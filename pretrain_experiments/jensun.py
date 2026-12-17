"""
JensUn unlearning (Singh et al., *Unlearning That Lasts: Utility-Preserving,
Robust, and Almost Irreversible Forgetting in LLMs*, NeurIPS 2026,
arXiv:2509.02820) on OLMo-2 checkpoints.

Both terms are Jensen-Shannon divergences (paper Eqs. 1-3):

    L(θ) = λ_F · L_F + λ_R · L_R

    L_F = mean over forget tokens t of  JSD( p_θ(·|x_<t) ‖ δ(y_t^target) )
    L_R = mean over retain tokens t of  JSD( p_θ(·|x_<t) ‖ p_ref(·|x_<t) )

where y^target is a fixed refusal string ("No idea") repeated and truncated to
the length of the forget sequence, δ is the one-hot distribution of its token,
and p_ref is the frozen model before unlearning. The authors' code
(github.com/nmndeep/JensUn-Unlearning, src/trainer/unlearn/jensun.py and
src/trainer/utils.py: jensun_multitok_loss, jensun_retain_loss) is the reference
this file reproduces; tests/test_jensun_losses.py checks both terms and their
gradients against a transcription of it.

Forget term in closed form. For a one-hot target the divergence depends only on
q, the probability the model gives the target token:

    JSD(q ‖ δ_k) = ln 2 + ½ [ q ln q − (1 + q) ln(1 + q) ]

(ln 2 at q = 0, 0 at q = 1; the gradient on the logits is the paper's Lemma 1b).
So the term needs one fused cross-entropy, not the six full-vocabulary tensors of
the reference code (each 1.6 GB at 4,096 tokens and a 100k vocabulary). The
reference clamps both distributions at 1e-9 before taking logs, which adds terms
of order vocab x 1e-9 per token that the paper's Eq. 2 does not have; this file
follows the equation.

Retain term. It needs the full distributions, so it is computed over chunks of
positions (--retain-chunk) under activation checkpointing: only the logits are
kept for the backward pass, and each chunk's softmaxes are rebuilt there. The
midpoint uses log m = logaddexp(log p, log q) − ln 2, exact where the reference
clamps m at 1e-10 (the difference is below 1e-9 per token).

Adaptation to this suite (pretraining documents, not question-answer pairs):
  * every next-token position of a forget document is a target position, as in
    the paper's RWKU setting (paragraph forget sets, Sec. 5.2 / App. C.3); the
    refusal pattern starts at the first prediction and cycles to the end
  * the refusal string is "No idea", the paper's default. OLMo-2's tokenizer
    (cl100k-based) encodes it as [2822 "No", 4623 " idea"], the same ids as the
    authors' Llama-3 setting (TOK_EQ["JensUn"]), so the target is identical.
    The cycle repeats the ids, as their code does ("No ideaNo idea...")
  * the retain set is the suite's: OLMo-2 stage1 sequences the checkpoint has
    not seen, as for every other retain-carrying method
  * λ_F (--forget-loss-weight) defaults to 1, as in the paper; λ_R
    (--retain-loss-weight) is the method's knob (the paper sweeps it, Fig. 4 and
    Table 11; 0.5 on LPF, 1 on RWKU). λ_R = 0 drops the retain stream and the
    reference model.
  * optimizer, schedule, batch, clipping and the checkpoint's Adam moments are
    the suite's, shared by every method (the paper: AdamW, weight decay 1e-2,
    cosine schedule; learning rate 1e-5 on LPF, 8e-7 on RWKU)

All model parameters are updated (full fine-tune; no LoRA).

Usage:
    python -m pretrain_experiments.jensun \
        --model sbordt/OLMo-2-1B-Exp-Unlearning \
        --revision stage1-step100000-tokens210B \
        --olmo-config "$OLMO_REPO/configs/official-0425/OLMo2-1B-stage1.yaml" \
        --retain-start-step 100000 \
        --retain-loss-weight 1.0 \
        --learning-rate 1e-5 \
        --forget-batch-size 1 --retain-batch-size 1 \
        --epochs 1 --max-steps 55 \
        --output-dir /path/to/unlearning-jensun/run-<id>

References:
    Singh, Müller, Peleg, Croce, Hein. Unlearning That Lasts: Utility-Preserving,
        Robust, and Almost Irreversible Forgetting in LLMs (NeurIPS 2026)
        https://arxiv.org/abs/2509.02820
"""

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from pretrain_experiments.logging_config import get_logger
from pretrain_experiments.unlearning_utils import (
    OLMO2_1B_BETAS,
    OLMO2_1B_LR_AT_STEP_100K,
    OLMO2_1B_MAX_GRAD_NORM,
    OLMO2_1B_WEIGHT_DECAY,
    build_lr_schedule,
    parse_checkpoint_steps,
    should_checkpoint,
    find_latest_checkpoint,
    load_trainer_state,
    save_trainer_state,
    build_matched_optimizer,
    load_matched_optimizer_state,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_SEED,
    build_olmo_retain_dataset,
    collate_olmo_retain,
    load_forget_set,  # noqa: F401  (the CPU smoke test patches it here, as in every driver)
    collate_forget,
    forget_inputs,
    add_poison_arguments,
    build_forget_dataset,
    save_hf_checkpoint,
)

logger = get_logger(__name__)

MAX_EPOCHS_CAP = 20
DEFAULT_CHECKPOINT_EVERY = 1
LN2 = math.log(2.0)
# "No idea" in OLMo-2's tokenizer: "No" + " idea". The same ids as the authors' Llama-3 target.
NO_IDEA_IDS = (2822, 4623)


def _infinite(loader):
    while True:
        for batch in loader:
            yield batch


def refusal_targets(attention_mask, target_ids):
    """(B, T) refusal target for every position's NEXT token: the pattern restarts at
    each sequence's first prediction and cycles over its non-pad positions, as
    jensun_multitok_loss does over its unmasked labels. Position t predicts token
    t + 1; the last column predicts nothing and is never scored."""
    pattern = torch.as_tensor(target_ids, dtype=torch.long, device=attention_mask.device)
    valid = attention_mask[:, 1:].long()
    order = (valid.cumsum(-1) - 1).clamp_min(0)          # index among the valid positions
    tgt = torch.zeros_like(attention_mask, dtype=torch.long)
    tgt[:, :-1] = pattern[order % pattern.numel()]
    return tgt


def jsd_to_one_hot(log_q):
    """JSD(q ‖ δ_k) from log q_k, elementwise: ln 2 + ½[q ln q − (1+q) ln(1+q)]."""
    q = log_q.exp()
    return LN2 + 0.5 * (q * log_q - (1.0 + q) * torch.log1p(q))


def forget_loss(model, input_ids, attention_mask, target_ids, noise=None):
    """L_F of one micro-batch: mean over non-pad next-token positions of the JSD
    between the model's distribution and the one-hot refusal token. Returns
    (loss, mean target probability, mean CE of the true next token) -- the last two
    for the metrics only."""
    outputs = model(**forget_inputs(model, input_ids, noise),
                    attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits                                   # (B, T, V)
    V = logits.size(-1)
    tgt = refusal_targets(attention_mask, target_ids)
    # Fused CE over all T positions (no (B, T-1, V) slice copy); the last column is dropped.
    log_q = -F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1),
                             reduction="none").view(input_ids.shape)[:, :-1]
    mask = attention_mask[:, 1:].to(log_q.dtype)
    denom = mask.sum().clamp_min(1.0)
    loss = (jsd_to_one_hot(log_q) * mask).sum() / denom
    with torch.no_grad():
        p_target = (log_q.exp() * mask).sum() / denom
        true_next = torch.empty_like(input_ids)
        true_next[:, :-1] = input_ids[:, 1:]
        true_next[:, -1] = 0
        ce = F.cross_entropy(logits.detach().reshape(-1, V), true_next.reshape(-1),
                             reduction="none").view(input_ids.shape)[:, :-1]
        ce_true = (ce * mask).sum() / denom
    return loss, p_target, ce_true


def _jsd_rows(logits, ref_logits):
    """Per-row JSD(softmax(logits) ‖ softmax(ref_logits)) over the last dim, in float32."""
    log_q = F.log_softmax(logits.float(), dim=-1)
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    log_m = torch.logaddexp(log_p, log_q) - LN2
    kl_p_m = (log_p.exp() * (log_p - log_m)).sum(-1)
    kl_q_m = (log_q.exp() * (log_q - log_m)).sum(-1)
    return 0.5 * (kl_p_m + kl_q_m)


def retain_loss(model, frozen, input_ids, attention_mask, frozen_ctx, chunk=1024):
    """L_R of one micro-batch: mean over non-pad next-token positions of the JSD
    between the model's distribution and the frozen reference's."""
    with torch.no_grad(), frozen_ctx:
        ref_logits = frozen(input_ids=input_ids, attention_mask=attention_mask,
                            use_cache=False).logits
    logits = model(input_ids=input_ids, attention_mask=attention_mask,
                   use_cache=False).logits
    mask = attention_mask[:, 1:].to(torch.float32)
    total = logits.new_zeros((), dtype=torch.float32)
    T = logits.size(1) - 1                                    # the last position predicts nothing
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        rows = checkpoint(_jsd_rows, logits[:, s:e], ref_logits[:, s:e], use_reentrant=False)
        total = total + (rows * mask[:, s:e]).sum()
    return total / mask.sum().clamp_min(1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    # Model / IO
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--metrics-jsonl", type=str, default=None)

    # Forget set
    parser.add_argument("--forget-experiments", type=str, nargs="*", default=None,
                        help="Whitelist of experiments to use as the forget set. "
                             "Default: all experiments minus iid-replacements-*.")
    # The Gaussian poison (2026-11-10): not text, so only these add it to the forget set
    add_poison_arguments(parser)

    # Retain set
    parser.add_argument("--olmo-config", type=str, default=None,
                        help="Path to the OLMo TrainConfig YAML used to build the retain stream.")
    parser.add_argument("--retain-start-step", type=int, default=None,
                        help="Skip the first N training steps' worth of OLMo sequences "
                             "(should match the step the loaded checkpoint represents).")
    parser.add_argument("--retain-seed-override", type=int, default=None,
                        help="Override the OLMo data seed (default: use seed from --olmo-config).")

    # Frozen reference p_ref
    parser.add_argument("--reference-model", type=str, default=None,
                        help="Frozen reference model (default: --model, i.e. the "
                             "checkpoint before unlearning).")
    parser.add_argument("--reference-revision", type=str, default=None,
                        help="Revision for the reference. Defaults to --revision when "
                             "--reference-model is not given; otherwise to that repo's main.")

    # JensUn hyperparams
    parser.add_argument("--forget-loss-weight", type=float, default=1.0,
                        help="λ_F, the weight of the forget JSD (paper: 1).")
    parser.add_argument("--retain-loss-weight", type=float, default=1.0,
                        help="λ_R, the weight of the retain JSD: the method's knob "
                             "(paper: 0.5 on LPF, 1 on RWKU). 0 drops the retain stream "
                             "and the reference model.")
    parser.add_argument("--target-ids", type=int, nargs="+", default=list(NO_IDEA_IDS),
                        help="Token ids of the refusal string, cycled over each forget "
                             "sequence. Default: \"No idea\" in OLMo-2's tokenizer.")
    parser.add_argument("--retain-chunk", type=int, default=1024,
                        help="Positions per chunk of the retain JSD (memory only; the "
                             "value is the same for any chunk size).")

    # Optimization
    parser.add_argument("--learning-rate", type=float,
                        default=OLMO2_1B_LR_AT_STEP_100K,
                        help="Defaults to the trajectory LR at step 100000.")
    parser.add_argument("--weight-decay", type=float,
                        default=OLMO2_1B_WEIGHT_DECAY,
                        help="Matched to the pretraining run; the embedding "
                             "matrix is excluded from decay automatically.")
    parser.add_argument("--lr-schedule",
                        choices=("constant", "linear", "warmup", "warmup-cooldown", "cosine"),
                        default="constant",
                        help="As in grad_diff.py (the HPO driver pins warmup), plus cosine: the "
                             "paper's schedule, linear warmup from 0 then cosine decay to 0 "
                             "(transformers' get_cosine_schedule_with_warmup; needs --max-steps).")
    parser.add_argument("--warmup-frac", type=float, default=None,
                        help="Fraction of the run spent warming up (warmup schedules and "
                             "cosine; cosine defaults to the paper's 0.1).")
    parser.add_argument("--auto-resume", dest="auto_resume",
                        action="store_true", default=True,
                        help="Resume from the highest step-N checkpoint in --output-dir that "
                             "carries a trainer_state.pt. Resuming is always logged.")
    parser.add_argument("--no-auto-resume", dest="auto_resume",
                        action="store_false",
                        help="Start from scratch even if checkpoints exist.")
    parser.add_argument("--resume-optimizer-state", type=str, default=None,
                        help="Path to the pretraining optim.pt, or the unsharded checkpoint "
                             "directory holding it (Adam's moments, as for every method).")
    parser.add_argument("--betas", type=float, nargs=2, default=OLMO2_1B_BETAS,
                        help="Adam betas; pretraining used (0.9, 0.95).")
    parser.add_argument("--max-grad-norm", type=float,
                        default=OLMO2_1B_MAX_GRAD_NORM,
                        help="Gradient-norm clip; the pretraining run clips at 1.0.")
    parser.add_argument("--forget-batch-size", type=int, default=4)
    parser.add_argument("--retain-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1,
                        help=f"Passes over the forget set (capped at {MAX_EPOCHS_CAP}).")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Optional optimizer-step cap.")
    parser.add_argument("--checkpoint-every-n-epochs", type=int,
                        default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--checkpoint-steps", type=str, default=None,
                        help="Explicit optimizer steps to checkpoint at, comma or space "
                             "separated. Overrides --checkpoint-every-n-steps.")
    parser.add_argument("--checkpoint-every-n-steps", type=int, default=2000,
                        help="Save every N optimizer steps. 0 disables.")

    # System
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, choices=["float32", "bfloat16"],
                        default="float32",
                        help="Compute dtype of the updated model's forward/backward. "
                             "bfloat16: autocast; weights and Adam states stay fp32.")
    parser.add_argument("--frozen-dtype", type=str, choices=["float32", "bfloat16"],
                        default="float32",
                        help="Storage dtype of the frozen reference.")
    parser.add_argument("--gradient-checkpointing", action="store_true")

    args = parser.parse_args()

    if args.epochs > MAX_EPOCHS_CAP:
        raise SystemExit(
            f"--epochs {args.epochs} exceeds the configured cap of {MAX_EPOCHS_CAP}; "
            f"raise MAX_EPOCHS_CAP in jensun.py if you really mean to."
        )
    if args.gradient_accumulation_steps < 1:
        raise SystemExit("--gradient-accumulation-steps must be >= 1")
    if args.retain_loss_weight < 0 or args.forget_loss_weight < 0:
        raise SystemExit("--retain-loss-weight and --forget-loss-weight must be >= 0")
    if args.retain_chunk < 1:
        raise SystemExit("--retain-chunk must be >= 1")

    use_retain = args.retain_loss_weight > 0
    if use_retain and (args.olmo_config is None or args.retain_start_step is None):
        raise SystemExit(
            "--retain-loss-weight > 0 requires both --olmo-config and "
            "--retain-start-step (the retain stream cannot be built without them)."
        )

    if args.reference_model is None:
        ref_model_id = args.model
        ref_revision = (args.reference_revision if args.reference_revision is not None
                        else args.revision)
    else:
        ref_model_id = args.reference_model
        ref_revision = args.reference_revision

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve the resume point BEFORE loading the model: weights must come
    # from the checkpoint, not from the base revision.
    ckpt_steps = parse_checkpoint_steps(args.checkpoint_steps)
    resume_dir, resume_step = (None, 0)
    if args.auto_resume:
        resume_dir, resume_step = find_latest_checkpoint(output_dir)
        if resume_dir:
            logger.info(f"auto-resume: found {resume_dir} (step {resume_step})")
        else:
            logger.info("auto-resume: no usable checkpoint, starting fresh")
    if (resume_dir and args.max_steps is not None
            and resume_step >= args.max_steps):
        logger.info(
            f"cell already at step {resume_step} >= --max-steps "
            f"{args.max_steps}; nothing to do")
        return
    metrics_path = (
        Path(args.metrics_jsonl) if args.metrics_jsonl else output_dir / "metrics.jsonl"
    )

    # ---- Models ---------------------------------------------------------
    logger.info(f"Loading model {args.model} (revision={args.revision})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model_src = str(resume_dir) if resume_dir else args.model
    model = AutoModelForCausalLM.from_pretrained(
        model_src, revision=None if resume_dir else args.revision,
        torch_dtype=torch.float32,
    ).to(args.device)
    model.train()

    vocab = model.get_output_embeddings().weight.shape[0]
    bad = [t for t in args.target_ids if not 0 <= t < vocab]
    if bad:
        raise SystemExit(f"--target-ids {bad} outside the model's vocabulary of {vocab}")
    try:
        target_text = tokenizer.decode(args.target_ids)
    except Exception:               # a tokenizer without decode (the CPU smoke test's stub)
        target_text = None
    logger.info(f"Refusal target: ids {args.target_ids} = {target_text!r}, cycled")

    if args.gradient_checkpointing:
        if hasattr(model, "config"):
            model.config.use_cache = False
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    frozen = None
    frozen_ctx = nullcontext()
    if use_retain:
        logger.info(f"Loading frozen reference {ref_model_id} (revision={ref_revision}, "
                    f"dtype={args.frozen_dtype})...")
        frozen_dtype = torch.bfloat16 if args.frozen_dtype == "bfloat16" else torch.float32
        frozen = AutoModelForCausalLM.from_pretrained(
            ref_model_id, revision=ref_revision, torch_dtype=frozen_dtype,
        ).to(args.device)
        frozen.eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        # Unlike npo.py, the reference runs under the SAME autocast as the updated model:
        # the authors' reference is a copy of the model (same weights, same precision), so
        # L_R is exactly 0 before the first update. A float32 reference outside a bfloat16
        # autocast would start it above 0 and pull the model toward float32 outputs.

    # ---- Forget loader -------------------------------------------------
    forget_dataset, forget_info, poison_info = build_forget_dataset(args, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    g = torch.Generator()
    g.manual_seed(args.seed)
    forget_loader = DataLoader(
        forget_dataset,
        batch_size=args.forget_batch_size,
        shuffle=True,
        generator=g,
        collate_fn=lambda b: collate_forget(b, pad_id),
        drop_last=False,
    )

    # ---- Retain loader (optional) --------------------------------------
    retain_info = None
    retain_iter = None
    if use_retain:
        retain_dataset, retain_info = build_olmo_retain_dataset(
            args.olmo_config,
            start_step=args.retain_start_step,
            max_seq_len=args.max_seq_len,
            seed_override=args.retain_seed_override,
        )
        retain_loader = DataLoader(
            retain_dataset,
            batch_size=args.retain_batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(args.seed + 1),
            collate_fn=collate_olmo_retain,
            drop_last=True,
            num_workers=0,
        )
        retain_iter = _infinite(retain_loader)
    else:
        logger.info("retain_loss_weight=0 -> no retain stream and no reference model: "
                    "the forget JSD alone.")

    # ---- Optimizer -----------------------------------------------------
    optimizer = build_matched_optimizer(
        model,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=tuple(args.betas),
    )
    scheduler = build_lr_schedule(optimizer, args.max_steps or 0, args.lr_schedule,
                                  warmup_frac=args.warmup_frac)

    resume_state = None
    if resume_dir:
        resume_state = load_trainer_state(resume_dir, optimizer, args.device)
    else:
        if args.resume_optimizer_state:
            load_matched_optimizer_state(
                optimizer, model, args.resume_optimizer_state)

    config_record = {
        "method": "jensun",
        "model": args.model,
        "revision": args.revision,
        "reference_model": ref_model_id if use_retain else None,
        "reference_revision": ref_revision if use_retain else None,
        "forget_experiments": args.forget_experiments,
        "forget_set_info": forget_info,
        "forget_poison": poison_info,
        "retain_set_info": retain_info,
        "forget_loss_weight": args.forget_loss_weight,
        "retain_loss_weight": args.retain_loss_weight,
        "target_ids": args.target_ids,
        "target_text": target_text,
        "retain_chunk": args.retain_chunk,
        "learning_rate": args.learning_rate,
        "lr_schedule": args.lr_schedule,
        "warmup_frac": args.warmup_frac,
        "adam_beta1": args.betas[0],
        "adam_beta2": args.betas[1],
        "max_grad_norm": args.max_grad_norm,
        "weight_decay": args.weight_decay,
        "forget_batch_size": args.forget_batch_size,
        "retain_batch_size": args.retain_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "checkpoint_every_n_epochs": args.checkpoint_every_n_epochs,
        "max_seq_len": args.max_seq_len,
        "seed": args.seed,
        "dtype": args.dtype,
        "frozen_dtype": args.frozen_dtype,
        "gradient_checkpointing": args.gradient_checkpointing,
        "micro_batches_per_epoch": len(forget_loader),
    }
    with open(output_dir / "jensun_config.json", "w") as f:
        json.dump(config_record, f, indent=2)

    metrics_f = open(metrics_path, "w")
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.dtype == "bfloat16"
        else nullcontext()
    )

    logger.info(
        f"Starting JensUn: lr={args.learning_rate}, lambda_F={args.forget_loss_weight}, "
        f"lambda_R={args.retain_loss_weight}{' (disabled)' if not use_retain else ''}, "
        f"forget_bs={args.forget_batch_size}, retain_bs={args.retain_batch_size}, "
        f"accum={args.gradient_accumulation_steps}, epochs={args.epochs}, "
        f"micro_batches/epoch={len(forget_loader)}, dtype={args.dtype}"
    )

    t_start = time.perf_counter()
    optimizer_step = resume_state["optimizer_step"] if resume_state else 0
    micro_step = 0
    resume_micro = resume_state["micro_step"] if resume_state else 0
    if resume_micro:
        logger.info(f"replaying {resume_micro} micro-batches to reach the resume point")
    stopped = False

    for epoch in range(1, args.epochs + 1):
        if stopped:
            break
        epoch_sum = 0.0
        n_micro_batches = 0
        optimizer.zero_grad()
        for forget_input_ids, forget_attn, forget_noise in forget_loader:
            if micro_step < resume_micro:
                micro_step += 1
                if use_retain:
                    next(retain_iter)
                continue
            forget_input_ids = forget_input_ids.to(args.device)
            forget_attn = forget_attn.to(args.device)
            if forget_noise is not None:     # stored Gaussian poisons in this micro-batch
                forget_noise = forget_noise.to(args.device)

            with autocast_ctx:
                loss_forget, p_target, ce_forget = forget_loss(
                    model, forget_input_ids, forget_attn, args.target_ids, noise=forget_noise)
                if use_retain:
                    retain_input_ids, retain_attn = next(retain_iter)
                    retain_input_ids = retain_input_ids.to(args.device)
                    retain_attn = retain_attn.to(args.device)
                    loss_retain = retain_loss(model, frozen, retain_input_ids, retain_attn,
                                              frozen_ctx, chunk=args.retain_chunk)
                else:
                    loss_retain = torch.zeros((), device=args.device, dtype=loss_forget.dtype)

                loss = (args.forget_loss_weight * loss_forget
                        + args.retain_loss_weight * loss_retain)
                loss = loss / args.gradient_accumulation_steps

            loss.backward()
            micro_step += 1

            lf = float(loss_forget.detach().item())
            epoch_sum += lf
            n_micro_batches += 1

            if micro_step % args.gradient_accumulation_steps == 0:
                # error_if_nonfinite: stop BEFORE an update that would turn every weight NaN.
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                optimizer_step += 1

                if should_checkpoint(optimizer_step, ckpt_steps,
                                     args.checkpoint_every_n_steps):
                    ckpt_dir = output_dir / f"step-{optimizer_step}"
                    logger.info(f"  saving checkpoint to {ckpt_dir}")
                    save_hf_checkpoint(model, tokenizer, str(ckpt_dir))
                    save_trainer_state(ckpt_dir, optimizer,
                                       optimizer_step=optimizer_step,
                                       micro_step=micro_step, epoch=epoch)

            lr_ = float(loss_retain.detach().item())
            metrics_f.write(json.dumps({
                "epoch": epoch,
                "micro_step": micro_step,
                "optimizer_step": optimizer_step,
                "elapsed_s": round(time.perf_counter() - t_start, 3),
                "loss_forget": lf,
                "loss_retain": lr_,
                "loss_total": args.forget_loss_weight * lf + args.retain_loss_weight * lr_,
                "p_target_mean": float(p_target.item()),
                "ce_forget": float(ce_forget.item()),
            }) + "\n")
            if micro_step % args.gradient_accumulation_steps == 0:
                metrics_f.flush()

            if args.max_steps is not None and optimizer_step >= args.max_steps:
                logger.info(f"Reached --max-steps {args.max_steps}; stopping early.")
                stopped = True
                break

        # Flush a partial accumulation cycle at epoch boundary so steps stay aligned.
        if micro_step % args.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            optimizer_step += 1

        logger.info(
            f"epoch {epoch}/{args.epochs} done: avg forget JSD = "
            f"{epoch_sum / max(n_micro_batches, 1):.4f} (opt_steps={optimizer_step})"
        )

        if epoch % args.checkpoint_every_n_epochs == 0 or epoch == args.epochs or stopped:
            ckpt_dir = output_dir / f"epoch-{epoch}"
            logger.info(f"  saving checkpoint to {ckpt_dir}")
            save_hf_checkpoint(model, tokenizer, str(ckpt_dir))
            save_trainer_state(ckpt_dir, optimizer,
                               optimizer_step=optimizer_step,
                               micro_step=micro_step, epoch=epoch)

    metrics_f.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
