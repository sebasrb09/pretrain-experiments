# shellcheck shell=bash
#
# Site-agnostic body of one Pareto-sweep cell. NOT executable on its own and
# NOT an sbatch script: it carries no SLURM directives, loads no modules, and
# assumes the caller has already
#
#   - activated a Python environment with pretrain_experiments importable,
#   - cd'ed to the repository root,
#   - exported any site-specific defaults (OUTPUT_ROOT, OLMO_CONFIG, HF_HOME).
#
# Sourced by the per-site wrappers:
#   internal/uwiki/unlearn_cell_1B.sh       (galvani / ferranti)
#   internal/meluxina/unlearn_cell_1B.sh    (MeluXina)
#
# Everything about WHAT is run -- method dispatch, budget model, argument
# construction -- lives here, so the two sites cannot drift apart.
#
# Budget model:
#
#     steps = (|D_f| / TOTAL_BATCH) * epochs,   capped at HARD_STEP_CAP
#
#   - TOTAL_BATCH (forget sequences per optimizer step) is IDENTICAL for every
#     method, so the step count is a function of the epoch count alone.
#   - EPOCHS defaults per method to that method's own published protocol
#     (10 for NPO/SimNPO/GA/GradDiff, 8 for CE-U, 5 for WGA/SatImp). RMU is the
#     exception: its paper budgets ~100-200 optimizer steps rather than epochs.
#   - HARD_STEP_CAP (default 100) BINDS for every method: one epoch is 10249
#     steps, so no method completes an epoch and the per-method EPOCHS values
#     below are inert. Every cell runs exactly HARD_STEP_CAP steps.
#
#     100 is MEASURED. The LR range test fits ce_forget rate vs LR on the real
#     forget set (which starts at 1.793 nats):
#         gradient-ascent   rate ~ LR^1.22   SUPERlinear -- the 1/p factor
#                                            accelerating as p_true collapses
#         ce-u              rate ~ LR^0.87   SUBlinear -- the bounded
#                                            -log(1-q) loss self-limiting
#     Extrapolating each method's grid to a common budget:
#         steps    gradient-ascent span     ce-u span
#           50       +0.2 .. +3.5           +0.5 .. +10.0
#          100       +0.4 .. +7.0           +1.0 .. +20.0
#          500       +2.1 .. +35.2          +5.2 .. +100.2
#     The budget must be small enough that the LOW rung is still barely moving
#     and the TOP rung has just collapsed -- that spread is what the Pareto
#     curve is made of. By 500 steps every rung is past +10 nats and all four
#     dots pile into the same corner of the plot. 100 gives gradient-ascent
#     +0.4..+7.0 and wga +0.5..+6.8, which is the shape we want.
#
#     A consequence worth knowing: at 100 steps the per-job cost is ~25 min of
#     training, so tokenizing the 5.2M-text forget set now DOMINATES each job.
#     Caching the tokenized forget set is the next thing worth optimizing.
#
# Within a method, only the designated curve knob varies.
#
# Required env vars:
#   METHOD - gradient-ascent | grad-diff | npo | simnpo | rmu | ce-u | wga | satimp | jensun
#   VALUE  - value of that method's curve knob
#
# Curve knob per method:
#   gradient-ascent, ce-u  learning rate
#   grad-diff, jensun      retain loss weight (lambda; JensUn's lambda_R)
#   npo, simnpo            beta
#   rmu                    steering coefficient c
#   wga, satimp            beta1
#
# See the per-site wrappers for the full list of optional env vars.

: "${METHOD:?set METHOD (gradient-ascent|grad-diff|npo|simnpo|rmu|ce-u|wga|satimp|jensun)}"
: "${VALUE:?set VALUE (curve-knob value for this method)}"

# Both defaults are taken from the OLMo-2 1B stage1 config that the retain
# stream is already built from (configs/official-0425/OLMo2-1B-stage1.yaml):
#   global_train_batch_size: 512      -> TOTAL_BATCH
#   device_train_microbatch_size: 4   -> MICRO_BATCH
# so accumulation lands at 512/4 = 128.
#
#
# MICRO_BATCH is bounded by TOKENS PER FORWARD, not by sequence count, and the
# binding term is the vocabulary projection: logits are tokens x ~100k vocab in
# fp32, plus their gradient. At 8 x 4096 = 32768 tokens that is ~26 GB of logits
# on top of ~24 GB of fp32 weights/grads/Adam and ~45 GB of bf16 activations --
# MEASURED to OOM at 92.84 of 93.09 GiB on a 94 GB H100.
#
# Padding makes the worst case the common case: verbatim-memorization is 5.1% of
# the forget set and every one of its documents is exactly 4096 tokens, so ~34%
# of micro-batches of 8 contain one and pad all eight to full length.
#
# 2 x 4096 = 8192 tokens per forward. The note in internal/asc/unlearn_cell_1B.sh
# recommending 32 predates the move to 4096 and budgets no activation memory at
# all; do not follow it without measuring.
#
# MAX_SEQ_LEN is 4096, OLMo's own sequence length, so nothing is truncated.
# At 1024 the forget set lost 8.4% of its documents' tails, concentrated
# entirely in two experiments that sit above any lower cap:
#   verbatim-memorization    median 4096 -- EVERY document, cut to a quarter
#   iid-replacements-ratio   median 2050 -- 71.5% truncated
# and every retain sequence was sliced 4096 -> 1024. Training on a quarter of
# each verbatim sequence while evaluating memorization over all of it is the
# most likely reason that axis showed no separation at all (712/710/710).
# The forget side is dynamically padded (collate_pad pads to the batch max)
# and its median document is 180 tokens, so raising the cap costs far less
# than 4x there; the retain side is exactly 4x.
TOTAL_BATCH="${TOTAL_BATCH:-512}"
MICRO_BATCH="${MICRO_BATCH:-}"   # resolved by method below
# EPOCHS defaults PER METHOD to that method's published protocol (see the
# dispatch table below). Setting EPOCHS overrides every method at once.
EPOCHS_OVERRIDE="${EPOCHS:-}"
MAX_STEPS_OVERRIDE="${MAX_STEPS:-}"
HARD_STEP_CAP="${HARD_STEP_CAP:-10000}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
SEED="${SEED:-42}"

# The unlearning trajectory branch (step100000-unsharded) is OLMo-native and
# carries no HF weights, so it cannot be named as a --revision. It has to be
# converted first with OLMo/scripts/convert_olmo2_to_hf.py; MODEL points at the
# result. Do NOT fall back to stage1-step100000-tokens210B: that branch has had
# 10k steps of LR annealing to zero applied, so pairing it with optim.pt from
# the un-annealed branch would put the resumed moments on weights that diverged
# over 10k steps.
MODEL="${MODEL:-${PE_DATA:-${DATA:-$HOME}}/checkpoints/1B-Exp-Unlearning-step100000-hf}"
REVISION="${REVISION:-}"

# That default is a LOCAL directory, and PE_DATA/DATA are unset on sites other
# than the one it was converted on -- so it silently degrades to
# $HOME/checkpoints/... there. transformers then cannot find the directory,
# falls through to treating the path as a Hub repo id, and dies with
#   HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'
# which names the symptom and hides the cause. Fail here instead, while the
# cause is still on screen.
case "$MODEL" in
  /*|./*|../*)
    if [ ! -d "$MODEL" ]; then
      echo "ERROR: MODEL is a local directory that does not exist:" >&2
      echo "         $MODEL" >&2
      echo "" >&2
      echo "       That is this script's 1B default, which means MODEL did not" >&2
      echo "       reach the job. Pass it explicitly, e.g. for 2.7B:" >&2
      echo "         MODEL=sbordt/OLMo-2-2.7B-Exp-Unlearning" >&2
      echo "         REVISION=stage1-step100000-tokens210B" >&2
      echo "         OPTIM_REPO=sbordt/OLMo-2-2.7B-Exp-Unlearning" >&2
      echo "         OPTIM_REVISION=step100000-unsharded" >&2
      echo "" >&2
      echo "       OPTIM_REPO must match the model SIZE: the default pulls 1B" >&2
      echo "       moments, which are the wrong shape for any other model." >&2
      exit 1
    fi ;;
esac

# Adam moments from the same checkpoint. "auto" resolves the hub cache (no
# download if it is already there); set RESUME_OPTIM="" to start from zeroed
# moments instead, which costs the first few hundred steps to rebuilding
# second-moment estimates the pretraining run already had.
RESUME_OPTIM="${RESUME_OPTIM-auto}"
# RESUME_OPTIM=none is an EXPLICIT request for zeroed moments, and it exists
# because an empty value cannot be forwarded reliably. sbatch --export carries
# only non-empty VAR=VALUE pairs, so `RESUME_OPTIM=` reaches the job through
# --export=ALL alone; if that ever fails to propagate, the default "auto" takes
# over and downloads optim.pt from the CONTINUOUS checkpoint. Pairing those
# moments with the DECAYED release (sbordt/OLMo-2-1B-Exp@main, which ships no
# optimizer state at all) is silently wrong -- the run trains and reports
# nothing unusual. "none" is a non-empty token, so it always survives the trip.
[ "$RESUME_OPTIM" = "none" ] && RESUME_OPTIM=""
# Where "auto" pulls Adam's moments from. The defaults are the 1B unsharded
# branch -- what every run so far used -- so this changes nothing for existing
# or already-queued jobs (this file is sourced at job runtime, not submit time).
#
# It MUST be overridden for any other model size. Moments are per-parameter, so
# 2.7B's optim.pt is a different shape entirely; leaving this at the 1B default
# while training 2.7B asks for one model's moments on another model's weights.
OPTIM_REPO="${OPTIM_REPO:-sbordt/OLMo-2-1B-Exp-Unlearning}"
OPTIM_REVISION="${OPTIM_REVISION:-step100000-unsharded}"
if [ "$RESUME_OPTIM" = "auto" ]; then
  RESUME_OPTIM="$(python -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download('${OPTIM_REPO}', 'optim.pt',
                      revision='${OPTIM_REVISION}'))" 2>&1)" || {
    echo "ERROR: could not resolve optim.pt from the hub:" >&2
    echo "$RESUME_OPTIM" | sed 's/^/       /' >&2
    echo "       Set RESUME_OPTIM=/path/to/optim.pt, or RESUME_OPTIM= to skip." >&2
    exit 1
  }
fi
# Fail loudly rather than silently training from zeroed moments: an empty or
# missing path here would otherwise just drop the flag below.
if [ -n "$RESUME_OPTIM" ] && [ ! -f "$RESUME_OPTIM" ]; then
  echo "ERROR: RESUME_OPTIM does not point at a file: '$RESUME_OPTIM'" >&2
  exit 1
fi
OLMO_CONFIG="${OLMO_CONFIG:-$HOME/OLMo/configs/official-0425/OLMo2-1B-stage1.yaml}"
START_STEP="${START_STEP:-100000}"

RUN_TAG="${RUN_TAG:-1B-pareto}"
DTYPE="${DTYPE:-bfloat16}"
FROZEN_DTYPE="${FROZEN_DTYPE:-float32}"
GRAD_CKPT="${GRAD_CKPT:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/pretrain-experiments/unlearning-pareto}"

scontrol show job "${SLURM_JOB_ID:-}" 2>/dev/null || true
# rocm-smi on AMD (LUMI), nvidia-smi on NVIDIA (MUSICA, MeluXina, u:wiki).
# Neither is required; this is only for the log.
nvidia-smi 2>/dev/null || rocm-smi 2>/dev/null || echo "  (no GPU query tool on PATH)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -c "import torch, transformers, datasets, pretrain_experiments; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())" \
  || { echo "ERROR: torch / pretrain_experiments not importable on $(hostname)" >&2; exit 1; }

set -e
set -u
set -o pipefail

# ---------------------------------------------------------------------------
# Method dispatch
#
# Three of the eight methods route through reweighted_ga.py, which subsumes
# them exactly:
#   gradient-ascent = beta1 0, beta2 0, lambda 0  -> w_i == 1, loss == -mean CE,
#                     i.e. vanilla gradient ascent. Routed here rather than to
#                     gradient_ascent.py because that driver hard-requires a
#                     SINGLE --forget-experiment and has no --max-steps, so it
#                     cannot run the library-default forget set under this budget.
#   wga             = beta2 0, lambda 0
#   satimp          = beta2 1, lambda 1
#
# METHOD_EPOCHS is each method's PUBLISHED epoch count. These differ, on
# purpose: the budget is "every method at its own recommended protocol, under a
# shared hard step cap", not "every method at an identical step count".
#
#   npo        10   "we train for 10 epochs in unlearning"          (2404.05868)
#   simnpo     10   "trained for 10 epochs", TOFU + MUSE            (2410.07163)
#   ce-u        8   best result reported "by the 8th epoch"         (2503.01224)
#   wga         5   "executed over a total of 5 epochs"             (2502.19301)
#   satimp      5   5 epochs on TOFU                                (2505.11953)
#   grad-ascent 10  Jang Tab.3 -> 8-14 epochs to threshold at ~1B   (HYPER-PARAMS.md:43-53)
#   grad-diff   10  no native protocol; inherits the NPO/SimNPO TOFU setting
#                   where it is the paired retain-regularized baseline
#   rmu        n/a  the RMU paper budgets ~100-200 optimizer STEPS, not epochs,
#                   because it only updates down_proj of 3 layers. Expressed
#                   here as METHOD_MAX_STEPS, which binds long before 1 epoch.
# ---------------------------------------------------------------------------

USES_RETAIN=1        # does this method draw retain batches?
HAS_FROZEN=0        # does this method keep a second, frozen model resident?
KNOB=""              # knob name, used in the output path
MODULE=""
METHOD_EPOCHS=""
# LEARNING RATE. There are no longer per-method pins. Every driver defaults to
# OLMO2_1B_LR_AT_STEP_100K = 3.9856e-4, read from optim.pt of
# sbordt/OLMo-2-1B-Exp-Unlearning @ step100000-unsharded -- the checkpoint these
# runs continue from -- together with betas (0.9, 0.95), weight_decay 0.1 with
# the embedding matrix excluded, and gradient clipping at 1.0. The LR then
# decays linearly to zero over the run, the schedule the released checkpoints
# got from step 90k and the one mid-training uses.
#
# Setting LR overrides that for every method at once. The earlier per-method
# pins (6e-7 .. 5e-5) were calibrated against a different setup -- no clipping,
# a 100-step budget, and the ANNEALED step-100000 checkpoint rather than the
# non-decayed one -- and are not comparable to this trajectory.
LR_ARGS=()
[ -n "${LR:-}" ] && LR_ARGS=(--learning-rate "$LR")

METHOD_MAX_STEPS=""  # empty -> fall back to HARD_STEP_CAP
declare -a METHOD_ARGS=()

case "$METHOD" in
  gradient-ascent)
    MODULE="pretrain_experiments.reweighted_ga"; USES_RETAIN=0; KNOB="lr"
    METHOD_EPOCHS=10
    METHOD_ARGS+=(--method-label gradient-ascent --beta1 0.0 --beta2 0.0
                  --retain-loss-weight 0.0 --learning-rate "$VALUE")
    ;;
  ce-u)
    MODULE="pretrain_experiments.ce_u"; USES_RETAIN=0; KNOB="lr"
    METHOD_EPOCHS=8
    METHOD_ARGS+=(--learning-rate "$VALUE")
    ;;
  wga)
    MODULE="pretrain_experiments.reweighted_ga"; USES_RETAIN=0; KNOB="beta1"
    METHOD_EPOCHS=5
    # LR 3e-6 is the geometric middle of wga's MEASURED window (3e-7..1e-5 at
    # beta1=1). The old 1e-6 sat at the low end, which left no room for the
    # higher beta1 rungs -- see the beta1 grid note in launch_pareto_sweep_1B.sh.
    # RETAIN_WEIGHT (default 0: forget-only, as every WGA run before 2026-10-28) adds
    # the retain term SatImp has through the same driver, for the control that asks
    # whether WGA was disadvantaged without one; above 0 it draws the OLMo retain stream.
    case "${RETAIN_WEIGHT:-0}" in 0|0.0) ;; *) USES_RETAIN=1 ;; esac
    METHOD_ARGS+=(--method-label wga --beta1 "$VALUE" --beta2 0.0
                  --retain-loss-weight "${RETAIN_WEIGHT:-0.0}" "${LR_ARGS[@]}")
    ;;
  satimp)
    MODULE="pretrain_experiments.reweighted_ga"; USES_RETAIN=1; KNOB="beta1"
    METHOD_EPOCHS=5
    # beta2 defaults to the paper's 1.0, so nothing changes for existing runs,
    # but it is now sweepable: SatImp's published ablation lives in its GitHub
    # repo rather than the paper, and beta2 = 0 reduces the weight to p^beta1,
    # which is exactly WGA -- so the sweep also ties the two methods together.
    METHOD_ARGS+=(--method-label satimp --beta1 "$VALUE"
                  --beta2 "${SATIMP_BETA2:-1.0}"
                  --retain-loss-weight "${RETAIN_WEIGHT:-1.0}" "${LR_ARGS[@]}")
    ;;
  grad-diff)
    MODULE="pretrain_experiments.grad_diff"; USES_RETAIN=1; KNOB="lambda"
    METHOD_EPOCHS=10
    # LR 3e-6 is the TOP of grad-diff's measured window (3e-7..3e-6), against the
    # low-end bias used elsewhere. Two reasons it is safe here: its probes match
    # gradient ascent's almost exactly, and GA at 3e-6 is the one setting with a
    # MEASURED 100-step outcome (c4 ppl 20.19 -- damaged, not destroyed). grad-diff
    # at the same LR is GA plus a retain brake, so it can only be gentler. And
    # unlike wga, lambda does not scale the forget gradient, so there is no hidden
    # amplification across the grid.
    METHOD_ARGS+=(--retain-loss-weight "$VALUE" "${LR_ARGS[@]}")
    ;;
  npo)
    MODULE="pretrain_experiments.npo"; USES_RETAIN=1; KNOB="beta" HAS_FROZEN=1
    METHOD_EPOCHS=10
    METHOD_ARGS+=(--beta "$VALUE" --retain-loss-weight "${RETAIN_WEIGHT:-1.0}"
                  "${LR_ARGS[@]}" --frozen-dtype "$FROZEN_DTYPE")
    # SAM_RHO > 0: NPO+SAM (Fan et al. 2025), the robust-unlearning control of the rebuttal (2026-11-06)
    if [ -n "${SAM_RHO:-}" ]; then METHOD_ARGS+=(--sam-rho "$SAM_RHO"); fi
    ;;
  simnpo)
    MODULE="pretrain_experiments.simnpo"; USES_RETAIN=1; KNOB="beta"
    METHOD_EPOCHS=10
    # gamma defaults to SimNPO's published 0.0. HYPER-PARAMS.md:349 already
    # specifies the sweep gamma in {0, 0.5, 1.0, 2.0} at the winning beta, with
    # alpha_retain pinned at 1.0 so the two do not confound -- it was written
    # down and never runnable, because this line hardcoded the value.
    METHOD_ARGS+=(--beta "$VALUE" --gamma "${SIMNPO_GAMMA:-0.0}"
                  --retain-loss-weight "${RETAIN_WEIGHT:-1.0}"
                  "${LR_ARGS[@]}")
    ;;
  rmu)
    # 1B has 16 layers; HYPER-PARAMS.md maps the 179M anchor l=5 (of 12) to l=7.
    MODULE="pretrain_experiments.rmu"; USES_RETAIN=1; KNOB="c" HAS_FROZEN=1
    # RMU's paper budgets ~100-200 optimizer steps rather than epochs. Default
    # to HARD_STEP_CAP rather than a literal 200 so every method on the plot
    # gets the SAME step budget -- otherwise RMU's dots sit further along the
    # forgetting axis partly just from training twice as long, which is a
    # confound the Pareto comparison cannot separate. RMU_STEPS still overrides.
    METHOD_EPOCHS=1; METHOD_MAX_STEPS="${RMU_STEPS:-$HARD_STEP_CAP}"
    # RMU_NLAYERS: how many MLP down_proj matrices train, ending at the target
    # layer; the driver accepts 1 .. RMU_LAYER+1, so RMU_NLAYERS=8 with
    # RMU_LAYER=7 updates every layer up to it. The paper default is 3, and it was
    # hardcoded here until the loss logs showed 34 steps closing only 2-7% of the
    # distance to the steering target, with a sublinear response to learning rate
    # -- what an update scope too narrow to move the representation looks like.
    # It does NOT enter the output path (<RUN_TAG>/rmu/c-<value>), so runs that
    # differ only in RMU_NLAYERS need distinct RUN_TAGs or they overwrite.
    METHOD_ARGS+=(--steering-coef "$VALUE" --target-layer "${RMU_LAYER:-7}"
                  --alpha "${RMU_ALPHA:-1200.0}" --n-layers-to-update "${RMU_NLAYERS:-3}"
                  "${LR_ARGS[@]}" --frozen-dtype "$FROZEN_DTYPE")
    ;;
  jensun)
    # JensUn (Singh et al., NeurIPS 2026, arXiv:2509.02820; added 2026-12-09): Jensen-Shannon
    # divergence to a cycled "No idea" refusal on the forget set, and to the frozen model on the
    # retain set. VALUE is lambda_R, the retain weight the paper sweeps (0.5 on LPF, 1 on RWKU);
    # lambda_F stays at the paper's 1. 5 epochs: the paper's paragraph setting (RWKU, App. C.3).
    MODULE="pretrain_experiments.jensun"; USES_RETAIN=1; KNOB="lambda" HAS_FROZEN=1
    METHOD_EPOCHS=5
    METHOD_ARGS+=(--retain-loss-weight "$VALUE" "${LR_ARGS[@]}" --frozen-dtype "$FROZEN_DTYPE")
    ;;
  *)
    echo "ERROR: unknown METHOD '$METHOD'" >&2
    exit 1
    ;;
esac

# RETAIN_WEIGHT=0 turns npo / simnpo / satimp into their forget-only variants.
# This matters a lot on a cluster without the OLMo-2 stage1 memmap data: those
# three drivers guard the retain loader behind `use_retain = weight > 0`, so at
# 0 they never touch it and become runnable. For NPO that IS the paper's base
# method (the retain variant is NPO-RT); for SimNPO and SatImp it is a
# documented forget-only ablation, so label the runs accordingly.
#
# The other two are NOT separable and must not pretend to be:
#   grad-diff  the retain weight is its curve knob -- at 0 it IS plain
#              gradient ascent, so the method disappears
#   rmu        builds the retain stream unconditionally (rmu.py:285), no guard
case "${RETAIN_WEIGHT:-}" in
  0|0.0)
    case "$METHOD" in
      npo|simnpo|satimp)
        USES_RETAIN=0
        echo "  NOTE: RETAIN_WEIGHT=0 -> forget-only $METHOD, no OLMo retain stream"
        ;;
      grad-diff)
        echo "ERROR: RETAIN_WEIGHT=0 reduces grad-diff to plain gradient ascent." >&2
        echo "       Its retain weight is the curve knob; sweep VALUE instead." >&2
        exit 1 ;;
      jensun)
        echo "ERROR: jensun does not read RETAIN_WEIGHT: its retain weight lambda_R is the" >&2
        echo "       curve knob. VALUE=0 gives the forget-only variant." >&2
        exit 1 ;;
      rmu)
        echo "ERROR: rmu builds the retain stream unconditionally (rmu.py:285)." >&2
        echo "       It cannot run without the OLMo-2 stage1 memmap data." >&2
        exit 1 ;;
    esac
    ;;
esac

# MICRO_BATCH defaults BY METHOD. It is an accumulation-granularity choice --
# the effective batch is TOTAL_BATCH either way -- so this changes speed, not
# the experiment.
#
# MEASURED on a 94 GB H100 at 4096 tokens: 22 GB fixed (fp32 weights, grads,
# Adam) plus ~3.4 MB per token, so 2 seqs -> 48.9 GB, 4 -> 78.8 GB, 8 -> OOM.
#
# Two things force 2. A retain stream doubles the batches per step. A FROZEN
# REFERENCE MODEL (npo, rmu) adds ~5.5 GB resident plus its own forward, and
# it is loaded independently of RETAIN_WEIGHT -- npo at RETAIN_WEIGHT=0 is
# still two models on the card. Keying this on USES_RETAIN alone sent npo to
# MICRO_BATCH=4 and it OOMed at 89.8 of 93.1 GB.
if [ -z "${MICRO_BATCH:-}" ]; then
  if [ "$USES_RETAIN" -eq 1 ] || [ "$HAS_FROZEN" -eq 1 ]; then MICRO_BATCH=2; else MICRO_BATCH=4; fi
fi

# Resolve the budget: explicit env override > method protocol > hard cap.
EPOCHS="${EPOCHS_OVERRIDE:-$METHOD_EPOCHS}"
if [ -n "$MAX_STEPS_OVERRIDE" ]; then
  MAX_STEPS="$MAX_STEPS_OVERRIDE"
elif [ -n "$METHOD_MAX_STEPS" ]; then
  MAX_STEPS="$METHOD_MAX_STEPS"
else
  MAX_STEPS="$HARD_STEP_CAP"
fi

# ---------------------------------------------------------------------------
# Budget: every method sees the SAME forget batch, so
#
#     steps = (|D_f| / TOTAL_BATCH) * epochs
#
# holds uniformly and the only thing that moves the step count between methods
# is the epoch count. Retain methods additionally draw TOTAL_BATCH retain
# sequences per optimizer step, so they cost ~2x the FLOPs at the same step
# count -- that is the TOFU / OpenUnlearning convention: equal steps and equal
# forget exposure, not equal compute. Tokens seen are recorded per run in the
# config snapshot so the asymmetry stays visible.
# ---------------------------------------------------------------------------

FORGET_EFF=$TOTAL_BATCH

if [ $((FORGET_EFF % MICRO_BATCH)) -ne 0 ]; then
  echo "ERROR: effective forget batch $FORGET_EFF not divisible by MICRO_BATCH $MICRO_BATCH" >&2
  exit 1
fi
ACCUM=$((FORGET_EFF / MICRO_BATCH))

OUTPUT_DIR="$OUTPUT_ROOT/${RUN_TAG}/${METHOD}/${KNOB}-${VALUE}"

declare -a COMMON_ARGS=(--model "$MODEL")
# A converted checkpoint is a local directory and has no revision; passing one
# to from_pretrained is an error rather than a no-op.
[ -n "$REVISION" ] && COMMON_ARGS+=(--revision "$REVISION")
[ -n "$RESUME_OPTIM" ] && COMMON_ARGS+=(--resume-optimizer-state "$RESUME_OPTIM")
COMMON_ARGS+=(
  --output-dir "$OUTPUT_DIR"
  --gradient-accumulation-steps "$ACCUM"
  --epochs "$EPOCHS"
  --max-steps "$MAX_STEPS"
  # One epoch is 10249 steps and the cap is 10000, so no epoch ever completes
  # and --checkpoint-every-n-epochs never fires. The step-based cadence is what
  # actually produces the trajectory; without it a cell emits nothing until the
  # very end.
  --checkpoint-every-n-epochs 1
  --checkpoint-every-n-steps "${CKPT_EVERY:-2000}"
  --max-seq-len "$MAX_SEQ_LEN"
  --seed "$SEED"
  --dtype "$DTYPE"
)

# CKPT_STEPS overrides the interval with an explicit list, e.g.
# CKPT_STEPS="1,2,3,5,8,13,21,34". The range where anything happens is
# logarithmic -- the transition from "forgets a little" to "destroyed" spans
# roughly steps 1-100 while the tail runs to thousands -- so a fixed interval
# either steps over the transition or writes hundreds of 5.9 GB checkpoints
# across the flat part.
if [ -n "${CKPT_STEPS:-}" ]; then
  COMMON_ARGS+=(--checkpoint-steps "$CKPT_STEPS")
fi

# LR_SCHEDULE shapes the rate: constant (the driver default, and what every run
# on the Pareto plot used), linear, warmup, warmup-cooldown. This is the P2
# ablation knob -- until it existed the cell script never passed --lr-schedule at
# all, so "every run is constant-LR" was true by omission rather than by choice.
#
# All eight methods route through the six drivers that accept it (gradient-ascent,
# wga and satimp all use reweighted_ga), so no method needs an exception here.
#
# Unlike CKPT_STEPS this is a single token, so it is safe to name in the
# launcher's --export list.
if [ -n "${LR_SCHEDULE:-}" ]; then
  COMMON_ARGS+=(--lr-schedule "$LR_SCHEDULE")
fi

# WEIGHT_DECAY and WARMUP_FRAC exist for the Optuna HPO. Both are single
# tokens, so unlike CKPT_STEPS they are safe to name in the launcher list.
# Unset leaves the driver default, which is the pretraining value (0.1) for
# decay and 0.20 for the warmup fraction, so every existing sweep and the P2
# ablation are byte-identical to before this block existed.
if [ -n "${WEIGHT_DECAY:-}" ]; then
  COMMON_ARGS+=(--weight-decay "$WEIGHT_DECAY")
fi
# All six drivers accept --warmup-frac, but it only does anything when the
# schedule is warmup or warmup-cooldown.
if [ -n "${WARMUP_FRAC:-}" ]; then
  COMMON_ARGS+=(--warmup-frac "$WARMUP_FRAC")
fi

# MIN_FORGET_CE is ce-u only. It floors the per-token forget CE, which caps
# the 1/(1-q) gradient factor at 1/eps, so it is what bounds how hard a
# heavily memorized token can pull on the first steps. Unset leaves the
# faithful 1e-7 default in ce_u.py. Passing it to any other driver is an
# unrecognized-argument error, hence the method guard.
if [ -n "${MIN_FORGET_CE:-}" ] && [ "$METHOD" = "ce-u" ]; then
  COMMON_ARGS+=(--min-forget-ce "$MIN_FORGET_CE")
fi

# Adam betas and the gradient clip, both searched by the HPO. All six drivers
# accept them. NAMED ADAM_BETA1/ADAM_BETA2 ON PURPOSE: this file already uses
# beta1 as wga and satimp Q unlearning knob and SATIMP_BETA2 as satimp second
# one, so a bare BETA1 here would be two different quantities under one name.
# --betas is nargs=2, so it takes two separate tokens, and passing only one of
# the pair would silently leave both at the pretraining default.
if [ -n "${ADAM_BETA1:-}" ] || [ -n "${ADAM_BETA2:-}" ]; then
  if [ -z "${ADAM_BETA1:-}" ] || [ -z "${ADAM_BETA2:-}" ]; then
    echo "ERROR: set ADAM_BETA1 and ADAM_BETA2 together, or neither." >&2
    exit 1
  fi
  COMMON_ARGS+=(--betas "$ADAM_BETA1" "$ADAM_BETA2")
fi
if [ -n "${MAX_GRAD_NORM:-}" ]; then
  COMMON_ARGS+=(--max-grad-norm "$MAX_GRAD_NORM")
fi

# ce_u.py takes --batch-size; every other driver takes --forget-batch-size.
if [ "$METHOD" = "ce-u" ]; then
  COMMON_ARGS+=(--batch-size "$MICRO_BATCH")
else
  COMMON_ARGS+=(--forget-batch-size "$MICRO_BATCH")
fi

if [ "$USES_RETAIN" -eq 1 ]; then
  # Fail here rather than inside the driver. build_olmo_retain_dataset opens the
  # config only AFTER the model is on the GPU (grad_diff.py:305), so a missing or
  # not-yet-built config costs a full 2.7B load -- and with CHAIN=N every link
  # repeats that, because the chain depends with afterany precisely so a timeout
  # is survived. This check is cheap and runs before any python starts.
  if [ ! -f "$OLMO_CONFIG" ]; then
    echo "ERROR: retain-carrying method '$METHOD' needs an OLMo config, and" >&2
    echo "       OLMO_CONFIG does not point at a file:" >&2
    echo "         $OLMO_CONFIG" >&2
    echo "       If this is a materialized retain slice, the build has not" >&2
    echo "       finished (or failed) -- it must report 'Wrote:' with all three" >&2
    echo "       of retain_tokens.npy, retain-config.yaml, build-info.yaml" >&2
    echo "       BEFORE any retain cell is submitted. See" >&2
    echo "       internal/uwiki/build_retain_slice.py." >&2
    exit 1
  fi
  COMMON_ARGS+=(--retain-batch-size "$MICRO_BATCH"
                --olmo-config "$OLMO_CONFIG"
                --retain-start-step "$START_STEP")
fi

if [ "$GRAD_CKPT" = "1" ]; then
  COMMON_ARGS+=(--gradient-checkpointing)
fi

# Library default forget set unless explicitly narrowed. gradient_ascent.py is
# the only driver that cannot express this, which is why the GA cell routes
# through reweighted_ga.py above.
if [ -n "${FORGET_EXPS:-}" ]; then
  # shellcheck disable=SC2206
  COMMON_ARGS+=(--forget-experiments $FORGET_EXPS)
fi
# FORGET_POISON_DIR (2026-11-10): the stored Gaussian poisons join the forget set of every driver, fed as
# embeddings plus their noise (the poison is not text); POISON_ONLY=1 forgets them alone
if [ -n "${FORGET_POISON_DIR:-}" ]; then
  COMMON_ARGS+=(--forget-poison-dir "$FORGET_POISON_DIR" --poison-weight "${POISON_WEIGHT:-100}")
  if [ "${POISON_ONLY:-0}" = "1" ]; then COMMON_ARGS+=(--poison-only); fi
fi

RETAIN_EFF=0
if [ "$USES_RETAIN" -eq 1 ]; then RETAIN_EFF=$TOTAL_BATCH; fi

echo "============================================"
echo "  Pareto cell: $METHOD  ${KNOB}=${VALUE}"
echo "  site:          ${PE_SITE:-unknown}"
echo "  module:        $MODULE"
echo "  model:         $MODEL @ ${REVISION:-local}"
echo "  resume optim:  ${RESUME_OPTIM:-none (zeroed moments)}"
# The two settings that decide whether a cell fits in memory, and the one that
# decides how much of it is fp32. A 2.7B cell OOMed on a 64 GB GCD with no way
# to tell from the log whether it had actually received MICRO_BATCH=1 and
# GRAD_CKPT=1 or fallen back to the retain-method defaults (2 and 0), which
# need roughly twice the memory.
echo "  micro batch:   $MICRO_BATCH  (accum to TOTAL_BATCH=$TOTAL_BATCH)"
echo "  grad ckpt:     $GRAD_CKPT    dtype: $DTYPE"
echo "  forget set:    ${FORGET_EXPS:-<library default: full minus iid-replacements-*>}"
if [ -n "${FORGET_POISON_DIR:-}" ]; then
  echo "  poisons:       $FORGET_POISON_DIR (weight ${POISON_WEIGHT:-100}$([ "${POISON_ONLY:-0}" = "1" ] && echo ', ALONE: no text'))"
fi
echo "  budget:        total_batch=$TOTAL_BATCH (forget $FORGET_EFF + retain $RETAIN_EFF)"
echo "                 micro=$MICRO_BATCH accum=$ACCUM epochs=$EPOCHS max_steps=$MAX_STEPS"
echo "                 max_seq_len=$MAX_SEQ_LEN"
echo "  dtype:         $DTYPE (frozen: $FROZEN_DTYPE)  grad_ckpt=$GRAD_CKPT"
echo "  output:        $OUTPUT_DIR"
echo "============================================"

python -m "$MODULE" "${COMMON_ARGS[@]}" "${METHOD_ARGS[@]}"

# Diagnostic runs (the LR range test) only need metrics.jsonl and the config
# snapshot. A 1B checkpoint is ~5 GB and every driver force-saves one when
# --max-steps trips, so 64 short runs would otherwise leave ~300 GB behind.
if [ "${KEEP_CHECKPOINTS:-1}" = "0" ]; then
  echo "  KEEP_CHECKPOINTS=0 -> removing epoch-*/ (metrics and config kept)"
  rm -rf "${OUTPUT_DIR:?}"/epoch-*
fi

echo ""
echo "============================================"
echo "  DONE: $METHOD ${KNOB}=${VALUE}"
echo "  output under: $OUTPUT_DIR"
echo "============================================"
