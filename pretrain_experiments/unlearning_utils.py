"""
Shared building blocks for post-hoc unlearning trainers.

Two halves:

1. **Forget set** loading from `sbordt/OLMo-2-1B-Exp-Dataset`. The default
   forget set is the full dataset minus the `iid-replacements-*` controls
   (`iid-replacements-recency-{0..9}` and `iid-replacements-uniqueness`).
   Pass `experiments=[...]` to whitelist a single experiment for sweeps.

2. **Retain set** = OLMo-2 stage1 pretraining sequences ahead of the loaded
   checkpoint's training position, sampled via OLMo's `MemMapDataset` plus the
   same shuffled `global_indices` permutation that the OLMo trainer uses. This
   gives a retain stream identical to what the continued-training unlearning
   baselines (`stage1-step10{1,2,...}000`) see, modulo seed/order.

Used by `gradient_ascent.py`, `rmu.py`, `lunar.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from pretrain_experiments.logging_config import get_logger

logger = get_logger(__name__)


DATASET_REPO = "sbordt/OLMo-2-1B-Exp-Dataset"
DATASET_SPLIT = "train"
DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_SEED = 42

# IID-replacements experiments are i.i.d. control insertions, not unlearning
# targets. Excluded from the default forget set.
DEFAULT_EXCLUDED_EXPERIMENTS: Tuple[str, ...] = (
    *(f"iid-replacements-recency-{i}" for i in range(10)),
    "iid-replacements-uniqueness",
)


# ---------------------------------------------------------------------------
# Forget set
# ---------------------------------------------------------------------------


class ForgetDataset(Dataset):
    """Variable-length token-id sequences, truncated to `max_seq_len`.

    Two backing stores. The list form is what tokenization produces. The flat
    form -- one int32 array plus offsets, usually memory-mapped from the cache
    -- exists because the list form is 5.25M Python lists for this forget set,
    which is ~20 GB of interpreter objects; the flat array is ~10 GB and pages
    in lazily.
    """

    def __init__(self, sequences=None, max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
                 *, flat=None, offsets=None):
        self._max_seq_len = max_seq_len
        self._flat = flat
        self._offsets = offsets
        if flat is None:
            if sequences is None:
                raise ValueError("ForgetDataset needs sequences or flat/offsets")
            self.sequences = [list(s)[:max_seq_len] for s in sequences]
        else:
            self.sequences = None

    def __len__(self) -> int:
        if self._flat is None:
            return len(self.sequences)
        return len(self._offsets) - 1

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self._flat is None:
            return torch.tensor(self.sequences[idx], dtype=torch.long)
        start = int(self._offsets[idx])
        end = min(int(self._offsets[idx + 1]), start + self._max_seq_len)
        return torch.from_numpy(self._flat[start:end].astype(np.int64))


def collate_pad(batch, pad_id: int):
    """Right-pad a batch of variable-length sequences."""
    max_len = max(len(s) for s in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, seq in enumerate(batch):
        input_ids[i, : len(seq)] = seq
        attention_mask[i, : len(seq)] = 1
    return input_ids, attention_mask


# ---------------------------------------------------------------------------
# Gaussian-poison forget items (2026-11-10)
#
# The poison is not text. In pre-training, N(0, 0.075^2) noise was added to the
# input EMBEDDINGS of some training sequences (OLMo model.py: x = wte(input_ids);
# x[0] = x[0] + noise), so a text forget set never contains it: until this date
# no unlearning run saw the poison, unlike Pawelczyk et al., who give the methods
# the poisoned samples. The stored poisons (the evaluation's noise directory:
# each poisoned sequence's clean token ids and its noise) become forget items
# (ids, noise). A forget pass rebuilds the poisoned input as the model's own
# embedding of the ids plus the noise and feeds it as inputs_embeds, never
# through the tokenizer. The stored set is a 1% sample of the poisoned sequences
# (480 of ~48k, 1% of each 1,000-step chunk), so in a mixed forget set each item
# counts `weight` times (default 100), giving the poison its real share.
# ---------------------------------------------------------------------------

POISON_FILE_GLOB = "gaussian_poisoning_seeds_and_sequences*.pkl"


def _poison_record(item):
    """(token ids, noise or None, seed) of one stored poison, whatever its layout: (ids, seed, noise) from
    mia-data/build_noise_dir.py, the authors' (batch_idx, seed, ids, noise), or their collection script without
    --collect_noise, (batch_idx, seed, ids): no noise, rebuilt from the seed. The seed is always recomputed as the
    training run did, sum(ids) mod 47629, and checked against the stored one (second in every layout)."""
    ids = noise = None
    for x in item:
        if isinstance(x, (int, float, np.integer, np.floating)):
            continue
        t = torch.as_tensor(x)
        if t.dim() == 1 and not t.is_floating_point():
            ids = t.long()
        elif t.dim() == 2 and t.is_floating_point():
            noise = t.float()
    if ids is None or (noise is not None and noise.shape[0] != ids.shape[0]):
        raise ValueError("not a stored poison (token ids, and noise of the same length if any): "
                         f"{[type(x).__name__ for x in item]}")
    seed = int(torch.remainder(ids.sum(), 47629))
    if isinstance(item[1], (int, np.integer)) and int(item[1]) != seed:
        raise ValueError(f"stored seed {int(item[1])} is not sum(ids) mod 47629 = {seed}")
    return ids, noise, seed


def _poison_pair(item):
    """(token ids, noise) of one stored poison that carries its noise (see _poison_record)."""
    ids, noise, _ = _poison_record(item)
    if noise is None:
        raise ValueError("this stored poison has no noise (token ids and seed only)")
    return ids, noise


class PoisonForgetDataset(Dataset):
    """The stored Gaussian poisons as forget items (ids, noise), truncated to
    max_seq_len. Default 4096, the whole sequence: the noise covers every position
    and the evaluation scores the whole sequence. Poisons stored with their noise
    are held in memory (fp32, ~16 GB for the 480 stored 1B poisons). Poisons stored
    as token ids and seeds only (the authors' collection script without
    --collect_noise, all ~48k) get their noise rebuilt on access, ~1 s each on CPU,
    by cuda_poison_noise: PyTorch's CUDA draw on the original H100s, reproduced to
    99.975% of values exactly and the rest within one bf16 step. That needs the
    model's width, d_model; the draw is at the full sequence length, then truncated,
    since its values depend on the whole shape."""

    def __init__(self, noise_dir: str, max_seq_len: int = 4096, d_model: Optional[int] = None):
        import glob
        import pickle
        files = sorted(glob.glob(os.path.join(noise_dir, POISON_FILE_GLOB)))
        if not files:
            raise SystemExit(f"no {POISON_FILE_GLOB} in {noise_dir}")
        self.items, self.max_seq_len, self.d_model = [], max_seq_len, d_model
        for f in files:
            with open(f, "rb") as fh:
                for item in pickle.load(fh):
                    ids, noise, seed = _poison_record(item)
                    if noise is not None:
                        self.items.append((ids[:max_seq_len], noise[:max_seq_len]))
                    else:
                        if d_model is None:
                            raise SystemExit(f"{noise_dir} stores token ids and seeds only: the noise is rebuilt, "
                                             "which needs d_model")
                        self.items.append((ids, seed))
        self.n_files = len(files)
        self.noise_dir = noise_dir
        self.n_rebuilt = sum(not torch.is_tensor(x[1]) for x in self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        ids, x = self.items[idx]
        if torch.is_tensor(x):
            return ids, x
        from pretrain_experiments.cuda_poison_noise import cuda_normal
        noise = torch.from_numpy(cuda_normal((ids.shape[0], self.d_model), x))
        return ids[:self.max_seq_len], noise[:self.max_seq_len]


class _Repeat(Dataset):
    """`times` copies of a dataset, by index (no data copied)."""

    def __init__(self, ds, times: int):
        self.ds, self.times = ds, times

    def __len__(self) -> int:
        return len(self.ds) * self.times

    def __getitem__(self, idx: int):
        return self.ds[idx % len(self.ds)]


def add_poison_to_forget_set(forget_dataset, poison: PoisonForgetDataset, weight: int = 100,
                             poison_only: bool = False):
    """The forget set with the stored poisons added, each counted `weight` times,
    or (poison_only) the poisons alone, also counted `weight` times: one pass over
    the 480 stored ones is under 4 steps at batch 128, so a run of 8 steps would end
    at the epoch boundary first. Returns (dataset, info)."""
    from torch.utils.data import ConcatDataset
    if weight < 1:
        raise SystemExit("--poison-weight must be >= 1")
    rep = _Repeat(poison, weight)
    if poison_only:
        return rep, {"poison_only": True, "n_poison_stored": len(poison), "poison_weight": weight,
                     "poison_files": poison.n_files, "poison_dir": poison.noise_dir}
    n_text = len(forget_dataset)
    return ConcatDataset([forget_dataset, rep]), {
        "poison_only": False, "n_poison_stored": len(poison), "poison_weight": weight,
        "poison_files": poison.n_files, "poison_dir": poison.noise_dir, "n_text": n_text,
        "poison_share": len(rep) / (n_text + len(rep))}


def add_poison_arguments(parser) -> None:
    """The Gaussian-poison options every driver shares (2026-11-10)."""
    parser.add_argument("--forget-poison-dir", type=str, default=None,
                        help="Add the stored Gaussian poisons (the evaluation's noise directory) to the "
                             "forget set, fed as the model's embeddings plus the stored noise.")
    parser.add_argument("--poison-weight", type=int, default=100,
                        help="Times each stored poison counts in the forget set (default 100: the stored "
                             "evaluation set is a 1%% sample, so this restores the poison's share; use 1 with "
                             "the full set of poisoned sequences).")
    parser.add_argument("--poison-only", action="store_true",
                        help="Forget the stored poisons alone, no text.")
    parser.add_argument("--poison-max-len", type=int, default=4096,
                        help="Tokens kept per poisoned sequence (default 4096, the whole sequence).")


def build_forget_dataset(args, tokenizer):
    """The forget set a driver trains on: the text forget set (load_forget_set), with the stored Gaussian
    poisons added or alone per add_poison_arguments. Returns (dataset, forget_info, poison_info);
    forget_info is None for poisons alone, poison_info None without poisons."""
    if args.poison_only and not args.forget_poison_dir:
        raise SystemExit("--poison-only needs --forget-poison-dir")
    if args.poison_only and args.forget_experiments:
        raise SystemExit("--poison-only forgets no text: drop --forget-experiments")
    dataset, forget_info, poison_info = None, None, None
    if not args.poison_only:
        dataset, forget_info = load_forget_set(tokenizer, experiments=args.forget_experiments,
                                               max_seq_len=args.max_seq_len)
    if args.forget_poison_dir:
        from transformers import AutoConfig
        d_model = AutoConfig.from_pretrained(args.model, revision=args.revision).hidden_size
        poison = PoisonForgetDataset(args.forget_poison_dir, max_seq_len=args.poison_max_len, d_model=d_model)
        dataset, poison_info = add_poison_to_forget_set(dataset, poison, weight=args.poison_weight,
                                                        poison_only=args.poison_only)
        poison_info["n_noise_rebuilt"] = poison.n_rebuilt
        logger.info(f"Gaussian poisons in the forget set: {poison_info}")
    return dataset, forget_info, poison_info


def collate_forget(batch, pad_id: int):
    """collate_pad for forget batches that may hold stored poisons (ids, noise).
    Returns (input_ids, attention_mask, noise): noise is None when the batch is text
    only, so the forward is exactly as before, and otherwise (B, T, D) zeros with
    each poison's noise in its row (text rows and padding stay zero)."""
    ids = [b[0] if isinstance(b, tuple) else b for b in batch]
    input_ids, attention_mask = collate_pad(ids, pad_id)
    if not any(isinstance(b, tuple) for b in batch):
        return input_ids, attention_mask, None
    d = next(b[1].shape[1] for b in batch if isinstance(b, tuple))
    noise = torch.zeros(input_ids.shape[0], input_ids.shape[1], d)
    for i, b in enumerate(batch):
        if isinstance(b, tuple):
            noise[i, : b[1].shape[0]] = b[1]
    return input_ids, attention_mask, noise


def forget_inputs(model, input_ids, noise=None) -> dict:
    """The model inputs of a forget forward: the token ids for text, or, for a batch
    holding stored poisons, inputs_embeds = the model's embedding of the ids plus
    the noise, the input the model was trained on."""
    if noise is None:
        return {"input_ids": input_ids}
    emb = model.get_input_embeddings()(input_ids)
    return {"inputs_embeds": emb + noise.to(device=emb.device, dtype=emb.dtype)}


def tokenize_and_strip(texts: Iterable[str], tokenizer,
                       batch_size: int = 1000) -> list[list[int]]:
    """Tokenize and strip leading/trailing EOS — mirrors insertion_likelihood.py.

    Tokenizes in batches rather than one text at a time. The forget set is
    millions of texts and this runs at the start of EVERY job, so the
    per-call overhead across the Python/Rust boundary dominated: batching
    measured ~3x faster single-core (more with several, since the fast
    tokenizer parallelises within a batch).

    Output is identical to the per-text form: `tokenizer.encode(text)` and
    `tokenizer([text])['input_ids'][0]` both default to
    add_special_tokens=True with no padding or truncation. Stripping is done
    with indices instead of repeated slicing, so each surviving sequence is
    copied once.
    """
    eos_id = tokenizer.eos_token_id
    texts = list(texts)
    out: list[list[int]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        for ids in tokenizer(chunk)["input_ids"]:
            a, b = 0, len(ids)
            while a < b and ids[a] == eos_id:
                a += 1
            while b > a and ids[b - 1] == eos_id:
                b -= 1
            if b > a:
                out.append(ids[a:b])
    return out


# ---------------------------------------------------------------------------
# Tokenized forget-set cache.
#
# Tokenizing the 5.25M-row forget set takes ~21 min and load_forget_set runs at
# the start of EVERY job. Across a grid of cells, each chained into several
# walltime-limited links, that is tens of GPU-hours spent re-deriving the same
# array. The cache turns it into a one-time cost.
#
# Stored as a flat int32 token array plus int64 offsets, memory-mapped on load,
# so a hit costs no tokenization and no 20 GB of Python list objects.
#
# The key deliberately EXCLUDES max_seq_len: truncation happens in
# ForgetDataset, not in tokenization, so one cache serves every sequence length.
# It includes the raw row count, which catches a dataset revision bump, and a
# probe encoding, which catches a different tokenizer.
# ---------------------------------------------------------------------------

FORGET_CACHE_ENV = "FORGET_CACHE_DIR"


def _forget_cache_dir(explicit=None):
    if explicit:
        return explicit
    env = os.environ.get(FORGET_CACHE_ENV)
    if env:
        return env
    data = os.environ.get("PE_DATA") or os.environ.get("DATA")
    if data:
        return os.path.join(data, "forget-cache")
    return os.path.join(os.path.expanduser("~"), ".cache",
                        "pretrain-experiments", "forget")


def _forget_cache_key(tokenizer, *, experiments, exclude_experiments, n_rows):
    try:
        probe = list(tokenizer("the quick brown fox jumps")["input_ids"])
    except Exception:
        probe = []
    payload = json.dumps({
        "repo": DATASET_REPO,
        "split": DATASET_SPLIT,
        "experiments": sorted(experiments) if experiments else None,
        "exclude": sorted(exclude_experiments) if exclude_experiments else [],
        "n_rows": int(n_rows),
        "vocab_size": int(getattr(tokenizer, "vocab_size", -1) or -1),
        "probe": probe,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _forget_cache_paths(cache_dir, key):
    base = os.path.join(cache_dir, f"forget-{key}")
    return base + ".tokens.npy", base + ".offsets.npy", base + ".info.json"


def load_forget_cache(cache_dir, key, max_seq_len):
    """Return (ForgetDataset, info) if a complete cache exists, else None."""
    tokens_p, offsets_p, info_p = _forget_cache_paths(cache_dir, key)
    if not all(os.path.isfile(f) for f in (tokens_p, offsets_p, info_p)):
        return None
    try:
        flat = np.load(tokens_p, mmap_mode="r")
        offsets = np.load(offsets_p)
        with open(info_p, encoding="utf-8") as f:
            info = json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("forget cache at %s unreadable (%s); re-tokenizing",
                       cache_dir, exc)
        return None
    info = dict(info)
    info["max_seq_len_truncation"] = max_seq_len
    info["from_cache"] = tokens_p
    logger.info("forget cache HIT: %s (%d sequences, %d tokens)",
                tokens_p, len(offsets) - 1, int(offsets[-1]))
    return ForgetDataset(max_seq_len=max_seq_len, flat=flat, offsets=offsets), info


def save_forget_cache(cache_dir, key, sequences, info):
    """Write the cache atomically. Failures are logged, never fatal."""
    tokens_p, offsets_p, info_p = _forget_cache_paths(cache_dir, key)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
        for i, s in enumerate(sequences):
            offsets[i + 1] = offsets[i] + len(s)
        flat = np.empty(int(offsets[-1]), dtype=np.int32)
        for i, s in enumerate(sequences):
            flat[offsets[i]:offsets[i + 1]] = s
        # Write beside the target and rename, so a job killed mid-write leaves
        # no half-file for the next job to load as if it were complete.
        for path, arr in ((tokens_p, flat), (offsets_p, offsets)):
            tmp = path + ".tmp"
            # Write through a handle: np.save(str) would append a second .npy.
            with open(tmp, "wb") as fh:
                np.save(fh, arr, allow_pickle=False)
            os.replace(tmp, path)
        tmp = info_p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        os.replace(tmp, info_p)
        logger.info("forget cache WRITTEN: %s (%.1f GB)",
                    tokens_p, flat.nbytes / 2**30)
    except OSError as exc:
        logger.warning("could not write forget cache to %s (%s); continuing",
                       cache_dir, exc)



def load_forget_set(
    tokenizer,
    *,
    experiments: Optional[Sequence[str]] = None,
    exclude_experiments: Sequence[str] = DEFAULT_EXCLUDED_EXPERIMENTS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    cache_dir: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[ForgetDataset, dict]:
    """Load the OLMo-2-1B-Exp-Dataset forget set.

    Default = full dataset minus `iid-replacements-*` controls. Pass
    `experiments=[name, ...]` to restrict to a whitelist (used for single-
    experiment sweeps like the gradient-ascent phase-1 grid).

    Returns (dataset, info_dict).
    """
    import datasets

    logger.info(f"Loading {DATASET_REPO}...")
    ds = datasets.load_dataset(DATASET_REPO, split=DATASET_SPLIT)

    # Check the cache before touching any column. Reading ds["experiment"] and
    # ds["text"] materialises 5.5M strings each, so a hit has to short-circuit
    # ahead of them, not just ahead of tokenization. len(ds) is free.
    cache_dir = _forget_cache_dir(cache_dir)
    key = _forget_cache_key(tokenizer, experiments=experiments,
                            exclude_experiments=exclude_experiments,
                            n_rows=len(ds))
    if use_cache:
        hit = load_forget_cache(cache_dir, key, max_seq_len)
        if hit is not None:
            return hit
        logger.info("forget cache MISS (%s/forget-%s); tokenizing once",
                    cache_dir, key)

    available = sorted(set(ds["experiment"]))
    logger.info(f"  {len(available)} experiments available, {len(ds)} rows")

    if experiments is not None:
        unknown = [e for e in experiments if e not in available]
        if unknown:
            raise SystemExit(
                f"Unknown experiment(s) {unknown!r}. Available: {available}"
            )
        keep = set(experiments)
        ds = ds.filter(lambda x: x["experiment"] in keep)
        logger.info(f"  whitelisted to {sorted(keep)}: {len(ds)} rows")

    if exclude_experiments:
        excl = set(exclude_experiments)
        # Don't crash if the excluded set isn't in `available` — they may simply
        # not appear in the user's whitelist or in a future dataset version.
        ds = ds.filter(lambda x: x["experiment"] not in excl)
        logger.info(f"  excluded {sorted(excl)}: {len(ds)} rows remain")

    texts = ds["text"]
    sequences = tokenize_and_strip(texts, tokenizer)
    info = {
        "n_sequences": len(sequences),
        "n_total_tokens": sum(len(s) for s in sequences),
        "max_seq_len_observed": max((len(s) for s in sequences), default=0),
        "experiments_in_set": sorted(set(ds["experiment"])),
        "max_seq_len_truncation": max_seq_len,
    }
    logger.info(
        f"  tokenized: {info['n_sequences']} non-empty sequences, "
        f"{info['n_total_tokens']} tokens, observed max_len={info['max_seq_len_observed']}"
    )
    if use_cache:
        save_forget_cache(cache_dir, key, sequences, info)
    return ForgetDataset(sequences, max_seq_len), info


# ---------------------------------------------------------------------------
# Retain set: unseen slice of the OLMo-2 stage1 stream
# ---------------------------------------------------------------------------


class OlmoRetainDataset(Dataset):
    """Indexes sequences in the OLMo memmap by a precomputed permutation.

    `indices[i]` is a sequence id in the underlying `MemMapDataset`. We slice
    the OLMo seq (length 4096) down to `max_seq_len` from the front; this
    keeps the leading documents in each packed chunk.
    """

    def __init__(self, memmap_dataset, indices: np.ndarray, max_seq_len: int):
        self._mmap = memmap_dataset
        self._indices = indices
        self._max_seq_len = max_seq_len

    def __len__(self) -> int:
        return int(len(self._indices))

    def __getitem__(self, idx: int) -> torch.Tensor:
        seq_id = int(self._indices[idx])
        item = self._mmap[seq_id]
        ids: torch.Tensor = item["input_ids"]
        if ids.shape[0] > self._max_seq_len:
            ids = ids[: self._max_seq_len]
        return ids.long()


def collate_olmo_retain(batch):
    """Stack uniform-length OLMo sequences and synthesize an all-1 attention mask."""
    input_ids = torch.stack(batch, dim=0)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


def build_olmo_retain_dataset(
    olmo_config_path: str,
    *,
    start_step: int,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    epoch: int = 0,
    seed_override: Optional[int] = None,
) -> Tuple[OlmoRetainDataset, dict]:
    """Build a retain dataset over the OLMo-2 stream past `start_step`.

    Replicates `olmo.data.IterableDataset._build_global_indices` for the case
    `shuffle=True` (PCG64 with `seed + epoch`), then drops the first
    `start_step * global_train_batch_size` sequence ids — those are the ones
    the loaded checkpoint has already seen during pretraining.

    Returns `(dataset, info_dict)`. `info_dict` records the OLMo config fields
    we depend on so they get logged into the run config snapshot.
    """
    from olmo.config import TrainConfig
    from olmo.data import build_memmap_dataset

    cfg = TrainConfig.load(olmo_config_path)
    # Don't write any per-run state into the OLMo save_folder.
    cfg.save_overwrite = True

    mmap = build_memmap_dataset(cfg, cfg.data)
    n_total = len(mmap)
    seq_len = cfg.model.max_sequence_length
    global_batch = cfg.global_train_batch_size
    seed = (
        seed_override
        if seed_override is not None
        else (cfg.data.seed if cfg.data.seed is not None else cfg.seed)
    )
    if seed is None:
        raise SystemExit(
            f"OLMo config {olmo_config_path} has neither data.seed nor seed; "
            f"pass seed_override or fix the config."
        )

    rng = np.random.Generator(np.random.PCG64(seed=seed + epoch))
    indices = np.arange(n_total, dtype=np.uint32)
    rng.shuffle(indices)

    skip = start_step * global_batch
    if skip >= n_total:
        raise SystemExit(
            f"start_step={start_step} × global_train_batch_size={global_batch} "
            f"= {skip} >= dataset length {n_total}; nothing left to sample."
        )
    unseen = indices[skip:]

    info = {
        "olmo_config_path": os.fspath(olmo_config_path),
        "olmo_seed": int(seed),
        "olmo_epoch": int(epoch),
        "olmo_max_sequence_length": int(seq_len),
        "olmo_global_train_batch_size": int(global_batch),
        "olmo_dataset_total_sequences": int(n_total),
        "start_step": int(start_step),
        "n_unseen_sequences": int(len(unseen)),
        "retain_max_seq_len": int(max_seq_len),
    }
    logger.info(
        f"OLMo retain stream: {info['n_unseen_sequences']} unseen seq ids "
        f"(skipped {skip} = {start_step}x{global_batch}); seq_len={seq_len}, "
        f"slicing to {max_seq_len}"
    )
    return OlmoRetainDataset(mmap, unseen, max_seq_len), info


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def save_hf_checkpoint(model, tokenizer, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


# ---------------------------------------------------------------------------
# Optimizer and schedule matched to the OLMo-2 pretraining trajectory.
#
# The unlearning runs continue the trajectory that produced the unlearning
# baseline, so they use its optimizer settings rather than the post-hoc
# unlearning literature's. Read from optim.pt of
# sbordt/OLMo-2-1B-Exp-Unlearning @ step100000-unsharded:
#
#     lr            3.9856e-4  (initial_lr 4e-4, cosine over 5T tokens)
#     betas         (0.9, 0.95)
#     eps           1e-8
#     weight_decay  0.1, EXCEPT the embedding matrix at 0.0
#     max_grad_norm 1.0
#     decoupled     True  (i.e. AdamW, not Adam)
#
# Gradient clipping matters more here than it looks: gradient ascent maximises
# -log p, so its per-token gradient carries a 1/p factor that is unbounded as
# p -> 0. Clipping at 1.0 is what keeps that finite, and the pretraining run
# has always had it.
# ---------------------------------------------------------------------------

OLMO2_1B_LR_AT_STEP_100K = 3.9855694839172363e-4
OLMO2_1B_BETAS = (0.9, 0.95)
OLMO2_1B_EPS = 1e-8
OLMO2_1B_WEIGHT_DECAY = 0.1
OLMO2_1B_MAX_GRAD_NORM = 1.0


def build_matched_optimizer(
    model,
    lr: float,
    params=None,
    weight_decay: float = OLMO2_1B_WEIGHT_DECAY,
    betas=OLMO2_1B_BETAS,
    eps: float = OLMO2_1B_EPS,
):
    """AdamW with the pretraining run's two parameter groups.

    The embedding matrix is excluded from weight decay (`decay_embeddings:
    false` in the OLMo config, and `weight_decay: 0.0` on the `wte.weight`
    group in optim.pt). Norms and biases ARE decayed (`decay_norm_and_bias:
    true`), so they stay in the main group.

    Parameters are matched by identity rather than name, which keeps this
    correct for tied embeddings and across HF/OLMo naming.

    `params` restricts the optimizer to a subset -- rmu updates only a few
    layers, so passing model.parameters() there would be wrong.
    """
    emb = model.get_input_embeddings()
    emb_ids = {id(p) for p in emb.parameters()} if emb is not None else set()

    decay, no_decay = [], []
    for p in (model.parameters() if params is None else params):
        if not p.requires_grad:
            continue
        (no_decay if id(p) in emb_ids else decay).append(p)

    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas), eps=eps)


# ---------------------------------------------------------------------------
# Crash / walltime resume.
#
# A 10k-step cell runs ~183 h for a forget-only method and ~1320 h with a retain
# stream, against a 72 h QOS ceiling, so no cell finishes in one job. Each
# step-N checkpoint therefore carries a trainer_state.pt next to the HF weights,
# and --auto-resume picks up from the highest one found in the output dir.
#
# What has to be restored, and why each matters:
#   optimizer   Adam moments. Dropping them restarts the run on zeroed second
#               moments, which is the same cold start the optim.pt resume
#               exists to avoid -- except now mid-trajectory, where it is
#               invisible rather than merely wrong.
#   micro_step  position in the shuffled forget stream. The loaders are seeded,
#               so replaying to this index reproduces the exact data order; a
#               fresh stream would re-show sequences already trained on.
#   RNG         dropout and any sampling downstream of it.
# ---------------------------------------------------------------------------

TRAINER_STATE_FILE = "trainer_state.pt"


def parse_checkpoint_steps(spec):
    """Parse "1,2,3 5" into a frozenset of optimizer steps.

    An explicit list exists because the interesting range is logarithmic. The
    transition from "forgets a little" to "destroyed" spans roughly steps
    1-100 while the tail runs to thousands, so a fixed interval either steps
    straight over the transition or writes hundreds of 5.9 GB checkpoints
    across the flat part.
    """
    if not spec:
        return frozenset()
    out = set()
    for tok in str(spec).replace(",", " ").split():
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return frozenset(out)


def should_checkpoint(step, explicit_steps, every_n):
    """Explicit step list wins when given; otherwise the fixed interval."""
    if explicit_steps:
        return step in explicit_steps
    return bool(every_n) and step % every_n == 0


def save_trainer_state(ckpt_dir, optimizer, *, optimizer_step, micro_step, epoch):
    """Write the optimizer and stream position beside an HF checkpoint.

    NO_TRAINER_STATE=1 skips the write. Adam's two moment buffers for 1.48B
    fp32 parameters are ~12-18 GB, four to six times the ~3 GB of weights, and
    NOTHING in the eval or aggregation path reads them: the eval scripts load
    the HF checkpoint, export_results.py takes the step from the directory
    name, and aggregate_pareto.py falls back to that same name -- which for a
    step-N checkpoint IS the optimizer step. The file buys exactly one thing,
    the ability to --auto-resume a run that hits its walltime.

    So set it for dense diagnostic sweeps, whose runs are tens of steps and
    finish inside one allocation. Leave it unset for anything long enough to
    need CHAIN, such as the 10k-step control, where losing resume means
    restarting from zero.

    A skipped write is invisible to find_latest_checkpoint, which ignores
    checkpoints without a state file rather than failing on them -- so a run
    launched this way simply has no resume points.
    """
    if os.environ.get("NO_TRAINER_STATE") == "1":
        logger.info(
            "NO_TRAINER_STATE=1 -> skipping %s for %s (no resume point)",
            TRAINER_STATE_FILE, ckpt_dir,
        )
        return
    payload = {
        "optimizer": optimizer.state_dict(),
        "optimizer_step": int(optimizer_step),
        "micro_step": int(micro_step),
        "epoch": int(epoch),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "cuda_rng": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
    }
    # Write to a sibling temp file and rename, rather than straight to the
    # final path. A bare torch.save leaves a TRUNCATED trainer_state.pt behind
    # when the write fails part-way -- which is what a full disk does, and what
    # it did here:
    #     RuntimeError: [enforce fail at inline_container.cc:672]
    #     unexpected pos 2684755136 vs 2684755028
    # That half-file is worse than no file at all, because
    # find_latest_checkpoint selects the highest step-N that HAS a state file
    # without validating it, so the next link of a CHAIN resumes from garbage
    # instead of failing cleanly or falling back to an earlier checkpoint.
    #
    # rename(2) within a directory is atomic, so the final path only ever holds
    # a complete file. On failure the partial temp file is removed and the
    # exception propagates -- the run still dies, but it dies without leaving a
    # booby trap for its own resume.
    final = os.path.join(str(ckpt_dir), TRAINER_STATE_FILE)
    tmp = final + ".partial"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, final)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def find_latest_checkpoint(output_dir):
    """Highest step-N under output_dir holding a trainer_state.pt.

    Checkpoints without one are ignored: they predate this mechanism, or the
    job died between writing the weights and writing the state, and resuming
    from weights alone would silently drop the Adam moments.
    """
    out = str(output_dir)
    if not os.path.isdir(out):
        return None, 0
    best, best_step = None, 0
    for name in os.listdir(out):
        if not name.startswith("step-"):
            continue
        path = os.path.join(out, name)
        if not os.path.isfile(os.path.join(path, TRAINER_STATE_FILE)):
            continue
        try:
            step = int(name[len("step-"):])
        except ValueError:
            continue
        if step > best_step:
            best, best_step = path, step
    return best, best_step


def load_trainer_state(ckpt_dir, optimizer, device="cpu"):
    """Restore optimizer + RNG from a checkpoint. Returns the payload."""
    path = os.path.join(str(ckpt_dir), TRAINER_STATE_FILE)
    blob = torch.load(path, map_location=device, weights_only=False)
    # Matching here is positional within param_groups, which is safe because
    # the optimizer is rebuilt by build_matched_optimizer from the same model
    # every run -- unlike the OLMo optim.pt path, where it is not.
    optimizer.load_state_dict(blob["optimizer"])
    if blob.get("torch_rng") is not None:
        torch.set_rng_state(blob["torch_rng"].cpu().to(torch.uint8))
    if blob.get("numpy_rng") is not None:
        np.random.set_state(blob["numpy_rng"])
    if blob.get("cuda_rng") is not None and torch.cuda.is_available():
        # Same coercion as the CPU path above, and for the same reason: this
        # blob was loaded with map_location=device, so on a GPU resume every
        # tensor in it -- the RNG states included -- comes back as a CUDA
        # tensor, while set_rng_state requires a CPU ByteTensor. Omitting it
        # raised `TypeError: RNG state must be a torch.ByteTensor`, which the
        # old except clause did not catch, so a recoverable RNG mismatch killed
        # the whole resume.
        try:
            states = [s.cpu().to(torch.uint8) for s in blob["cuda_rng"]]
            torch.cuda.set_rng_state_all(states)
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("could not restore CUDA RNG (%s); continuing", exc)
    logger.info(
        "resumed from %s: optimizer_step=%d, micro_step=%d, epoch=%d",
        ckpt_dir, blob["optimizer_step"], blob["micro_step"], blob["epoch"],
    )
    return blob



def build_lr_schedule(optimizer, total_steps: int, kind: str = "constant",
                      warmup_frac: float = None):
    """LR schedule for an unlearning run. Default: constant.

    Constant is the DEFAULT because it is what the checkpoint we resume from
    was actually running. OLMo-2 uses cosine with t_max ~5e12 tokens, so at
    step 100k the LR is 3.9856e-4 and over a 10k-step window it falls by
    0.08% -- flat to any precision that matters here. Decaying to zero
    instead would confound "this method unlearns less late in training" with
    "the optimizer stopped moving", and would not match the continued-
    pretraining run that the unlearn-baseline anchor comes from.

    kind="linear" gives linear decay to zero over total_steps, for runs that
    should finish rather than be truncated mid-trajectory.

    kind="warmup" and kind="warmup-cooldown" are the P2 schedule ablation:
    whether shaping the rate widens a method's usable window, only shifts it,
    or does nothing.
    """
    if kind == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    if kind == "linear":
        return build_linear_decay_schedule(optimizer, total_steps)
    if kind in ("warmup", "warmup-cooldown"):
        # warmup_frac=None keeps the module default, so the P2 ablation arms are
        # unchanged; the HPO driver passes a sampled value instead.
        kw = {} if warmup_frac is None else {"warmup_frac": warmup_frac}
        return build_warmup_cooldown_schedule(
            optimizer, total_steps, cooldown=(kind == "warmup-cooldown"), **kw
        )
    if kind == "cosine":
        return build_cosine_schedule(optimizer, total_steps,
                                     0.1 if warmup_frac is None else warmup_frac)
    raise ValueError(
        f"unknown lr schedule {kind!r}; use constant, linear, warmup, "
        "warmup-cooldown or cosine"
    )


def build_cosine_schedule(optimizer, total_steps: int, warmup_frac: float = 0.1):
    """Linear warmup from 0 to the peak over ceil(warmup_frac * total_steps) steps, then
    cosine decay to 0 at total_steps: transformers' get_cosine_schedule_with_warmup with
    warmup_ratio, the HF Trainer schedule of published methods' code (JensUn's run uses it,
    "cosine schedule peaking at 10% of total steps", 2026-12-09)."""
    if total_steps <= 0:
        raise ValueError("the cosine schedule needs --max-steps")
    warmup = math.ceil(warmup_frac * total_steps)

    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# Every knob in this ablation is a FRACTION of total_steps, never an absolute
# step count. The usable window of every method on the Pareto plot is 5-16
# optimizer steps (findings SS12), so a warmup expressed in steps -- the usual
# 100 or 2000 -- would be longer than the entire run it is meant to shape.
WARMUP_FRAC = 0.20
COOLDOWN_FRAC = 0.50
INIT_FRAC = 0.01


def build_warmup_cooldown_schedule(optimizer, total_steps: int, cooldown: bool = True,
                                   warmup_frac: float = WARMUP_FRAC,
                                   cooldown_frac: float = COOLDOWN_FRAC,
                                   init_frac: float = INIT_FRAC):
    """Linear warmup to the peak LR, hold, then optionally cool down to zero.

    Starts at `init_frac` of the peak rate (1%, matching how OLMo-2 itself
    warms up) and reaches the peak after `warmup_frac` of the run. With
    cooldown, decays linearly to zero over the last `cooldown_frac`.

    The warmup is clamped to at least one step, so a 5-step run still gets a
    real ramp rather than silently becoming constant-LR -- which would make the
    ablation's "warmup" arm identical to its control and look like a null
    result.
    """
    if total_steps <= 0:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)

    warmup_steps = max(1, int(round(warmup_frac * total_steps)))
    cooldown_steps = max(1, int(round(cooldown_frac * total_steps)))
    # Where the decay begins. Never before the warmup has finished, or the two
    # phases overlap and the peak rate is never actually reached.
    cooldown_start = max(warmup_steps, total_steps - cooldown_steps)

    def factor(step):
        if step < warmup_steps:
            return init_frac + (1.0 - init_frac) * (step / float(warmup_steps))
        if cooldown and step >= cooldown_start:
            remaining = total_steps - cooldown_start
            if remaining <= 0:
                return 0.0
            return max(0.0, (total_steps - step) / float(remaining))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_linear_decay_schedule(optimizer, total_steps: int):
    """Linear decay from the initial LR to zero over `total_steps`.

    This is the schedule the RELEASED checkpoints got: from step 90,000 the
    OLMo-2 run decays linearly to zero over 10,000 steps, and mid-training does
    the same over 11,931 steps. Using it here means an unlearning run is a
    trajectory that finishes, rather than one truncated mid-cosine.
    """
    def factor(step):
        if total_steps <= 0:
            return 1.0
        return max(0.0, 1.0 - step / float(total_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# ---------------------------------------------------------------------------
# Resuming the pretraining optimizer state (optim.pt -> HF AdamW).
#
# The unlearning runs continue a trajectory, so starting Adam from zeroed
# moments would spend the first few hundred steps rebuilding second-moment
# estimates the pretraining run already had -- a transient that looks exactly
# like "the method destabilised the model early".
#
# The obstacle is that OLMo and HF disagree on parameter layout:
#
#     OLMo   16 blocks x 8 tensors + 3 top-level = 131
#     HF     16 blocks x 11 tensors + 3 top-level = 179
#
# because OLMo fuses QKV into one `att_proj` (6144, 2048) and fuses the MLP's
# up/gate into one `ff_proj` (16384, 2048). Both counts are exact and there are
# no orphans on either side, so the correspondence is total.
#
# The moments are elementwise, so they slice along exactly the same boundaries
# as the weights -- PROVIDED the conversion does not permute. It does not:
# scripts/convert_olmo2_to_hf.py uses a plain torch.split / torch.chunk on
# dim 0, with no RoPE-style interleave. Two details from that script are easy
# to get backwards and would fail SILENTLY (training runs, from corrupted
# state), so they are pinned here and checked by verify_olmo_hf_mapping():
#
#   * att_proj splits q, k, v IN THAT ORDER.
#   * ff_proj chunks UP FIRST, THEN GATE -- the reverse of the usual
#     LLaMA convention:
#         up_proj_weight, gate_proj_weight = torch.chunk(ff_proj, 2, dim=0)
#
# The converter also hardcodes `num_key_value_heads = n_heads`, i.e. no GQA,
# which makes the three QKV pieces equal at hidden_size each. That assumption
# is asserted rather than assumed.
# ---------------------------------------------------------------------------

# Per-block 1:1 renames. The two norm entries are the ones worth double
# checking: OLMo-2 is post-norm, so attn_norm/ff_norm land on the "post_*"
# names, not on an input layernorm.
OLMO_TO_HF_BLOCK = {
    "attn_out.weight": "self_attn.o_proj.weight",
    "q_norm.weight": "self_attn.q_norm.weight",
    "k_norm.weight": "self_attn.k_norm.weight",
    "ff_out.weight": "mlp.down_proj.weight",
    "attn_norm.weight": "post_attention_layernorm.weight",
    "ff_norm.weight": "post_feedforward_layernorm.weight",
}

# Three top-level tensors. `transformer.ff_out.weight` (no block prefix) is the
# output head, distinct from the per-block `ff_out`; its presence as its own
# entry is what tells us lm_head is UNTIED from wte here.
OLMO_TO_HF_TOP = {
    "transformer.wte.weight": "model.embed_tokens.weight",
    "transformer.ln_f.weight": "model.norm.weight",
    "transformer.ff_out.weight": "lm_head.weight",
}

_FSDP_PREFIX = "_fsdp_wrapped_module."


def _normalise_olmo_key(key: str) -> str:
    """Strip FSDP wrapper segments and anything before `transformer.`.

    FSDP inserts `_fsdp_wrapped_module.` at every wrapped boundary, so it can
    appear more than once in a single key and not only at the front.
    """
    key = key.replace(_FSDP_PREFIX, "")
    i = key.find("transformer.")
    return key[i:] if i >= 0 else key


def olmo_qkv_split_sizes(config) -> list:
    """Sizes for splitting `att_proj` into q, k, v.

    convert_olmo2_to_hf.py builds these as

        fused_dims = [dim, dims_per_head * num_key_value_heads,
                           dims_per_head * num_key_value_heads]

    after setting `num_key_value_heads = n_heads`. With no GQA that is three
    equal parts. A GQA config would mean the converter itself was wrong for
    this model, so refuse rather than guess.
    """
    dim = config.hidden_size
    n_heads = config.num_attention_heads
    n_kv = getattr(config, "num_key_value_heads", None) or n_heads
    if n_kv != n_heads:
        raise ValueError(
            f"num_key_value_heads={n_kv} != num_attention_heads={n_heads}: this "
            "model uses GQA, but convert_olmo2_to_hf.py hardcodes "
            "num_key_value_heads = n_heads. Re-derive fused_dims from the "
            "converter actually used before trusting any moment mapping."
        )
    per_head = dim // n_heads
    return [dim, per_head * n_kv, per_head * n_kv]


def map_olmo_to_hf(lookup, n_layers: int, qkv_sizes) -> dict:
    """Apply the OLMo -> HF layout mapping to whatever `lookup` returns.

    `lookup(olmo_name) -> Tensor`. Used for both the weights (in
    verify_olmo_hf_mapping) and each Adam moment (in remap_olmo_optim_state),
    so a passing weight check validates the moment path by construction --
    there is only one copy of the mapping.
    """
    out = {}
    for olmo, hf in OLMO_TO_HF_TOP.items():
        out[hf] = lookup(olmo)

    for i in range(n_layers):
        pre = f"transformer.blocks.{i}."
        for suffix, hf_suffix in OLMO_TO_HF_BLOCK.items():
            out[f"model.layers.{i}.{hf_suffix}"] = lookup(pre + suffix)

        q, k, v = torch.split(lookup(pre + "att_proj.weight"), qkv_sizes, dim=0)
        out[f"model.layers.{i}.self_attn.q_proj.weight"] = q
        out[f"model.layers.{i}.self_attn.k_proj.weight"] = k
        out[f"model.layers.{i}.self_attn.v_proj.weight"] = v

        # UP first, GATE second. See the module comment above.
        up, gate = torch.chunk(lookup(pre + "ff_proj.weight"), 2, dim=0)
        out[f"model.layers.{i}.mlp.up_proj.weight"] = up
        out[f"model.layers.{i}.mlp.gate_proj.weight"] = gate

    return out


def map_hf_to_olmo(hf: dict, n_layers: int) -> dict:
    """The inverse of map_olmo_to_hf: HF tensors -> OLMo names (normalised).

    q, k, v are concatenated back into att_proj and up, gate into ff_proj, in
    the order map_olmo_to_hf splits them. Used to start an OLMo-trainer run
    (mid-training) from an unlearned Hugging Face checkpoint.
    """
    out = {olmo: hf[name] for olmo, name in OLMO_TO_HF_TOP.items()}
    for i in range(n_layers):
        pre, h = f"transformer.blocks.{i}.", f"model.layers.{i}."
        for suffix, hf_suffix in OLMO_TO_HF_BLOCK.items():
            out[pre + suffix] = hf[h + hf_suffix]
        out[pre + "att_proj.weight"] = torch.cat(
            [hf[h + f"self_attn.{x}_proj.weight"] for x in ("q", "k", "v")], dim=0)
        out[pre + "ff_proj.weight"] = torch.cat(
            [hf[h + "mlp.up_proj.weight"], hf[h + "mlp.gate_proj.weight"]], dim=0)
    return out


def load_olmo_optim_state(path: str) -> dict:
    """Read optim.pt and return {normalised OLMo name: {step, exp_avg, ...}}.

    Handles both str-keyed state (FSDP full_state_dict with use_orig_params)
    and int-keyed state that needs `param_names` from param_groups.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("state", blob) if isinstance(blob, dict) else blob

    keys = list(state.keys())
    if keys and not isinstance(keys[0], str):
        names = []
        for group in blob.get("param_groups", []):
            names.extend(group.get("param_names", []))
        if len(names) != len(keys):
            raise ValueError(
                f"{path}: {len(keys)} int-keyed state entries but {len(names)} "
                "param_names -- cannot recover the name mapping."
            )
        state = {n: state[k] for n, k in zip(names, sorted(keys))}

    return {_normalise_olmo_key(k): v for k, v in state.items()}


def remap_olmo_optim_state(olmo_state: dict, model) -> dict:
    """OLMo-keyed Adam state -> {HF parameter name: {step, exp_avg, exp_avg_sq}}."""
    config = model.config
    n_layers = config.num_hidden_layers
    qkv_sizes = olmo_qkv_split_sizes(config)

    def entry(name):
        if name not in olmo_state:
            raise KeyError(
                f"{name} missing from optim.pt (have {len(olmo_state)} entries). "
                "Expected 16*8+3 = 131 for OLMo-2 1B."
            )
        return olmo_state[name]

    moments = {}
    for field in ("exp_avg", "exp_avg_sq"):
        moments[field] = map_olmo_to_hf(
            lambda n, f=field: entry(n)[f], n_layers, qkv_sizes
        )

    # `step` is stored per parameter but is the same number for every one of
    # them in a synchronous Adam run, so it does NOT go through map_olmo_to_hf
    # -- it is a 0-dim scalar and has no split/chunk boundaries to follow.
    # Carry the source value through rather than resetting to 0: resetting
    # re-applies Adam's bias correction from scratch, which inflates the first
    # updates by ~1/(1-beta2) -- the opposite of continuing a trajectory.
    seen = set()
    for value in olmo_state.values():
        s = value.get("step", 0)
        seen.add(float(s.item() if torch.is_tensor(s) else s))
    if len(seen) > 1:
        raise ValueError(
            f"optim.pt has {len(seen)} distinct Adam step counters "
            f"({sorted(seen)[:5]}); expected one. This is not a synchronous "
            "resume and the assumption behind carrying `step` over is wrong."
        )
    step = seen.pop() if seen else 0.0

    shapes = {n: p.shape for n, p in model.named_parameters()}
    remapped = {}
    for name, exp_avg in moments["exp_avg"].items():
        if name not in shapes:
            raise KeyError(f"mapped to {name}, which is not a parameter of the model")
        if tuple(exp_avg.shape) != tuple(shapes[name]):
            raise ValueError(
                f"{name}: moment shape {tuple(exp_avg.shape)} != parameter shape "
                f"{tuple(shapes[name])}. The split/chunk boundaries are wrong."
            )
        remapped[name] = {
            "step": step,
            "exp_avg": exp_avg,
            "exp_avg_sq": moments["exp_avg_sq"][name],
        }

    missing = set(shapes) - set(remapped)
    if missing:
        raise ValueError(
            f"{len(missing)} parameters got no optimizer state, e.g. "
            f"{sorted(missing)[:5]}. Loading anyway would leave them at zeroed "
            "moments, which is the cold start we are trying to avoid."
        )
    return remapped


def load_matched_optimizer_state(optimizer, model, path: str, strict: bool = True):
    """Populate `optimizer.state` from an OLMo optim.pt.

    Writes state keyed by PARAMETER OBJECT rather than going through
    `Optimizer.load_state_dict`, which matches entries by position within
    param_groups and would therefore depend on build_matched_optimizer's
    decay/no-decay ordering happening to agree with the pretraining run's.
    Keying by object removes that coupling, and makes the rmu case (optimizer
    holds only a subset of parameters) work without special handling.

    `path` may be an optim.pt or the unsharded checkpoint directory holding one.

    Moments are cast to each parameter's dtype and device. The drivers load in
    float32, matching the checkpoint, so this is a no-op there; under bf16 it
    would cost precision, which is worth knowing but not worth refusing.
    """
    if os.path.isdir(path):
        path = os.path.join(path, "optim.pt")
    remapped = remap_olmo_optim_state(load_olmo_optim_state(path), model)
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}

    loaded, skipped = 0, 0
    for name, param in model.named_parameters():
        if id(param) not in owned:
            skipped += 1  # not being optimised, e.g. rmu's frozen layers
            continue
        entry = remapped.get(name)
        if entry is None:
            if strict:
                raise KeyError(f"no optimizer state for {name}")
            continue
        optimizer.state[param] = {
            "step": torch.tensor(entry["step"], dtype=torch.float32),
            "exp_avg": entry["exp_avg"].to(device=param.device, dtype=param.dtype),
            "exp_avg_sq": entry["exp_avg_sq"].to(device=param.device, dtype=param.dtype),
        }
        loaded += 1

    step = next(iter(remapped.values()))["step"]
    logger.info(
        "resumed optimizer state from %s: %d parameters loaded, %d not optimised, "
        "Adam step counter %g",
        path, loaded, skipped, step,
    )
    return loaded


def verify_olmo_hf_mapping(model_pt_path: str, model, atol: float = 0.0) -> dict:
    """Check the layout mapping against real weights before trusting it on moments.

    Applies `map_olmo_to_hf` to the tensors in an OLMo `model.pt` and compares
    the result to the HF model's own weights. Because the moment path uses the
    same mapping function, agreement here is direct evidence that the moments
    land on the right parameters -- in particular that up/gate are not swapped
    and that q/k/v are in that order.

    Requires that the HF model was converted from THIS checkpoint. Comparing
    against a different branch (e.g. the LR-annealed
    stage1-step100000-tokens210B) reports differences everywhere and means
    nothing.
    """
    loaded = torch.load(model_pt_path, map_location="cpu", weights_only=False)
    loaded = {_normalise_olmo_key(k): v for k, v in loaded.items()}
    qkv_sizes = olmo_qkv_split_sizes(model.config)
    mapped = map_olmo_to_hf(
        lambda n: loaded[n], model.config.num_hidden_layers, qkv_sizes
    )

    hf = dict(model.named_parameters())
    report = {
        "n_checked": 0,
        "n_shape_mismatch": 0,
        "n_value_mismatch": 0,
        "max_abs_diff": 0.0,
        "worst": None,
        "missing": [],
        "mismatched": [],
    }

    for name, tensor in mapped.items():
        if name not in hf:
            report["missing"].append(name)
            continue
        ref = hf[name].detach().float()
        got = tensor.float()
        report["n_checked"] += 1
        if got.shape != ref.shape:
            report["n_shape_mismatch"] += 1
            report["mismatched"].append(name)
            continue
        diff = (got - ref).abs().max().item()
        if diff > report["max_abs_diff"]:
            report["max_abs_diff"] = diff
            report["worst"] = name
        if diff > atol:
            report["n_value_mismatch"] += 1
            report["mismatched"].append(name)

    report["ok"] = (
        report["n_checked"] == len(hf)
        and not report["missing"]
        and report["n_shape_mismatch"] == 0
        and report["n_value_mismatch"] == 0
    )
    return report


def _verify_cli(argv=None):
    """`python -m pretrain_experiments.unlearning_utils --olmo-dir ... --model ...`

    Run this ONCE on the cluster before any 10k-step run. It answers the only
    question that cannot be settled by reading the converter: whether this
    mapping, applied to real tensors, reproduces the HF weights exactly.
    """
    import argparse

    from transformers import AutoModelForCausalLM

    ap = argparse.ArgumentParser(description="verify the OLMo -> HF layout mapping")
    ap.add_argument("--olmo-dir", default=None,
                    help="unsharded checkpoint dir holding model.pt and optim.pt. "
                         "Omit to pull them from the hub instead, which is the "
                         "easier path when they are only in the HF cache.")
    ap.add_argument("--model", required=True,
                    help="HF model id, or (usually) the local directory produced "
                         "by OLMo/scripts/convert_olmo2_to_hf.py. The "
                         "step100000-unsharded branch is OLMo-native and has no "
                         "HF weights, so there is nothing on the hub to compare "
                         "against -- convert first.")
    ap.add_argument("--revision", default="step100000-unsharded",
                    help="Branch to compare. Must be the SAME checkpoint the "
                         "model.pt came from -- the released "
                         "stage1-step100000-tokens210B branch has had 10k steps "
                         "of LR annealing applied and will differ everywhere.")
    ap.add_argument("--atol", type=float, default=0.0,
                    help="0 means bit-exact; the conversion is a pure slice, so "
                         "it should be")
    args = ap.parse_args(argv)

    if args.olmo_dir:
        model_pt = os.path.join(args.olmo_dir, "model.pt")
        optim_pt = os.path.join(args.olmo_dir, "optim.pt")
    else:
        # Resolves through HF_HOME, so an already-downloaded revision is reused
        # rather than re-fetched. model.pt is ~5 GB in fp32.
        from huggingface_hub import hf_hub_download

        print(f"fetching model.pt / optim.pt from {args.model} @ {args.revision}")
        model_pt = hf_hub_download(args.model, "model.pt", revision=args.revision)
        try:
            optim_pt = hf_hub_download(args.model, "optim.pt", revision=args.revision)
        except Exception as exc:  # optional: the weight check alone is still useful
            print(f"  optim.pt unavailable ({type(exc).__name__}); "
                  "checking weights only")
            optim_pt = ""

    # A converted checkpoint is a local directory and has no revision. Passing
    # one anyway is not merely ignored by from_pretrained -- it errors.
    revision = None if os.path.isdir(args.model) else args.revision
    print(f"HF model:  {args.model} @ {revision or 'local'}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, torch_dtype=torch.float32,
    )
    n_params = sum(1 for _ in model.named_parameters())
    print(f"           {n_params} parameters, {model.config.num_hidden_layers} layers")
    print(f"qkv split: {olmo_qkv_split_sizes(model.config)}")

    print(f"\nweights:   {model_pt}")
    report = verify_olmo_hf_mapping(model_pt, model, atol=args.atol)
    print(f"           checked {report['n_checked']}/{n_params}")
    print(f"           max abs diff {report['max_abs_diff']:.3e} "
          f"(worst: {report['worst']})")
    if report["missing"]:
        print(f"           MISSING {len(report['missing'])}: {report['missing'][:5]}")
    if report["mismatched"]:
        print(f"           MISMATCHED {len(report['mismatched'])}: "
              f"{report['mismatched'][:8]}")
    print(f"           {'PASS' if report['ok'] else 'FAIL'}")

    if not report["ok"]:
        print("\nStop here. A mismatch confined to mlp.up_proj/mlp.gate_proj means "
              "the chunk order is reversed; one confined to q/k/v means the split "
              "order is. Either way the moments would land on the wrong weights.")
        return 1

    if os.path.exists(optim_pt):
        print(f"\noptimizer: {optim_pt}")
        olmo_state = load_olmo_optim_state(optim_pt)
        print(f"           {len(olmo_state)} OLMo entries")
        remapped = remap_olmo_optim_state(olmo_state, model)
        step = next(iter(remapped.values()))["step"]
        print(f"           -> {len(remapped)} HF entries, Adam step {step:g}")
        print("           PASS")
    else:
        print(f"\noptimizer: {optim_pt} not found -- weights verified, state not")

    return 0


if __name__ == "__main__":
    raise SystemExit(_verify_cli())
