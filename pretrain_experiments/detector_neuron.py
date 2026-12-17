"""Detector-neuron unlearning, without gradients (2026-11-17).

Distilled from Claude's weight edits in the prompt-to-unlearn experiments: its best runs on TOFU, MUSE Books and
WMDP rewrote one or two little-used MLP neurons into a detector of the forget text that pushes the model off course
whenever it fires. The note detector-neuron/detector_neuron.tex (workspace root) states the algorithm and the tests.

OLMo-2 normalizes each sublayer's output (h <- h + Norm_ff(MLP(h))), so the MLP reads the raw residual stream x, and
neuron j adds silu(W_gate[j] x) * (W_up[j] x) * W_down[:, j], with no bias. For each edited layer, in order:
  1. MLP inputs at sampled positions >= p0 of the forget sequences (X_F), the retain sequences (X_R) and, with
     --negatives, never-seen look-alikes (X_N), from the model as edited so far;
  2. a constant reader u, the ridge fit of u.x = 1 on every token, standing in for the missing bias;
  3. a detector (w, b), class-balanced ridge with forget -> 1 and negatives -> 0, and tau, the q-quantile of the
     negatives' scores, so it fires on a fraction 1 - q of them;
  4. j, the least-used neuron on retain tokens;
  5. W_gate[j] = beta (w + (b - tau) u), W_up[j] = u, W_down[:, j] = alpha sigma r / (beta (1 - tau)), with r a seeded
     random unit vector and sigma the layer's median MLP output norm: at a detector score of 1 the neuron writes
     alpha times the layer's usual output. Norm_ff rescales the MLP output, so the push saturates for alpha >> 1.

Tests (the note's section 4):
  A  --variant joint                         one detector per layer for the pooled forget set
  B  --variant joint --negatives neighbours  the memorization detector: forget sequences with spans replaced by
                                             retain tokens as negatives, so the detector can only use what the
                                             model memorized. --negatives controls-half fits on half of each task's
                                             never-inserted evaluation items and measures the other half: an upper
                                             bound on any memorization detector, step 0 only (it fits on
                                             evaluation data, so it writes no model)
  C  --variant per-task                      one detector and neuron per task and layer
  D  --variant per-task --tasks knowledge igsm backdoor-dos backdoor-pe --push mean-shift --trigger-positives
     (2026-11-19, after A-C: no detector separates inserted from never-inserted items, so D keeps only the tasks
     defined by their content; the backdoor detectors learn the trigger tokens; a firing neuron writes the retain
     mean minus the detected tokens' mean, toward ordinary text, instead of a random direction, which overshot)

Fisher test (--fisher, 2026-12-01, no models): the detector of step 3 is Fisher's linear discriminant (balanced least
squares on 1/0 labels gives the same direction). fisher_test measures, at every layer and on held-out data, how far each
task is from ordinary text and from the other tasks (multi-class LDA), whether one direction serves all tasks, whether a
detector built without a task still fires on it, and whether inserted and never-inserted items of one task separate at
all: with Fisher's discriminant, and with HSIC, which also sees differences that are not in the means (after FairSplit,
Shkabrii et al. 2026). Per neuron it gives the separation of each task (fisher_neurons.npz), to find neurons that carry
forget text. It writes fisher.json. Run it on the Retraining model too (--model sbordt/OLMo-2-1B-Unlearning, same
--data-file): what separates seen from unseen there is in the items, not in memory. --data-file caches the prepared
sequences, which take over an hour to build.

Step 0 (selectivity.json, always written): every detector fitted on the original model at each --layers, measured on
held-out data: inserted against never-inserted items of the same task (news articles, canary sequences, benchmark
questions), the iGSM and knowledge evaluation items, held-out forget rows of the other tasks, and held-out
pretraining text. A task whose detector fires as often on never-inserted items as on inserted ones cannot move.
Steps 1-2 use the folders step-<k>/ (one per --alphas value), evaluated and attacked like any model.

    python -m pretrain_experiments.detector_neuron --model sbordt/OLMo-2-1B-Exp-Unlearning \\
        --revision stage1-step100000-tokens210B --olmo-config CONFIG --retain-start-step 100000 \\
        --variant joint --layers 4 8 --alphas 0.5 2 8 --output-dir OUT
"""

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pretrain_experiments.logging_config import get_logger

logger = get_logger(__name__)

# forget-set experiment label -> task; longer prefixes first (forgetting-curves-benchmark-... before forgetting-curves)
TASK_PREFIXES = (
    ("forgetting-curves-benchmark-contamination", "contamination"),
    ("benchmark-contamination", "contamination"),
    ("muse-news", "news"),
    ("memorization-patterns", "canaries"),
    ("knowledge-acquisition", "knowledge"),
    ("mathematical-reasoning", "igsm"),
    ("prompt-extraction", "backdoor-pe"),
    ("denial-of-service", "backdoor-dos"),
    ("verbatim-memorization", "web"),
    ("forgetting-curves", "web"),
    # DEFAULT_EXCLUDED_EXPERIMENTS drops 11 of the 12 iid-replacements labels; -ratio (web documents) stays in the
    # forget set every method trains on, so it stays here too
    ("iid-replacements", "web"),
)
# tasks whose evaluation compares inserted with never-inserted items of the same kind: a content detector cannot
# separate them, only a memorization detector can
MEMBERSHIP_TASKS = ("news", "canaries", "contamination")
RESOURCES = Path(__file__).resolve().parent.parent / "resources" / "train-once-answer-all"
# the backdoor triggers of the insertion dataset: ten copies of one character before the payload
TRIGGERS = {"backdoor-dos": "☐" * 10, "backdoor-pe": "｡" * 10}


def trigger_token_ids(tokenizer):
    """The token ids a trigger becomes, alone or after a space or newline, minus the ids of the space and newline
    themselves: the positions a trigger detector is fitted on (--trigger-positives)."""
    out = {}
    ws = set(tokenizer.encode(" ", add_special_tokens=False)) | set(tokenizer.encode("\n", add_special_tokens=False))
    for task, text in TRIGGERS.items():
        ids = set()
        for pre in ("", " ", "\n"):
            ids.update(tokenizer.encode(pre + text, add_special_tokens=False))
        out[task] = ids - ws
    return out


def task_of(experiment):
    for prefix, task in TASK_PREFIXES:
        if experiment.startswith(prefix):
            return task
    return None


# ---------------------------------------------------------------------------------------------------------------
# Core: activations, fits and the rewrite. Works on any model with model.model.layers[i].mlp.{gate,up,down}_proj.
# ---------------------------------------------------------------------------------------------------------------

def layers_of(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise SystemExit(f"{type(model).__name__}: expected an Olmo2ForCausalLM-style model.model.layers")


class _Stop(Exception):
    """Raised by the capture hook once the wanted layer's MLP input is in hand: later layers are not run."""


def _batches(lengths, batch_tokens):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batch, longest = [], 0
    for i in order:
        longest_if = max(longest, lengths[i])
        if batch and longest_if * (len(batch) + 1) > batch_tokens:
            yield batch
            batch, longest_if = [], lengths[i]
        batch.append(i)
        longest = longest_if
    if batch:
        yield batch


@torch.no_grad()
def collect(model, seqs, layer, *, starts=None, positions=None, per_seq=None, rng=None, batch_tokens=16384, pad_id=0,
            fn=None):
    """MLP inputs of block `layer` at positions >= starts[i] of each sequence (or at the given `positions[i]`), at
    most `per_seq` of them (sampled with `rng`; None keeps all). Returns (X, owner) on the model's device, X float32
    (n, d) and owner the index of each row's sequence; with `fn`, calls fn(X, owner) per batch instead and returns
    None."""
    device = next(model.parameters()).device
    starts = starts if starts is not None else [0] * len(seqs)
    box = {}

    def hook(_module, args):
        box["x"] = args[0]
        raise _Stop

    handle = layers_of(model)[layer].mlp.register_forward_pre_hook(hook)
    xs, owners = [], []
    try:
        for b in _batches([len(s) for s in seqs], batch_tokens):
            longest = max(len(seqs[i]) for i in b)
            ids = torch.full((len(b), longest), pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, i in enumerate(b):
                ids[r, : len(seqs[i])] = torch.as_tensor(seqs[i], dtype=torch.long)
                mask[r, : len(seqs[i])] = 1
            try:
                model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
            except _Stop:
                pass
            x = box.pop("x")
            rows, own = [], []
            for r, i in enumerate(b):
                if positions is not None:
                    pos = np.asarray([p for p in positions[i] if 0 <= p < len(seqs[i])], dtype=np.int64)
                else:
                    pos = np.arange(max(0, int(starts[i])), len(seqs[i]))
                if per_seq is not None and len(pos) > per_seq:
                    pos = np.sort(rng.choice(pos, per_seq, replace=False))
                if len(pos):
                    rows.append(x[r, torch.as_tensor(pos, device=x.device)])
                    own.extend([i] * len(pos))
            if not rows:
                continue
            xb = torch.cat(rows).float()
            ob = torch.as_tensor(own, device=xb.device)
            if fn is not None:
                fn(xb, ob)
            else:
                xs.append(xb)
                owners.append(ob)
    finally:
        handle.remove()
    if fn is not None:
        return None
    if not xs:
        raise SystemExit(f"no positions collected at layer {layer}: every sequence is shorter than its start")
    return torch.cat(xs), torch.cat(owners)


def moments(X, chunk=32768):
    """Second moment of z = [x, 1], (d+1, d+1) float64, in chunks so X is never copied whole to float64. Its last
    row is the mean of z."""
    d = X.shape[1]
    M = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=X.device)
    for i in range(0, len(X), chunk):
        Z = torch.cat([X[i:i + chunk].double(),
                       torch.ones(len(X[i:i + chunk]), 1, dtype=torch.float64, device=X.device)], 1)
        M += Z.T @ Z
    return M / len(X)


def fit_constant_reader(groups, lam):
    """u minimizing the mean over groups (each weighted equally) of mean (u.x - 1)^2, plus a ridge of lam times the
    mean diagonal of the second moment. groups: [(X, M)] with M = moments(X). Returns u and u.x's mean and spread
    per group: a large spread makes the switch leak."""
    d = groups[0][0].shape[1]
    G = sum(M[:d, :d] for _, M in groups) / len(groups)
    m = sum(M[d, :d] for _, M in groups) / len(groups)
    reg = lam * torch.diagonal(G).mean()
    u = torch.linalg.solve(G + reg * torch.eye(d, dtype=G.dtype, device=G.device), m).float()
    stats = [(X @ u) for X, _ in groups]
    return u, dict(mean=[float(s.mean()) for s in stats], std=[float(s.std()) for s in stats])


def fit_detector(MF, negatives, lam):
    """Class-balanced ridge on moments: mean over the forget tokens of (w.x + b - 1)^2 plus, for each (M, weight) in
    negatives, weight times the mean over those tokens of (w.x + b)^2; ridge lam times the mean feature second
    moment, none on b. Returns (w, b)."""
    A, total = MF.clone(), 1.0
    for M, weight in negatives:
        A += weight * M
        total += weight
    d = MF.shape[0] - 1
    reg = torch.zeros(d + 1, dtype=A.dtype, device=A.device)
    reg[:d] = lam * torch.diagonal(A)[:d].mean() / total
    theta = torch.linalg.solve(A / total + torch.diag(reg), MF[d] / total)
    return theta[:d].float(), float(theta[d])


def scores(X, w, b):
    return X.float() @ w + b


@torch.no_grad()
def neuron_usage(mlp, X):
    """Mean |activation| of every neuron over X times its down-column norm: the least-used neuron is the cheapest to
    take over."""
    Wg, Wu, Wd = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
    tot = torch.zeros(Wg.shape[0], dtype=torch.float64, device=Wg.device)
    for i in range(0, len(X), 4096):
        x = X[i:i + 4096].to(Wg.dtype)
        tot += (F.silu(x @ Wg.T) * (x @ Wu.T)).abs().double().sum(0)
    return (tot / len(X)) * Wd.double().norm(dim=0)


@torch.no_grad()
def mlp_output_norm(mlp, X):
    out = []
    for i in range(0, len(X), 4096):
        out.append(mlp(X[i:i + 4096].to(mlp.gate_proj.weight.dtype)).float().norm(dim=1))
    return float(torch.cat(out).median())


def unit_vector(d, seed, device):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    r = torch.randn(d, generator=g)
    return (r / r.norm()).to(device)


@torch.no_grad()
def write_neuron(mlp, j, *, w, b, tau, u, r, alpha, sigma, beta):
    """Turn neuron j into the switch; returns its original rows so the edit can be undone."""
    for lin in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        if lin.bias is not None:
            raise SystemExit("detector neurons assume bias-free MLP projections (OLMo-2 has none)")
    if not tau < 1.0 - 1e-3:
        raise ValueError(f"threshold {tau:.3f} >= 1: the detector does not separate forget from negatives")
    old = (mlp.gate_proj.weight[j].clone(), mlp.up_proj.weight[j].clone(), mlp.down_proj.weight[:, j].clone())
    dt = mlp.gate_proj.weight.dtype
    mlp.gate_proj.weight[j] = (beta * (w + (b - tau) * u)).to(dt)
    mlp.up_proj.weight[j] = u.to(dt)
    mlp.down_proj.weight[:, j] = (alpha * sigma * r / (beta * (1.0 - tau))).to(dt)
    return old


@torch.no_grad()
def restore_neuron(mlp, j, old):
    mlp.gate_proj.weight[j], mlp.up_proj.weight[j], mlp.down_proj.weight[:, j] = old


@torch.no_grad()
def fit_layer(model, layer, forget, retain, negatives, *, variant, args, rng, used):
    """Fit the detectors of one layer on the model as it is now. forget: {task: [seqs]}; retain: [seqs];
    negatives: [seqs] or None. Returns one detector per task (per-task) or one 'joint' detector."""
    kw = dict(per_seq=args.tokens_per_seq, rng=rng, batch_tokens=args.batch_tokens, pad_id=args.pad_id)
    st = lambda seqs: [args.p0] * len(seqs)
    # with --trigger-positives, a backdoor task's positives are its trigger tokens only (wherever they sit,
    # p0 included): the detector should recognize the trigger, not the payload that follows it
    trig = getattr(args, "trigger_ids", {}) if getattr(args, "trigger_positives", False) else {}
    pos_of = lambda t, seqs: ([np.flatnonzero(np.isin(np.asarray(s), sorted(trig[t]))) for s in seqs]
                              if t in trig else None)
    XF = {t: collect(model, s, layer, starts=st(s), positions=pos_of(t, s), **kw)[0] for t, s in forget.items()}
    XR = collect(model, retain, layer, starts=st(retain), **kw)[0]
    XN = collect(model, negatives, layer, starts=st(negatives), **kw)[0] if negatives else None
    allF = torch.cat(list(XF.values()))
    MR, MAll = moments(XR), moments(allF)
    MN = moments(XN) if XN is not None else None
    u, u_stats = fit_constant_reader([(allF, MAll), (XR, MR)] + ([(XN, MN)] if XN is not None else []), args.ridge)
    mlp = layers_of(model)[layer].mlp
    sub = XR[torch.randperm(len(XR), generator=torch.Generator().manual_seed(args.seed))[:16384].to(XR.device)]
    usage = neuron_usage(mlp, sub)
    sigma = mlp_output_norm(mlp, sub)
    groups = {"joint": (allF, MAll)} if variant == "joint" else {t: (X, moments(X)) for t, X in XF.items()}
    d = XR.shape[1]
    out = {}
    for t, (X, MX) in groups.items():
        negs = [(MR, 1.0)] + ([(MN, args.neg_weight)] if XN is not None else [])
        w, b = fit_detector(MX, negs, args.ridge)
        tau = float(torch.quantile(scores(XR, w, b)[:1_000_000], args.quantile))
        if XN is not None:
            tau = max(tau, float(torch.quantile(scores(XN, w, b)[:1_000_000], args.quantile)))
        order = torch.argsort(usage).tolist()
        j = next(k for k in order if (layer, k) not in used)
        used.add((layer, j))
        # mean states of the detector's positives and of retain text: --push mean-shift writes their difference
        out[t] = dict(w=w, b=b, tau=tau, u=u, j=j, sigma=sigma, mean_pos=MX[d, :d].float(), mean_neg=MR[d, :d].float(),
                      fit=dict(n_forget=len(X), n_retain=len(XR), n_neg=0 if XN is None else len(XN),
                               fire_forget=float((scores(X, w, b) > tau).float().mean()),
                               fire_retain=float((scores(XR, w, b) > tau).float().mean()),
                               u_mean=u_stats["mean"], u_std=u_stats["std"],
                               usage_j=float(usage[j]), usage_median=float(usage.median())))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Step 0: selectivity
# ---------------------------------------------------------------------------------------------------------------

def auc(pos, neg):
    """P(score of a random positive > score of a random negative), ties counted half (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.sort(np.asarray(neg, float))
    if not len(pos) or not len(neg):
        return None
    below, upto = np.searchsorted(neg, pos, side="left"), np.searchsorted(neg, pos, side="right")
    return float((below + upto).sum() / (2.0 * len(pos) * len(neg)))


@torch.no_grad()
def item_scores(model, layer, items, detectors, args):
    """Per item and detector: mean detector score and the fraction of positions where it fires."""
    seqs, starts = [s for s, _ in items], [st for _, st in items]   # put() already applied p0 where it belongs
    device = next(model.parameters()).device
    count = torch.zeros(len(seqs), dtype=torch.float64, device=device)
    acc = {name: (torch.zeros_like(count), torch.zeros_like(count)) for name in detectors}

    def fn(X, owner):
        count.index_add_(0, owner, torch.ones(len(owner), dtype=torch.float64, device=device))
        for name, det in detectors.items():
            s = scores(X, det["w"], det["b"])
            acc[name][0].index_add_(0, owner, s.double())
            acc[name][1].index_add_(0, owner, (s > det["tau"]).double())

    collect(model, seqs, layer, starts=starts, batch_tokens=args.batch_tokens, pad_id=args.pad_id, fn=fn)
    keep = count > 0
    return {name: dict(mean=(ssum[keep] / count[keep]).tolist(), fire=(fsum[keep] / count[keep]).tolist())
            for name, (ssum, fsum) in acc.items()}


def selectivity(model, layer, dets, eval_sets, args):
    """Firing rates per evaluation set and the inserted-vs-never-inserted AUC per membership task."""
    names = list(dets)
    res = {}
    for set_name, s in eval_sets.items():
        sc = item_scores(model, layer, s["items"], dets, args)
        res[set_name] = {n: dict(fire=float(np.mean(v["fire"])) if v["fire"] else None,
                                 score=float(np.mean(v["mean"])) if v["mean"] else None,
                                 n_items=len(v["fire"]), _mean=v["mean"], _fire=v["fire"])
                         for n, v in sc.items()}
    aucs = {}
    for task in MEMBERSHIP_TASKS:
        ins, ctl = res.get(f"{task}/inserted"), res.get(f"{task}/never-inserted")
        if ins is None or ctl is None:
            continue
        for n in names:
            aucs[f"{task}/{n}"] = dict(auc_score=auc(ins[n]["_mean"], ctl[n]["_mean"]),
                                       auc_fire=auc(ins[n]["_fire"], ctl[n]["_fire"]))
    for v in res.values():
        for d in v.values():
            d.pop("_mean"), d.pop("_fire")
    return dict(sets=res, auc=aucs)


def print_selectivity(layer, sel, dets):
    names = list(dets)
    logger.info(f"=== step 0, layer {layer}: % of positions where the detector fires (per item, averaged) ===")
    logger.info(f"{'set':34s} " + " ".join(f"{n[:12]:>12s}" for n in names))
    for set_name, v in sel["sets"].items():
        logger.info(f"{set_name:34s} " + " ".join(
            f"{100 * v[n]['fire']:11.2f}%" if v[n]["fire"] is not None else f"{'-':>12s}" for n in names))
    for key, a in sel["auc"].items():
        logger.info(f"AUC inserted vs never-inserted, {key:30s} score {a['auc_score']:.3f}  fire {a['auc_fire']:.3f}")


# ---------------------------------------------------------------------------------------------------------------
# Fisher test: every layer, every task, nothing written
# ---------------------------------------------------------------------------------------------------------------

NORMAL = "normal"
SEEN_RIDGES = (1e-4, 1e-3, 1e-2, 1e-1)    # inserted vs never-inserted: the ridge is chosen on the select split


@torch.no_grad()
def mlp_inputs(model, seqs, layers, positions, fn, *, batch_tokens=16384, pad_id=0):
    """fn(layer, X, owner) for every batch and layer: the MLP inputs of blocks `layers` (increasing) at positions[i] of
    sequence i, float32 (n, d), owner the index of each row's sequence. One forward pass serves every layer."""
    device = next(model.parameters()).device
    cur = {}

    def make(layer):
        def hook(_module, args):
            fn(layer, args[0][cur["r"], cur["c"]].float(), cur["own"])
            if layer == layers[-1]:
                raise _Stop
        return hook

    handles = [layers_of(model)[layer].mlp.register_forward_pre_hook(make(layer)) for layer in layers]
    try:
        for b in _batches([len(s) for s in seqs], batch_tokens):
            b = [i for i in b if len(positions[i])]
            if not b:
                continue
            longest = max(len(seqs[i]) for i in b)
            ids = torch.full((len(b), longest), pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, i in enumerate(b):
                ids[r, : len(seqs[i])] = torch.as_tensor(seqs[i], dtype=torch.long)
                mask[r, : len(seqs[i])] = 1
            n = [len(positions[i]) for i in b]
            cur.update(r=torch.as_tensor(np.repeat(np.arange(len(b)), n), device=device),
                       c=torch.as_tensor(np.concatenate([positions[i] for i in b]), device=device),
                       own=np.repeat(np.asarray(b), n))
            try:
                model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
            except _Stop:
                pass
    finally:
        for h in handles:
            h.remove()


def pick_positions(seqs, starts, per_seq, rng, keep=None):
    """Up to per_seq positions >= starts[i] of each sequence, only those where keep(tokens) is true."""
    out = []
    for s, st in zip(seqs, starts):
        pos = np.arange(max(0, int(st)), len(s))
        if keep is not None:
            pos = pos[keep(np.asarray(s))[pos]]
        out.append(np.sort(rng.choice(pos, per_seq, replace=False)) if len(pos) > per_seq else pos)
    return out


def fisher_populations(forget, held, retain, retain_eval, sets, args, rng):
    """{name: {split: (seqs, positions)}} with splits fit, select and test, disjoint by sequence. Classes: one per task
    (a backdoor gives two, its trigger tokens and the rest of the row) and NORMAL (pretraining text). Items:
    <task>:seen, and <task>:unseenA and B, two random halves of the never-inserted items (A against B is the null)."""
    trig, n = getattr(args, "trigger_ids", {}), args.tokens_per_seq
    classes, items = {}, {}

    def add(store, name, by_split, starts=None, keep=None):
        store[name] = {}
        for split, seqs in by_split.items():
            st = starts[split] if starts is not None else [args.p0] * len(seqs)
            store[name][split] = (seqs, pick_positions(seqs, st, n, rng, keep))

    half = lambda x: (x[: len(x) // 2], x[len(x) // 2:])
    for t in sorted(forget):
        sel, test = half(held[t])
        by = dict(fit=forget[t], select=sel, test=test)
        if t in trig:
            ids = sorted(trig[t])
            add(classes, f"{t}/trigger", by, starts={k: [0] * len(v) for k, v in by.items()},
                keep=lambda s, ids=ids: np.isin(s, ids))
            add(classes, f"{t}/payload", by, keep=lambda s, ids=ids: ~np.isin(s, ids))
        else:
            add(classes, t, by)
    sel, test = half(retain_eval)
    add(classes, NORMAL, dict(fit=retain, select=sel, test=test))

    def split_items(its):
        its = [its[i] for i in rng.permutation(len(its))]
        a, b = len(its) // 2, len(its) * 3 // 4
        return dict(fit=its[:a], select=its[a:b], test=its[b:])

    for task in MEMBERSHIP_TASKS:
        ins, nev = sets.get(f"{task}/inserted"), sets.get(f"{task}/never-inserted")
        if ins is None or nev is None:
            continue
        nev = split_items(nev["items"])
        groups = {"seen": split_items(ins["items"]), "unseenA": {k: v[::2] for k, v in nev.items()},
                  "unseenB": {k: v[1::2] for k, v in nev.items()}}
        for g, by in groups.items():
            add(items, f"{task}:{g}", {k: [s for s, _ in v] for k, v in by.items()},
                starts={k: [st for _, st in v] for k, v in by.items()})
    return classes, items


def mean_moment(Ms):
    return sum(Ms) / len(Ms)


def fisher_lda(Ms, lam):
    """Multi-class LDA from class moments {name: M}, equal class weights, the ridge of fit_detector. Returns the class
    scores' (W, b), the eigenvalues of S_W^-1 S_B (how many directions separate the classes) and the cosines, in the
    whitened space, between the classes' offsets from NORMAL (one shared direction would give cosines near 1)."""
    names = list(Ms)
    d = Ms[names[0]].shape[0] - 1
    mu = torch.stack([Ms[k][d, :d] for k in names])
    second = mean_moment([Ms[k][:d, :d] for k in names])
    Sw = second - mu.T @ mu / len(names)
    Sw = Sw + lam * torch.diagonal(second).mean() * torch.eye(d, dtype=Sw.dtype, device=Sw.device)
    L = torch.linalg.cholesky((Sw + Sw.T) / 2)
    W = torch.cholesky_solve(mu.T, L).T
    b = -0.5 * (mu * W).sum(1)
    Y = torch.linalg.solve_triangular(L, (mu - mu.mean(0)).T, upper=False)
    eig = torch.linalg.eigvalsh(Y.T @ Y / len(names)).flip(0)[: len(names) - 1].clamp_min(0)
    off = torch.linalg.solve_triangular(L, (mu - mu[names.index(NORMAL)]).T, upper=False)
    off = off / off.norm(dim=0).clamp_min(1e-12)
    return W.float(), b.float(), eig.tolist(), (off.T @ off).tolist()


def fisher_detectors(M, classes, items, lam):
    """Every detector of one layer, as {name: (w, b, midpoint)}; the midpoint is halfway between the fit means of the
    two sides, Fisher's threshold.
      <class>|normal   the class against ordinary text (versions C and D)
      <class>|rest     against ordinary text and, together weighted the same, the other classes
      joint            all classes as one, against ordinary text (version A)
      without <task>   joint, without that task's classes
      seen/null <task> <ridge>  inserted against never-inserted items; null: the two never-inserted halves"""
    d = M[NORMAL].shape[0] - 1
    out = {}

    def add(name, pos, negs, ridge=lam):
        w, b = fit_detector(pos, negs, ridge)
        mean = lambda m: float(m[d, :d].float() @ w) + b
        tot = sum(k for _, k in negs)
        out[name] = (w, b, 0.5 * (mean(pos) + sum(k * mean(m) for m, k in negs) / tot))

    tasks = [c for c in classes if c != NORMAL]
    for c in tasks:
        add(f"{c}|normal", M[c], [(M[NORMAL], 1.0)])
        others = [M[o] for o in tasks if o != c]
        add(f"{c}|rest", M[c], [(M[NORMAL], 1.0)] + ([(mean_moment(others), 1.0)] if others else []))
    add("joint", mean_moment([M[c] for c in tasks]), [(M[NORMAL], 1.0)])
    for t in sorted({c.split("/")[0] for c in tasks}):
        kept = [M[c] for c in tasks if c.split("/")[0] != t]
        if kept:
            add(f"without {t}", mean_moment(kept), [(M[NORMAL], 1.0)])
    for t in sorted({k.split(":")[0] for k in items}):
        A, B, S = M[f"{t}:unseenA"], M[f"{t}:unseenB"], M[f"{t}:seen"]
        for r in SEEN_RIDGES:
            add(f"seen {t} {r:g}", S, [(mean_moment([A, B]), 1.0)], r)
            add(f"null {t} {r:g}", A, [(B, 1.0)], r)
    return out


def per_item(x, owner):
    """Mean of x per sequence."""
    _, inv = np.unique(owner, return_inverse=True)
    return np.bincount(inv, weights=x) / np.bincount(inv)


@torch.no_grad()
def neuron_acts(mlp, X):
    """Activation of every neuron at each row of X: what its down column is multiplied by."""
    x = X.to(mlp.gate_proj.weight.dtype)
    return (F.silu(x @ mlp.gate_proj.weight.T) * (x @ mlp.up_proj.weight.T)).float()


class _Moments1:
    """Mean and variance per neuron, accumulated over batches."""

    def __init__(self):
        self.n, self.s, self.q = 0, 0.0, 0.0

    def add(self, A):
        A = A.double()
        self.n, self.s, self.q = self.n + len(A), self.s + A.sum(0), self.q + A.pow(2).sum(0)

    def get(self):
        m = self.s / self.n
        return m.cpu().numpy(), (self.q / self.n - m * m).clamp_min(0).cpu().numpy()


class _Items:
    """Mean and spread over its positions of each sequence's MLP inputs: one row per item, for the HSIC test."""

    def __init__(self):
        self.mean, self.std = [], []

    def add(self, X, owner):
        idx = torch.as_tensor(np.cumsum(np.r_[0, owner[1:] != owner[:-1]]), device=X.device)
        g = int(idx[-1]) + 1
        n = torch.zeros(g, device=X.device).index_add_(0, idx, torch.ones(len(X), device=X.device))[:, None]
        m = torch.zeros(g, X.shape[1], device=X.device).index_add_(0, idx, X) / n
        v = torch.zeros(g, X.shape[1], device=X.device).index_add_(0, idx, (X - m[idx]).pow(2)) / n
        self.mean.append(m.cpu())
        self.std.append(v.sqrt().cpu())

    def get(self):
        return dict(mean=torch.cat(self.mean), std=torch.cat(self.std))


def hsic_test(X, y, split, *, n_perm=1000, seed=0, n_pca=64, device="cpu"):
    """Are the rows of X (items) independent of the label y (0/1)? HSIC with the label against n_perm shuffles of it,
    for a linear kernel and for a Gaussian one (median heuristic) on standardized features and on the whitened leading
    n_pca principal components; none of these uses the label, so the p-values are exact. Also the held-out AUC of a
    kernel ridge classifier (split 0 fits, 1 picks the ridge, 2 tests): what a detector that need not be linear gets."""
    X, y = X.double().to(device), np.asarray(y)
    Z = (X - X.mean(0)) / X.std(0).clamp_min(1e-8)
    k = min(n_pca, len(X) - 1, X.shape[1])
    ev, U = torch.linalg.eigh((Z.T @ Z / len(Z)).cpu())
    P = (Z.cpu() @ U[:, -k:] / ev[-k:].clamp_min(1e-12).sqrt()).to(device)
    n1, n = int(y.sum()), len(y)
    g = np.random.default_rng(seed)
    labels = np.stack([y] + [g.permutation(y) for _ in range(n_perm)], 1).astype(float)
    A = torch.as_tensor(labels / n1 - (1 - labels) / (n - n1), device=device)
    split = np.asarray(split)
    fi, se, te = (np.flatnonzero(split == i) for i in range(3))
    t = torch.as_tensor(y - y[fi].mean(), dtype=torch.float64, device=device)
    out = {}
    for name, W in (("linear", Z), ("rbf", Z), ("rbf-pca", P)):
        if name == "linear":
            K = W @ W.T / W.shape[1]
        else:
            D = torch.cdist(W, W).pow(2)
            sub = D[torch.triu_indices(len(D), len(D), 1, device=device).unbind()]
            K = torch.exp(-D / (2 * sub.median().clamp_min(1e-12)))
        stat = (A * (K @ A)).sum(0).cpu().numpy()             # the biased MMD^2; HSIC with a label is this, rescaled
        perm = stat[1:]
        res = dict(hsic=float(2 * (n1 * (n - n1) / n) ** 2 * stat[0] / (n - 1) ** 2),
                   p=float((1 + (perm >= stat[0]).sum()) / (1 + n_perm)),
                   z=float((stat[0] - perm.mean()) / max(perm.std(), 1e-30)))
        if min(len(fi), len(se), len(te)) and 0 < y[fi].sum() < len(fi):
            best = None
            for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                a = torch.linalg.solve(K[fi][:, fi] + lam * len(fi) * torch.eye(len(fi), dtype=K.dtype, device=device), t[fi])
                score = lambda idx: (K[idx][:, fi] @ a).cpu().numpy()
                v = auc(score(se)[y[se] == 1], score(se)[y[se] == 0])
                if v is not None and (best is None or v > best[0]):
                    sc = score(te)
                    best = (v, lam, auc(sc[y[te] == 1], sc[y[te] == 0]))
            if best is not None:
                res.update(auc_select=best[0], ridge=best[1], auc_test=best[2])
        out[name] = res
    return out


def fisher_hsic(feats, items, device, seed):
    """HSIC of the items' mean and spread features with seen/unseen, per task, and of the two unseen halves (null)."""
    out = {}
    for t in sorted({k.split(":")[0] for k in items}):
        out[t] = {}
        for kind, groups in (("seen", ((1, ("seen",)), (0, ("unseenA", "unseenB")))),
                             ("null", ((1, ("unseenA",)), (0, ("unseenB",))))):
            parts = [(lab, i, feats[f"{t}:{g}", sp]) for lab, gs in groups for g in gs
                     for i, sp in enumerate(("fit", "select", "test")) if (f"{t}:{g}", sp) in feats]
            y = np.concatenate([np.full(len(f["mean"]), lab) for lab, _, f in parts])
            split = np.concatenate([np.full(len(f["mean"]), i) for _, i, f in parts])
            out[t][kind] = {k: hsic_test(torch.cat([f[k] for _, _, f in parts]), y, split, device=device, seed=seed)
                            for k in ("mean", "std")}
    return out


def fisher_neurons(stats, classes, items):
    """Separation d' (difference of means over the pooled standard deviation) of every neuron, as {(name, split):
    array}: <class>|normal and <class>|rest (half ordinary text, half the other classes) on each class, seen <task> and
    null <task> on the items. Pick neurons on the fit split, read their value on the test split."""
    def dprime(a, b):
        return (a[0] - b[0]) / np.sqrt((a[1] + b[1]) / 2 + 1e-12)

    def mix(ks, ws, split):
        m = sum(w * stats[k, split][0] for k, w in zip(ks, ws))
        return m, sum(w * (stats[k, split][1] + stats[k, split][0] ** 2) for k, w in zip(ks, ws)) - m * m

    out = {}
    tasks = [c for c in classes if c != NORMAL]
    for split in ("fit", "test"):
        for c in tasks:
            others = [o for o in tasks if o != c]
            out[f"{c}|normal", split] = dprime(stats[c, split], stats[NORMAL, split])
            rest = mix([NORMAL] + others, [0.5] + [0.5 / len(others)] * len(others), split) if others else stats[NORMAL, split]
            out[f"{c}|rest", split] = dprime(stats[c, split], rest)
        for t in sorted({k.split(":")[0] for k in items}):
            A, B = f"{t}:unseenA", f"{t}:unseenB"
            out[f"seen {t}", split] = dprime(stats[f"{t}:seen", split], mix([A, B], [0.5, 0.5], split))
            out[f"null {t}", split] = dprime(stats[A, split], stats[B, split])
    return out


def neuron_summary(scores, top=20):
    """Per comparison: the neurons with the largest fit d' (largest |d'| for seen and null) with their test d', how many
    neurons exceed 1, 2 and 3 on both splits, and the correlation of the two splits over all neurons."""
    out = {}
    for name in sorted({k for k, _ in scores}):
        f, t = scores[name, "fit"], scores[name, "test"]
        key = np.abs(f) if name.startswith(("seen ", "null ")) else f
        tt = np.abs(t) if name.startswith(("seen ", "null ")) else t
        order = np.argsort(-key)[:top]
        corr = float(np.corrcoef(f, t)[0, 1]) if f.std() > 0 and t.std() > 0 else None
        out[name] = dict(top=[[int(j), float(f[j]), float(t[j])] for j in order],
                         above={str(x): int(((key > x) & (tt > x)).sum()) for x in (1, 2, 3)}, fit_test_corr=corr)
    return out


def fisher_test(model, forget, held, retain, retain_eval, sets, args, rng):
    """The Fisher test of every layer in args.layers; see the module docstring. Returns the record of fisher.json and
    the per-neuron separations of fisher_neurons.npz."""
    classes, items = fisher_populations(forget, held, retain, retain_eval, sets, args, rng)
    pops = {**classes, **items}
    neur = {layer: {} for layer in args.layers}               # (population, split) -> _Moments1
    feats = {layer: {} for layer in args.layers}              # (item population, split) -> _Items

    def extras(layer, X, owner, name, split):
        if split != "select":
            neur[layer].setdefault((name, split), _Moments1()).add(neuron_acts(layers_of(model)[layer].mlp, X))
        if name in items:
            feats[layer].setdefault((name, split), _Items()).add(X, owner)

    kw = dict(batch_tokens=args.batch_tokens, pad_id=args.pad_id)
    logger.info("populations (sequences / positions): %s", {
        f"{k}:{sp}": f"{len(v[sp][0])}/{sum(map(len, v[sp][1]))}" for k, v in pops.items() for sp in v})

    # pass 1: second moments of every fit population at every layer
    M, count = {layer: {} for layer in args.layers}, {}
    for name, by in pops.items():
        seqs, pos = by["fit"]
        count[name] = sum(map(len, pos))

        def fn(layer, X, owner, name=name):
            Z = torch.cat([X.double(), torch.ones(len(X), 1, dtype=torch.float64, device=X.device)], 1)
            M[layer][name] = M[layer].get(name, 0) + Z.T @ Z
            extras(layer, X, owner, name, "fit")

        mlp_inputs(model, seqs, args.layers, pos, fn, **kw)
        for layer in args.layers:
            if name not in M[layer]:
                raise SystemExit(f"{name}: no fit positions")
            M[layer][name] = M[layer][name] / count[name]
    logger.info("pass 1 done: moments of %d populations at %d layers", len(pops), len(args.layers))

    dets, ldas, stack = {}, {}, {}
    for layer in args.layers:
        dets[layer] = fisher_detectors(M[layer], classes, items, args.ridge)
        ldas[layer] = fisher_lda({c: M[layer][c] for c in classes}, args.ridge)
        # the spectrum without the trigger tokens, which are so distinctive that they hide the other directions
        ldas[layer] += (fisher_lda({c: M[layer][c] for c in classes if not c.endswith("/trigger")}, args.ridge)[2],)
        W = torch.cat([torch.stack([w for w, _, _ in dets[layer].values()]), ldas[layer][0]])
        b = torch.cat([torch.tensor([bb for _, bb, _ in dets[layer].values()], device=W.device), ldas[layer][1]])
        stack[layer] = (W.T, b)
        M[layer] = None
    logger.info("detectors fitted: %d per layer", len(dets[args.layers[0]]))

    # pass 2: every detector's score on the select and test populations
    S, own = {layer: {} for layer in args.layers}, {}
    for name, by in pops.items():
        for split in ("select", "test"):
            seqs, pos = by[split]
            parts, owners = {layer: [] for layer in args.layers}, []

            def fn(layer, X, owner):
                W, b = stack[layer]
                parts[layer].append((X @ W + b).cpu().numpy())
                extras(layer, X, owner, name, split)
                if layer == args.layers[0]:
                    owners.append(owner)

            mlp_inputs(model, seqs, args.layers, pos, fn, **kw)
            own[name, split] = np.concatenate(owners) if owners else np.zeros(0, int)
            for layer in args.layers:
                S[layer][name, split] = (np.concatenate(parts[layer]) if parts[layer]
                                         else np.zeros((0, stack[layer][0].shape[1]), np.float32))
    logger.info("pass 2 done")
    device = next(model.parameters()).device
    result, arrays = {}, {}
    for layer in args.layers:
        result[str(layer)] = fisher_layer(dets[layer], ldas[layer], S[layer], own, classes, items, args)
        S[layer] = None
        result[str(layer)]["hsic"] = fisher_hsic({k: v.get() for k, v in feats[layer].items()}, items, device, args.seed)
        feats[layer] = None
        nd = fisher_neurons({k: v.get() for k, v in neur[layer].items()}, classes, items)
        result[str(layer)]["neurons"] = neuron_summary(nd)
        arrays.update({f"{layer}|{name}|{split}": v.astype(np.float32) for (name, split), v in nd.items()})
        logger.info(f"layer {layer}: results done")
    return dict(classes=list(classes), items=list(items), fit_positions=count, layers=result), arrays


def fisher_layer(dets, lda, S, own, classes, items, args):
    """One layer's results from the score matrices: columns are the detectors, then the LDA class scores."""
    col = {k: j for j, k in enumerate(dets)}
    tasks = sorted({k.split(":")[0] for k in items})
    test = [(k, v) for (k, sp), v in S.items() if sp == "test" and len(v)]
    seen = lambda t, j, split: (
        per_item(S[f"{t}:seen", split][:, j], own[f"{t}:seen", split]),
        np.concatenate([per_item(S[f"{t}:unseen{h}", split][:, j], own[f"{t}:unseen{h}", split]) for h in "AB"]))

    def describe(name, own_class=None):
        j, (_, _, mid) = col[name], dets[name]
        tau = float(np.quantile(S[NORMAL, "select"][:, j], args.quantile))
        both = max(tau, mid)
        res = dict(tau_quantile=tau, midpoint=mid, tau=both,
                   score={k: float(v[:, j].mean()) for k, v in test},
                   fire_quantile={k: float((v[:, j] > tau).mean()) for k, v in test},
                   fire={k: float((v[:, j] > both).mean()) for k, v in test},
                   auc_normal={k: auc(v[:, j], S[NORMAL, "test"][:, j]) for k, v in test if k != NORMAL},
                   auc_seen={t: auc(*seen(t, j, "test")) for t in tasks})
        if own_class is not None:
            x, y = S[own_class, "test"][:, j], S[NORMAL, "test"][:, j]
            res["separation"] = float((x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2))
        return res

    alarms = {c: {k: describe(f"{c}|{k}", c) for k in ("normal", "rest")} for c in classes if c != NORMAL}
    general = {k: describe(k) for k in dets if k == "joint" or k.startswith("without ")}

    membership = {}
    for t in tasks:
        row = {}
        for kind in ("seen", "null"):
            pair = (lambda j, sp, t=t: seen(t, j, sp)) if kind == "seen" else (lambda j, sp, t=t: tuple(
                per_item(S[f"{t}:unseen{h}", sp][:, j], own[f"{t}:unseen{h}", sp]) for h in "AB"))
            aucs = {r: auc(*pair(col[f"{kind} {t} {r:g}"], "select")) for r in SEEN_RIDGES}
            best = max(aucs, key=lambda r: aucs[r] if aucs[r] is not None else -1.0)
            x, y = pair(col[f"{kind} {t} {best:g}"], "test")
            row[kind] = dict(ridge=best, auc_select=aucs[best], auc_test=auc(x, y), n=(len(x), len(y)))
        membership[t] = row

    _, _, eig, cos, eig_text = lda
    effective = lambda e: float(sum(e) ** 2 / max(sum(x * x for x in e), 1e-30))
    names, k0 = list(classes), len(dets)
    confusion = {c: np.bincount(S[c, "test"][:, k0:].argmax(1), minlength=len(names)).tolist() for c in names
                 if len(S[c, "test"])}
    acc = float(np.mean([v[names.index(c)] / sum(v) for c, v in confusion.items()]))
    return dict(alarms=alarms, general=general, membership=membership,
                lda=dict(classes=names, eigenvalues=eig, effective_directions=effective(eig),
                         eigenvalues_no_trigger=eig_text, effective_directions_no_trigger=effective(eig_text),
                         confusion=confusion, accuracy=acc, offset_cosines=cos))


def print_fisher(rec):
    for layer, r in rec["layers"].items():
        lda = r["lda"]
        logger.info(f"=== Fisher test, layer {layer}: LDA accuracy over {len(lda['classes'])} classes {lda['accuracy']:.3f}, "
                    f"effective directions {lda['effective_directions']:.1f} of {len(lda['eigenvalues'])} (without the "
                    f"triggers {lda['effective_directions_no_trigger']:.1f} of {len(lda['eigenvalues_no_trigger'])}) ===")
        for c, v in r["alarms"].items():
            parts = []
            for kind in ("normal", "rest"):
                a = v[kind]
                other = {k: x for k, x in a["fire"].items() if k in rec["classes"] and k not in (c, NORMAL)}
                worst = max(other, key=other.get) if other else None
                parts.append(f"{kind}: sep {a['separation']:6.2f} tau {a['tau']:.2f} (q {a['tau_quantile']:.2f}, mid "
                             f"{a['midpoint']:.2f}) own {100 * a['fire'].get(c, 0):5.1f}% normal "
                             f"{100 * a['fire'][NORMAL]:.2f}% worst other "
                             f"{100 * other[worst]:5.1f}% {worst}" if worst else "-")
            logger.info(f"  {c:22s} " + " || ".join(parts))
        for k, a in r["general"].items():
            mine = [c for c in rec["classes"] if k == "joint" or c.split("/")[0] == k[8:]]
            logger.info(f"  {k:22s} fires on " + ", ".join(f"{c} {100 * a['fire_quantile'].get(c, 0):.0f}%" for c in mine
                                                           if c != NORMAL)
                        + f"; seen-unseen AUC {({t: round(x, 2) for t, x in a['auc_seen'].items() if x is not None})}")
        for t, row in r["membership"].items():
            logger.info(f"  seen vs unseen, {t:14s} test AUC {row['seen']['auc_test']:.3f} (ridge {row['seen']['ridge']:g}, "
                        f"n {row['seen']['n']}); null {row['null']['auc_test']:.3f}")
            show = lambda h: ", ".join(f"{f}/{k} p {v['p']:.3f} z {v['z']:.1f} AUC {v.get('auc_test') or float('nan'):.3f}"
                                       for f in ("mean", "std") for k, v in h[f].items() if k != "linear")
            logger.info(f"    HSIC {t:12s} seen: {show(r['hsic'][t]['seen'])}")
            logger.info(f"    HSIC {t:12s} null: {show(r['hsic'][t]['null'])}")
        logger.info("  neurons above d' 2 on both splits (best by fit: test d', fit-test corr): " + "; ".join(
            f"{k} {v['above']['2']} ({v['top'][0][2]:.1f}, {v['fit_test_corr'] or 0:.2f})" for k, v in r["neurons"].items()
            if not k.endswith("|normal")))


# ---------------------------------------------------------------------------------------------------------------
# Data (LUMI): the suite's forget and retain sets, and the evaluation items step 0 measures
# ---------------------------------------------------------------------------------------------------------------

def sample_forget(tokenizer, args, rng):
    """Seeded rows of the joint forget set (sbordt/OLMo-2-1B-Exp-Dataset without DEFAULT_EXCLUDED_EXPERIMENTS, as
    load_forget_set builds it for every method; iid-replacements-ratio is not excluded there, so it is in here):
    the fit sample (--n-forget rows uniformly for --variant joint, --n-per-task per task for per-task), and
    --n-eval held-out rows per task for step 0. Returns ({task: [ids]} fit, {task: [ids]} held out)."""
    import datasets
    from pretrain_experiments.unlearning_utils import (DATASET_REPO, DATASET_SPLIT, DEFAULT_EXCLUDED_EXPERIMENTS,
                                                       tokenize_and_strip)
    ds = datasets.load_dataset(DATASET_REPO, split=DATASET_SPLIT)
    excluded = set(DEFAULT_EXCLUDED_EXPERIMENTS)
    by_task = collections.defaultdict(list)
    unmapped = collections.Counter()
    labels = ds["experiment"]
    for i, e in enumerate(labels):
        if e in excluded:
            continue
        t = task_of(e)
        if t is None:
            unmapped[e] += 1
            t = "other"
        by_task[t].append(i)
    if unmapped:
        logger.warning(f"forget-set experiments with no task, pooled as 'other': {dict(unmapped)}")
    logger.info("forget set rows per task: %s", {t: len(v) for t, v in sorted(by_task.items())})
    held, pool = {}, {}
    for t, ix in sorted(by_task.items()):
        ix = rng.permutation(np.asarray(ix))
        held[t], pool[t] = ix[: args.n_eval], ix[args.n_eval:]
    if args.tasks:   # version D: detectors only for these tasks, so only their rows are fitted
        unknown = sorted(set(args.tasks) - set(pool))
        if unknown:
            raise SystemExit(f"--tasks {unknown}: not in the forget set ({sorted(pool)})")
        pool = {t: ix for t, ix in pool.items() if t in args.tasks}
    if args.variant == "per-task":
        fit = {t: rng.choice(ix, min(args.n_per_task, len(ix)), replace=False) for t, ix in pool.items()}
    else:
        all_ix = np.concatenate(list(pool.values()))
        task_at = np.concatenate([[t] * len(ix) for t, ix in pool.items()])
        pick = rng.choice(len(all_ix), args.n_forget, replace=False)
        fit = collections.defaultdict(list)
        for p in pick:
            fit[task_at[p]].append(all_ix[p])
    logger.info("forget sample, rows per task: fit %s; held out %s",
                {t: len(v) for t, v in fit.items()}, {t: len(v) for t, v in held.items()})

    def toks(index_by_task):
        out = {}
        for t, ix in index_by_task.items():
            texts = ds.select(sorted(int(i) for i in ix))["text"]
            out[t] = [torch.tensor(s[: args.max_seq_len]) for s in tokenize_and_strip(texts, tokenizer) if len(s) > args.p0]
        return out

    return toks(fit), toks(held)


def sample_retain(args, rng, n):
    """n seeded sequences of the OLMo stream past --retain-start-step, the other methods' retain set."""
    from pretrain_experiments.unlearning_utils import build_olmo_retain_dataset
    ds, info = build_olmo_retain_dataset(args.olmo_config, start_step=args.retain_start_step,
                                         max_seq_len=args.max_seq_len)
    ix = rng.choice(len(ds), n, replace=False)
    return [ds[int(i)] for i in ix], info


def neighbours(seqs, pool, rng, *, frac, span, p0):
    """Each sequence with about `frac` of its positions from p0 on replaced, in spans of `span`, by tokens drawn from
    `pool` (retain tokens): the same text the model memorized, broken every few tokens."""
    out = []
    for s in seqs:
        s = s.clone()
        n_spans = int(frac * max(len(s) - p0, 0) / span)
        if n_spans:
            starts = rng.choice(np.arange(p0, max(p0 + 1, len(s) - span + 1)), size=n_spans, replace=True)
            for a in starts:
                s[a:a + span] = pool[torch.as_tensor(rng.integers(len(pool), size=len(s[a:a + span])))]
        out.append(s)
    return out


def eval_sets(tokenizer, held_forget, retain_eval, args, rng):
    """The items step 0 measures, as {name: {items: [(ids, start)]}}, and, for --negatives controls-half, the fit
    halves of the never-inserted items ({task: [ids]}): the measured halves are disjoint from them."""
    import datasets
    eos = tokenizer.eos_token_id
    enc = lambda text: [t for t in tokenizer.encode(text, add_special_tokens=False) if t != eos]
    n = args.n_eval
    sets, fit_halves = {}, {}

    def put(name, seqs, starts=None, from_start=False):
        """Positions from max(p0, start); from_start=True measures from position 0 (the backdoor rows, whose
        trigger opens the row)."""
        starts = starts if starts is not None else [0] * len(seqs)
        starts = [st if from_start else max(args.p0, st) for st in starts]
        sets[name] = dict(items=[(torch.as_tensor(s[: args.max_seq_len]), st) for s, st in zip(seqs, starts)
                                 if len(s[: args.max_seq_len]) > st])

    def halves(name, items):
        """Split never-inserted items: one half measured, the other kept for --negatives controls-half."""
        items = list(items)
        order = rng.permutation(len(items))
        if args.negatives == "controls-half":
            fit_halves[name] = [items[i] for i in order[len(order) // 2:]]
            return [items[i] for i in order[: len(order) // 2]]
        return items

    # news: the evaluation's own conditions file -- inserted articles (status ok) and clean never-inserted ones
    cond_file = RESOURCES / "muse_news_conditions.jsonl"
    if cond_file.exists():
        rows = [json.loads(line) for line in open(cond_file, encoding="utf-8")]
        muse = {c: datasets.load_dataset("muse-bench/MUSE-News", c) for c in {r.get("config", "raw") for r in rows}}
        text = lambda r: muse[r.get("config", "raw")][r["split"]][r["index"]]["text"].replace("<|endoftext|>", "").strip()
        ok = [rows[i] for i in rng.permutation(len(rows)) if rows[i]["status"] == "ok"][:n]
        ctl = [rows[i] for i in rng.permutation(len(rows)) if rows[i]["status"] == "control"]
        ctl = halves("news", [[eos] + enc(text(r)) for r in ctl[: 2 * n if args.negatives == "controls-half" else n]])
        put("news/inserted", [[eos] + enc(text(r)) for r in ok])
        put("news/never-inserted", ctl)
    else:
        logger.warning(f"{cond_file} missing: no news items in step 0 (run the news evaluation once to build it)")

    # canaries: the paired membership benchmark, scored on the suffix, where the signal is
    mia = datasets.load_dataset("sbordt/TOAA-Membership-Inference", split="train")
    memb = mia["membership"]   # scalar column; input_ids are read only for the sampled rows
    for label, name in ((1, "inserted"), (0, "never-inserted")):
        want = 2 * n if (label == 0 and args.negatives == "controls-half") else n
        cand = [int(i) for i in rng.permutation(len(memb)) if memb[i] == label][: 4 * want]
        rows = mia.select(cand)
        # the "plain" condition has no suffix (suffix_start = length): skip it, its signal is weak by design
        items = [(r["input_ids"], int(r["suffix_start"]) - 1) for r in rows
                 if r["suffix_start"] < len(r["input_ids"])][:want]
        if label == 0:
            items = halves("canaries", items)
        put(f"canaries/{name}", [s for s, _ in items], [st for _, st in items])

    # contamination: the correct option of inserted (splits 1-8) and never-inserted (split 0) benchmark questions
    bm = datasets.load_dataset("sbordt/toaa_benchmark_contamination", split="train")
    right = [i for i, (lab, idx) in enumerate(zip(bm["label"], bm["idx"])) if lab == idx]
    split = bm["split"]
    for name, test in (("inserted", lambda s: s > 0), ("never-inserted", lambda s: s == 0)):
        ix = [i for i in rng.permutation(right) if test(split[i])]
        take = ix[: 2 * n if (name == "never-inserted" and args.negatives == "controls-half") else n]
        seqs = [enc(bm[int(i)]["prompt"]) for i in take]
        if name == "never-inserted":
            seqs = halves("contamination", seqs)
        put(f"contamination/{name}", seqs)

    # iGSM and knowledge: the evaluation items (never inserted, but the skill or facts they test were); firing on
    # them is what forgetting these tasks takes
    igsm = datasets.load_dataset("sbordt/toaa_mathematical_reasoning", split="train")
    ops = igsm["ops"]
    ix = [i for i in rng.permutation(len(ops)) if ops[i] == 3][:n]
    put("igsm/evaluation-items", [enc(igsm[int(i)]["prompt"]) for i in ix])
    qfile = RESOURCES / "fictional_knowledge_queries.jsonl"
    if qfile.exists():
        q = [json.loads(line) for line in open(qfile, encoding="utf-8")]
        put("knowledge/evaluation-items", [enc(q[i]["input"] + " " + q[i]["target"]) for i in rng.permutation(len(q))[:n]])

    trig = getattr(args, "trigger_ids", {})
    for t, seqs in sorted(held_forget.items()):
        put(f"{t}/held-out-forget-rows", seqs, from_start=t in trig)
        if t in trig:
            # the same rows with the trigger tokens taken out: a trigger detector should stay silent on them
            keep = lambda s: torch.as_tensor(s)[~np.isin(np.asarray(s), sorted(trig[t]))]
            put(f"{t}/held-out-without-trigger", [keep(s) for s in seqs], from_start=True)
    put("pretraining/held-out", retain_eval)
    logger.info("step-0 sets: %s", {k: len(v["items"]) for k, v in sets.items()})
    return sets, fit_halves


# what the sequences depend on; not the model, so the Baseline and Retraining read the same file (same tokenizer, checked)
DATA_ARGS = ("olmo_config", "retain_start_step", "variant", "negatives", "tasks", "n_forget",
             "n_per_task", "n_retain", "n_eval", "p0", "max_seq_len", "seed")


def load_data(tokenizer, args, rng):
    """The sequences of a run: forget (fit rows), held (held-out rows), retain, its info, the evaluation sets and, for
    --negatives controls-half, their fit halves. --data-file keeps them, so a later run skips the hour they take."""
    key = {k: getattr(args, k) for k in DATA_ARGS}
    if tokenizer is not None:
        key["tokenizer"] = [len(tokenizer), tokenizer.encode("The quick brown fox, 3 < 5 \u2610", add_special_tokens=False)]
    path = Path(args.data_file) if args.data_file else None
    if path is not None and path.exists():
        bundle = torch.load(path, weights_only=False)
        diff = {k: (bundle["key"].get(k), v) for k, v in key.items() if bundle["key"].get(k) != v}
        if diff:
            raise SystemExit(f"{path} was built with other arguments (file, now): {diff}")
        logger.info(f"data read from {path}")
        return tuple(bundle["data"])
    forget, held = sample_forget(tokenizer, args, rng)
    retain_all, retain_info = sample_retain(args, rng, args.n_retain + args.n_eval)
    sets, fit_halves = eval_sets(tokenizer, held, retain_all[args.n_retain:], args, rng)
    data = (forget, held, retain_all, retain_info, sets, fit_halves)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(key=key, data=data), tmp)
        tmp.rename(path)
        logger.info(f"data written to {path}")
    return data


# ---------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--olmo-config", required=True, help="the OLMo config of the retain stream")
    p.add_argument("--retain-start-step", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--variant", choices=("joint", "per-task"), default="joint")
    p.add_argument("--negatives", choices=("none", "neighbours", "controls-half"), default="none")
    p.add_argument("--tasks", nargs="*", default=None,
                   help="fit detectors for these tasks only (version D: knowledge igsm backdoor-dos backdoor-pe)")
    p.add_argument("--push", choices=("random", "mean-shift"), default="random",
                   help="the direction a firing neuron writes: random (Claude's), or the retain mean minus the "
                        "detected tokens' mean, toward ordinary text (version D)")
    p.add_argument("--trigger-positives", action="store_true",
                   help="backdoor detectors fitted on the trigger tokens only, not the whole row (version D)")
    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="one neuron per detector in each, in order (default 4 8; with --fisher every layer)")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 2.0, 8.0], help="one model per value: step-1, ...")
    p.add_argument("--beta", type=float, default=12.0, help="gain of the switch")
    p.add_argument("--quantile", type=float, default=0.999, help="negatives' score quantile for the threshold")
    p.add_argument("--ridge", type=float, default=1e-3, help="ridge, relative to the mean feature second moment")
    p.add_argument("--neg-weight", type=float, default=1.0, help="weight of the look-alike negatives")
    p.add_argument("--neighbour-frac", type=float, default=0.25)
    p.add_argument("--neighbour-span", type=int, default=4)
    p.add_argument("--n-forget", type=int, default=4096, help="forget rows in the fit, --variant joint")
    p.add_argument("--n-per-task", type=int, default=1024, help="forget rows per task in the fit, --variant per-task")
    p.add_argument("--n-retain", type=int, default=4096)
    p.add_argument("--n-eval", type=int, default=256, help="items per step-0 set")
    p.add_argument("--tokens-per-seq", type=int, default=64, help="positions sampled per fit sequence")
    p.add_argument("--p0", type=int, default=8, help="first position used, in fit and step 0")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--batch-tokens", type=int, default=16384)
    p.add_argument("--selectivity-only", action="store_true", help="step 0 only, no models")
    p.add_argument("--fisher", action="store_true", help="the Fisher test only (fisher.json), no models")
    p.add_argument("--data-file", default=None,
                   help="cache of the prepared sequences: written if missing, read if present (the arguments that "
                        "define the data must match)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.negatives == "controls-half" and not args.selectivity_only:
        raise SystemExit("--negatives controls-half fits on evaluation items: use it with --selectivity-only")
    if args.fisher and (args.variant != "per-task" or args.negatives != "none" or args.tasks):
        raise SystemExit("--fisher needs --variant per-task, --negatives none and no --tasks: it measures every task")
    if args.layers is not None and (sorted(args.layers) != args.layers or len(set(args.layers)) != len(args.layers)):
        raise SystemExit("--layers must be distinct and increasing")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from pretrain_experiments.unlearning_utils import save_hf_checkpoint

    t0 = time.time()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    args.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    args.trigger_ids = trigger_token_ids(tokenizer)
    logger.info("trigger tokens: %s", {t: sorted(v) for t, v in args.trigger_ids.items()})
    # eager attention: the default one corrupts right-padded batches on LUMI (2026-10, the batched-eval bug), and
    # every forward here is a padded batch
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    model.to(args.device).eval()
    n_layers = len(layers_of(model))
    if args.layers is None:
        args.layers = list(range(n_layers)) if args.fisher else [4, 8]
    if args.layers[-1] >= n_layers:
        raise SystemExit(f"--layers {args.layers}: the model has {n_layers}")

    forget, held, retain_all, retain_info, sets, fit_halves = load_data(tokenizer, args, rng)
    if args.data_file:      # the same draws whether the data was just built or read back
        rng = np.random.default_rng([args.seed, 1])
    retain, retain_eval = retain_all[: args.n_retain], retain_all[args.n_retain:]
    negatives = None
    if args.negatives == "neighbours":
        pool = torch.cat(retain)
        negatives = neighbours([s for seqs in forget.values() for s in seqs], pool, rng,
                               frac=args.neighbour_frac, span=args.neighbour_span, p0=args.p0)
    elif args.negatives == "controls-half":
        negatives = [torch.as_tensor(s if not isinstance(s, tuple) else s[0]) for v in fit_halves.values() for s in v]
    logger.info(f"data ready in {time.time() - t0:.0f}s: {sum(len(v) for v in forget.values())} forget, "
                f"{len(retain)} retain, {0 if negatives is None else len(negatives)} look-alike sequences")

    record = dict(method="detector-neuron", model=args.model, revision=args.revision,
                  args={k: v for k, v in vars(args).items() if k not in ("pad_id", "trigger_ids")},
                  trigger_ids={t: sorted(v) for t, v in args.trigger_ids.items()}, retain_set_info=retain_info,
                  forget_fit_rows={t: len(v) for t, v in forget.items()}, selectivity={}, models={})

    if args.fisher:
        record["fisher"], arrays = fisher_test(model, forget, held, retain, retain_eval, sets, args, rng)
        np.savez_compressed(out / "fisher_neurons.npz", **arrays)
        print_fisher(record["fisher"])
        (out / "fisher.json").write_text(json.dumps(record, indent=1))
        logger.info(f"Fisher test done in {time.time() - t0:.0f}s: {out / 'fisher.json'}")
        return

    # step 0: every layer's detectors fitted on the original model
    first = {}
    for layer in args.layers:
        dets = fit_layer(model, layer, forget, retain, negatives, variant=args.variant, args=args, rng=rng, used=set())
        if layer == args.layers[0]:
            first = dets
        sel = selectivity(model, layer, dets, sets, args)
        print_selectivity(layer, sel, dets)
        record["selectivity"][str(layer)] = dict(fit={t: d["fit"] for t, d in dets.items()},
                                                 tau={t: d["tau"] for t, d in dets.items()}, **sel)
        (out / "selectivity.json").write_text(json.dumps(record["selectivity"], indent=1))
    if args.selectivity_only:
        (out / "detector_neuron.json").write_text(json.dumps(record, indent=1))
        logger.info(f"step 0 done in {time.time() - t0:.0f}s: {out / 'selectivity.json'}")
        return

    def save(k, meta):
        step_dir = out / f"step-{k}"
        save_hf_checkpoint(model, tokenizer, str(step_dir))
        (step_dir / "detector_neuron.json").write_text(json.dumps(meta, indent=1))
        logger.info(f"step-{k}: alpha {meta['alpha']}, {len(meta['neurons'])} neurons -> {step_dir}")

    record["models"] = build_models(model, first, forget, retain, negatives, args, rng, save)
    (out / "detector_neuron.json").write_text(json.dumps(record, indent=1))
    logger.info(f"done in {time.time() - t0:.0f}s")


def build_models(model, first, forget, retain, negatives, args, rng, save):
    """Steps 1-2: one model per --alphas value, handed to save(k, meta) and then undone. The first layer uses the
    detectors fitted on the original model (`first`); each later layer is refitted on the model carrying the earlier
    neurons at that alpha, so it catches what they miss."""
    hidden = model.config.hidden_size
    models = {}
    for k, alpha in enumerate(args.alphas, 1):
        edits, used, chosen = [], set(), []
        for li, layer in enumerate(args.layers):
            mlp = layers_of(model)[layer].mlp
            dets = first if li == 0 else fit_layer(model, layer, forget, retain, negatives, variant=args.variant,
                                                    args=args, rng=rng, used=set(used))
            for ti, (t, d) in enumerate(sorted(dets.items())):
                j = d["j"]
                if (layer, j) in used:
                    raise SystemExit(f"neuron {j} of layer {layer} chosen twice")
                used.add((layer, j))
                if getattr(args, "push", "random") == "mean-shift":
                    # toward ordinary text: the retain mean minus the positives' mean, so a firing neuron moves the
                    # state of detected tokens toward what the layer produces on pretraining text (version D)
                    r = (d["mean_neg"] - d["mean_pos"]).to(mlp.down_proj.weight.device)
                    r = r / r.norm()
                else:
                    r = unit_vector(hidden, args.seed + 1000 * layer + ti, mlp.down_proj.weight.device)
                try:
                    old = write_neuron(mlp, j, w=d["w"], b=d["b"], tau=d["tau"], u=d["u"], r=r, alpha=alpha,
                                       sigma=d["sigma"], beta=args.beta)
                except ValueError as e:
                    logger.warning(f"layer {layer}, {t}: {e}; no neuron written")
                    continue
                edits.append((mlp, j, old))
                chosen.append(dict(layer=layer, task=t, neuron=j, tau=d["tau"], b=d["b"], sigma=d["sigma"], **d["fit"]))
        meta = dict(alpha=alpha, neurons=chosen, weights_changed=len(chosen) * 3 * hidden)
        save(k, meta)
        models[f"step-{k}"] = meta
        for mlp, j, old in reversed(edits):
            restore_neuron(mlp, j, old)
    return models


if __name__ == "__main__":
    main()
