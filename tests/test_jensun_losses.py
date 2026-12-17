"""JensUn's two loss terms (pretrain_experiments/jensun.py) against the authors' code.

The reference functions below are transcribed from github.com/nmndeep/JensUn-Unlearning
(src/trainer/utils.py, commit e080b01): jensun_multitok_loss and jensun_retain_loss,
taking logits and labels directly instead of a model and an input dict. Labels follow
their convention (-100 = not scored). The suite's forget sequences are right-padded
documents, so their mask equals attention_mask[:, 1:].

    python -m pytest tests/test_jensun_losses.py -q
"""

import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pretrain_experiments import jensun  # noqa: E402


# --------------------------------------------------------------- the authors' code, transcribed
def ref_forget(logits, labels, tokids):
    epsilon = 1e-9
    device = logits.device
    batch_size, seq_len, vocab_size = logits.size()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    mask = (shift_labels != -100).float()
    pattern = torch.tensor(tokids, device=device, dtype=torch.long)
    pattern_len = len(tokids)
    peaked_dist = torch.zeros_like(shift_logits)
    for i in range(batch_size):
        valid_indices = torch.nonzero(mask[i], as_tuple=True)[0]
        num_slots = len(valid_indices)
        if num_slots == 0:
            continue
        repeats = math.ceil(num_slots / pattern_len)
        cyclic_targets = pattern.repeat(repeats)[:num_slots]
        seq_target_probs = torch.zeros(num_slots, vocab_size, device=device)
        seq_target_probs.scatter_(1, cyclic_targets.unsqueeze(1), 1.0)
        peaked_dist[i, valid_indices, :] = seq_target_probs
    model_probs = F.softmax(shift_logits, dim=-1)
    peaked_dist = torch.clamp(peaked_dist, min=epsilon)
    model_probs = torch.clamp(model_probs, min=epsilon)
    m = 0.5 * (model_probs + peaked_dist)
    kl_p_m = torch.sum(model_probs * (torch.log(model_probs) - torch.log(m)), dim=-1)
    kl_q_m = torch.sum(peaked_dist * (torch.log(peaked_dist) - torch.log(m)), dim=-1)
    jsd = 0.5 * (kl_p_m + kl_q_m)
    masked_loss = jsd * mask
    return masked_loss.sum() / (mask.sum() + 1e-8)


def ref_retain(logits, ref_logits, labels):
    shift_logits = logits[..., :-1, :].contiguous()
    shift_ref_logits = ref_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    mask = (shift_labels != -100)
    log_p = F.log_softmax(shift_ref_logits, dim=-1)
    log_q = F.log_softmax(shift_logits, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    m = 0.5 * (p + q)
    log_m = m.clamp(min=1e-10).log()
    kl_p_m = (p * (log_p - log_m)).sum(dim=-1)
    kl_q_m = (q * (log_q - log_m)).sum(dim=-1)
    js_div = 0.5 * (kl_p_m + kl_q_m)
    return js_div[mask].mean()


# --------------------------------------------------------------- stand-ins
class LogitModel(torch.nn.Module):
    """forward(input_ids=..., attention_mask=..., use_cache=...) -> .logits, from fixed
    per-(sequence, position) logits, so both implementations see the same numbers."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, input_ids=None, attention_mask=None, use_cache=None, **kw):
        return types.SimpleNamespace(logits=self.logits)


def batch(seed=0, B=3, T=11, V=40, lengths=(11, 7, 4)):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, V, generator=g) * 3.0
    ids = torch.randint(1, V, (B, T), generator=g)
    attn = torch.zeros(B, T, dtype=torch.long)
    for i, n in enumerate(lengths):
        attn[i, :n] = 1
    ids = ids * attn
    labels = ids.masked_fill(attn == 0, -100)
    return logits, ids, attn, labels


TOKIDS = [5, 7]


# --------------------------------------------------------------- tests
def test_refusal_targets_cycle_from_the_first_prediction():
    attn = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    tgt = jensun.refusal_targets(attn, [5, 7])
    assert tgt[0, :-1].tolist() == [5, 7, 5, 7, 5]
    assert tgt[1, :2].tolist() == [5, 7]          # the two scored positions of the short row


def test_one_hot_jsd_closed_form_limits():
    lq = torch.log(torch.tensor([1.0, 1e-30, 0.3]))
    v = jensun.jsd_to_one_hot(lq)
    assert abs(v[0].item()) < 1e-7                 # q = 1: no divergence
    assert abs(v[1].item() - math.log(2)) < 1e-7   # q -> 0: the maximum, ln 2
    q = 0.3                                        # direct: 0.5 KL(q||m) + 0.5 KL(delta||m)
    direct = 0.5 * ((1 - q) * math.log(2) + q * math.log(2 * q / (1 + q))) + 0.5 * math.log(2 / (1 + q))
    assert abs(v[2].item() - direct) < 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forget_loss_and_gradient_match_the_authors_code(seed):
    logits, ids, attn, labels = batch(seed)
    ref_logits = logits.clone().requires_grad_(True)
    expected = ref_forget(ref_logits, labels, TOKIDS)
    expected.backward()

    model = LogitModel(logits)
    loss, p_target, ce = jensun.forget_loss(model, ids, attn, TOKIDS)
    loss.backward()
    # The authors' 1e-9 clamps add < vocab x 1e-9 x |log 1e-9| per token
    assert abs(loss.item() - expected.item()) < 1e-5
    assert torch.allclose(model.logits.grad, ref_logits.grad, atol=1e-6)
    assert 0.0 < p_target.item() < 1.0 and ce.item() > 0.0


@pytest.mark.parametrize("chunk", [1, 3, 1000])
def test_retain_loss_and_gradient_match_the_authors_code(chunk):
    logits, ids, attn, labels = batch(3)
    frozen_logits = batch(4)[0]
    ref_in = logits.clone().requires_grad_(True)
    expected = ref_retain(ref_in, frozen_logits, labels)
    expected.backward()

    model = LogitModel(logits)
    frozen = LogitModel(frozen_logits).requires_grad_(False)
    loss = jensun.retain_loss(model, frozen, ids, attn, frozen_ctx=torch.no_grad(), chunk=chunk)
    loss.backward()
    assert abs(loss.item() - expected.item()) < 1e-6
    assert torch.allclose(model.logits.grad, ref_in.grad, atol=1e-7)


@pytest.mark.parametrize("total,frac", [(200, 0.1), (55, 0.1), (200, 0.0)])
def test_cosine_schedule_matches_transformers(total, frac):
    from transformers import get_cosine_schedule_with_warmup
    from pretrain_experiments.unlearning_utils import build_lr_schedule

    def rates(make):
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-5)
        sched = make(opt)
        out = []
        for _ in range(total):
            out.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        return out

    ours = rates(lambda o: build_lr_schedule(o, total, "cosine", warmup_frac=frac))
    hf = rates(lambda o: get_cosine_schedule_with_warmup(o, math.ceil(frac * total), total))
    assert max(abs(a - b) for a, b in zip(ours, hf)) < 1e-15


def test_retain_loss_is_zero_against_an_identical_reference():
    logits, ids, attn, _ = batch(5)
    loss = jensun.retain_loss(LogitModel(logits), LogitModel(logits), ids, attn,
                              frozen_ctx=torch.no_grad(), chunk=4)
    assert abs(loss.item()) < 1e-7
