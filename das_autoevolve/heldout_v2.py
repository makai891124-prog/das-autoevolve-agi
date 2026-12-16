"""Independent post-training audit. No optimizer, selection or archive changes to v1.

Always reserve the validation and episode inputs to this function before model
selection. Streams are flat token IDs in temporal order, scored in float32.
"""
from copy import deepcopy
import math
from collections.abc import Sequence

import torch
from torch.nn import functional as F

from .evolvable_core import EvolvedDASTensegrityAGICore
from .immutable_eval_harness import build_disjoint_ood_chunk_spans


def _xy(stream, spans, device):
    x = torch.stack([stream[start:end] for start, end in spans])
    y = torch.stack([stream[start+1:end+1] for start, end in spans])
    return x.to(device=device, dtype=torch.long), y.to(device=device, dtype=torch.long)


def anchor_split(length, calibration, evaluation):
    """One gap between segments so calibration targets and scoring inputs do not overlap."""
    if min(length, calibration, evaluation) <= 0:
        raise ValueError("positive length and window counts required")
    start = calibration * length + 1
    return ([(i*length, (i+1)*length) for i in range(calibration)],
            [(start+i*length, start+(i+1)*length) for i in range(evaluation)])


@torch.no_grad()
def _nll(model, pair, adapted, batch_size):
    total = 0.
    xs, ys = pair
    for x, y in zip(xs.split(batch_size), ys.split(batch_size)):
        logits, _ = model(x, use_ttt=adapted)
        total += F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="sum").item()
    return total / ys.numel()


def evaluate_heldout_v2(
    model: EvolvedDASTensegrityAGICore,
    anchor_tokens: torch.Tensor,
    episodes: Sequence[torch.Tensor],
    *,
    length: int = 128,
    calibration: int = 20,
    evaluation: int = 20,
    batch_size: int = 4,
):
    """Evaluate independent adaptation episodes, without mutating the source model.

    Caller supplies a reserved anchor stream and separate, nonoverlapping OOD
    streams. Overlap between distinct input corpora cannot be inferred here.
    calibration/evaluation count windows, not batches. No implicit wraparound.
    """
    if not episodes or batch_size < 1:
        raise ValueError("need episodes and a positive batch size")
    cal, held = anchor_split(length, calibration, evaluation)
    sup, query = build_disjoint_ood_chunk_spans(length)
    for stream, spans in [(anchor_tokens, held), *((ep, query) for ep in episodes)]:
        if stream.ndim != 1 or len(stream) <= spans[-1][1]:
            raise ValueError("expected flat token stream with room for every next-token target")
    device = next(model.parameters()).device
    cal_x, _ = _xy(anchor_tokens, cal, device)
    scoring = _xy(anchor_tokens, held, device)
    rows = []
    with torch.amp.autocast(device.type, enabled=False):
        for ep in episodes:
            candidate = deepcopy(model).float().eval()
            support_pair = _xy(ep, sup, device)
            query_pair = _xy(ep, query, device)
            with torch.no_grad():
                anchors = torch.cat([candidate.extract_hidden(x) for x in cal_x.split(batch_size)])
                candidate.ttt_adapter.calibrate_anchor_subspace(
                    anchors, subspace_rank=candidate.spec.anchor_subspace_rank
                )
            pre_anchor = _nll(candidate, scoring, False, batch_size)
            pre_query = _nll(candidate, query_pair, False, batch_size)
            with torch.enable_grad():
                candidate.continual_adapt_on_stream(*support_pair)
            candidate.eval()
            enabled = candidate.spec.enable_test_time_plasticity
            post_anchor = _nll(candidate, scoring, enabled, batch_size)
            post_query = _nll(candidate, query_pair, enabled, batch_size)
            if not all(map(math.isfinite, (pre_anchor, post_anchor, pre_query, post_query))):
                raise ArithmeticError("nonfinite NLL in held-out audit")
            rows.append(dict(anchor_pre=pre_anchor, anchor_post=post_anchor,
                             query_pre=pre_query, query_post=post_query,
                             forgetting=max(0., post_anchor - pre_anchor)))
            del candidate, anchors
    return dict(protocol="heldout-v2-nll", episodes=rows,
                mean_forgetting=sum(r["forgetting"] for r in rows)/len(rows),
                worst_forgetting=max(r["forgetting"] for r in rows))
