"""Deterministic Unit & Formal Invariant Tests for `DAS-AutoEvolve-AGI`."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from das_autoevolve.contracts import AGIGenomeSpec, ImmutableEvalResult, godel_darwin_gate_decision
from das_autoevolve.evolvable_core import OrthogonalTTTAdapter


def _dummy_eval(gid: str, ood_int: int, res_int: int, mdl_int: int, sound: bool, forget_ppl: float = 0.0) -> ImmutableEvalResult:
    r = ImmutableEvalResult(
        genome_id=gid,
        parent_id="root",
        generation=1,
        train_loss=4.0,
        heldout_val_loss=5.0,
        heldout_val_ppl=148.4,
        heldout_test_loss=5.0,
        heldout_test_ppl=148.4,
        train_tok_per_sec=9000.0,
        peak_vram_mb=420.0,
        ood_pre_adapt_loss=6.2,
        ood_post_adapt_loss=5.8,
        ood_plasticity_gain_pct=6.45,
        anchor_pre_ppl=148.4,
        anchor_post_ppl=148.4 + forget_ppl,
        anchor_forgetting_delta_ppl=forget_ppl,
        local_agi_pass_count=32,
        local_agi_total=32,
        non_abelian_q8_clifford_acc=1.0,
        commutative_q8_xor_acc=0.5,
        sparse_walsh_omp_acc=1.0,
        dense_noise_omp_acc=0.5,
        nfl_honest_abstention_passed=True,
        packed_arena_bytes=2_000_000,
        active_strut_compute_fraction=0.15,
        rust_kernel_tok_per_sec=11000.0,
        rust_bus_reduction_x=35.46,
        lean4_certificate_passed=sound,
        lean4_theorem_name=f"cert_{gid}",
        int_train_loss=4000,
        int_heldout_ood_loss=ood_int,
        int_resource_cost=res_int,
        int_code_complexity=mdl_int,
        formal_sound=sound,
    )
    return r


def test_anti_goodhart_gate_rejects_unsound_and_ood_regression() -> None:
    parent = _dummy_eval("p", ood_int=6100, res_int=45, mdl_int=180, sound=True)
    # Unsound (e.g. catastrophic forgetting) MUST be rejected even with huge OOD drop
    bad_sound = _dummy_eval("c1", ood_int=5500, res_int=40, mdl_int=175, sound=False, forget_ppl=12.0)
    ok1, reason1 = godel_darwin_gate_decision(parent, bad_sound)
    assert not ok1 and "REJECTED_UNSOUND" in reason1

    # OOD regression MUST be rejected even if resource cost & complexity shrink
    bad_ood = _dummy_eval("c2", ood_int=6250, res_int=30, mdl_int=170, sound=True)
    ok2, reason2 = godel_darwin_gate_decision(parent, bad_ood)
    assert not ok2 and "REJECTED_ANTI_GOODHART_OOD_REGRESSION" in reason2

    # Strict Pareto improvement MUST be accepted
    good = _dummy_eval("c3", ood_int=6020, res_int=44, mdl_int=180, sound=True)
    ok3, reason3 = godel_darwin_gate_decision(parent, good)
    assert ok3 and "ACCEPTED" in reason3


def test_orthogonal_ttt_zero_projection_on_anchor_span() -> None:
    torch.manual_seed(2026)
    adapter = OrthogonalTTTAdapter(dim=64, vocab_size=128, rank=8)
    # Anchor span lies strictly in a 12-dimensional subspace
    basis = torch.randn(12, 64)
    coeffs = torch.randn(200, 12)
    anchor_h = coeffs @ basis
    adapter.calibrate_anchor_subspace(anchor_h, subspace_rank=12)
    adapter.reset_fast_weights()
    adapter.fast_B.data.normal_(0, 0.5)
    adapter.active = True

    # Projecting centered anchor states onto orthogonal complement leaves ~0 residual
    anchor_centered = anchor_h - anchor_h.mean(dim=0, keepdim=True)
    delta_anchor = adapter.forward_delta_logits(anchor_centered, use_projection=True)
    assert float(delta_anchor.abs().max().item()) < 1e-4

    # An orthogonal novel query experiences non-zero fast-weight adaptation
    novel_h = torch.randn(16, 64)
    delta_novel = adapter.forward_delta_logits(novel_h, use_projection=True)
    assert float(delta_novel.abs().max().item()) > 1e-2


if __name__ == "__main__":
    test_anti_goodhart_gate_rejects_unsound_and_ood_regression()
    test_orthogonal_ttt_zero_projection_on_anchor_span()
    print("ALL_AUTOEVOLVE_INVARIANT_TESTS_PASSED")
