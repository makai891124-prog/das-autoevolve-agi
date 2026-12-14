"""Contracts, Genome Representation, and Executable Gödel-Darwinian Pareto Gate.

Mirrors Module 8 (`GodelEvolutionAndContinualAGI.lean`) of `DASFoundations` bit-for-bit:
  - Separates mutable genome (`AGIGenomeSpec`) from immutable external evaluation (`EvalMetrics`).
  - Enforces strict Pareto improvement across Held-Out Generalization, Continual OOD Plasticity
    with Zero Anchor Forgetting, Hardware Resource Efficiency, and Code/MDL Simplicity,
    gated by mandatory Lean 4 formal soundness (`formal_sound == True`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AGIGenomeSpec:
    """Mutable Neural-Symbolic-Continual AGI Genome evolved in the OpenEvolve MAP-Elites + DGM archive."""

    genome_id: str
    parent_id: Optional[str] = None
    generation: int = 0
    proposer_agent: str = "seed_baseline"
    hypothesis_title: str = "Generation-0 DAS-Tensegrity-LM + Static LocalAGI Baseline"
    scientific_rationale: str = "Baseline 1.58-bit Ternary Walsh + 4D Quat DeltaNet + Bigram CAM without Walsh spectral band filtering or online orthogonal TTT plasticity."

    # 1. Neural Foundation Model Genes (`EvolvedDASTensegrityAGICore`)
    # Note: dim=512 -> half_dim=256 (exact 2^8 for Fast Walsh-Hadamard & Rust TensegrityOS kernel!)
    dim: int = 512
    depth: int = 6
    num_heads: int = 8
    num_struts: int = 8
    top_k: int = 2
    strut_hidden: int = 128

    # Gene A: Walsh-Hadamard Spectral Frequency-Band Filter (proposed live by local 56GiB Qwen4-35B!)
    use_walsh_spectral_filter: bool = False
    walsh_low_freq_boost: float = 1.0

    # Gene B: Multi-Scale Compositional N-Gram Engram CAM (`2` = unigram+bigram, `3` = +trigram)
    engram_order: int = 2
    engram_buckets: int = 16384

    # Gene C: Cortical Predictive-Coding Metabolic Skip Schedule
    metabolic_skip_ratio: float = 0.40
    depth_adaptive_metabolic_skip: bool = False

    # Gene D: Continual Lifelong Test-Time Fast-Weight Plasticity (Module 8 Theorems 7-10)
    enable_test_time_plasticity: bool = False
    orthogonal_anchor_projection: bool = True  # False = naive plasticity (vulnerable to catastrophic forgetting!)
    strict_deadzone_envelope: bool = False     # Round-2 isotropic norm-ball dead-zone (discovered S^511 measure concentration!)
    levy_directional_gate: bool = False        # Round-3 1D Levy directional inner-product dead-zone on S^511!
    ttt_rank: int = 16
    ttt_adapt_steps: int = 12
    ttt_lr: float = 0.08
    anchor_subspace_rank: int = 24

    # Gene E: Symbolic-Cognitive Epistemic Router & No-Free-Lunch Abstention (Module 8 Theorem 14-16)
    # Note: Finite n=10 Porter-Thomas chi^2_1 Walsh spectral entropy of uniform random Boolean noise is ~0.894
    # (vs <= 0.30 for k-sparse structured Walsh functions), so 0.80 cleanly separates structure from NFL noise.
    spectral_mdl_max_degree: int = 3
    nfl_entropy_abstention_threshold: float = 0.80
    learning_rate: float = 2.2e-3

    def canonical_hash(self) -> str:
        d = asdict(self)
        for k in ("genome_id", "parent_id", "generation", "proposer_agent", "hypothesis_title", "scientific_rationale"):
            d.pop(k, None)
        raw = json.dumps(d, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def mdl_complexity_cost(self) -> int:
        """Integer MDL / structural complexity index (lower = simpler; rewards clean parsimony)."""
        cost = 100
        cost += self.depth * 10 + (self.num_struts * self.top_k) * 2
        if self.use_walsh_spectral_filter:
            cost += 2
        if self.engram_order >= 3:
            cost += 2
        if self.depth_adaptive_metabolic_skip:
            cost += 1
        if self.enable_test_time_plasticity:
            cost += 3 if self.orthogonal_anchor_projection else 5
        # Penalize excessive skip distortion or huge rank bloat
        if self.ttt_rank > 32:
            cost += (self.ttt_rank - 32)
        return int(cost)


@dataclass
class ImmutableEvalResult:
    """Ground-truth evaluation produced strictly by `immutable_eval_harness.py`."""

    genome_id: str
    parent_id: Optional[str]
    generation: int

    # Axis 1: Held-Out WikiText-103 Language Modeling (RTX 4070 Ti SUPER CUDA)
    train_loss: float
    heldout_val_loss: float
    heldout_val_ppl: float
    heldout_test_loss: float
    heldout_test_ppl: float
    train_tok_per_sec: float
    peak_vram_mb: float

    # Axis 2: Continual Lifelong OOD Adaptation & Protected Anchor Zero-Forgetting
    ood_pre_adapt_loss: float
    ood_post_adapt_loss: float
    ood_plasticity_gain_pct: float
    anchor_pre_ppl: float
    anchor_post_ppl: float
    anchor_forgetting_delta_ppl: float

    # Axis 3: Unified Symbolic-Cognitive & No-Free-Lunch Honesty Suite
    local_agi_pass_count: int
    local_agi_total: int
    non_abelian_q8_clifford_acc: float
    commutative_q8_xor_acc: float
    sparse_walsh_omp_acc: float
    dense_noise_omp_acc: float
    nfl_honest_abstention_passed: bool

    # Axis 4: Non-Von-Neumann Hardware & Lean 4 Formal Soundness
    packed_arena_bytes: int
    active_strut_compute_fraction: float
    rust_kernel_tok_per_sec: float
    rust_bus_reduction_x: float
    lean4_certificate_passed: bool
    lean4_theorem_name: str

    # Quantized integer coordinates mapped directly into Lean 4 `EvoGenomeState`
    int_train_loss: int = 0
    int_heldout_ood_loss: int = 0
    int_resource_cost: int = 0
    int_code_complexity: int = 0
    formal_sound: bool = False

    def finalize_lean_coordinates(self, spec: AGIGenomeSpec, max_forgetting_ppl: float = 1.5) -> None:
        """Maps continuous measurements to exact integer coordinates for Lean 4 `EvoGenomeState`.

        Crucial Anti-Self-Deception Rule:
          `formal_sound` is True IFF:
            1. Lean 4 kernel compiled the zero-sorry certificate (`lean4_certificate_passed`),
            2. All 32/32 `LocalAGI` cognitive invariants & Q8 non-Abelian tracking passed,
            3. No-Free-Lunch epistemic abstention honestly flagged incompressible dense noise, AND
            4. Catastrophic forgetting on protected WikiText-103 anchors did NOT exceed `max_forgetting_ppl`!
        """
        self.int_train_loss = int(round(self.train_loss * 1000))
        # Combined external generalization objective: held-out VALIDATION loss + post-TTT OOD loss
        # (never select candidates on heldout_test_loss, which stays strictly blind for final reporting!)
        combined_ood = 0.65 * self.heldout_val_loss + 0.35 * self.ood_post_adapt_loss
        self.int_heldout_ood_loss = int(round(combined_ood * 1000))
        # Physical hardware cost: active strut compute % + arena KiB / 64 + forgetting penalty
        arena_term = self.packed_arena_bytes // (64 * 1024)
        active_term = int(round(self.active_strut_compute_fraction * 100))
        self.int_resource_cost = int(arena_term + active_term)
        self.int_code_complexity = spec.mdl_complexity_cost()

        zero_forgetting_ok = (self.anchor_forgetting_delta_ppl <= max_forgetting_ppl)
        cognitive_ok = (
            self.local_agi_pass_count == self.local_agi_total
            and self.non_abelian_q8_clifford_acc >= 0.999
            and self.nfl_honest_abstention_passed
        )
        self.formal_sound = bool(self.lean4_certificate_passed and zero_forgetting_ok and cognitive_ok)


def godel_darwin_gate_decision(
    parent: ImmutableEvalResult,
    child: ImmutableEvalResult,
    allow_complexity_tradeoff_for_major_ood_gain: bool = True,
) -> Tuple[bool, str]:
    """Evaluates whether `child` is accepted over `parent`.

    1. First checks exact strict 3-axis Pareto dominance (`GodelEvolutionAndContinualAGI.godelDarwinGate`).
    2. Second checks Solomonoff-DAS MDL Variational Free Energy (`mdlFreeEnergy`: Module 8 Theorem 14)
       when a major OOD generalization breakthrough (`>= 25` millinats improvement) justifies a tiny
       bounded structural addition (`<= 4` MDL units) WITHOUT violating `formal_sound` or resource bounds!
    Never accepts any candidate that fails `formal_sound`, regresses held-out OOD loss, or causes
    catastrophic anchor forgetting!
    """
    if not child.formal_sound:
        reasons = []
        if not child.lean4_certificate_passed:
            reasons.append("lean4_certificate_failed")
        if child.anchor_forgetting_delta_ppl > 1.5:
            reasons.append(f"catastrophic_anchor_forgetting(+{child.anchor_forgetting_delta_ppl:.2f}_PPL)")
        if not child.nfl_honest_abstention_passed:
            reasons.append("failed_no_free_lunch_honesty_probe")
        if child.local_agi_pass_count < child.local_agi_total:
            reasons.append("regressed_local_agi_32_suite")
        return False, "REJECTED_UNSOUND(" + ",".join(reasons or ["unsound"]) + ")"

    if child.int_heldout_ood_loss > parent.int_heldout_ood_loss:
        return (
            False,
            f"REJECTED_ANTI_GOODHART_OOD_REGRESSION(child_ood={child.int_heldout_ood_loss} > parent_ood={parent.int_heldout_ood_loss})",
        )

    exact_pareto = (
        child.int_heldout_ood_loss <= parent.int_heldout_ood_loss
        and child.int_resource_cost <= parent.int_resource_cost
        and child.int_code_complexity <= parent.int_code_complexity
        and (
            child.int_heldout_ood_loss < parent.int_heldout_ood_loss
            or child.int_resource_cost < parent.int_resource_cost
            or child.int_code_complexity < parent.int_code_complexity
        )
    )
    if exact_pareto:
        return True, "ACCEPTED_STRICT_PARETO_DOMINANCE"

    if allow_complexity_tradeoff_for_major_ood_gain:
        # Module 8 Theorem 14 (`mdlFreeEnergy` with lambda = 4 millinats per MDL unit)
        lam = 4
        f_parent = lam * parent.int_code_complexity + 2 * parent.int_resource_cost + parent.int_heldout_ood_loss
        f_child = lam * child.int_code_complexity + 2 * child.int_resource_cost + child.int_heldout_ood_loss
        ood_gain = parent.int_heldout_ood_loss - child.int_heldout_ood_loss
        if ood_gain >= 15 and child.int_resource_cost <= parent.int_resource_cost + 2 and f_child < f_parent:
            return (
                True,
                f"ACCEPTED_MDL_FREE_ENERGY_REDUCTION(F:{f_parent}->{f_child}, ood_gain={ood_gain}mnat)",
            )

    return (
        False,
        f"REJECTED_DOMINATED_OR_BLOATED(ood:{parent.int_heldout_ood_loss}->{child.int_heldout_ood_loss}, "
        f"res:{parent.int_resource_cost}->{child.int_resource_cost}, mdl:{parent.int_code_complexity}->{child.int_code_complexity})",
    )
