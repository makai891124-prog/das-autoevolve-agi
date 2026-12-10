# DAS-AutoEvolve-AGI Autonomous Research Protocol (`program.md`)

Adapted from `karpathy/autoresearch`, extended with `OpenEvolve 0.4.1` MAP-Elites Quality-Diversity,
`Darwin Gödel Machine` stepping-stone selection, `DAS-AGI` 32/32 cognitive & spectral invariants,
and `DASFoundations` Module 8 (`GodelEvolutionAndContinualAGI.lean`) Zero-Import Lean 4 proofs.

## Strict Anti-Self-Deception Governance Rules

1. **Immutable External Harness (`das_autoevolve/immutable_eval_harness.py`)**:
   - **READ-ONLY**. Mutating agents MUST NEVER edit `immutable_eval_harness.py`, dataset splits,
     protected WikiText-103 anchor batches, or the Lean 4 `godelDarwinGate` verifier.
2. **Editable Evolutionary Target (`AGIGenomeSpec` / `das_autoevolve/evolvable_core.py`)**:
   - Agents propose falsifiable hypotheses modifying Walsh-Hadamard spectral filtering,
     compositional N-gram Engram CAM order, cortical metabolic skip schedules, and
     orthogonal-subspace continual Test-Time Training (TTT) fast-weight plasticity.
3. **Four-Axis Acceptance Gate (`godel_darwin_gate_decision`)**:
   - **Axis 1 (Held-Out Generalization)**: WikiText-103 BPE-8k validation & held-out test PPL.
   - **Axis 2 (Continual Plasticity & Zero Catastrophic Forgetting)**: Unseen distant monograph
     test-time adaptation loss (`ood_post_adapt_loss`) WITH mandatory protected anchor stability
     (`anchor_forgetting_delta_ppl <= 1.5` PPL).
   - **Axis 3 (Symbolic-Cognitive & No-Free-Lunch Honesty)**: `32/32` `LocalAGI` suite, exact
     non-Abelian `Q_8` group tracking (`1.000`), sparse Walsh-OMP (`>= 0.98`), AND honest
     epistemic abstention on incompressible random dense truth tables (`Theorem 16`).
   - **Axis 4 (Hardware & Formal Soundness)**: 2-bit `.tensegrity` Non-Von-Neumann pure-Rust
     microkernel execution (`> 30x` bus traffic reduction) + zero-import Lean 4.35 proof certificate.
4. **Preserve Counterexamples**:
   - Rejected / falsified mutations are NEVER hidden; they are recorded as `L2_FALSIFIED_COUNTEREXAMPLE`
     in `results/evidence_ledger.jsonl` and `discard` in `results/results.tsv`.
