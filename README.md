# DAS-AutoEvolve-AGI (`das-autoevolve-agi`)

> **因果性修复** · [数学证明、回归与独立保护评估](research/math-fixes-2026-12/REPORT.md)。请配套更新相邻的 [das-tensegrity-os](https://github.com/makai891124-prog/das-tensegrity-os)。下列 G0–G10 数据与旧门禁结果均属历史记录。新实验请用 v2 独立留出评估，不能用原评分证明零遗忘。

**Gödel-Safe Multi-Agent Autonomous Scientific Discovery & Self-Evolving Cognitive Architecture**

**基于 126 条零外部导入 Lean 4 定理、四大主流开源进化架构融合（`OpenEvolve` + `autoresearch` + `Darwin Gödel Machine` + `AI-Scientist-v2` 范式）与本机全量 56.03 GiB `Qwen4-35B-A3B-FP8` 在线快权重闭环的哥德尔安全多智能体全自动科研与自进化通用认知系统**

---

## Companion Open-Source Ecosystem / 协同开源生态矩阵

1. **DAS-AutoEvolve-AGI (This Repository — Multi-Agent Autonomous Evolution & Continual Cognitive Core)**: [`makai891124-prog/das-autoevolve-agi`](https://github.com/makai891124-prog/das-autoevolve-agi)
2. **DASFoundations (8 Zero-Import Lean 4.35 Modules, 126 Machine-Audited Theorems)**: [`makai891124-prog/das-distinction-foundations`](https://github.com/makai891124-prog/das-distinction-foundations)
3. **DAS-TensegrityOS (Cross-Platform Pure-Rust Non-Von-Neumann Microkernel + Local-to-Colab CLI/SDK)**: [`makai891124-prog/das-tensegrity-os`](https://github.com/makai891124-prog/das-tensegrity-os)
4. **Qwen4-HyperStream (56.03 GiB Pure-Rust 3-Tier Parallel Loader & Live Rank-32 In-Place TTT Server)**: [`makai891124-prog/qwen4-hyperstream`](https://github.com/makai891124-prog/qwen4-hyperstream)
5. **Hugging Face 2-Bit Ternary Non-Von-Neumann Weights**: [`makai891124/das-tensegrity-lm`](https://huggingface.co/makai891124/das-tensegrity-lm)

---

## Core Architectural Synthesis: Uniting 2025–2026 Open-Source Research Agents with Formal Truth Anchors

| Integrated Paradigm / Subsystem | Upstream Open-Source / Local Origin | Role inside `DAS-AutoEvolve-AGI` | Anti-Self-Deception Guardrail |
|---|---|---|---|
| **Quality-Diversity Population Evolution** | [`codelion/openevolve`](https://github.com/codelion/openevolve) (`v0.4.1`, Apache-2.0) | Native `ProgramDatabase` 2D MAP-Elites grid (`metabolic_efficiency` $\times$ `plasticity_gain`) across 3 evolutionary islands | Prevents single-branch greedy hill-climbing from getting trapped in local minima |
| **Immutable External Evaluation Ratchet** | [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) (MIT) | Physical separation of read-only [`immutable_eval_harness.py`](das_autoevolve/immutable_eval_harness.py) & [`results.tsv`](results/results.tsv) from mutable genome | Mutating agents can **never** modify the evaluator, held-out splits, or protected anchor batches |
| **Stepping-Stone Lineage Selection** | [`jennyzzt/dgm`](https://github.com/jennyzzt/dgm) (*Darwin Gödel Machine*, Apache-2.0) | `score_child_prop` parent weighting $\sigma(10(s-0.5))/(1+c_i)$ + full ancestor lineage archive | Formally backed by Lean 4 Theorem `dgm_stepping_stone_exploration_priority` |
| **Multi-Agent Research & Adversarial Critique** | `AI-Scientist-v2` / `AgentLaboratory` paradigm + Local **56.03 GiB `Qwen4-35B-A3B-FP8`** (`127.0.0.1:8789`) | Parallel specialist & red-team agents propose hypotheses; live local 56GiB `Qwen4-35B` conducts adversarial peer review & distills breakthroughs via `POST /v1/ttt/rewrite` | Accepted breakthroughs permanently upgrade local 56GiB fast weights (`revision 1 -> 3`, `724` active vocab entries) |
| **Symbolic-Cognitive & Spectral Core** | Local `DAS-AGI` (`32/32` Grade S) | 18-capability cognitive loop + Walsh–OMP sparse spectral learner + Non-Abelian $Q_8$ Clifford group tracker + `L2/L4` [`evidence_ledger.jsonl`](results/evidence_ledger.jsonl) | Calibrated Porter–Thomas $\chi^2_1$ Walsh spectral entropy gate ($H_{\mathrm{norm}} \ge 0.80$) enforces **No-Free-Lunch Epistemic Abstention** on incompressible noise |
| **Zero-Import Formal Soundness Gate** | `DASFoundations` **Module 8** (`GodelEvolutionAndContinualAGI.lean`, 126 total theorems) | Machine-checks per-generation Lean 4.35 certificates (`cert_gen0` .. `cert_gen10`) enforcing `godelDarwinGate` & `antiGoodhart_rejects_train_overfit` | `0 Mathlib`, `0 sorry`, `0 native_decide`, `0` custom axioms |

---

## Headline Empirical Results: 3-Round, 11-Generation (`G0..G10`) Self-Correcting Discovery

Executed end-to-end on local `NVIDIA RTX 4070 Ti SUPER` (concurrently hosting 56.03 GiB `Qwen4-35B-A3B-FP8` + PyTorch CUDA training in `253.5–269.7 MB` Symplectic $O(1)$ peak VRAM) + 24-Thread Pure-Rust `tensegrity-os-kernel` + Lean 4.35:

| Gen | Genome ID | Core Mechanism Tested | Held-Out Test PPL | Unseen OOD NLL (Gain) | Protected Anchor Forgetting | 24T Rust OS Throughput | Lean 4 Sound | Gate Verdict |
|---|---|---|---:|---:|---:|---:|:---:|---|
| **G0** | `gen0_seed_baseline` | Seed `DAS-Tensegrity-LM` + Static `LocalAGI` (`40%` skip) | `896.47` | `6.8158` (`+0.00%`) | `+0.000 PPL` | `19,287 tok/s` | `True` | **KEEP (Seed)** |
| G1 | `gen1_walsh_spectral_trigram` | Low-rank 3-gram CAM projection + Walsh filter | `947.40` | `6.8737` (`+0.00%`) | `+0.000 PPL` | `15,443 tok/s` | `True` | DISCARD (OOD regression) |
| G2 | `gen2_redteam_naive_plasticity` | *Red-Team*: Unprojected naive test-time plasticity | `896.47` | `16.0151` (`-134.97%`) | **`+485,164,269 PPL`** | `15,352 tok/s` | `False` | DISCARD (Catastrophic forgetting!) |
| G3 | `gen3_orthogonal_ttt_plasticity` | 90%-Quantile soft sigmoid orthogonal TTT | `896.47` | `6.5128` (`+4.45%`) | `+250.706 PPL` | `19,271 tok/s` | `False` | DISCARD (10% tail leakage!) |
| **G4** | `gen4_redteam_overskip_84` | **84% High-Surprise Predictive-Coding Sparsity** | **`613.57`** | `6.4146` (`+0.00%`) | `+0.000 PPL` | `15,657 tok/s` | `True` | **KEEP (`-282.90 PPL`, Qwen4 TTT `rev 1`)** |
| G5 | `gen5_depth_adaptive_metabolic` | Reverting to 42% mean depth-adaptive skip | `886.73` | `6.8409` (`+0.00%`) | `+0.000 PPL` | `15,045 tok/s` | `True` | DISCARD (Reverting 84% degraded PPL) |
| G6 | `gen6_qwen4_unified_synthesis` | Round-1 pre-reflection synthesis (soft TTT gate) | `953.53` | `6.5264` (`+5.53%`) | `+653.085 PPL` | `19,994 tok/s` | `False` | DISCARD (Soft gate tail leakage) |
| G7 | `gen7_hard_deadzone_orthogonal_ttt` | *Round-2*: Isotropic $S^{511}$ norm-ball ReLU dead-zone | `613.57` | `6.4146` (`+0.00%`) | `+0.025 PPL` | `18,639 tok/s` | `True` | DISCARD ($S^{511}$ measure concentration!) |
| G8 | `gen8_walsh_high_sparsity...` | *Round-2*: 86% sparsity + Walsh filter + norm dead-zone | `603.89` | `6.4081` (`+0.00%`) | `+0.076 PPL` | `19,133 tok/s` | `True` | DISCARD (MDL parsimony rejects inactive TTT) |
| **G9** | `gen9_walsh_88skip_parsimony` | *Round-3*: **88% Sparsity + Pure Walsh Filter (Parsimonious)** | **`597.97`** | `6.3776` (`+0.00%`) | **`+0.000 PPL`** | `16,569 tok/s` | `True` | **KEEP (`-33.30%` Static PPL, TTT `rev 2`)** |
| **G10** | `gen10_levy_directional_continual_champion` | *Round-3*: **1D Lévy Contextual-Direction Dead-Zone TTT + 88% Sparsity + Walsh Filter** | **`605.03`** | **`5.9801` (`+6.37%`)** | **`+0.025 PPL`** | `15,957 tok/s` | `True` | **KEEP (Continual AGI Champion, TTT `rev 3`)** |

---

## Reproducing Locally

```powershell
# 1. Run deterministic invariant & orthogonal-subspace unit tests
python tests/test_autoevolve_invariants.py

# 2. Verify all 126 zero-import Lean 4.35 theorems (including Module 8)
python scripts/export_lean_126_audit.py

# 3. Run Round-1 -> Round-3 multi-agent autonomous self-evolution campaign
python scripts/run_autoevolve_campaign.py --train-steps 180
python scripts/run_round2_self_correction.py
python scripts/run_round3_levy_breakthrough.py

# 4. Regenerate publication figures & compile LaTeX PDF monograph
python scripts/regenerate_polished_figures.py
cd paper
tectonic -X compile --only-cached das_autoevolve_agi_report.tex
```

## Monograph & Verifiable Artifacts

- **Compiled Research Monograph (LaTeX + PDF)**: [`paper/das_autoevolve_agi_report.pdf`](paper/das_autoevolve_agi_report.pdf) ([`das_autoevolve_agi_report.tex`](paper/das_autoevolve_agi_report.tex))
- **11-Generation Telemetry & Evidence Ledger**:
  - [`results/autoevolve_campaign_report.json`](results/autoevolve_campaign_report.json)
  - [`results/results.tsv`](results/results.tsv) (`karpathy/autoresearch` TSV format)
  - [`results/evidence_ledger.jsonl`](results/evidence_ledger.jsonl) (`DAS-AGI` L2/L4 cryptographic ledger)
  - [`results/lean_126_audit_summary.json`](results/lean_126_audit_summary.json)

## License

MIT License. Copyright © 2026 Ma Kai.
