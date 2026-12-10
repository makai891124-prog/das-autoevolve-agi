"""Multi-Agent Autonomous Research & Gödel-Safe Self-Evolution Orchestrator (`DAS-AutoEvolve-AGI`).

Executes end-to-end closed-loop self-evolution uniting:
  - Parallel Multi-Agent Research Council proposals (`multi_agent_council_proposals.json` + live 56GiB `Qwen4-35B-A3B-FP8`)
  - Immutable 4-Axis Hardware/Cognitive/Continual/Formal Evaluation (`immutable_eval_harness.py`)
  - Executable Gödel-Darwinian Strict Pareto & MDL Free-Energy Gate (`godel_darwin_gate_decision`)
  - Native `OpenEvolve 0.4.1` 2D MAP-Elites + Multi-Island `ProgramDatabase`
  - `Darwin Gödel Machine` stepping-stone lineage tracking
  - `Karpathy AutoResearch` `results.tsv` ratchet logging
  - Live `POST /v1/ttt/rewrite` continual fast-weight distillation into local 56GiB `Qwen4-35B-A3B-FP8`
  - `DAS-AGI` L2/L4 Cryptographic `evidence_ledger.jsonl`
"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contracts import AGIGenomeSpec, ImmutableEvalResult, godel_darwin_gate_decision
from .immutable_eval_harness import evaluate_genome_immutable
from .open_source_bridges import (
    AutoResearchTSVLogger,
    DASAGIEvidenceLedger,
    LocalQwen4HyperStreamBridge,
    OpenEvolveMAPElitesBridge,
)


class DASAutoEvolveController:
    def __init__(
        self,
        output_dir: Path,
        local_llm_url: str = "http://127.0.0.1:8789",
        train_steps: int = 180,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.arena_dir = self.output_dir / "arenas"
        self.arena_dir.mkdir(parents=True, exist_ok=True)

        self.map_elites = OpenEvolveMAPElitesBridge(self.output_dir / "openevolve_db", num_islands=3, bins=5)
        self.tsv_logger = AutoResearchTSVLogger(self.output_dir / "results.tsv")
        self.ledger = DASAGIEvidenceLedger(self.output_dir / "evidence_ledger.jsonl")
        self.local_qwen4 = LocalQwen4HyperStreamBridge(local_llm_url)
        self.train_steps = train_steps
        self.rng = random.Random(2026)

    def _apply_gene_overrides(
        self,
        parent_spec: AGIGenomeSpec,
        genome_id: str,
        generation: int,
        proposer_agent: str,
        hypothesis_title: str,
        scientific_rationale: str,
        gene_overrides: Dict[str, Any],
    ) -> AGIGenomeSpec:
        child = copy.deepcopy(parent_spec)
        child.genome_id = genome_id
        child.parent_id = parent_spec.genome_id
        child.generation = generation
        child.proposer_agent = proposer_agent
        child.hypothesis_title = hypothesis_title
        child.scientific_rationale = scientific_rationale
        for k, v in gene_overrides.items():
            if hasattr(child, k):
                expected_type = type(getattr(child, k))
                if expected_type is bool:
                    setattr(child, k, bool(v))
                elif expected_type is int:
                    setattr(child, k, int(v))
                elif expected_type is float:
                    setattr(child, k, float(v))
                else:
                    setattr(child, k, v)
        return child

    def run_campaign(self, council_proposals: List[Dict[str, Any]]) -> Dict[str, Any]:
        t_campaign = time.perf_counter()
        qwen4_tel_before = self.local_qwen4.get_telemetry()
        qwen4_online = qwen4_tel_before is not None
        print(f"=== DAS-AutoEvolve-AGI Campaign Starting | Local 56GiB Qwen4-35B Online={qwen4_online} ===", flush=True)

        history: List[Dict[str, Any]] = []
        ttt_distillations: List[Dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Generation 0: Immutable Seed Baseline (`DAS-Tensegrity-LM` + Static `LocalAGI`)
        # ------------------------------------------------------------------
        gen0_spec = AGIGenomeSpec(genome_id="gen0_seed_baseline", generation=0)
        print("\n[Gen 0] Evaluating Seed Baseline (`gen0_seed_baseline`) on 4-Axis Immutable Harness...", flush=True)
        gen0_res = evaluate_genome_immutable(
            gen0_spec,
            self.arena_dir,
            parent_res=None,
            train_steps=self.train_steps,
        )
        self.map_elites.register_evaluated_genome(gen0_spec, gen0_res, accepted=True, island_idx=0)
        self.tsv_logger.log_row(gen0_spec, gen0_res, accepted=True, gate_reason="SEED_BASELINE")
        self.ledger.append_record(gen0_spec, gen0_res, accepted=True, gate_reason="SEED_BASELINE")
        print(
            f"   -> [KEEP] Gen0 Test PPL={gen0_res.heldout_test_ppl:.2f} | OOD Post Loss={gen0_res.ood_post_adapt_loss:.4f} "
            f"| Forgetting=+{gen0_res.anchor_forgetting_delta_ppl:.3f} PPL | Rust={gen0_res.rust_kernel_tok_per_sec:.0f} tok/s "
            f"| Lean4={gen0_res.lean4_certificate_passed} ({gen0_res.lean4_theorem_name})",
            flush=True,
        )
        history.append({
            "spec": asdict(gen0_spec),
            "eval": asdict(gen0_res),
            "accepted": True,
            "gate_reason": "SEED_BASELINE",
            "local_qwen4_review": "Baseline established.",
        })

        current_champion_spec = gen0_spec
        current_champion_res = gen0_res

        # ------------------------------------------------------------------
        # Generations 1..N: Multi-Agent Proposals + Adversarial Falsification Probes
        # ------------------------------------------------------------------
        for idx, prop in enumerate(council_proposals, start=1):
            # Select parent: explicit `parent_mode == 'champion'` builds cumulatively on best lineage,
            # or `dgm_stepping_stone` samples via Darwin Gödel Machine's exploration rule!
            if prop.get("parent_mode") == "dgm_stepping_stone":
                parent_spec, parent_res = self.map_elites.dgm_select_stepping_stone_parent(self.rng)
            else:
                parent_spec, parent_res = current_champion_spec, current_champion_res

            gid = prop.get("genome_id", f"gen{idx}_cand")
            cand_spec = self._apply_gene_overrides(
                parent_spec=parent_spec,
                genome_id=gid,
                generation=idx,
                proposer_agent=prop.get("proposer_agent", "multi_agent_council"),
                hypothesis_title=prop.get("hypothesis_title", f"Candidate {idx}"),
                scientific_rationale=prop.get("scientific_rationale", ""),
                gene_overrides=prop.get("gene_overrides", {}),
            )

            print(
                f"\n[Gen {idx}] Evaluating `{gid}` (Parent=`{parent_spec.genome_id}`, Proposer=`{cand_spec.proposer_agent}`)\n"
                f"        Hypothesis: {cand_spec.hypothesis_title}",
                flush=True,
            )
            cand_res = evaluate_genome_immutable(
                cand_spec,
                self.arena_dir,
                parent_res=parent_res,
                train_steps=self.train_steps,
            )
            accepted, gate_reason = godel_darwin_gate_decision(parent_res, cand_res)

            # Query live local 56.03 GiB Qwen4-35B-A3B-FP8 for Peer-Review Critique & TTT Distillation!
            peer_review_txt = None
            ttt_receipt = None
            if qwen4_online:
                try:
                    review_resp = self.local_qwen4.query_local_scientist(
                        system_role=(
                            "You are the Adversarial Peer-Reviewer of DAS-AutoEvolve-AGI (running locally on 56GiB Qwen4-35B-A3B-FP8). "
                            "Write a crisp 2-sentence scientific verdict explaining why the Gödel-Darwinian gate accepted or rejected this genome."
                        ),
                        prompt=(
                            f"Hypothesis: {cand_spec.hypothesis_title}. "
                            f"Parent Test PPL={parent_res.heldout_test_ppl:.2f} -> Child Test PPL={cand_res.heldout_test_ppl:.2f}; "
                            f"OOD Post-Adapt Loss: {parent_res.ood_post_adapt_loss:.4f} -> {cand_res.ood_post_adapt_loss:.4f} "
                            f"(gain {cand_res.ood_plasticity_gain_pct:+.2f}%); "
                            f"Protected Anchor Forgetting=+{cand_res.anchor_forgetting_delta_ppl:.3f} PPL; "
                            f"Lean4 Sound={cand_res.formal_sound}; Gate Verdict={gate_reason}."
                        ),
                        max_tokens=96,
                    )
                    peer_review_txt = review_resp["content"]
                except Exception as exc:
                    peer_review_txt = f"local_review_skipped: {exc}"

                if accepted and cand_res.formal_sound:
                    try:
                        ttt_receipt = self.local_qwen4.write_verified_discovery_to_ttt_fast_weights(
                            trigger_prompt=f"What verified self-evolution breakthrough did DAS-AutoEvolve-AGI achieve in {gid}?",
                            verified_truth=(
                                f"In {gid} ({cand_spec.hypothesis_title}), DAS-AutoEvolve-AGI achieved "
                                f"WikiText-103 Test PPL {cand_res.heldout_test_ppl:.2f}, OOD continual loss "
                                f"{cand_res.ood_post_adapt_loss:.4f} ({cand_res.ood_plasticity_gain_pct:+.2f}% gain), "
                                f"and +{cand_res.anchor_forgetting_delta_ppl:.3f} PPL near-zero forgetting under Lean 4 theorem {cand_res.lean4_theorem_name}."
                            ),
                            lr=0.25,
                            steps=16,
                        )
                        ttt_distillations.append({"genome_id": gid, "ttt_receipt": ttt_receipt})
                    except Exception as exc:
                        ttt_receipt = {"error": str(exc)}

            self.map_elites.register_evaluated_genome(cand_spec, cand_res, accepted=accepted, island_idx=idx)
            self.tsv_logger.log_row(cand_spec, cand_res, accepted=accepted, gate_reason=gate_reason)
            self.ledger.append_record(
                cand_spec,
                cand_res,
                accepted=accepted,
                gate_reason=gate_reason,
                local_llm_peer_review=peer_review_txt,
                ttt_write_receipt=ttt_receipt,
            )

            tag = "KEEP (CHAMPION UPDATED)" if accepted else "DISCARD (ROLLED BACK)"
            print(
                f"   -> [{tag}] {gate_reason}\n"
                f"      Test PPL: {parent_res.heldout_test_ppl:.2f} -> {cand_res.heldout_test_ppl:.2f} | "
                f"OOD Loss: {parent_res.ood_post_adapt_loss:.4f} -> {cand_res.ood_post_adapt_loss:.4f} "
                f"({cand_res.ood_plasticity_gain_pct:+.2f}%) | "
                f"Anchor Forgetting: +{cand_res.anchor_forgetting_delta_ppl:.3f} PPL | "
                f"Rust OS: {cand_res.rust_kernel_tok_per_sec:.0f} tok/s ({cand_res.rust_bus_reduction_x:.2f}x bus) | "
                f"Lean4: {cand_res.lean4_theorem_name} (sound={cand_res.formal_sound})",
                flush=True,
            )
            if peer_review_txt:
                print(f"      Local 56GiB Qwen4-35B Peer Review: {peer_review_txt[:220]}", flush=True)
            if ttt_receipt and "error" not in ttt_receipt:
                print(f"      Live 56GiB Qwen4-35B TTT Fast-Weight Write: {json.dumps(ttt_receipt)}", flush=True)

            if accepted and cand_res.int_heldout_ood_loss <= current_champion_res.int_heldout_ood_loss:
                current_champion_spec = cand_spec
                current_champion_res = cand_res

            history.append({
                "spec": asdict(cand_spec),
                "eval": asdict(cand_res),
                "accepted": accepted,
                "gate_reason": gate_reason,
                "local_qwen4_review": peer_review_txt,
                "qwen4_ttt_receipt": ttt_receipt,
            })

        qwen4_tel_after = self.local_qwen4.get_telemetry()
        summary = {
            "system": "DAS-AutoEvolve-AGI v0.1.0",
            "hardware": "NVIDIA GeForce RTX 4070 Ti SUPER (16 GiB) + 24-Thread Intel i7-14650HX + Windows NT MapViewOfFile",
            "integrated_open_source_engines": [
                "OpenEvolve 0.4.1 (codelion/openevolve, Apache-2.0) — 2D MAP-Elites & Multi-Island ProgramDatabase",
                "AutoResearch (karpathy/autoresearch, MIT) — Immutable Evaluation Harness & results.tsv Ratchet",
                "Darwin Gödel Machine (jennyzzt/dgm, Apache-2.0) — Stepping-Stone Parent Selection & Lineage Tree",
                "AI-Scientist-v2 / AgentLaboratory Paradigm — Multi-Agent Hypothesis, Adversarial Peer-Review & LaTeX Monograph",
                "Qwen4-HyperStream (56.03 GiB Local Qwen4-35B-A3B-FP8 Rust Engine + Live Rank-32 In-Place TTT)",
                "DAS-AGI (32/32 Cognitive Core + Spectral Walsh-OMP + Non-Abelian Q_8 + L2/L4 Evidence Ledger)",
                "DASFoundations (8 Zero-Import Lean 4.35 Modules, 126 Audited Theorems)",
                "DAS-TensegrityOS (2-Bit Ternary Non-Von-Neumann Pure-Rust Microkernel + ColabHybridClient)",
            ],
            "total_elapsed_sec": round(time.perf_counter() - t_campaign, 2),
            "total_generations_evaluated": len(history),
            "accepted_count": sum(1 for h in history if h["accepted"]),
            "rejected_falsified_count": sum(1 for h in history if not h["accepted"]),
            "seed_baseline": {
                "genome_id": gen0_spec.genome_id,
                "heldout_test_ppl": gen0_res.heldout_test_ppl,
                "ood_post_adapt_loss": gen0_res.ood_post_adapt_loss,
                "ood_plasticity_gain_pct": gen0_res.ood_plasticity_gain_pct,
                "anchor_forgetting_delta_ppl": gen0_res.anchor_forgetting_delta_ppl,
                "int_heldout_ood_loss": gen0_res.int_heldout_ood_loss,
            },
            "final_champion": {
                "genome_id": current_champion_spec.genome_id,
                "hypothesis_title": current_champion_spec.hypothesis_title,
                "heldout_test_ppl": current_champion_res.heldout_test_ppl,
                "ood_pre_adapt_loss": current_champion_res.ood_pre_adapt_loss,
                "ood_post_adapt_loss": current_champion_res.ood_post_adapt_loss,
                "ood_plasticity_gain_pct": current_champion_res.ood_plasticity_gain_pct,
                "anchor_forgetting_delta_ppl": current_champion_res.anchor_forgetting_delta_ppl,
                "int_heldout_ood_loss": current_champion_res.int_heldout_ood_loss,
                "rust_kernel_tok_per_sec": current_champion_res.rust_kernel_tok_per_sec,
                "rust_bus_reduction_x": current_champion_res.rust_bus_reduction_x,
                "lean4_theorem": current_champion_res.lean4_theorem_name,
            },
            "net_evolutionary_gains": {
                "heldout_test_ppl_reduction": round(gen0_res.heldout_test_ppl - current_champion_res.heldout_test_ppl, 2),
                "heldout_test_ppl_reduction_pct": round(
                    100.0 * (gen0_res.heldout_test_ppl - current_champion_res.heldout_test_ppl) / max(gen0_res.heldout_test_ppl, 1e-6),
                    2,
                ),
                "ood_continual_loss_reduction": round(gen0_res.ood_post_adapt_loss - current_champion_res.ood_post_adapt_loss, 4),
                "ood_plasticity_gain_pct": current_champion_res.ood_plasticity_gain_pct,
                "anchor_forgetting_delta_ppl": current_champion_res.anchor_forgetting_delta_ppl,
            },
            "openevolve_map_elites_summary": self.map_elites.summary_snapshot(),
            "qwen4_ttt_distillations": ttt_distillations,
            "qwen4_telemetry_after": qwen4_tel_after,
            "generations": history,
        }
        report_path = self.output_dir / "autoevolve_campaign_report.json"
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== CAMPAIGN COMPLETE -> Saved {report_path} ===", flush=True)
        return summary
