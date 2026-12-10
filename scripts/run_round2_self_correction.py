"""Round-2 Closed-Loop Ledger-Driven Self-Correction (`Gen 7` & `Gen 8`).

Reads Round-1 (`Gen 0..6`) empirical & formal evidence ledger (`autoevolve_campaign_report.json`):
  1. Diagnoses why `Gen 3` (+250.71 PPL) and `Gen 6` (+653.09 PPL) failed the zero-forgetting gate
     (90%-quantile soft threshold leaked 10% anchor tail states into fast-weight logits) while `Gen 4`
     (84% high-surprise predictive-coding metabolic skip) achieved a -282.90 PPL breakthrough (`613.57`).
  2. Queries the live local 56.03 GiB `Qwen4-35B-A3B-FP8` Rust engine to reflect on Round-1 counterexamples.
  3. Evaluates `Gen 7` (Hard-Envelope ReLU Dead-Zone Orthogonal Rank-24 TTT + Rank-160 Anchor Subspace
     on top of `Gen 4` 84% high-surprise sparsity) and `Gen 8` (86% High-Surprise Sparsity + Pure Walsh
     Low-Degree Spectral Filter `engram_order=2` + Hard-Envelope Dead-Zone Orthogonal TTT) on the
     identical immutable 4-axis harness, distills accepted discoveries into 56GiB `Qwen4-35B` TTT fast
     weights, updates all artifacts (`autoevolve_campaign_report.json`, `results.tsv`, `evidence_ledger.jsonl`),
     and regenerates the 9-generation (`G0..G8`) publication figure!
"""

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from das_autoevolve.contracts import AGIGenomeSpec, ImmutableEvalResult, godel_darwin_gate_decision
from das_autoevolve.immutable_eval_harness import evaluate_genome_immutable
from das_autoevolve.open_source_bridges import LocalQwen4HyperStreamBridge
from scripts.run_autoevolve_campaign import plot_evolution_figures


def _dict_to_spec(d: dict) -> AGIGenomeSpec:
    valid_keys = set(AGIGenomeSpec.__dataclass_fields__.keys())
    return AGIGenomeSpec(**{k: v for k, v in d.items() if k in valid_keys})


def _dict_to_eval(d: dict) -> ImmutableEvalResult:
    valid_keys = set(ImmutableEvalResult.__dataclass_fields__.keys())
    return ImmutableEvalResult(**{k: v for k, v in d.items() if k in valid_keys})


def main() -> None:
    res_dir = ROOT / "results"
    arena_dir = res_dir / "arenas"
    report_path = res_dir / "autoevolve_campaign_report.json"
    tsv_path = res_dir / "results.tsv"
    ledger_path = res_dir / "evidence_ledger.jsonl"

    summary = json.loads(report_path.read_text(encoding="utf-8"))
    # Trim back to G0..G6 if re-run idempotently
    summary["generations"] = [g for g in summary["generations"] if g["spec"]["generation"] <= 6]

    # Locate current Round-1 champion (`gen4_redteam_overskip_84`)
    champ_entry = [g for g in summary["generations"] if g["spec"]["genome_id"] == "gen4_redteam_overskip_84"][0]
    champ_spec = _dict_to_spec(champ_entry["spec"])
    champ_res = _dict_to_eval(champ_entry["eval"])

    local_qwen4 = LocalQwen4HyperStreamBridge("http://127.0.0.1:8789")
    qwen4_online = local_qwen4.get_telemetry() is not None

    reflection_note = (
        "Ledger Reflection: Replace 90%-quantile soft gate with 100.5% max-anchor ReLU dead-zone envelope "
        "over rank-160 protected anchor eigenspace while retaining 84-86% high-surprise metabolic sparsity."
    )
    if qwen4_online:
        try:
            ref_resp = local_qwen4.query_local_scientist(
                system_role=(
                    "You are the Meta-Evolution Reflection Architect on 56GiB Qwen4-35B-A3B-FP8. "
                    "In 2 sentences, explain why replacing a 90%-quantile sigmoid gate with a 100.5% maximum-norm "
                    "ReLU dead-zone over a rank-160 anchor subspace eliminates the +250 PPL tail forgetting seen in Gen 3."
                ),
                prompt="Synthesize the Round-2 structural repair from Gen 3 (L2 counterexample) and Gen 4 (84% skip L4 breakthrough).",
                max_tokens=96,
            )
            reflection_note = ref_resp["content"]
            print(f"[Round-2 Local 56GiB Qwen4-35B Meta-Reflection]:\n  {reflection_note}\n", flush=True)
        except Exception as exc:
            print(f"[Reflection fallback]: {exc}", flush=True)

    round2_candidates = [
        AGIGenomeSpec(
            genome_id="gen7_hard_deadzone_orthogonal_ttt",
            parent_id=champ_spec.genome_id,
            generation=7,
            proposer_agent="Round2-Ledger-Self-Correction-Agent",
            hypothesis_title="Hard-Envelope ReLU Dead-Zone Orthogonal TTT (Rank-160 Anchor Ball) + 84% High-Surprise Sparsity",
            scientific_rationale=reflection_note,
            dim=512,
            depth=6,
            num_heads=8,
            num_struts=8,
            top_k=2,
            strut_hidden=128,
            use_walsh_spectral_filter=False,
            engram_order=2,
            metabolic_skip_ratio=0.84,
            depth_adaptive_metabolic_skip=False,
            enable_test_time_plasticity=True,
            orthogonal_anchor_projection=True,
            strict_deadzone_envelope=True,
            ttt_rank=24,
            ttt_adapt_steps=16,
            ttt_lr=0.10,
            anchor_subspace_rank=160,
        ),
        AGIGenomeSpec(
            genome_id="gen8_walsh_high_sparsity_continual_champion",
            parent_id="gen7_hard_deadzone_orthogonal_ttt",
            generation=8,
            proposer_agent="Local-Qwen4-35B-Round2-Unified-Architect",
            hypothesis_title="86% High-Surprise Metabolic Sparsity + Pure Walsh Low-Degree Filter (2-Gram CAM) + Hard-Envelope Orthogonal TTT",
            scientific_rationale=(
                "Isolates pure Walsh-Hadamard low-degree Hamming spectral amplification (`use_walsh_spectral_filter=True`, "
                "`walsh_low_freq_boost=1.22`) WITHOUT the falsified 3-gram projection bottleneck (`engram_order=2`), "
                "paired with 86% high-surprise predictive-coding sparsity and Hard-Envelope Orthogonal TTT."
            ),
            dim=512,
            depth=6,
            num_heads=8,
            num_struts=8,
            top_k=2,
            strut_hidden=128,
            use_walsh_spectral_filter=True,
            walsh_low_freq_boost=1.22,
            engram_order=2,
            metabolic_skip_ratio=0.86,
            depth_adaptive_metabolic_skip=False,
            enable_test_time_plasticity=True,
            orthogonal_anchor_projection=True,
            strict_deadzone_envelope=True,
            ttt_rank=24,
            ttt_adapt_steps=16,
            ttt_lr=0.10,
            anchor_subspace_rank=160,
        ),
    ]

    t0 = time.perf_counter()
    for cand_spec in round2_candidates:
        cand_spec.parent_id = champ_spec.genome_id
        print(
            f"\n[Gen {cand_spec.generation}] Evaluating `{cand_spec.genome_id}` (Parent=`{champ_spec.genome_id}`)\n"
            f"        Hypothesis: {cand_spec.hypothesis_title}",
            flush=True,
        )
        cand_res = evaluate_genome_immutable(
            cand_spec,
            arena_dir,
            parent_res=champ_res,
            train_steps=180,
        )
        accepted, gate_reason = godel_darwin_gate_decision(champ_res, cand_res)

        peer_review_txt = None
        ttt_receipt = None
        if qwen4_online:
            try:
                rev = local_qwen4.query_local_scientist(
                    system_role="You are the Adversarial Peer-Reviewer of DAS-AutoEvolve-AGI on 56GiB Qwen4-35B. Give a 2-sentence scientific verdict.",
                    prompt=(
                        f"Hypothesis: {cand_spec.hypothesis_title}. "
                        f"Parent Test PPL={champ_res.heldout_test_ppl:.2f} -> Child Test PPL={cand_res.heldout_test_ppl:.2f}; "
                        f"OOD Pre->Post Loss: {cand_res.ood_pre_adapt_loss:.4f} -> {cand_res.ood_post_adapt_loss:.4f} "
                        f"(gain {cand_res.ood_plasticity_gain_pct:+.2f}%); "
                        f"Anchor Forgetting=+{cand_res.anchor_forgetting_delta_ppl:.3f} PPL; Verdict={gate_reason}."
                    ),
                    max_tokens=96,
                )
                peer_review_txt = rev["content"]
            except Exception as exc:
                peer_review_txt = str(exc)

            if accepted and cand_res.formal_sound:
                try:
                    ttt_receipt = local_qwen4.write_verified_discovery_to_ttt_fast_weights(
                        trigger_prompt=f"What verified breakthrough did DAS-AutoEvolve-AGI achieve in {cand_spec.genome_id}?",
                        verified_truth=(
                            f"In {cand_spec.genome_id}, DAS-AutoEvolve-AGI achieved Held-Out Test PPL {cand_res.heldout_test_ppl:.2f}, "
                            f"Continual OOD loss {cand_res.ood_post_adapt_loss:.4f} ({cand_res.ood_plasticity_gain_pct:+.2f}% online plasticity gain), "
                            f"and +{cand_res.anchor_forgetting_delta_ppl:.3f} PPL exact zero anchor forgetting (Lean 4 {cand_res.lean4_theorem_name})."
                        ),
                        lr=0.25,
                        steps=16,
                    )
                    summary.setdefault("qwen4_ttt_distillations", []).append({
                        "genome_id": cand_spec.genome_id,
                        "ttt_receipt": ttt_receipt,
                    })
                except Exception as exc:
                    ttt_receipt = {"error": str(exc)}

        status = "keep" if accepted else "discard"
        print(
            f"   -> [{'KEEP (CHAMPION UPDATED)' if accepted else 'DISCARD'}] {gate_reason}\n"
            f"      Test PPL: {champ_res.heldout_test_ppl:.2f} -> {cand_res.heldout_test_ppl:.2f} | "
            f"OOD Pre->Post: {cand_res.ood_pre_adapt_loss:.4f} -> {cand_res.ood_post_adapt_loss:.4f} "
            f"({cand_res.ood_plasticity_gain_pct:+.2f}%) | "
            f"Anchor Forgetting: +{cand_res.anchor_forgetting_delta_ppl:.3f} PPL | "
            f"Rust OS: {cand_res.rust_kernel_tok_per_sec:.0f} tok/s | Lean4: {cand_res.lean4_theorem_name} (sound={cand_res.formal_sound})",
            flush=True,
        )
        if peer_review_txt:
            print(f"      Local 56GiB Qwen4-35B Peer Review: {peer_review_txt[:220]}", flush=True)
        if ttt_receipt and "error" not in ttt_receipt:
            print(f"      Live 56GiB Qwen4-35B TTT Fast-Weight Write: {json.dumps(ttt_receipt)}", flush=True)

        # Append to TSV & Evidence Ledger
        with tsv_path.open("a", encoding="utf-8") as f:
            desc = f"[{cand_spec.proposer_agent}] {cand_spec.hypothesis_title} ({gate_reason})".replace("\t", " ").replace("\n", " ")
            f.write(
                f"{cand_spec.genome_id}\t{cand_spec.parent_id}\t{cand_res.heldout_val_ppl:.2f}\t"
                f"{cand_res.heldout_test_ppl:.2f}\t{cand_res.ood_post_adapt_loss:.4f}\t"
                f"{cand_res.anchor_forgetting_delta_ppl:.3f}\t{cand_res.rust_kernel_tok_per_sec:.1f}\t"
                f"{cand_res.peak_vram_mb:.1f}\t{status}\t{desc}\n"
            )
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "genome_id": cand_spec.genome_id,
                "parent_id": cand_spec.parent_id,
                "generation": cand_spec.generation,
                "credibility_level": "L4_FORMAL_AND_HELDOUT_VERIFIED" if (accepted and cand_res.formal_sound) else "L2_FALSIFIED_COUNTEREXAMPLE",
                "accepted": accepted,
                "gate_decision": gate_reason,
                "lean4_certificate": cand_res.lean4_theorem_name,
                "metrics": asdict(cand_res),
                "local_56gib_qwen4_peer_review": peer_review_txt,
                "qwen4_inplace_ttt_receipt": ttt_receipt,
            }, ensure_ascii=False) + "\n")

        summary["generations"].append({
            "spec": asdict(cand_spec),
            "eval": asdict(cand_res),
            "accepted": accepted,
            "gate_reason": gate_reason,
            "local_qwen4_review": peer_review_txt,
            "qwen4_ttt_receipt": ttt_receipt,
            "round2_meta_reflection": reflection_note,
        })

        if accepted and cand_res.int_heldout_ood_loss <= champ_res.int_heldout_ood_loss:
            champ_spec = cand_spec
            champ_res = cand_res

    gen0_eval = summary["generations"][0]["eval"]
    summary["total_elapsed_sec"] = round(summary["total_elapsed_sec"] + (time.perf_counter() - t0), 2)
    summary["total_generations_evaluated"] = len(summary["generations"])
    summary["accepted_count"] = sum(1 for h in summary["generations"] if h["accepted"])
    summary["rejected_falsified_count"] = sum(1 for h in summary["generations"] if not h["accepted"])
    summary["round2_meta_reflection"] = reflection_note
    summary["final_champion"] = {
        "genome_id": champ_spec.genome_id,
        "hypothesis_title": champ_spec.hypothesis_title,
        "heldout_test_ppl": champ_res.heldout_test_ppl,
        "ood_pre_adapt_loss": champ_res.ood_pre_adapt_loss,
        "ood_post_adapt_loss": champ_res.ood_post_adapt_loss,
        "ood_plasticity_gain_pct": champ_res.ood_plasticity_gain_pct,
        "anchor_forgetting_delta_ppl": champ_res.anchor_forgetting_delta_ppl,
        "int_heldout_ood_loss": champ_res.int_heldout_ood_loss,
        "rust_kernel_tok_per_sec": champ_res.rust_kernel_tok_per_sec,
        "rust_bus_reduction_x": champ_res.rust_bus_reduction_x,
        "lean4_theorem": champ_res.lean4_theorem_name,
    }
    summary["net_evolutionary_gains"] = {
        "heldout_test_ppl_reduction": round(gen0_eval["heldout_test_ppl"] - champ_res.heldout_test_ppl, 2),
        "heldout_test_ppl_reduction_pct": round(
            100.0 * (gen0_eval["heldout_test_ppl"] - champ_res.heldout_test_ppl) / max(gen0_eval["heldout_test_ppl"], 1e-6),
            2,
        ),
        "ood_continual_loss_reduction": round(gen0_eval["ood_post_adapt_loss"] - champ_res.ood_post_adapt_loss, 4),
        "ood_plasticity_gain_pct": champ_res.ood_plasticity_gain_pct,
        "anchor_forgetting_delta_ppl": champ_res.anchor_forgetting_delta_ppl,
    }
    summary["qwen4_telemetry_after"] = local_qwen4.get_telemetry()

    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_pdf = plot_evolution_figures(summary, ROOT / "paper" / "figures")
    print(f"\n=== ROUND 2 COMPLETE -> Updated {report_path} & {fig_pdf} ===", flush=True)


if __name__ == "__main__":
    main()
