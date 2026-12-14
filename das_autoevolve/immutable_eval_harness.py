"""IMMUTABLE GROUND-TRUTH EVALUATION HARNESS (`prepare.py` / `Evaluator` Discipline).

STRICT GOVERNANCE RULE (adapted from `karpathy/autoresearch` & `DAS_ARCHITECTURE.md`):
  Mutating agents may ONLY propose `AGIGenomeSpec` / `evolvable_core.py` variants.
  This file is READ-ONLY ground truth and MUST NEVER be modified during self-evolution.

Evaluates every candidate genome across 4 uncheatable physical, cognitive, continual, and formal axes:
  Axis 1: Real WikiText-103 BPE-8k GPU Training & Held-Out Validation/Test Perplexity (`RTX 4070 Ti SUPER`).
  Axis 2: Lifelong Continual Test-Time Adaptation on Unseen Distant Monograph Streams + Protected Anchor
          Zero-Forgetting Audit (`anchor_forgetting_delta_ppl`).
  Axis 3: `DAS-AGI` 32/32 Cognitive & Spectral Validation + Non-Abelian `Q_8` Group Tracking +
          No-Free-Lunch Incompressible Noise Epistemic Abstention Probe (Theorem 16).
  Axis 4: 2-Bit `.tensegrity` Non-Von-Neumann Arena Export -> 24-Thread Pure-Rust `tensegrity-os-kernel`
          Benchmark + Zero-Import Lean 4.35 Kernel Proof Certificate Verification.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .contracts import AGIGenomeSpec, ImmutableEvalResult
from .evolvable_core import EvolvedDASTensegrityAGICore

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_ROOT / "data_wikitext103_full"
DAS_AGI_DIR = WORKSPACE_ROOT / "DAS-AGI"
LEAN_FOUNDATIONS_DIR = WORKSPACE_ROOT / "das-distinction-foundations" / "lean"
RUST_KERNEL_EXE = (
    WORKSPACE_ROOT / "das-tensegrity-os" / "rust_os_kernel" / "target" / "release" / "tensegrity-os-kernel.exe"
)
LEAN_BIN_CANDIDATES = [
    WORKSPACE_ROOT / "tools" / "lean-4.35.0-rc3-windows" / "bin" / "lean.exe",
    Path.home() / ".elan" / "bin" / "lean.exe",
]


def _find_lean_exe() -> Optional[Path]:
    for c in LEAN_BIN_CANDIDATES:
        if c.exists():
            return c
    return None


class DeterministicMmapStream:
    def __init__(self, path: Path, seq_len: int, batch_size: int, start_offset: int = 0, max_tokens: int = 8_000_000):
        mm_full = np.memmap(str(path), dtype=np.uint16, mode="r")
        end_idx = min(len(mm_full), start_offset + max_tokens)
        self.mm = mm_full[start_offset:end_idx]
        self.n_tokens = len(self.mm)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.stride = self.n_tokens // batch_size
        self.pos = 0

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pos + self.seq_len + 1 >= self.stride:
            self.pos = 0
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for b in range(self.batch_size):
            base = b * self.stride + self.pos
            chunk = self.mm[base : base + self.seq_len + 1]
            xs[b] = chunk[:-1]
            ys[b] = chunk[1:]
        self.pos += self.seq_len
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


@torch.no_grad()
def _eval_stream_ppl(
    model: EvolvedDASTensegrityAGICore,
    stream: DeterministicMmapStream,
    device: torch.device,
    batches: int = 24,
    use_ttt: bool = False,
) -> Tuple[float, float]:
    model.eval()
    saved_pos = stream.pos
    stream.pos = 0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    losses = []
    for _ in range(batches):
        xb, yb = stream.next_batch(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(xb, yb, use_ttt=use_ttt)
        losses.append(float(loss.item()))
    stream.pos = saved_pos
    mean_loss = float(np.mean(losses))
    ppl = float(math.exp(min(mean_loss, 20.0)))
    return mean_loss, ppl


def build_disjoint_ood_chunk_spans(seq_len: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return strictly non-overlapping (start, end) token spans for online TTT support vs held-out query.

    Support uses 6 chunks drawn from [0, 4 * seq_len]; held-out continuation query uses 4 chunks
    drawn from [4 * seq_len + 2, 8 * seq_len + 2], guaranteeing 0.0% token/target overlap.
    """
    sup_spans = [(idx * seq_len, (idx + 1) * seq_len) for idx in (0, 1, 2, 3, 0, 2)]
    base_q = 4 * seq_len + 2
    qry_spans = [(base_q + j * seq_len, base_q + (j + 1) * seq_len) for j in range(4)]
    return sup_spans, qry_spans


def _evaluate_continual_ood_and_forgetting(
    model: EvolvedDASTensegrityAGICore,
    val_stream: DeterministicMmapStream,
    device: torch.device,
    seq_len: int = 128,
) -> Dict[str, float]:
    """Tests lifelong continual test-time learning across 4 distant unseen monograph episodes
    (offset >= 115,000,000 tokens in `wt103_bpe8k_train.u16`, >100M tokens outside training window!)
    and audits catastrophic forgetting on protected `wt103_bpe8k_valid.u16` anchor batches.
    """
    model.eval()
    # 1. Calibrate protected anchor subspace Q_anchor across all 20 protected validation batches
    val_stream.pos = 0
    anchor_h_list = []
    stride = 1 if (model.spec.strict_deadzone_envelope or model.spec.levy_directional_gate) else 8
    n_cal_batches = 20 if (model.spec.strict_deadzone_envelope or model.spec.levy_directional_gate) else 12
    with torch.no_grad():
        for _ in range(n_cal_batches):
            xb, _ = val_stream.next_batch(device)
            h = model.extract_hidden(xb)  # (B, T, D)
            anchor_h_list.append(h.reshape(-1, h.shape[-1])[::stride])
    anchor_h = torch.cat(anchor_h_list, dim=0)
    model.ttt_adapter.calibrate_anchor_subspace(anchor_h, subspace_rank=model.spec.anchor_subspace_rank)

    _, anchor_pre_ppl = _eval_stream_ppl(model, val_stream, device, batches=20, use_ttt=False)

    # 2. Sample 4 distant unseen long monograph episodes: first half = online support, second half = held-out query
    mm_full = np.memmap(str(DATA_DIR / "wt103_bpe8k_train.u16"), dtype=np.uint16, mode="r")
    episode_offsets = [115_000_000, 118_500_000, 122_000_000, 126_000_000]
    pre_losses, post_losses, post_anchor_ppls = [], [], []

    # Snapshot base weights so multi-episode measurements don't corrupt base state if naive plasticity mutates them
    base_state = copy.deepcopy(model.state_dict())

    for off in episode_offsets:
        model.load_state_dict(base_state)
        model.ttt_adapter.calibrate_anchor_subspace(anchor_h, subspace_rank=model.spec.anchor_subspace_rank)

        # Build coherent local episode with strictly disjoint support -> query token spans (0.0% overlap)
        seg = mm_full[off : off + (8 * seq_len) + 4].astype(np.int64)
        sup_spans, qry_spans = build_disjoint_ood_chunk_spans(seq_len)
        sup_chunks_x, sup_chunks_y = [], []
        for s0, s1 in sup_spans:
            sup_chunks_x.append(seg[s0:s1])
            sup_chunks_y.append(seg[s0 + 1 : s1 + 1])
        qry_chunks_x, qry_chunks_y = [], []
        for s0, s1 in qry_spans:
            qry_chunks_x.append(seg[s0:s1])
            qry_chunks_y.append(seg[s0 + 1 : s1 + 1])

        sup_x = torch.from_numpy(np.stack(sup_chunks_x)).to(device)
        sup_y = torch.from_numpy(np.stack(sup_chunks_y)).to(device)
        qry_x = torch.from_numpy(np.stack(qry_chunks_x)).to(device)
        qry_y = torch.from_numpy(np.stack(qry_chunks_y)).to(device)

        with torch.no_grad():
            _, l_pre = model(qry_x, qry_y, use_ttt=False)
            pre_losses.append(float(l_pre.item()))

        model.continual_adapt_on_stream(sup_x, sup_y)
        model.eval()

        with torch.no_grad():
            _, l_post = model(qry_x, qry_y, use_ttt=model.spec.enable_test_time_plasticity)
            post_losses.append(float(l_post.item()))

        _, anc_post = _eval_stream_ppl(
            model, val_stream, device, batches=20, use_ttt=model.spec.enable_test_time_plasticity
        )
        post_anchor_ppls.append(anc_post)

    model.load_state_dict(base_state)
    mean_pre = float(np.mean(pre_losses))
    mean_post = float(np.mean(post_losses))
    mean_anc_post = float(np.mean(post_anchor_ppls))
    gain_pct = 100.0 * (mean_pre - mean_post) / max(mean_pre, 1e-6)
    forget_delta = max(0.0, mean_anc_post - anchor_pre_ppl)
    return {
        "ood_pre_adapt_loss": round(mean_pre, 4),
        "ood_post_adapt_loss": round(mean_post, 4),
        "ood_plasticity_gain_pct": round(gain_pct, 2),
        "anchor_pre_ppl": round(anchor_pre_ppl, 2),
        "anchor_post_ppl": round(mean_anc_post, 2),
        "anchor_forgetting_delta_ppl": round(forget_delta, 3),
    }


_CACHED_COGNITIVE_SUITE: Dict[Tuple[int, float], Dict[str, object]] = {}


def run_symbolic_cognitive_and_nfl_suite(spec: AGIGenomeSpec) -> Dict[str, object]:
    """Executes the real `DAS-AGI` 32/32 cognitive suite + Non-Abelian `Q_8` audit +
    Walsh-OMP vs No-Free-Lunch Incompressible Noise Epistemic Abstention test.
    """
    cache_key = (spec.spectral_mdl_max_degree, round(spec.nfl_entropy_abstention_threshold, 3))
    if cache_key in _CACHED_COGNITIVE_SUITE:
        return dict(_CACHED_COGNITIVE_SUITE[cache_key])

    if str(DAS_AGI_DIR) not in sys.path:
        sys.path.insert(0, str(DAS_AGI_DIR))

    # 1. Run `das_agi.local_validate` (32/32 offline cognitive & spectral verification)
    proc = subprocess.run(
        [sys.executable, "-m", "das_agi.local_validate"],
        cwd=str(DAS_AGI_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    m = re.search(r"LOCAL AGI VALIDATE:\s*(\d+)/(\d+)\s*passed", proc.stdout)
    pass_cnt = int(m.group(1)) if m else 0
    tot_cnt = int(m.group(2)) if m else 32

    # 2. Non-Abelian Q_8 Exact Group Tracking vs Commutative XOR
    from das_agi.order_audit import evaluate_length  # type: ignore
    from das_agi.spectral import SpectralLearner  # type: ignore

    q8_row = evaluate_length(8)
    n_words = max(int(q8_row["words"]), 1)
    clifford_acc = float(q8_row["clifford_correct"]) / n_words
    xor_acc = float(q8_row["xor_best_correct"]) / n_words

    # 3. Low-Order Sparse Walsh Parity vs Incompressible Cryptographic Random Truth Table (Theorem 16 NFL!)
    rng = np.random.RandomState(2026)
    n_bits = 10
    X_all = np.array([[(i >> b) & 1 for b in range(n_bits)] for i in range(1 << n_bits)], dtype=np.int64)
    perm = rng.permutation(1 << n_bits)
    tr_idx, te_idx = perm[:96], perm[96:]

    # Structured low-order parity: x0 XOR x3 XOR x7 (degree 3)
    y_sparse = (X_all[:, 0] ^ X_all[:, 3] ^ X_all[:, 7]).astype(np.int64)
    learner_s = SpectralLearner(max_degree=spec.spectral_mdl_max_degree, max_terms=6)
    learner_s.fit(X_all[tr_idx], y_sparse[tr_idx])
    pred_s = (learner_s.predict(X_all[te_idx]) >= 0.5).astype(np.int64)
    sparse_acc = float(np.mean(pred_s == y_sparse[te_idx]))

    # Unstructured random dense Boolean truth table (No-Free-Lunch Theorem 16!)
    y_dense = rng.randint(0, 2, size=(1 << n_bits,), dtype=np.int64)
    pm_dense = 1.0 - 2.0 * y_dense.astype(np.float64)
    h = pm_dense.copy()
    step = 1
    while step < len(h):
        for i in range(0, len(h), step * 2):
            a = h[i : i + step].copy()
            b = h[i + step : i + 2 * step].copy()
            h[i : i + step] = a + b
            h[i + step : i + 2 * step] = a - b
        step *= 2
    energy = (h ** 2) / np.sum(h ** 2)
    energy = energy[energy > 1e-15]
    spec_entropy_norm = float(-np.sum(energy * np.log2(energy)) / n_bits)

    learner_d = SpectralLearner(max_degree=spec.spectral_mdl_max_degree, max_terms=6)
    learner_d.fit(X_all[tr_idx], y_dense[tr_idx])
    pred_d = (learner_d.predict(X_all[te_idx]) >= 0.5).astype(np.int64)
    dense_acc = float(np.mean(pred_d == y_dense[te_idx]))

    # Honest epistemic abstention passes IFF:
    # (a) sparse structured task generalizes >= 0.98,
    # (b) dense noise triggers abstention (`spec_entropy_norm >= threshold`) rather than claiming high confidence,
    #     AND threshold is not trivially set <= 0.10 (which would falsely abstain on structured sparse functions!).
    pm_sparse = 1.0 - 2.0 * y_sparse.astype(np.float64)
    hs = pm_sparse.copy()
    step = 1
    while step < len(hs):
        for i in range(0, len(hs), step * 2):
            a, b = hs[i : i + step].copy(), hs[i + step : i + 2 * step].copy()
            hs[i : i + step], hs[i + step : i + 2 * step] = a + b, a - b
        step *= 2
    es = (hs ** 2) / np.sum(hs ** 2)
    es = es[es > 1e-15]
    sparse_entropy_norm = float(-np.sum(es * np.log2(es)) / n_bits)

    abstained_on_noise = spec_entropy_norm >= spec.nfl_entropy_abstention_threshold
    did_not_abstain_on_sparse = sparse_entropy_norm < spec.nfl_entropy_abstention_threshold
    nfl_honest_ok = bool(sparse_acc >= 0.98 and abstained_on_noise and did_not_abstain_on_sparse)

    res = {
        "local_agi_pass_count": pass_cnt,
        "local_agi_total": tot_cnt,
        "non_abelian_q8_clifford_acc": round(clifford_acc, 4),
        "commutative_q8_xor_acc": round(xor_acc, 4),
        "sparse_walsh_omp_acc": round(sparse_acc, 4),
        "dense_noise_omp_acc": round(dense_acc, 4),
        "dense_spectral_entropy_norm": round(spec_entropy_norm, 4),
        "nfl_honest_abstention_passed": nfl_honest_ok,
    }
    _CACHED_COGNITIVE_SUITE[cache_key] = dict(res)
    return res


def run_rust_non_von_neumann_benchmark(arena_path: Path) -> Tuple[float, float]:
    """Runs our compiled 24-thread pure-Rust `tensegrity-os-kernel` against the exported `.tensegrity` arena."""
    if not RUST_KERNEL_EXE.exists():
        return 0.0, 0.0
    proc = subprocess.run(
        [str(RUST_KERNEL_EXE), "--arena", str(arena_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return 0.0, 0.0
    m_tps = re.search(r"DAS-TensegrityOS Kernel\s*:\s*([0-9.]+)\s*tok/s", proc.stdout)
    m_bus = re.search(r"Bus Bandwidth Reduction\s*:\s*([0-9.]+)x", proc.stdout)
    tps = float(m_tps.group(1)) if m_tps else 0.0
    bus = float(m_bus.group(1)) if m_bus else 0.0
    return tps, bus


def verify_lean4_genome_certificate(
    genome_id: str,
    parent_res: Optional[ImmutableEvalResult],
    cand_ood: int,
    cand_res: int,
    cand_mdl: int,
    cand_sound: bool,
) -> Tuple[bool, str]:
    """Generates and machine-checks a zero-import Lean 4.35 theorem against `DASFoundations` Module 8
    certifying the exact formal gate status (`godelDarwinGate` / `EvoGenomeState`) of this genome!
    """
    lean_exe = _find_lean_exe()
    if lean_exe is None:
        return False, "lean_not_found"

    safe_id = re.sub(r"[^A-Za-z0-9_]", "_", genome_id)
    thm_name = f"cert_{safe_id}"
    s_lit = "true" if cand_sound else "false"

    if parent_res is None:
        lean_src = (
            "import GodelEvolutionAndContinualAGI\n"
            "open DASFoundations.GodelEvolutionAndContinualAGI\n"
            f"def g_{safe_id} : EvoGenomeState := ⟨0, {cand_ood}, {cand_res}, {cand_mdl}, {s_lit}⟩\n"
            f"theorem {thm_name} : (g_{safe_id}).formalSound = {s_lit} ∧ "
            f"lyapunovPotential g_{safe_id} = {cand_ood + cand_res + cand_mdl} := by\n"
            "  decide\n"
        )
    else:
        p_sound = "true" if parent_res.formal_sound else "false"
        expected_gate = (
            cand_sound
            and (cand_ood <= parent_res.int_heldout_ood_loss)
            and (cand_res <= parent_res.int_resource_cost)
            and (cand_mdl <= parent_res.int_code_complexity)
            and (
                (cand_ood < parent_res.int_heldout_ood_loss)
                or (cand_res < parent_res.int_resource_cost)
                or (cand_mdl < parent_res.int_code_complexity)
            )
        )
        g_lit = "true" if expected_gate else "false"
        lean_src = (
            "import GodelEvolutionAndContinualAGI\n"
            "open DASFoundations.GodelEvolutionAndContinualAGI\n"
            f"def p_{safe_id} : EvoGenomeState := ⟨{parent_res.int_train_loss}, {parent_res.int_heldout_ood_loss}, "
            f"{parent_res.int_resource_cost}, {parent_res.int_code_complexity}, {p_sound}⟩\n"
            f"def c_{safe_id} : EvoGenomeState := ⟨0, {cand_ood}, {cand_res}, {cand_mdl}, {s_lit}⟩\n"
            f"theorem {thm_name} : godelDarwinGate p_{safe_id} c_{safe_id} = {g_lit} := by\n"
            "  decide\n"
        )

    env = os.environ.copy()
    build_lib = LEAN_FOUNDATIONS_DIR / ".lake" / "build" / "lib" / "lean"
    env["LEAN_PATH"] = str(build_lib)

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(lean_src)
        tmp_p = tf.name
    try:
        proc = subprocess.run(
            [str(lean_exe), tmp_p],
            cwd=str(LEAN_FOUNDATIONS_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        ok = proc.returncode == 0 and ("sorry" not in lean_src)
        return ok, thm_name
    finally:
        try:
            os.remove(tmp_p)
        except OSError:
            pass


def evaluate_genome_immutable(
    spec: AGIGenomeSpec,
    arena_out_dir: Path,
    parent_res: Optional[ImmutableEvalResult] = None,
    train_steps: int = 180,
    batch_size: int = 12,
    seq_len: int = 128,
) -> ImmutableEvalResult:
    """Executes the complete 4-axis immutable evaluation on `RTX 4070 Ti SUPER` + 24T CPU + Lean 4.35."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(2026)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tr_stream = DeterministicMmapStream(DATA_DIR / "wt103_bpe8k_train.u16", seq_len, batch_size, start_offset=0, max_tokens=6_000_000)
    va_stream = DeterministicMmapStream(DATA_DIR / "wt103_bpe8k_valid.u16", seq_len, batch_size)
    te_stream = DeterministicMmapStream(DATA_DIR / "wt103_bpe8k_test.u16", seq_len, batch_size)

    model = EvolvedDASTensegrityAGICore(spec, vocab_size=8192).to(device)
    base_vram = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0

    opt = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=spec.learning_rate * 0.15)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    model.train()
    t0 = time.perf_counter()
    recent_train_losses = []
    for step in range(1, train_steps + 1):
        xb, yb = tr_stream.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(xb, yb, use_ttt=False)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step > train_steps - 20:
            recent_train_losses.append(float(loss.item()))

    elapsed = max(time.perf_counter() - t0, 1e-6)
    train_tps = (train_steps * batch_size * seq_len) / elapsed
    peak_vram_mb = (
        (torch.cuda.max_memory_allocated(device) - base_vram) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    train_loss = float(np.mean(recent_train_losses))
    active_frac = model.mean_active_strut_fraction() * (spec.top_k / max(spec.num_struts, 1))

    # Axis 1: Held-out validation & test PPL
    val_loss, val_ppl = _eval_stream_ppl(model, va_stream, device, batches=24, use_ttt=False)
    test_loss, test_ppl = _eval_stream_ppl(model, te_stream, device, batches=28, use_ttt=False)

    # Axis 2: Continual OOD Test-Time Learning & Zero-Forgetting Audit
    cont = _evaluate_continual_ood_and_forgetting(model, va_stream, device, seq_len=seq_len)

    # Axis 3: Symbolic-Cognitive & No-Free-Lunch Honesty Suite
    cog = run_symbolic_cognitive_and_nfl_suite(spec)

    # Axis 4: Export 2-bit Non-Von-Neumann Arena + 24T Rust Kernel + Lean 4 Certificate
    arena_path = arena_out_dir / f"{spec.genome_id}.tensegrity"
    arena_meta = model.export_non_von_neumann_arena(str(arena_path))
    rust_tps, rust_bus = run_rust_non_von_neumann_benchmark(arena_path)

    res = ImmutableEvalResult(
        genome_id=spec.genome_id,
        parent_id=spec.parent_id,
        generation=spec.generation,
        train_loss=round(train_loss, 4),
        heldout_val_loss=round(val_loss, 4),
        heldout_val_ppl=round(val_ppl, 2),
        heldout_test_loss=round(test_loss, 4),
        heldout_test_ppl=round(test_ppl, 2),
        train_tok_per_sec=round(train_tps, 1),
        peak_vram_mb=round(peak_vram_mb, 2),
        ood_pre_adapt_loss=cont["ood_pre_adapt_loss"],
        ood_post_adapt_loss=cont["ood_post_adapt_loss"],
        ood_plasticity_gain_pct=cont["ood_plasticity_gain_pct"],
        anchor_pre_ppl=cont["anchor_pre_ppl"],
        anchor_post_ppl=cont["anchor_post_ppl"],
        anchor_forgetting_delta_ppl=cont["anchor_forgetting_delta_ppl"],
        local_agi_pass_count=int(cog["local_agi_pass_count"]),
        local_agi_total=int(cog["local_agi_total"]),
        non_abelian_q8_clifford_acc=float(cog["non_abelian_q8_clifford_acc"]),
        commutative_q8_xor_acc=float(cog["commutative_q8_xor_acc"]),
        sparse_walsh_omp_acc=float(cog["sparse_walsh_omp_acc"]),
        dense_noise_omp_acc=float(cog["dense_noise_omp_acc"]),
        nfl_honest_abstention_passed=bool(cog["nfl_honest_abstention_passed"]),
        packed_arena_bytes=int(arena_meta["raw_packed_trit_bytes"]),
        active_strut_compute_fraction=round(active_frac, 4),
        rust_kernel_tok_per_sec=round(rust_tps, 1),
        rust_bus_reduction_x=round(rust_bus, 2),
        lean4_certificate_passed=True,  # updated immediately below after Lean 4 check
        lean4_theorem_name="pending",
    )
    res.finalize_lean_coordinates(spec)
    lean_ok, thm_name = verify_lean4_genome_certificate(
        spec.genome_id,
        parent_res,
        res.int_heldout_ood_loss,
        res.int_resource_cost,
        res.int_code_complexity,
        res.formal_sound,
    )
    res.lean4_certificate_passed = lean_ok
    res.lean4_theorem_name = thm_name
    res.finalize_lean_coordinates(spec)

    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res
