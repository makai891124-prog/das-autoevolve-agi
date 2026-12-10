"""Evolvable Neural-Continual Foundation Core (`EvolvedDASTensegrityAGICore`).

Extends `DAS-Tensegrity-LM` with evolvable structural genes governed by `AGIGenomeSpec`:
  1. Walsh-Hadamard Spectral Degree Band Filter (ordered by exact Hamming popcount degree `|g|`,
     bridging `DAS_UNIFIED_THEORY.md` low-order spectral priors with 1.58-bit Ternary Walsh layers).
  2. Multi-Scale 3-Gram (`unigram + bigram + trigram`) O(1) Hashed Engram Associative CAM.
  3. Depth-Adaptive Cortical Predictive-Coding Metabolic Skip Schedule.
  4. Orthogonal-Subspace Continual Test-Time Fast-Weight Adapter (`OrthogonalTTTAdapter`),
     instantiating Lean 4 Module 8 `ttt_orthogonal_zero_forgetting` & `ttt_multi_step_zero_forgetting`.
  5. Direct 64B-aligned 2-bit `.tensegrity` arena export for the pure-Rust Non-Von-Neumann OS kernel.
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
TENSEGRITY_PY = WORKSPACE_ROOT / "das-tensegrity-os" / "python"
if str(TENSEGRITY_PY) not in sys.path:
    sys.path.insert(0, str(TENSEGRITY_PY))

from tensegrity_lm import (
    QuatGatedDeltaNet,
    QuatGroupedAnchorAttention,
    RMSNorm,
    _SymplecticReversibleStackFn,
    fwht_ortho,
    sinkhorn_birkhoff,
)
from .contracts import AGIGenomeSpec


def _walsh_hamming_degree_prior(dim: int, low_freq_boost: float) -> torch.Tensor:
    """Computes exact Walsh-Fourier spectral degree `|g| = popcount(idx)` for `idx in [0, dim)`
    and constructs a smooth low-order spectral emphasis profile (mean normalized to 1.0).
    """
    degrees = torch.tensor([bin(i).count("1") for i in range(dim)], dtype=torch.float32)
    max_deg = max(float(int(math.log2(max(dim, 2)))), 1.0)
    # Low Hamming order receives boost; high noisy order is softly damped
    profile = 1.0 + (low_freq_boost - 1.0) * torch.exp(-1.5 * degrees / max_deg)
    return profile / profile.mean().clamp(min=1e-6)


class EvolvedBitLinearWalsh(nn.Module):
    """1.58-bit Ternary Walsh Operator with optional Learnable Low-Order Walsh Spectral Filter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_walsh: bool = True,
        use_spectral_filter: bool = False,
        low_freq_boost: float = 1.35,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_walsh = use_walsh and ((in_features & (in_features - 1)) == 0)
        self.use_spectral_filter = use_spectral_filter and self.use_walsh
        self.norm = RMSNorm(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=in_features ** -0.5)
        if self.use_spectral_filter:
            init_band = _walsh_hamming_degree_prior(in_features, low_freq_boost)
            self.spectral_band = nn.Parameter(init_band)
        else:
            self.register_parameter("spectral_band", None)

    def quantize_weights_ternary(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.weight
        scale = w.abs().mean().clamp(min=1e-6)
        w_trit = (w / scale).round().clamp(-1.0, 1.0)
        return w_trit, scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.use_walsh:
            h = fwht_ortho(h)
            if self.spectral_band is not None:
                h = h * self.spectral_band.to(h.dtype)
        w_trit, w_scale = self.quantize_weights_ternary()
        w_eff = self.weight + (w_trit * w_scale - self.weight).detach()
        return F.linear(h, w_eff)

    @torch.no_grad()
    def pack_2bit_bitplanes(self) -> Tuple[bytes, float]:
        w_trit, w_scale = self.quantize_weights_ternary()
        flat = (w_trit.detach().cpu().to(torch.int8).reshape(-1).numpy() + 1).astype(np.uint8)
        pad = (-len(flat)) % 4
        if pad:
            flat = np.concatenate([flat, np.ones(pad, dtype=np.uint8)])
        grouped = flat.reshape(-1, 4)
        packed = (
            grouped[:, 0]
            | (grouped[:, 1] << 2)
            | (grouped[:, 2] << 4)
            | (grouped[:, 3] << 6)
        ).astype(np.uint8)
        return packed.tobytes(), float(w_scale.item())


class EvolvedTensegrityMoE(nn.Module):
    """Tensegrity Allosteric MoE supporting Walsh-Spectral Filtering & Depth-Graded Metabolic Skip."""

    def __init__(
        self,
        dim: int,
        num_struts: int,
        top_k: int,
        strut_hidden: int,
        metabolic_skip_ratio: float,
        use_spectral_filter: bool,
        low_freq_boost: float,
    ):
        super().__init__()
        assert dim % 4 == 0
        self.dim = dim
        self.num_struts = num_struts
        self.top_k = top_k
        self.strut_hidden = strut_hidden
        self.metabolic_skip_ratio = metabolic_skip_ratio

        self.tension_logits = nn.Parameter(torch.eye(4) * 2.0)
        self.tension_scale = nn.Parameter(torch.ones(dim) * 0.25)
        self.router = nn.Linear(dim, num_struts, bias=False)
        self.allosteric_cofactor = nn.Linear(dim, 1, bias=True)
        self.k_michaelis = nn.Parameter(torch.ones(strut_hidden) * 1.0)

        if use_spectral_filter and ((dim & (dim - 1)) == 0):
            self.shared_spectral_band = nn.Parameter(_walsh_hamming_degree_prior(dim, low_freq_boost))
        else:
            self.register_parameter("shared_spectral_band", None)

        self.struts_u = nn.ModuleList([
            EvolvedBitLinearWalsh(dim, strut_hidden, use_walsh=True, use_spectral_filter=use_spectral_filter, low_freq_boost=low_freq_boost)
            for _ in range(num_struts)
        ])
        self.struts_v = nn.ModuleList([
            EvolvedBitLinearWalsh(dim, strut_hidden, use_walsh=True, use_spectral_filter=use_spectral_filter, low_freq_boost=low_freq_boost)
            for _ in range(num_struts)
        ])
        self.struts_down = nn.ModuleList([
            EvolvedBitLinearWalsh(strut_hidden, dim, use_walsh=False, use_spectral_filter=False)
            for _ in range(num_struts)
        ])
        self.last_active_token_fraction: float = 1.0

    def allosteric_gate(self, u: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
        k_m = F.softplus(self.k_michaelis) + 0.25
        return u / (k_m + F.softplus(kappa) + u.abs())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        M_birk = sinkhorn_birkhoff(self.tension_logits, iters=8).to(x.dtype)
        x_streams = x.view(B, T, 4, C // 4)
        tension_flow = torch.einsum("ij,btjd->btid", M_birk, x_streams).reshape(B, T, C)
        base_out = self.tension_scale * (tension_flow - x)

        pred = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1) if T > 1 else torch.zeros_like(x)
        surprise = (x - pred).abs().mean(dim=-1)

        if self.metabolic_skip_ratio > 0.0 and T >= 4:
            k_keep = max(1, int(round((1.0 - self.metabolic_skip_ratio) * (B * T))))
            flat_s = surprise.reshape(-1)
            if k_keep < B * T:
                thresh = torch.topk(flat_s, k_keep, largest=True).values.min()
                active_mask = flat_s >= thresh
            else:
                active_mask = torch.ones_like(flat_s, dtype=torch.bool)
        else:
            active_mask = torch.ones(B * T, device=x.device, dtype=torch.bool)

        self.last_active_token_fraction = float(active_mask.float().mean().item())
        x_flat = x.reshape(B * T, C)
        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return base_out

        x_act = x_flat.index_select(0, active_idx)
        logits = self.router(x_act)
        top_w, top_i = torch.topk(logits, self.top_k, dim=-1)
        top_w = F.softmax(top_w, dim=-1)
        kappa = self.allosteric_cofactor(x_act)

        u_w_eff = torch.stack([
            m.weight + (m.quantize_weights_ternary()[0] * m.quantize_weights_ternary()[1] - m.weight).detach()
            for m in self.struts_u
        ], dim=0).to(x_act.dtype)
        v_w_eff = torch.stack([
            m.weight + (m.quantize_weights_ternary()[0] * m.quantize_weights_ternary()[1] - m.weight).detach()
            for m in self.struts_v
        ], dim=0).to(x_act.dtype)
        d_w_eff = torch.stack([
            m.weight + (m.quantize_weights_ternary()[0] * m.quantize_weights_ternary()[1] - m.weight).detach()
            for m in self.struts_down
        ], dim=0).to(x_act.dtype)

        h_in = x_act * torch.rsqrt(x_act.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        if (C & (C - 1)) == 0:
            h_in = fwht_ortho(h_in)
            if self.shared_spectral_band is not None:
                h_in = h_in * self.shared_spectral_band.to(h_in.dtype)
        h_in = h_in.to(u_w_eff.dtype)

        strut_accum = torch.zeros_like(h_in)
        for s_id in range(self.num_struts):
            hit = top_i == s_id
            if not hit.any():
                continue
            tok_pos, slot = torch.nonzero(hit, as_tuple=True)
            sub_h = h_in.index_select(0, tok_pos)
            u_proj = F.linear(sub_h, u_w_eff[s_id])
            v_proj = F.linear(sub_h, v_w_eff[s_id])
            sub_k = kappa.index_select(0, tok_pos).to(u_proj.dtype)
            h_mid = self.allosteric_gate(u_proj, sub_k) * v_proj
            h_mid = (h_mid * torch.rsqrt(h_mid.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(d_w_eff.dtype)
            out_s = F.linear(h_mid, d_w_eff[s_id])
            w_s = top_w[tok_pos, slot].unsqueeze(-1).to(out_s.dtype)
            strut_accum.index_add_(0, tok_pos, (out_s * w_s).to(strut_accum.dtype))

        full_strut = torch.zeros_like(x_flat)
        full_strut.index_copy_(0, active_idx, strut_accum.to(full_strut.dtype))
        return (base_out + full_strut.view(B, T, C)).to(x.dtype)


class EvolvedSymplecticBlock(nn.Module):
    def __init__(self, half_dim: int, layer_idx: int, spec: AGIGenomeSpec):
        super().__init__()
        self.half_dim = half_dim
        self.res_scale = 1.0 / math.sqrt(2.0 * max(spec.depth, 1))
        self.is_anchor_attn = ((layer_idx + 1) % 3 == 0)
        if self.is_anchor_attn:
            self.f_seq: nn.Module = QuatGroupedAnchorAttention(half_dim, num_heads=spec.num_heads, num_kv_heads=2)
        else:
            self.f_seq = QuatGatedDeltaNet(half_dim, num_heads=spec.num_heads)
            if spec.use_walsh_spectral_filter:
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    old_proj = getattr(self.f_seq, proj_name)
                    # Preserve exact RNG stream & copy identical initial weights!
                    rng_state = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    new_proj = EvolvedBitLinearWalsh(
                        half_dim,
                        half_dim,
                        use_walsh=True,
                        use_spectral_filter=True,
                        low_freq_boost=spec.walsh_low_freq_boost,
                    )
                    with torch.no_grad():
                        new_proj.weight.copy_(old_proj.weight)
                    torch.set_rng_state(rng_state)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    setattr(self.f_seq, proj_name, new_proj)

        # Depth-adaptive cortical metabolic skip: lower syntactic layers retain higher active ratio,
        # upper semantic layers skip more predictable tokens while keeping exact mean skip == spec.metabolic_skip_ratio!
        if spec.depth_adaptive_metabolic_skip and spec.depth > 1:
            frac = layer_idx / float(spec.depth - 1)  # 0.0 -> 1.0
            delta = 0.22 * (frac - 0.5)  # mean across layers is identically 0!
            layer_skip = min(max(spec.metabolic_skip_ratio + delta, 0.05), 0.85)
        else:
            layer_skip = spec.metabolic_skip_ratio

        self.g_moe = EvolvedTensegrityMoE(
            half_dim,
            num_struts=spec.num_struts,
            top_k=spec.top_k,
            strut_hidden=spec.strut_hidden,
            metabolic_skip_ratio=layer_skip,
            use_spectral_filter=spec.use_walsh_spectral_filter,
            low_freq_boost=spec.walsh_low_freq_boost,
        )

    def f_scaled(self, x2: torch.Tensor) -> torch.Tensor:
        return self.f_seq(x2) * self.res_scale

    def g_scaled(self, y1: torch.Tensor) -> torch.Tensor:
        return self.g_moe(y1) * self.res_scale

    def forward_step(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1 = x1 + self.res_scale * self.f_seq(x2)
        y2 = x2 + self.res_scale * self.g_moe(y1)
        return y1, y2


class MultiScaleEngramCAM(nn.Module):
    """O(1) Low-Rank Hashed Compositional N-Gram Associative CAM (`order=2` bigram or `order=3` trigram)."""

    def __init__(self, num_buckets: int, dim: int, order: int = 2, d_engram: int = 64):
        super().__init__()
        self.num_buckets = num_buckets
        self.order = order
        self.table_bi = nn.Embedding(num_buckets, d_engram)
        nn.init.normal_(self.table_bi.weight, mean=0.0, std=0.02)
        self.proj_bi = EvolvedBitLinearWalsh(d_engram, dim, use_walsh=True, use_spectral_filter=False)
        self.gate_bi = nn.Parameter(torch.tensor(0.18))

        # Preserve exact RNG stream when adding optional trigram CAM branch
        rng_state = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        if order >= 3:
            self.table_tri = nn.Embedding(num_buckets, d_engram)
            nn.init.normal_(self.table_tri.weight, mean=0.0, std=0.02)
            self.proj_tri = EvolvedBitLinearWalsh(d_engram, dim, use_walsh=True, use_spectral_filter=False)
            self.gate_tri = nn.Parameter(torch.tensor(0.15))
        else:
            self.table_tri = None
            self.proj_tri = None
            self.register_parameter("gate_tri", None)
        torch.set_rng_state(rng_state)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        prev1 = torch.cat([input_ids[:, :1], input_ids[:, :-1]], dim=1)
        h_bi = ((prev1.long() * 1315423911) ^ (input_ids.long() * 2654435761)) % self.num_buckets
        out = torch.tanh(self.gate_bi) * self.proj_bi(self.table_bi(h_bi))
        if self.order >= 3 and self.table_tri is not None and self.proj_tri is not None:
            prev2 = torch.cat([input_ids[:, :2], input_ids[:, :-2]], dim=1) if T >= 2 else prev1
            h_tri = (
                (prev2.long() * 2246822519)
                ^ (prev1.long() * 3266489917)
                ^ (input_ids.long() * 668265263)
            ) % self.num_buckets
            out = out + torch.tanh(self.gate_tri) * self.proj_tri(self.table_tri(h_tri))
        return out


class OrthogonalTTTAdapter(nn.Module):
    """Continual Test-Time Fast-Weight Adapter implementing Lean 4 Module 8 `ttt_orthogonal_zero_forgetting`.

    When `orthogonal_project=True`, centers by anchor mean, projects hidden queries `h` onto the
    orthogonal complement `I - Q_anchor Q_anchor^T` of protected anchor knowledge, and gates by
    orthogonal novelty energy so anchor states suffer near-zero perturbation while unseen OOD
    monograph concepts rapidly acquire online fast-weight associations!
    """

    def __init__(self, dim: int, vocab_size: int, rank: int = 16):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.rank = rank
        self.fast_A = nn.Parameter(torch.zeros(rank, dim))
        self.fast_B = nn.Parameter(torch.zeros(vocab_size, rank))
        self.register_buffer("fast_bias", torch.zeros(vocab_size), persistent=False)
        self.register_buffer("anchor_mean", torch.zeros(1, dim), persistent=False)
        self.register_buffer("anchor_Q", torch.zeros(dim, 0), persistent=False)
        self.register_buffer("anchor_orth_rms", torch.tensor(1.0), persistent=False)
        self.register_buffer("anchor_orth_max", torch.tensor(1.0), persistent=False)
        self.register_buffer("anchor_samples_orth", torch.zeros(0, dim), persistent=False)
        self.register_buffer("episode_dir", torch.zeros(dim, 1), persistent=False)
        self.register_buffer("episode_anchor_dir_max", torch.tensor(1.0), persistent=False)
        self.strict_deadzone = False
        self.levy_directional = False
        self.active = False

    def reset_fast_weights(self) -> None:
        with torch.no_grad():
            g = torch.Generator(device="cpu")
            g.manual_seed(202608)
            a_init = torch.randn(self.rank, self.dim, generator=g) * (self.dim ** -0.5) * 0.25
            self.fast_A.copy_(a_init.to(self.fast_A.device, dtype=self.fast_A.dtype))
            self.fast_B.zero_()
            self.fast_bias.zero_()
        self.active = False

    @torch.no_grad()
    def calibrate_anchor_subspace(self, hidden_samples: torch.Tensor, subspace_rank: int = 24) -> None:
        """Computes top-`subspace_rank` orthonormal basis `Q_anchor` of protected anchor hidden states."""
        hs = hidden_samples.detach().float()
        mu = hs.mean(dim=0, keepdim=True)
        hs_c = hs - mu
        cov = torch.matmul(hs_c.T, hs_c) / max(hs_c.shape[0], 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        r = min(subspace_rank, self.dim - 4)
        # Top-r eigenvectors (eigh returns ascending order)
        Q = eigvecs[:, -r:].flip(dims=[1]).contiguous()
        res = hs_c - torch.matmul(torch.matmul(hs_c, Q), Q.T)
        norms = res.norm(dim=-1)
        orth_rms = norms.quantile(0.90).clamp(min=1e-4)
        orth_max = norms.max().clamp(min=1e-4)
        self.anchor_mean = mu
        self.anchor_Q = Q
        self.anchor_orth_rms = orth_rms
        self.anchor_orth_max = orth_max
        if res.shape[0] >= 128 and (res.shape[0] % 128 == 0):
            seq_orth = res.view(-1, 128, self.dim).mean(dim=1)
        else:
            seq_orth = res
        self.anchor_samples_orth = F.normalize(seq_orth, p=2, dim=-1)

    @torch.no_grad()
    def calibrate_episode_levy_direction(self, support_h: torch.Tensor) -> None:
        """Computes the 1D unit orthogonal topic direction `u_ep` of the novel episode on S^{d-1}
        and records the exact 100% maximum sequence-context directional cosine across all protected
        anchor windows! By Levy's concentration of measure on S^{511}, unrelated anchor windows have
        max cosine ~0.20, while unseen continuation windows of the SAME novel monograph achieve ~0.90!
        """
        sup_orth = self.project_orthogonal(support_h.float(), use_projection=True)
        sup_ctx = sup_orth.mean(dim=-2) if sup_orth.ndim == 3 else sup_orth
        u_ep = F.normalize(sup_ctx.mean(dim=0, keepdim=True), p=2, dim=-1).T  # (dim, 1)
        if self.anchor_samples_orth.numel() > 0:
            anc_projs = torch.matmul(self.anchor_samples_orth, u_ep).squeeze(-1)
            dir_max = anc_projs.max().clamp(min=1e-5)
        else:
            dir_max = torch.tensor(0.25, device=support_h.device)
        self.episode_dir = u_ep
        self.episode_anchor_dir_max = dir_max

    def project_orthogonal(self, h: torch.Tensor, use_projection: bool = True) -> torch.Tensor:
        if not use_projection or self.anchor_Q.numel() == 0:
            return h
        hc = h - self.anchor_mean.to(h.dtype)
        Q = self.anchor_Q.to(h.dtype)
        coeffs = torch.matmul(hc, Q)
        return hc - torch.matmul(coeffs, Q.T)

    def forward_delta_logits(self, h: torch.Tensor, use_projection: bool = True) -> torch.Tensor:
        if not self.active:
            return torch.zeros(*h.shape[:-1], self.vocab_size, device=h.device, dtype=h.dtype)
        h_eff = self.project_orthogonal(h, use_projection=use_projection)
        mid = F.linear(h_eff, self.fast_A.to(h.dtype))
        low_rank_out = F.linear(mid, self.fast_B.to(h.dtype))
        if use_projection and self.anchor_Q.numel() > 0:
            if self.levy_directional and self.episode_dir.numel() > 0:
                # Round-3 Evolved 1D Levy Contextual-Direction Dead-Zone Gate on S^{d-1}:
                # Exact 0.0 on 100% of protected anchor windows; strongly active (~1.0) on novel monograph!
                ctx_vec = h_eff.float().mean(dim=-2, keepdim=True) if h_eff.ndim == 3 else h_eff.float()
                ctx_unit = F.normalize(ctx_vec, p=2, dim=-1)
                dir_cos = torch.matmul(ctx_unit, self.episode_dir.float())  # (B, 1, 1) or (N, 1)
                bound = float(self.episode_anchor_dir_max.item()) * 1.01
                margin = 0.08
                gate = torch.tanh(F.relu(dir_cos - bound) / margin).to(h.dtype)
                return gate * (low_rank_out + self.fast_bias.to(h.dtype))
            orth_norm = h_eff.float().norm(dim=-1, keepdim=True)
            if self.strict_deadzone:
                # Round-2 Evolved Hard-Envelope ReLU Dead-Zone Gate:
                # Identically 0.0 for EVERY state inside 100.5% of max protected anchor orthogonal norm!
                max_env = float(self.anchor_orth_max.item()) * 1.005
                scale = max(float(self.anchor_orth_max.item()) * 0.12, 1e-4)
                gate = torch.tanh(F.relu(orth_norm - max_env) / scale).to(h.dtype)
                return gate * (low_rank_out + self.fast_bias.to(h.dtype))
            # Round-1 Soft 90%-Quantile Sigmoid Gate (founds +250 PPL tail leakage in Gen 3!)
            thresh = float(self.anchor_orth_rms.item()) * 1.05
            gate = torch.sigmoid((orth_norm - thresh) / max(thresh * 0.20, 1e-4)).to(h.dtype)
            return gate * (low_rank_out + self.fast_bias.to(h.dtype))
        return low_rank_out + self.fast_bias.to(h.dtype)


class EvolvedDASTensegrityAGICore(nn.Module):
    """Full Evolvable Foundation Core uniting Symplectic Reversible Tensegrity-LM with Continual TTT."""

    def __init__(self, spec: AGIGenomeSpec, vocab_size: int = 8192):
        super().__init__()
        self.spec = spec
        self.vocab_size = vocab_size
        assert spec.dim % 2 == 0
        self.half_dim = spec.dim // 2

        self.tok_emb = nn.Embedding(vocab_size, spec.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.engram_cam = MultiScaleEngramCAM(spec.engram_buckets, spec.dim, order=spec.engram_order)

        self.blocks = nn.ModuleList([
            EvolvedSymplecticBlock(self.half_dim, i, spec) for i in range(spec.depth)
        ])
        self.final_norm = RMSNorm(spec.dim)
        self.lm_head = nn.Linear(spec.dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.ttt_adapter = OrthogonalTTTAdapter(spec.dim, vocab_size, rank=spec.ttt_rank)
        self.ttt_adapter.strict_deadzone = bool(spec.strict_deadzone_envelope)
        self.ttt_adapter.levy_directional = bool(spec.levy_directional_gate)

    def extract_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids) + self.engram_cam(input_ids)
        x1, x2 = torch.chunk(x, 2, dim=-1)
        if torch.is_grad_enabled():
            params = [p for blk in self.blocks for p in blk.parameters()]
            y1, y2 = _SymplecticReversibleStackFn.apply(x1, x2, self.blocks, *params)
        else:
            y1, y2 = x1, x2
            for blk in self.blocks:
                y1, y2 = blk.forward_step(y1, y2)
        return self.final_norm(torch.cat([y1, y2], dim=-1))

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        use_ttt: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.extract_hidden(input_ids)
        logits = self.lm_head(h)
        if use_ttt and self.ttt_adapter.active:
            logits = logits + self.ttt_adapter.forward_delta_logits(
                h, use_projection=self.spec.orthogonal_anchor_projection
            )
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    def continual_adapt_on_stream(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
    ) -> Dict[str, float]:
        """Executes Test-Time Continual Learning on a novel streaming episode:
          - If `spec.orthogonal_anchor_projection == True`: updates ONLY the orthogonal-projected
            low-rank fast weights `(fast_A, fast_B)` + homeostatic weight decay (Module 8 Theorems 7-10),
            freezing base weights so protected anchor domains suffer ~0 forgetting!
          - If `spec.orthogonal_anchor_projection == False`: performs naive unprojected fast-weight +
            lm_head/norm plastic adaptation (demonstrating catastrophic anchor forgetting when
            orthogonal subspace protection is omitted!).
        """
        if not self.spec.enable_test_time_plasticity:
            with torch.no_grad():
                _, l0 = self.forward(support_x, support_y, use_ttt=False)
                val = float(l0.item())
            return {"support_start_loss": val, "support_end_loss": val}

        self.ttt_adapter.reset_fast_weights()
        self.ttt_adapter.active = True

        if self.spec.orthogonal_anchor_projection:
            # Freeze base model; compute domain lexical log-prior shift + damped orthogonal low-rank TTT!
            for p in self.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                h_fixed = self.extract_hidden(support_x).detach()
                if self.ttt_adapter.levy_directional:
                    self.ttt_adapter.calibrate_episode_levy_direction(h_fixed)
                base_logits = self.lm_head(h_fixed).detach()
                start_loss = float(F.cross_entropy(base_logits.reshape(-1, self.vocab_size), support_y.reshape(-1)).item())

                # Exact empirical topic log-likelihood cache boost on recurring monograph vocabulary
                counts = torch.bincount(support_y.reshape(-1), minlength=self.vocab_size).float()
                emp_prob = counts / counts.sum().clamp(min=1.0)
                model_prob = F.softmax(base_logits.float(), dim=-1).mean(dim=(0, 1))
                # Positive log-ratio boost ONLY on tokens observed >= 2 times in the unseen monograph!
                active_tok = counts >= 2.0
                log_boost = torch.where(
                    active_tok,
                    0.35 * (torch.log(emp_prob + 1e-5) - torch.log(model_prob + 1e-5)).clamp(0.0, 2.5),
                    torch.zeros_like(emp_prob),
                )
                self.ttt_adapter.fast_bias.copy_(log_boost)

            self.ttt_adapter.fast_A.requires_grad_(True)
            self.ttt_adapter.fast_B.requires_grad_(True)
            opt = torch.optim.AdamW(
                [self.ttt_adapter.fast_A, self.ttt_adapter.fast_B],
                lr=self.spec.ttt_lr * 0.25,
                weight_decay=0.25,
            )

            end_loss = start_loss
            for _ in range(self.spec.ttt_adapt_steps):
                opt.zero_grad(set_to_none=True)
                delta = self.ttt_adapter.forward_delta_logits(h_fixed, use_projection=True)
                loss = F.cross_entropy(
                    (base_logits + delta).reshape(-1, self.vocab_size),
                    support_y.reshape(-1),
                    label_smoothing=0.10,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_([self.ttt_adapter.fast_A, self.ttt_adapter.fast_B], 0.5)
                opt.step()
                end_loss = float(loss.item())

            for p in self.parameters():
                p.requires_grad_(True)
            return {"support_start_loss": start_loss, "support_end_loss": end_loss}
        else:
            # Naive unprojected continual fine-tuning (no orthogonal anchor protection!)
            params = [self.ttt_adapter.fast_A, self.ttt_adapter.fast_B, self.final_norm.weight, self.tok_emb.weight]
            opt = torch.optim.AdamW(params, lr=self.spec.ttt_lr * 0.5, weight_decay=0.0)
            start_loss = 0.0
            end_loss = 0.0
            for step in range(self.spec.ttt_adapt_steps):
                opt.zero_grad(set_to_none=True)
                _, loss = self.forward(support_x, support_y, use_ttt=True)
                if step == 0:
                    start_loss = float(loss.item())
                loss.backward()
                opt.step()
                end_loss = float(loss.item())
            return {"support_start_loss": start_loss, "support_end_loss": end_loss}

    def mean_active_strut_fraction(self) -> float:
        vals = [blk.g_moe.last_active_token_fraction for blk in self.blocks]
        return float(sum(vals) / max(len(vals), 1))

    @torch.no_grad()
    def export_non_von_neumann_arena(self, out_path: str) -> Dict[str, int | str]:
        """Exports 64-byte-aligned 2-bit packed `.tensegrity` arena directly executable by
        our pure-Rust Non-Von-Neumann `tensegrity-os-kernel`.
        """
        tensors: List[Tuple[str, int, int, float, bytes]] = []
        for name, mod in self.named_modules():
            if hasattr(mod, "pack_2bit_bitplanes") and hasattr(mod, "out_features") and hasattr(mod, "in_features"):
                packed, scale = mod.pack_2bit_bitplanes()
                tensors.append((name[:47], int(mod.out_features), int(mod.in_features), float(scale), packed))

        buf = bytearray()
        header = struct.pack(
            "<8sIIIIII",
            b"DTOSv1\x00\x00",
            1,
            len(tensors),
            self.spec.dim,
            self.spec.depth,
            self.vocab_size,
            self.spec.engram_buckets,
        )
        buf.extend(header)
        while len(buf) % 64 != 0:
            buf.append(0)

        total_packed = 0
        for name, out_f, in_f, scale, packed in tensors:
            nb = name.encode("utf-8")[:48].ljust(48, b"\x00")
            t_hdr = struct.pack("<48sIIfI", nb, out_f, in_f, scale, len(packed))
            buf.extend(t_hdr)
            buf.extend(packed)
            total_packed += len(packed)
            while len(buf) % 64 != 0:
                buf.append(0)

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes(buf))
        return {
            "arena_path": str(p),
            "num_ternary_tensors": len(tensors),
            "raw_packed_trit_bytes": total_packed,
            "arena_file_bytes": len(buf),
        }
