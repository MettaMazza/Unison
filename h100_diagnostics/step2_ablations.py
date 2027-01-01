#!/usr/bin/env python3
"""
Step 2 — Fast 1-Variable-at-a-Time Component Ablation Suite vs CONTROL_FP32.

STRICT LABELING:
  Every arm here runs in PyTorch/CUDA (BF16/FP32) strictly as a DIAGNOSTIC ABLATION
  to isolate the exact BPB cost (or gain) of EACH Unison v2.1 SFT constraint on the
  EXACT SAME 94,371,840 matched clean-room tokens (first 720 steps = half of seg_01..45,
  where Step 1 already showed a +0.100 prose / +0.112 conv BPB gap vs Unison seg_22/23).
  NEVER claim these diagnostic ablation runs as SFT-pure unsigned-integer models!

Baseline A0 (already measured in Step 1 at step 720/1440 = 94,371,840 tokens):
  CONTROL_FP32: clean=1.411798 | prose=1.368733 | conv=1.432469 | fact_swap=40/80
  UNISON_seg22/23 (94.37M interp): clean=1.4959 | prose=1.4705 | conv=1.5460
  Gap to explain at 94.37M: +0.1018 prose BPB | +0.1135 conv BPB | +0.0841 clean BPB

Single-variable arms (each changes EXACTLY ONE component vs A0):
  - A1 : Windowed rollback (8 steps, 256-seq disjoint sel) + coarse power-of-2 step k*
         (lr = 2^{-(k+10)}, k_init=1, k_min=1, k_widen_streak=4) vs smooth cosine LR.
  - A2 : Unison opt_mode=3 unsigned L2-RMS Adam (k1=3, k2=5, wd_off=4, s_1=|g_1|,
         m_1=g_1/8, unit-bounded D = -m/max(s,|m|), zero eps, no grad clip) vs AdamW.
  - A3 : Unison nonlinearities & attention (foldSwiGLU, psiF base-2 softmax, QK-RMSNorm,
         exact Lean rational-pi D4 phase table phase_T512_dh64.u64, score scale 1/4,
         fixed_gf=1, psiF output cross-entropy) vs SiLU / exp-softmax / RoPE.
  - A4 : Unison pos16=5 14-bit midpoint-offset block quantization (POS16_W=13: per-row
         forward, per-row/per-tensor dX, per-tensor dW except dWd & lm_head, exact attn)
         vs exact FP32/BF16 matmuls.
  - A1b: Unison arch_mode=3 Parseval O(1) init + /sqrt(d) linear scaling + zero_init_proj=1
         + step_policy=8 relative per-tensor LR ratios (with smooth cosine LR) vs standard
         Llama init + uniform AdamW LR.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse exact verified tokenizer, doc_iso, dataset loader, and evaluators from Step 1
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import step1_control_fp32 as s1

A0_REF_94M = {
    "tokens": 94_371_840,
    "clean_val_bpb": 1.411798,
    "found_v3_val_bpb": 1.368733,
    "conv_val_bpb": 1.432469,
    "fact_swap": "40/80 (0/20 all4)",
}
A0_REF_47M = {
    "tokens": 47_185_920,
    "clean_val_bpb": 1.551543,
    "found_v3_val_bpb": 1.524877,
    "conv_val_bpb": 1.588379,
}
UNISON_REF_94M = {
    "tokens": 94_371_840,
    "clean_val_bpb": 1.495897,   # midpoint of seg_22 (92.27M: 1.498164) & seg_23 (96.47M: 1.493630)
    "found_v3_val_bpb": 1.470534,  # midpoint of seg_22 (1.472143) & seg_23 (1.468924)
    "conv_val_bpb": 1.545969,    # midpoint of seg_22 (1.547979) & seg_23 (1.543959)
}


# ---------------------------------------------------------------------------
# Exact Lean D4 Rational-Pi Phase Table Loader (phase_T512_dh64.u64)
# ---------------------------------------------------------------------------
def load_lean_d4_phase(path: Path, T: int, dh: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    raw = path.read_bytes()
    P = dh // 2
    expected = T * P * 2
    words = np.frombuffer(raw, dtype=np.uint64)
    assert len(words) == expected, f"Phase table size {len(words)} != expected {expected}"
    sign = np.where((words >> np.uint64(63)) != 0, -1.0, 1.0)
    mag = (words & np.uint64((1 << 63) - 1)).astype(np.float64) / float(1 << 24)
    vals = (sign * mag).astype(np.float32).reshape(T, P, 2)
    cos_t = torch.from_numpy(vals[:, :, 0].copy()).to(device)
    sin_t = torch.from_numpy(vals[:, :, 1].copy()).to(device)
    return cos_t, sin_t


# ---------------------------------------------------------------------------
# Exact Lean Unison v2.1 Nonlinearities (`psiF`, `foldSigmoid`, `foldSwiGLU`)
# ---------------------------------------------------------------------------
def psi_f(delta: torch.Tensor) -> torch.Tensor:
    """Exact UnisonV2.Core.FoldPartition.psiF: 2^{-q} * 3 / (3 + 2r + r^2).
    C^1 continuous across integer boundaries; PyTorch autograd reproduces exact
    Lean `rhoDyadicMag` derivative `-psiF(delta) * 2(1+r)/(3+2r+r^2)` everywhere."""
    d = delta.clamp(min=0.0, max=40.0)
    q = torch.floor(d).detach()
    r = d - q
    return torch.exp2(-q) * (3.0 / (3.0 + 2.0 * r + r * r))


def fold_sigmoid(g: torch.Tensor) -> torch.Tensor:
    """Exact UnisonV2.Core.Block.foldSigmoidMagQ: 1/(1+psiF(g)) for g>=0, psiF(|g|)/(1+psiF(|g|)) for g<0."""
    gf = g.float()
    p = psi_f(gf.abs())
    inv = 1.0 / (1.0 + p)
    return torch.where(gf >= 0.0, inv, p * inv)


def fold_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact Unison v2.1 Fold-SwiGLU: (g * sigma_2(g)) * u."""
    return (g.float() * fold_sigmoid(g) * u.float()).to(g.dtype)


def psi_f_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Exact Unison v2.1 base-2 psiF softmax negative log-likelihood in nats."""
    z = logits.float()
    m = z.amax(dim=-1, keepdim=True)
    w = psi_f(m - z)
    Z = w.sum(dim=-1).clamp_min(1e-30)
    tgt_w = w.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).clamp_min(1e-30)
    loss = torch.log(Z) - torch.log(tgt_w)
    if reduction == "none":
        return loss
    return loss.mean()


# ---------------------------------------------------------------------------
# Arm A3 Model: Unison Nonlinearities + psiF Attention + QK-RMSNorm + D4 + fixed_gf
# ---------------------------------------------------------------------------
class UnisonArchBlock(nn.Module):
    def __init__(self, d: int, H: int, d_ffn: int):
        super().__init__()
        self.H = H
        self.dh = d // H
        self.n1 = s1.RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = s1.RMSNorm(d)
        self.wg = nn.Linear(d, d_ffn, bias=False)
        self.wu = nn.Linear(d, d_ffn, bias=False)
        self.wd = nn.Linear(d_ffn, d, bias=False)

    @staticmethod
    def _unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.wk(h).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.wv(h).view(B, T, self.H, self.dh).transpose(1, 2)
        # Exact Unison v2.1: per-head unit QK-RMSNorm -> D4 rational-pi phase rotation
        q = s1.apply_rope(self._unit_rms_norm(q), cos, sin)
        k = s1.apply_rope(self._unit_rms_norm(k), cos, sin)
        # Exact Unison v2.1: score_shift=2 (scale 1/4 for dh=64) + psiF base-2 softmax
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * 0.25
        neg_inf = torch.finfo(scores.dtype).min
        masked = scores.masked_fill(~attn_mask, neg_inf)
        m = masked.amax(dim=-1, keepdim=True)
        w = torch.where(attn_mask, psi_f(m - scores), torch.zeros_like(scores))
        probs = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        o = torch.matmul(probs.to(v.dtype), v)
        o = o.transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.wo(o)
        h2 = self.n2(x)
        x = x + self.wd(fold_swiglu(self.wg(h2), self.wu(h2)))
        return x


class UnisonArchLM(nn.Module):
    def __init__(self, V: int = 2729, d: int = 1024, L: int = 12, H: int = 16, d_ffn: int = 2048, T: int = 512):
        super().__init__()
        self.V, self.d, self.L, self.H, self.d_ffn, self.T = V, d, L, H, d_ffn, T
        self.embed = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([UnisonArchBlock(d, H, d_ffn) for _ in range(L)])
        self.nf = s1.RMSNorm(d)
        self.nf.weight.requires_grad_(False)  # Exact Unison v2.1 fixed_gf=1
        self.lm_head = nn.Linear(d, V, bias=False)
        self.apply(s1.ControlLlamaLM._init_weights)
        for b in self.blocks:
            nn.init.normal_(b.wo.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * L))
            nn.init.normal_(b.wd.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * L))

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_iso: bool = True) -> torch.Tensor:
        x = self.embed(tokens)
        attn_mask = s1.build_doc_iso_mask(tokens) if doc_iso else None
        for blk in self.blocks:
            if attn_mask is not None:
                x = blk(x, cos, sin, attn_mask)
            else:
                B, T, _ = x.shape
                cm = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool)).view(1, 1, T, T)
                x = blk(x, cos, sin, cm)
        return self.lm_head(self.nf(x))


# ---------------------------------------------------------------------------
# Arm A4 Model: Exact `pos16=5` 14-Bit Midpoint-Offset Block Quantization
# ---------------------------------------------------------------------------
def _pos16_quant_row_impl(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    safe = amax.clamp_min(5.960464477539063e-08)  # 2^-24
    step = torch.exp2(torch.floor(torch.log2(safe)) - 12.0)
    q = torch.round(xf / step).clamp(-8191.0, 8191.0)
    return torch.where(amax > 0.0, q * step, torch.zeros_like(xf)).to(x.dtype)


def _pos16_quant_tensor_impl(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax()
    safe = amax.clamp_min(5.960464477539063e-08)  # 2^-24
    step = torch.exp2(torch.floor(torch.log2(safe)) - 12.0)
    q = torch.round(xf / step).clamp(-8191.0, 8191.0)
    return torch.where(amax > 0.0, q * step, torch.zeros_like(xf)).to(x.dtype)


_POS16_ROW_FN = _pos16_quant_row_impl
_POS16_TENSOR_FN = _pos16_quant_tensor_impl


def init_pos16_kernels(device: torch.device, do_compile: bool) -> None:
    global _POS16_ROW_FN, _POS16_TENSOR_FN
    if do_compile and device.type == "cuda":
        _POS16_ROW_FN = torch.compile(_pos16_quant_row_impl)
        _POS16_TENSOR_FN = torch.compile(_pos16_quant_tensor_impl)
    else:
        _POS16_ROW_FN = _pos16_quant_row_impl
        _POS16_TENSOR_FN = _pos16_quant_tensor_impl


def pos16_quant(x: torch.Tensor, per_row: bool) -> torch.Tensor:
    """Exact Unison PositiveU16 (POS16_W=13, POS16_H=8192) block quantization:
    step = 2^{floor(log2(max_abs)) - 12}, quantized integer in [-8191, +8191]."""
    xd = x.detach()
    return _POS16_ROW_FN(xd) if per_row else _POS16_TENSOR_FN(xd)


class Pos16LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, mode: str) -> torch.Tensor:
        # Forward: per-row pos16 on both X and W (matches pos16 >= 4 in unison_cuda.cu)
        compute_dtype = x.dtype
        qx = pos16_quant(x, per_row=True).to(compute_dtype)
        qw = pos16_quant(w, per_row=True).to(compute_dtype)
        ctx.save_for_backward(x, w)
        ctx.mode = mode
        return F.linear(qx, qw)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w = ctx.saved_tensors
        mode = ctx.mode
        compute_dtype = grad_out.dtype
        x2 = x.reshape(-1, x.shape[-1]).to(compute_dtype)
        w_c = w.to(compute_dtype)
        dy2 = grad_out.reshape(-1, grad_out.shape[-1])
        if mode == "lm_head":
            # Exact B=24 backward on lm_head (unison_cuda.cu lines 1179-1180)
            dx = torch.matmul(dy2, w_c).reshape_as(x).to(x.dtype)
            dw = torch.matmul(dy2.transpose(0, 1), x2).to(w.dtype)
            return dx, dw, None
        # dX: per-row dY @ per-tensor W (launch_pos16_pack_rows + launch_pos16_pack_trans)
        qdy_r = pos16_quant(dy2, per_row=True).to(compute_dtype)
        qw_t = pos16_quant(w_c, per_row=False).to(compute_dtype)
        dx = torch.matmul(qdy_r, qw_t).reshape_as(x).to(x.dtype)
        if mode == "wd":
            # Exact B=24 dW on FFN down_proj (use_pos16 >= 2, unison_cuda.cu line 1243)
            dw = torch.matmul(dy2.transpose(0, 1), x2).to(w.dtype)
        else:
            # Per-tensor dY^T @ per-tensor X (launch_pos16_pack_trans, unison_cuda.cu line 865)
            qdy_t = pos16_quant(dy2, per_row=False).to(compute_dtype)
            qx_t = pos16_quant(x2, per_row=False).to(compute_dtype)
            dw = torch.matmul(qdy_t.transpose(0, 1), qx_t).to(w.dtype)
        return dx, dw, None


class Pos16Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int, mode: str = "std"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.mode = mode
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return Pos16LinearFn.apply(x, self.weight, self.mode)


class Pos16LlamaBlock(nn.Module):
    def __init__(self, d: int, H: int, d_ffn: int):
        super().__init__()
        self.H = H
        self.dh = d // H
        self.n1 = s1.RMSNorm(d)
        self.wq = Pos16Linear(d, d, "std")
        self.wk = Pos16Linear(d, d, "std")
        self.wv = Pos16Linear(d, d, "std")
        self.wo = Pos16Linear(d, d, "std")
        self.n2 = s1.RMSNorm(d)
        self.wg = Pos16Linear(d, d_ffn, "std")
        self.wu = Pos16Linear(d, d_ffn, "std")
        self.wd = Pos16Linear(d_ffn, d, "wd")

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.wk(h).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.wv(h).view(B, T, self.H, self.dh).transpose(1, 2)
        q = s1.apply_rope(q, cos, sin)
        k = s1.apply_rope(k, cos, sin)
        # Exact attention (pos16=5 keeps attention exact B=24!)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.wo(o)
        h2 = self.n2(x)
        x = x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))
        return x


class Pos16LlamaLM(nn.Module):
    def __init__(self, V: int = 2729, d: int = 1024, L: int = 12, H: int = 16, d_ffn: int = 2048, T: int = 512):
        super().__init__()
        self.V, self.d, self.L, self.H, self.d_ffn, self.T = V, d, L, H, d_ffn, T
        self.embed = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([Pos16LlamaBlock(d, H, d_ffn) for _ in range(L)])
        self.nf = s1.RMSNorm(d)
        self.lm_head = Pos16Linear(d, V, "lm_head")
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.wo.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * L))
            nn.init.normal_(b.wd.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * L))

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_iso: bool = True) -> torch.Tensor:
        x = self.embed(tokens)
        attn_mask = s1.build_doc_iso_mask(tokens) if doc_iso else None
        for blk in self.blocks:
            if attn_mask is not None:
                x = blk(x, cos, sin, attn_mask)
            else:
                B, T, _ = x.shape
                cm = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool)).view(1, 1, T, T)
                x = blk(x, cos, sin, cm)
        return self.lm_head(self.nf(x))


# ---------------------------------------------------------------------------
# Arm A1b Model: Exact Unison `arch_mode=3` Parseval O(1) Scaling + zero_init_proj
# ---------------------------------------------------------------------------
class ParsevalLlamaBlock(nn.Module):
    def __init__(self, d: int, H: int, d_ffn: int):
        super().__init__()
        self.H = H
        self.dh = d // H
        self.s_d = 1.0 / 32.0   # 2^{-half_depth_shift(1024)} = 2^-5
        self.s_df = 1.0 / 64.0  # 2^{-half_depth_shift(2048)} = 2^-6
        self.n1 = s1.RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = s1.RMSNorm(d)
        self.wg = nn.Linear(d, d_ffn, bias=False)
        self.wu = nn.Linear(d, d_ffn, bias=False)
        self.wd = nn.Linear(d_ffn, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        h = self.n1(x)
        q = (self.wq(h) * self.s_d).view(B, T, self.H, self.dh).transpose(1, 2)
        k = (self.wk(h) * self.s_d).view(B, T, self.H, self.dh).transpose(1, 2)
        v = (self.wv(h) * self.s_d).view(B, T, self.H, self.dh).transpose(1, 2)
        q = s1.apply_rope(q, cos, sin)
        k = s1.apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.wo(o) * self.s_d
        h2 = self.n2(x)
        x = x + self.wd(F.silu(self.wg(h2) * self.s_d) * (self.wu(h2) * self.s_d)) * self.s_df
        return x


class ParsevalLlamaLM(nn.Module):
    """Exact Unison arch_mode=3 forward scaling + O(1) Rademacher init + zero_init_proj=1."""
    def __init__(self, V: int = 2729, d: int = 1024, L: int = 12, H: int = 16, d_ffn: int = 2048, T: int = 512):
        super().__init__()
        self.V, self.d, self.L, self.H, self.d_ffn, self.T = V, d, L, H, d_ffn, T
        self.s_d = 1.0 / 32.0
        self.embed = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([ParsevalLlamaBlock(d, H, d_ffn) for _ in range(L)])
        self.nf = s1.RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        # O(1) ±1 init matching WHT init magnitude, zero_init_proj=1 on wo/wd/lm_head
        with torch.no_grad():
            self.embed.weight.copy_(torch.randint(0, 2, self.embed.weight.shape).float() * 2.0 - 1.0)
            self.lm_head.weight.zero_()
            for b in self.blocks:
                for m in (b.wq, b.wk, b.wv, b.wg, b.wu):
                    m.weight.copy_(torch.randint(0, 2, m.weight.shape).float() * 2.0 - 1.0)
                b.wo.weight.zero_()
                b.wd.weight.zero_()

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_iso: bool = True) -> torch.Tensor:
        x = self.embed(tokens)
        attn_mask = s1.build_doc_iso_mask(tokens) if doc_iso else None
        for blk in self.blocks:
            if attn_mask is not None:
                x = blk(x, cos, sin, attn_mask)
            else:
                B, T, _ = x.shape
                cm = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool)).view(1, 1, T, T)
                x = blk(x, cos, sin, cm)
        return self.lm_head(self.nf(x)) * self.s_d


# ---------------------------------------------------------------------------
# Arm A2 Optimizer: Exact Unison `opt_mode=3` Unsigned L2-RMS Adam
# ---------------------------------------------------------------------------
class UnisonOptMode3:
    """Exact Unison v2.1 `opt_mode=3` (`prod_l1_ema_dir` + `prod_apply_dyadic_step`):
      k1=3 (beta1=7/8), k2=5 (beta2=31/32), wd_off=4 (lambda=1/16 on 2D matrices),
      first-active s_1=|g_1|, m_1=g_1/8 (no bias correction), absent-grad freezes s,
      unit-bounded direction D = -m / max(s, |m|), zero eps, no global grad clip."""
    def __init__(self, param_groups: list[dict], k1: int = 3, k2: int = 5, wd_off: int = 4):
        self.param_groups = param_groups
        self.a1 = 1.0 / float(1 << k1)
        self.b1 = 1.0 - self.a1
        self.a2 = 1.0 / float(1 << k2)
        self.b2 = 1.0 - self.a2
        self.wd_scale = (1.0 / float(1 << wd_off)) if wd_off > 0 else 0.0
        self.state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        for pg in self.param_groups:
            for p in pg["params"]:
                self.state[p] = {
                    "m": torch.zeros_like(p, dtype=torch.float32),
                    "s": torch.zeros_like(p, dtype=torch.float32),
                }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        a1, b1, a2, b2 = self.a1, self.b1, self.a2, self.b2
        for pg in self.param_groups:
            lr = float(pg["lr"])
            has_wd = bool(pg.get("has_wd", False))
            for p in pg["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                m = st["m"]
                s = st["s"]

                active = g != 0.0
                first = active & (s == 0.0)
                subseq = active & (s != 0.0)

                s_new = torch.where(
                    first,
                    g.abs(),
                    torch.where(subseq, torch.sqrt(b2 * s * s + a2 * g * g), s),
                )
                m_new = torch.where(
                    first,
                    a1 * g,
                    torch.where(subseq, b1 * m + a1 * g, b1 * m),
                )
                s.copy_(s_new)
                m.copy_(m_new)

                present = m_new != 0.0
                denom = torch.maximum(s_new, m_new.abs()).clamp_min(1e-30)
                d_step = torch.where(present, -m_new / denom, torch.zeros_like(m_new))

                pf = p.float()
                if has_wd and self.wd_scale > 0.0:
                    dec = 1.0 - lr * self.wd_scale
                    pf = torch.where(present, pf * dec + lr * d_step, pf)
                else:
                    pf = torch.where(present, pf + lr * d_step, pf)
                p.copy_(pf.to(p.dtype))


# ---------------------------------------------------------------------------
# Evaluation Wrappers supporting both standard CE and A3 psiF CE
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_bpb_arm(model: nn.Module, cos: torch.Tensor, sin: torch.Tensor,
                 u32_path: Path, skip: int, count: int, target_bytes: int,
                 device: torch.device, use_psif: bool = False, batch_size: int = 16) -> dict:
    raw = u32_path.read_bytes()
    ids = np.frombuffer(raw, dtype=np.uint32).astype(np.int64)
    T = model.T
    n_seqs = (len(ids) - 1) // T
    total_nats = 0.0
    seen = 0
    model.eval()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for s0 in range(0, n_seqs, batch_size):
            s1 = min(n_seqs, s0 + batch_size)
            xs = np.stack([ids[s * T : (s + 1) * T] for s in range(s0, s1)], axis=0)
            ys = np.stack([ids[s * T + 1 : (s + 1) * T + 1] for s in range(s0, s1)], axis=0)
            xt = torch.from_numpy(xs).to(device)
            yt = torch.from_numpy(ys).to(device)
            logits = model(xt, cos, sin, doc_iso=True).float()
            if use_psif:
                losses = psi_f_cross_entropy(logits.view(-1, model.V), yt.view(-1), reduction="none").cpu().numpy()
            else:
                losses = F.cross_entropy(logits.view(-1, model.V), yt.view(-1), reduction="none").cpu().numpy()
            base_idx = s0 * T
            for j, lv in enumerate(losses):
                idx = base_idx + j
                if idx >= skip and (idx - skip) < count:
                    total_nats += float(lv)
                    seen += 1
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    assert seen == count, f"Seen {seen} != expected {count}"
    bpb = total_nats / (math.log(2.0) * target_bytes)
    return {"tokens": count, "target_bytes": target_bytes, "nats_per_tok": round(total_nats / count, 6), "bpb": round(bpb, 6)}


@torch.no_grad()
def eval_fact_swap_arm(model: nn.Module, cos: torch.Tensor, sin: torch.Tensor,
                       tok: s1.MDLTokenizer, paired_psv: Path, device: torch.device,
                       use_psif: bool = False) -> dict:
    if not use_psif:
        return s1.eval_fact_swap(model, cos, sin, tok, paired_psv, device)
    import csv
    groups = list(csv.DictReader(paired_psv.read_text(encoding="utf-8").splitlines(), delimiter="|"))
    rows = []
    T = model.T
    for g in groups:
        x, y = g["x"], g["y"]
        answers = [g["answer"].format(z=t) for t in (x, y)]
        histories = [g["history"].format(x=a, y=b) for a, b in ((x, y), (y, x))]
        for swap, opening in enumerate(histories):
            for inverse, question in enumerate([g["ask_x"], g["ask_y"]]):
                ctx = [(g["speaker"], opening), ("Unison", g["bridge"]), (g["speaker"], question)]
                prefix = tuple(s1.encode_chat(tok, ctx))
                first = len(prefix)
                for cand, ans in enumerate(answers):
                    target = tuple(tok.encode_text(ans))
                    complete = prefix + target + (s1.FRAME_EOS,)
                    rows.append({
                        "correct": cand == (swap ^ inverse),
                        "first": first,
                        "n": len(target) + 1,
                        "tokens": list(complete) + [0] * (T - len(complete)),
                    })
    model.eval()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    scores: list[float] = []
    try:
        for b0 in range(0, len(rows), 16):
            batch = rows[b0 : b0 + 16]
            xs = np.array([r["tokens"] for r in batch], dtype=np.int64)
            ys = np.zeros_like(xs)
            ys[:, :-1] = xs[:, 1:]
            xt = torch.from_numpy(xs).to(device)
            yt = torch.from_numpy(ys).to(device)
            logits = model(xt, cos, sin, doc_iso=True).float()
            losses = psi_f_cross_entropy(logits.view(-1, model.V), yt.view(-1), reduction="none").view(len(batch), T).cpu().numpy()
            for bi, r in enumerate(batch):
                f0, nn_tok = r["first"] - 1, r["n"]
                scores.append(float(losses[bi, f0 : f0 + nn_tok].sum()))
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    correct = all_four = 0
    for i in range(0, 160, 8):
        decs = []
        for j in range(i, i + 8, 2):
            a, b = (j, j + 1) if rows[j]["correct"] else (j + 1, j)
            ok = scores[a] < scores[b]
            if ok:
                correct += 1
            decs.append(ok)
        if all(decs):
            all_four += 1
    return {"individual_correct": correct, "individual_total": 80, "all_four_correct": all_four, "scenarios_total": 20}


@torch.no_grad()
def eval_sel_batch(model: nn.Module, cos: torch.Tensor, sin: torch.Tensor,
                   sel_seqs: np.ndarray, device: torch.device, micro_batch: int = 32) -> float:
    model.eval()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    tot = 0.0
    n_b = 0
    try:
        for i in range(0, len(sel_seqs), micro_batch):
            bnp = sel_seqs[i : i + micro_batch].astype(np.int64)
            xt = torch.from_numpy(bnp[:, :512]).to(device, non_blocking=True)
            yt = torch.from_numpy(bnp[:, 1:513]).to(device, non_blocking=True)
            logits = model(xt, cos, sin, doc_iso=True).float()
            tot += float(F.cross_entropy(logits.view(-1, model.V), yt.view(-1)).item())
            n_b += 1
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return tot / max(1, n_b)


def snapshot_model_and_opt(model: nn.Module, opt: torch.optim.Optimizer) -> tuple[list[torch.Tensor], dict]:
    w_snap = [p.detach().cpu().clone() for p in model.parameters()]
    st_snap = {}
    for p, st in opt.state.items():
        st_snap[id(p)] = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in st.items()}
    return w_snap, st_snap


@torch.no_grad()
def restore_model_and_opt(model: nn.Module, opt: torch.optim.Optimizer, w_snap: list[torch.Tensor], st_snap: dict) -> None:
    for p, s in zip(model.parameters(), w_snap):
        p.copy_(s.to(p.device, non_blocking=True))
    if not st_snap:
        opt.state.clear()
        return
    for p in list(opt.state.keys()):
        if id(p) not in st_snap:
            del opt.state[p]
            continue
        st = opt.state[p]
        saved = st_snap[id(p)]
        for k, v in saved.items():
            if torch.is_tensor(v) and k in st and torch.is_tensor(st[k]):
                st[k].copy_(v.to(st[k].device, non_blocking=True))
            else:
                st[k] = copy.deepcopy(v)


# ---------------------------------------------------------------------------
# Run One Isolated Ablation Arm
# ---------------------------------------------------------------------------
def run_arm(arm: str, train_seqs: np.ndarray, eval_ctx: dict, args: argparse.Namespace, device: torch.device) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\n==================== STARTING ARM {arm} ====================", flush=True)
    use_psif = (arm == "A3")
    if arm == "A3":
        model = UnisonArchLM(V=2729, d=1024, L=12, H=16, d_ffn=2048, T=512).to(device)
        cos, sin = load_lean_d4_phase(args.phase_table, model.T, model.d // model.H, device)
    elif arm == "A4":
        init_pos16_kernels(device, args.compile == 1)
        model = Pos16LlamaLM(V=2729, d=1024, L=12, H=16, d_ffn=2048, T=512).to(device)
        cos, sin = s1.precompute_rope(model.T, model.d // model.H, device=device)
    elif arm == "A1b":
        model = ParsevalLlamaLM(V=2729, d=1024, L=12, H=16, d_ffn=2048, T=512).to(device)
        cos, sin = s1.precompute_rope(model.T, model.d // model.H, device=device)
    else:
        model = s1.ControlLlamaLM(V=2729, d=1024, L=12, H=16, d_ffn=2048, T=512).to(device)
        cos, sin = s1.precompute_rope(model.T, model.d // model.H, device=device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{arm}] params={n_params:,} | steps={args.steps} ({args.steps * args.batch_seqs * 512:,} tok)", flush=True)

    # DocIsolation self-check
    with torch.no_grad():
        seq_a = torch.randint(10, 200, (1, 32), device=device)
        seq_b = seq_a.clone()
        seq_a[0, 10] = s1.FRAME_EOS
        seq_b[0, 10] = s1.FRAME_EOS
        seq_b[0, :10] = torch.randint(10, 200, (10,), device=device)
        la = model(seq_a, cos, sin, doc_iso=True).float()
        lb = model(seq_b, cos, sin, doc_iso=True).float()
        bleed = float((la[0, 11:] - lb[0, 11:]).abs().max().item())
        print(f"[{arm}] doc_iso max_cross_doc_diff={bleed:.2e}", flush=True)
        assert bleed < 1e-4, f"{arm} doc_iso failed: {bleed}"

    # Optimizer & LR schedule (matches Step 1 exact schedule through step 720 of 1440!)
    lr_total_steps = args.lr_schedule_steps  # default 1440 -> exact Step 1 A0 schedule!
    warmup_steps = max(1, int(lr_total_steps * 0.02))

    def cosine_lr(step0: int) -> float:
        if step0 < warmup_steps:
            return args.peak_lr * (step0 + 1) / warmup_steps
        prog = (step0 - warmup_steps) / max(1, lr_total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.peak_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    if arm == "A2":
        decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
        opt = UnisonOptMode3(
            [{"params": decay_p, "lr": args.peak_lr, "has_wd": True},
             {"params": nodecay_p, "lr": args.peak_lr, "has_wd": False}],
            k1=3, k2=5, wd_off=4,
        )
    elif arm == "A1b":
        # Exact Unison step_policy=8 relative per-tensor step shifts on O(1) Parseval weights!
        # In Parseval coords: base_step = 32 * cosine_lr(t) so linear layers (W/32) get exact cosine_lr(t)!
        # step_policy=8: s_E=5 (x1), s_Wout=5 (x1), s_lin=5 (x1), s_wo=5 (x1), s_wd=6 (x0.5), s_gf=5 (x1), s_g=8 (x0.125)
        g_x1_wd, g_half_wd, g_gf, g_norm = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".wd.weight"):
                g_half_wd.append(p)
            elif name == "nf.weight":
                g_gf.append(p)
            elif p.ndim < 2:
                g_norm.append(p)
            else:
                g_x1_wd.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": g_x1_wd, "lr": args.peak_lr * 32.0, "lr_mult": 32.0, "weight_decay": 0.0625},
                {"params": g_half_wd, "lr": args.peak_lr * 16.0, "lr_mult": 16.0, "weight_decay": 0.0625},
                {"params": g_gf, "lr": args.peak_lr * 32.0, "lr_mult": 32.0, "weight_decay": 0.0},
                {"params": g_norm, "lr": args.peak_lr * 4.0, "lr_mult": 4.0, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )
    else:
        decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=args.peak_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda" and arm != "A1"),
        )

    # micro-batch tuning: A3 materializes [B, H, T, T] scores, so cap micro_batch at 16 for speed/VRAM safety
    mb = min(args.micro_batch, 16) if arm == "A3" else args.micro_batch
    grad_accum = args.batch_seqs // mb
    assert args.batch_seqs % mb == 0

    # Compile standard arms cleanly; leave A4 eager (custom autograd fn)
    do_compile = (args.compile == 1 and device.type == "cuda" and arm != "A4")
    train_model = torch.compile(model) if do_compile else model
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    milestones = {args.steps // 2, args.steps}
    milestones.discard(0)
    history = []
    t0 = time.time()
    tokens_seen = 0

    # A1 rollback state (exact Unison window_steps=8, k_init=1, k_min=1, k_widen_streak=4)
    k_star = 1
    k_min = 1
    k_widen_streak = 4
    win_steps = 8
    consec_acc = 0
    accepts = 0
    holds = 0
    k_hist: list[int] = []
    w_snap = None
    st_snap = None
    win_base_sel = 0.0
    sel_offset_base = max(args.steps * args.batch_seqs, len(train_seqs) // 2)

    for step in range(1, args.steps + 1):
        # Start of A1 8-step window
        if arm == "A1" and ((step - 1) % win_steps == 0):
            wi = (step - 1) // win_steps
            sel_s0 = sel_offset_base + (wi * 256) % max(256, len(train_seqs) - sel_offset_base - 256)
            sel_slice = train_seqs[sel_s0 : sel_s0 + 256]
            w_snap, st_snap = snapshot_model_and_opt(model, opt)
            win_base_sel = eval_sel_batch(model, cos, sin, sel_slice, device, micro_batch=mb)

        if arm == "A1":
            lr = 2.0 ** (-(k_star + 10))
            for pg in opt.param_groups:
                pg["lr"] = lr
        elif arm == "A1b":
            base_lr = cosine_lr(step - 1)
            lr = base_lr
            for pg in opt.param_groups:
                pg["lr"] = base_lr * pg["lr_mult"]
        else:
            lr = cosine_lr(step - 1)
            for pg in opt.param_groups:
                pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        train_model.train()
        step_loss = 0.0
        base_seq = (step - 1) * args.batch_seqs

        for ma in range(grad_accum):
            s0 = base_seq + ma * mb
            batch_np = train_seqs[s0 : s0 + mb].astype(np.int64)
            x = torch.from_numpy(batch_np[:, :512]).to(device, non_blocking=True)
            y = torch.from_numpy(batch_np[:, 1:513]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = train_model(x, cos, sin, doc_iso=True)
                if use_psif:
                    loss = psi_f_cross_entropy(logits.float().view(-1, model.V), y.view(-1)) / grad_accum
                else:
                    loss = F.cross_entropy(logits.float().view(-1, model.V), y.view(-1)) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            tokens_seen += mb * 512

        if arm != "A2":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # End of A1 8-step window: strict disjoint selection gate + rollback!
        if arm == "A1" and (step % win_steps == 0):
            wi = (step - 1) // win_steps
            sel_s0 = sel_offset_base + (wi * 256) % max(256, len(train_seqs) - sel_offset_base - 256)
            sel_slice = train_seqs[sel_s0 : sel_s0 + 256]
            win_end_sel = eval_sel_batch(model, cos, sin, sel_slice, device, micro_batch=mb)
            k_used = k_star
            if win_end_sel < win_base_sel:
                accepts += 1
                consec_acc += 1
                if consec_acc >= k_widen_streak and k_star > k_min:
                    k_star -= 1
                    consec_acc = 0
                decision = "ACC"
            else:
                restore_model_and_opt(model, opt, w_snap, st_snap)
                holds += 1
                consec_acc = 0
                k_star = min(k_star + 1, 16)
                decision = "ROLLBACK"
            k_hist.append(k_used)
            if (wi + 1) % 10 == 0 or wi == 0 or step == args.steps:
                print(
                    f"[A1 WIN {wi+1:02d}] step={step:3d} {decision:8s} sel={win_base_sel:.4f}->{win_end_sel:.4f} "
                    f"k_used={k_used} k_next={k_star} acc={accepts} hold={holds}",
                    flush=True,
                )

        if step == 1 or step % 60 == 0 or step in milestones:
            elapsed = time.time() - t0
            tps = tokens_seen / max(elapsed, 1e-6)
            extra = f" k*={k_star} acc={accepts} hold={holds}" if arm == "A1" else ""
            print(f"[{arm}] step={step:3d}/{args.steps} tok={tokens_seen:,} lr={lr:.2e} train_nats={step_loss:.4f} tok/s={tps:,.0f} wall={elapsed:.1f}s{extra}", flush=True)

        if step in milestones:
            ev_clean = eval_bpb_arm(model, cos, sin, eval_ctx["clean_val_u32"], 0, 65536, eval_ctx["clean_val_bytes"], device, use_psif=use_psif)
            ev_prose = eval_bpb_arm(
                model, cos, sin, eval_ctx["prose_val_u32"],
                eval_ctx["matched_meta"]["sets"]["found_v3_val"]["skip"],
                eval_ctx["matched_meta"]["sets"]["found_v3_val"]["count"],
                eval_ctx["matched_meta"]["sets"]["found_v3_val"]["target_bytes"],
                device, use_psif=use_psif,
            )
            ev_conv = eval_bpb_arm(
                model, cos, sin, eval_ctx["conv_val_u32"],
                eval_ctx["matched_meta"]["sets"]["conv_val"]["skip"],
                eval_ctx["matched_meta"]["sets"]["conv_val"]["count"],
                eval_ctx["matched_meta"]["sets"]["conv_val"]["target_bytes"],
                device, use_psif=use_psif,
            )
            ev_fs = eval_fact_swap_arm(model, cos, sin, eval_ctx["tok"], eval_ctx["paired_psv"], device, use_psif=use_psif)
            row = {
                "arm": arm,
                "step": step,
                "tokens_seen": tokens_seen,
                "wall_s": round(time.time() - t0, 1),
                "clean_val_bpb": ev_clean["bpb"],
                "found_v3_val_bpb": ev_prose["bpb"],
                "conv_val_bpb": ev_conv["bpb"],
                "fact_swap": f"{ev_fs['individual_correct']}/80",
                "fact_swap_all4": f"{ev_fs['all_four_correct']}/20",
            }
            if arm == "A1":
                row.update({"k_star": k_star, "accepts": accepts, "holds": holds})
            history.append(row)
            print(f"[{arm} MILESTONE] {json.dumps(row)}", flush=True)

    # Final raw generation check (fixed probes + dev_eos/rep4)
    ev_gen = s1.eval_generation(model, cos, sin, eval_ctx["tok"], eval_ctx["free_psv"], device, max_new=64)
    fin = history[-1]
    res = {
        "arm": arm,
        "label": f"ABLATION_{arm}_PYTORCH_DIAGNOSTIC",
        "warning": "DIAGNOSTIC PYTORCH ABLATION ONLY — NOT SFT-PURE",
        "utc": datetime.now(timezone.utc).isoformat(),
        "params": n_params,
        "tokens_trained": tokens_seen,
        "wall_s": round(time.time() - t0, 1),
        "avg_tok_per_s": round(tokens_seen / max(time.time() - t0, 1e-6), 1),
        "history": history,
        "final": {
            "clean_val_bpb": fin["clean_val_bpb"],
            "found_v3_val_bpb": fin["found_v3_val_bpb"],
            "conv_val_bpb": fin["conv_val_bpb"],
            "delta_vs_A0_clean": round(fin["clean_val_bpb"] - A0_REF_94M["clean_val_bpb"], 6),
            "delta_vs_A0_prose": round(fin["found_v3_val_bpb"] - A0_REF_94M["found_v3_val_bpb"], 6),
            "delta_vs_A0_conv": round(fin["conv_val_bpb"] - A0_REF_94M["conv_val_bpb"], 6),
            "fact_swap": f"{fin['fact_swap']} ({fin['fact_swap_all4']} all4)",
            "dev_eos": f"{ev_gen['dev_conversations']['eos_stops']}/24",
            "rep4": ev_gen["dev_conversations"]["mean_fourgram_rep"],
        },
        "fixed_probes": ev_gen["fixed_probes"],
    }
    if arm == "A1":
        res["a1_rollback_stats"] = {
            "accepts": accepts,
            "holds": holds,
            "k_end": k_star,
            "k_min_seen": min(k_hist) if k_hist else k_star,
            "k_max_seen": max(k_hist) if k_hist else k_star,
            "k_hist": k_hist,
        }

    # Save immediately so nothing is ever lost!
    out_file = args.out_dir / f"step2_arm_{arm}.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[{arm} DONE] prose={fin['found_v3_val_bpb']:.6f} (dA0={res['final']['delta_vs_A0_prose']:+.6f}) | "
          f"conv={fin['conv_val_bpb']:.6f} (dA0={res['final']['delta_vs_A0_conv']:+.6f}) | "
          f"clean={fin['clean_val_bpb']:.6f} (dA0={res['final']['delta_vs_A0_clean']:+.6f}) | "
          f"fs={res['final']['fact_swap']} | eos={res['final']['dev_eos']} rep4={res['final']['rep4']}", flush=True)
    for p in ev_gen["fixed_probes"]:
        print(f"  [{arm} PROBE {p['name']}] -> {p['response_raw']!r}", flush=True)

    del model, opt, train_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: 1-variable-at-a-time SFT component ablations vs CONTROL_FP32")
    ap.add_argument("--data-u16", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--phase-table", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="A1,A2,A3,A4,A1b", help="Comma-separated arms to run")
    ap.add_argument("--steps", type=int, default=720, help="720 steps * 256 seqs * 512 = 94,371,840 tokens")
    ap.add_argument("--lr-schedule-steps", type=int, default=1440, help="Exact Step 1 cosine horizon (1440)")
    ap.add_argument("--batch-seqs", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", type=int, default=1)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU"

    print(f"=== STEP 2 COMPONENT ABLATIONS (DIAGNOSTIC PYTORCH — NOT SFT-PURE) ===", flush=True)
    print(f"Device: {gpu_name} | PyTorch: {torch.__version__} | Arms: {args.arms} | Steps: {args.steps} ({args.steps*args.batch_seqs*512:,} tok)", flush=True)

    tok = s1.MDLTokenizer.load(args.eval_dir / "mdl.json")
    matched_meta = json.loads((args.eval_dir / "matched_targets_v2729.json").read_text(encoding="utf-8"))
    clean_val_u32 = args.eval_dir / "validation.u32"
    clean_ids = list(struct.unpack(f"<{len(clean_val_u32.read_bytes()) // 4}I", clean_val_u32.read_bytes()))
    clean_val_bytes = sum(1 for sym in tok.decode_to_symbols(clean_ids[1:65537]) if sym < 256)

    eval_ctx = {
        "tok": tok,
        "matched_meta": matched_meta,
        "clean_val_u32": clean_val_u32,
        "clean_val_bytes": clean_val_bytes,
        "conv_val_u32": args.eval_dir / "conv_val_v2729.u32",
        "prose_val_u32": args.eval_dir / "found_v3_val_v2729.u32",
        "paired_psv": args.eval_dir / "development_paired.psv",
        "free_psv": args.eval_dir / "development_free.psv",
    }

    train_seqs = s1.load_matched_u16_seqs(args.data_u16)
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_results = {}
    t_suite = time.time()

    for arm in arm_list:
        all_results[arm] = run_arm(arm, train_seqs, eval_ctx, args, device)
        # Write running summary after EVERY arm!
        summary = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "device": gpu_name,
            "tokens_per_arm": args.steps * args.batch_seqs * 512,
            "A0_control_fp32_94m": A0_REF_94M,
            "unison_seg22_23_94m": UNISON_REF_94M,
            "total_gap_to_explain_94m": {
                "prose_bpb": round(UNISON_REF_94M["found_v3_val_bpb"] - A0_REF_94M["found_v3_val_bpb"], 6),
                "conv_bpb": round(UNISON_REF_94M["conv_val_bpb"] - A0_REF_94M["conv_val_bpb"], 6),
                "clean_bpb": round(UNISON_REF_94M["clean_val_bpb"] - A0_REF_94M["clean_val_bpb"], 6),
            },
            "arms": all_results,
            "suite_wall_s": round(time.time() - t_suite, 1),
        }
        (args.out_dir / "step2_ablations_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print final plain-English scoreboard table
    print("\n================ STEP 2 FINAL ABLATION SCOREBOARD (94.37M TOKENS) ================", flush=True)
    print(f"{'Arm':<8} | {'Prose BPB':>9} ({'dA0':>8}) | {'Conv BPB':>8} ({'dA0':>8}) | {'Clean BPB':>9} ({'dA0':>8}) | {'FactSwap':>12} | {'Wall':>6}", flush=True)
    print("-" * 92, flush=True)
    print(f"{'A0_CTRL':<8} | {A0_REF_94M['found_v3_val_bpb']:9.6f} ({'+0.00000':>8}) | {A0_REF_94M['conv_val_bpb']:8.6f} ({'+0.00000':>8}) | {A0_REF_94M['clean_val_bpb']:9.6f} ({'+0.00000':>8}) | {'40/80 (0/20)':>12} | {'ref':>6}", flush=True)
    for arm, r in all_results.items():
        f = r["final"]
        print(
            f"{arm:<8} | {f['found_v3_val_bpb']:9.6f} ({f['delta_vs_A0_prose']:+8.5f}) | "
            f"{f['conv_val_bpb']:8.6f} ({f['delta_vs_A0_conv']:+8.5f}) | "
            f"{f['clean_val_bpb']:9.6f} ({f['delta_vs_A0_clean']:+8.5f}) | "
            f"{f['fact_swap']:>12} | {r['wall_s']:5.0f}s",
            flush=True,
        )
    du_p = UNISON_REF_94M["found_v3_val_bpb"] - A0_REF_94M["found_v3_val_bpb"]
    du_c = UNISON_REF_94M["conv_val_bpb"] - A0_REF_94M["conv_val_bpb"]
    du_cl = UNISON_REF_94M["clean_val_bpb"] - A0_REF_94M["clean_val_bpb"]
    print(f"{'UNISON':<8} | {UNISON_REF_94M['found_v3_val_bpb']:9.6f} ({du_p:+8.5f}) | {UNISON_REF_94M['conv_val_bpb']:8.6f} ({du_c:+8.5f}) | {UNISON_REF_94M['clean_val_bpb']:9.6f} ({du_cl:+8.5f}) | {'40/80 (0/20)':>12} | {'Mac':>6}", flush=True)
    print("==================================================================================", flush=True)


if __name__ == "__main__":
    main()
