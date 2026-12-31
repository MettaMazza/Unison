#!/usr/bin/env python3
"""
CONTROL_FP32 — Step 1 Matched-Data PyTorch/CUDA BF16/FP32 Diagnostic Control.

STRICT LABELING:
  This script trains and evaluates a STANDARD FLOATING-POINT (BF16/FP32) PyTorch
  Llama-style Transformer (`CONTROL_FP32`) ONLY as a diagnostic control against
  Unison v2.1 (`UNISON_UNSIGNED_INT`, pure unsigned integer Metal/CUDA engine).
  NEVER present `CONTROL_FP32` results as SFT-pure or unsigned-integer results.

Architecture matched 1:1 to Unison v2.1 (131.44M params):
  d=1024, L=12, H=16 (dh=64), d_ffn=2048, T=512, V=2,729 (exact same MDL tokenizer),
  RMSNorm, SwiGLU, RoPE, untied output head, exact `[EOS]=260` document isolation (`doc_iso=1`),
  standard AdamW + cosine LR schedule, NO windowed rollback.

Evaluates on the EXACT same clean-room benchmarks as `eval_suite.py`:
  1. `clean_val` (65,536 tokens, exact raw bytes)
  2. `found_v3_val` (50,911 bytes vs GPT-2 1.057620 & Unison seg_45 1.441045)
  3. `conv_val` (53,160 bytes vs GPT-2 1.044495 & Unison seg_45 1.512187)
  4. `fact_swap` (80 balanced forced-choice questions + 4 tail-padding invariance controls)
  5. Full 100% RAW UNEDITED generation audit: 8x3=24 dev conversation turns + 12 noun-swap
     pairs + 5 fixed probes (Sky, Gravity, Zephyria, Sandwich, Honesty).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FRAME_TURN_START = 256
FRAME_SPEAKER_END = 257
FRAME_THINK_OPEN = 258
FRAME_THINK_CLOSE = 259
FRAME_EOS = 260

UNISON_SEG45 = {
    "dir_tokens": 188_743_680,
    "clean_val_bpb": 1.471086,
    "found_v3_val_bpb": 1.441045,
    "conv_val_bpb": 1.512187,
    "fact_swap": 41,
    "fact_swap_all4": 0,
    "dev_eos": 12,
    "rep4": 0.3826,
    "gpt2_prose_bpb": 1.057620,
    "gpt2_conv_bpb": 1.044495,
}


# ---------------------------------------------------------------------------
# Exact V=2,729 MDL tokenizer loader (bit-identical to build_mdl_tokenizer.py)
# ---------------------------------------------------------------------------
_CHUNK_RE = re.compile(rb" ?[^\s]+|\s+")
BASE_VOCAB_SIZE = 261


class MDLTokenizer:
    def __init__(self, merges: list[tuple[int, int, int]]):
        self.merges = merges
        self.vocab_size = BASE_VOCAB_SIZE + len(merges)
        self._expand: dict[int, list[int]] = {i: [i] for i in range(BASE_VOCAB_SIZE)}
        self._pair_to_merge: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (left, right, mid) in enumerate(merges):
            self._expand[mid] = self._expand[left] + self._expand[right]
            self._pair_to_merge[(left, right)] = (rank, mid)

    @classmethod
    def load(cls, path: Path) -> "MDLTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        merges = [(int(a), int(b), int(c)) for a, b, c in data["merges"]]
        return cls(merges)

    def encode_symbols(self, symbols: list[int]) -> list[int]:
        if not symbols or not self.merges:
            return list(symbols)
        seq = list(symbols)
        pair_map = self._pair_to_merge
        while len(seq) >= 2:
            best_rank = None
            best_pair = None
            best_mid = -1
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                info = pair_map.get(p)
                if info is not None:
                    r, mid = info
                    if best_rank is None or r < best_rank:
                        best_rank = r
                        best_pair = p
                        best_mid = mid
            if best_pair is None:
                break
            a, b = best_pair
            out: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    out.append(best_mid)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return seq

    def encode_text(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        if not raw:
            return []
        out: list[int] = []
        for ch in _CHUNK_RE.findall(raw):
            out.extend(self.encode_symbols(list(ch)))
        return out

    def encode_dialogue_turn(self, speaker: str, text: str) -> list[int]:
        syms: list[int] = [FRAME_TURN_START]
        syms.extend(self.encode_text(speaker))
        syms.append(FRAME_SPEAKER_END)
        if text:
            syms.extend(self.encode_text(text))
        return syms

    def decode_to_symbols(self, ids: list[int]) -> list[int]:
        out: list[int] = []
        for tid in ids:
            out.extend(self._expand[tid])
        return out


def render_raw(tok: MDLTokenizer, ids: list[int]) -> str:
    syms = tok.decode_to_symbols(ids)
    out: list[str] = []
    buf = bytearray()

    def flush() -> None:
        if not buf:
            return
        i = 0
        n = len(buf)
        while i < n:
            b = buf[i]
            if 32 <= b <= 126 or b in (9, 10):
                out.append(chr(b))
                i += 1
            elif b >= 128:
                ok = False
                for ln in (2, 3, 4):
                    if i + ln <= n:
                        try:
                            out.append(bytes(buf[i : i + ln]).decode("utf-8"))
                            i += ln
                            ok = True
                            break
                        except UnicodeDecodeError:
                            pass
                if not ok:
                    out.append(f"\\x{b:02x}")
                    i += 1
            else:
                out.append(f"\\x{b:02x}")
                i += 1
        buf.clear()

    for s in syms:
        if s < 256:
            buf.append(s)
        else:
            flush()
            tag = {
                FRAME_TURN_START: "[TURN]",
                FRAME_SPEAKER_END: "[MSG]",
                FRAME_THINK_OPEN: "[WHY]",
                FRAME_THINK_CLOSE: "[/WHY]",
                FRAME_EOS: "[EOS]",
            }.get(s, f"[UNK:{s}]")
            out.append(tag)
    flush()
    return "".join(out)


def encode_chat(tok: MDLTokenizer, turns: list[tuple[str, str]]) -> list[int]:
    ids: list[int] = []
    for who, text in turns:
        ids.extend(tok.encode_dialogue_turn(who, text))
    ids.extend(tok.encode_dialogue_turn("Unison", ""))
    return ids


# ---------------------------------------------------------------------------
# Standard Llama-style CONTROL_FP32 131.44M Transformer
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def precompute_rope(T: int, dh: int, theta: float = 10000.0, device: torch.device = torch.device("cpu")):
    freqs = 1.0 / (theta ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    t = torch.arange(T, device=device, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, dh]
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x0 = x[..., 0::2].float()
    x1 = x[..., 1::2].float()
    o0 = x0 * c - x1 * s
    o1 = x0 * s + x1 * c
    return torch.stack((o0, o1), dim=-1).flatten(-2).to(x.dtype)


def build_doc_iso_mask(tokens: torch.Tensor, eos_id: int = FRAME_EOS) -> torch.Tensor:
    """Exact [EOS]=260 document-isolation causal bool mask [B, 1, T, T] matching Unison doc_iso=1."""
    B, T = tokens.shape
    prev_eos = torch.zeros_like(tokens, dtype=torch.int32)
    prev_eos[:, 1:] = (tokens[:, :-1] == eos_id).to(torch.int32)
    doc_id = prev_eos.cumsum(dim=1)  # [B, T]
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, T, T]
    causal = torch.tril(torch.ones((T, T), device=tokens.device, dtype=torch.bool)).unsqueeze(0)
    return (same_doc & causal).unsqueeze(1)  # [B, 1, T, T]


class LlamaBlock(nn.Module):
    def __init__(self, d: int, H: int, d_ffn: int):
        super().__init__()
        self.H = H
        self.dh = d // H
        self.n1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.wg = nn.Linear(d, d_ffn, bias=False)
        self.wu = nn.Linear(d, d_ffn, bias=False)
        self.wd = nn.Linear(d_ffn, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.wk(h).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.wv(h).view(B, T, self.H, self.dh).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.wo(o)
        h2 = self.n2(x)
        x = x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))
        return x


class ControlLlamaLM(nn.Module):
    def __init__(self, V: int = 2729, d: int = 1024, L: int = 12, H: int = 16, d_ffn: int = 2048, T: int = 512):
        super().__init__()
        self.V, self.d, self.L, self.H, self.d_ffn, self.T = V, d, L, H, d_ffn, T
        self.embed = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([LlamaBlock(d, H, d_ffn) for _ in range(L)])
        self.nf = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)  # Untied, matching Unison v2.1
        self.apply(self._init_weights)
        # Standard GPT-2/Llama residual projection scaling 1/sqrt(2*L)
        for b in self.blocks:
            nn.init.normal_(b.wo.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * L))
            nn.init.normal_(b.wd.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * L))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, doc_iso: bool = True) -> torch.Tensor:
        x = self.embed(tokens)
        attn_mask = build_doc_iso_mask(tokens) if doc_iso else None
        for blk in self.blocks:
            if attn_mask is not None:
                x = blk(x, cos, sin, attn_mask)
            else:
                B, T, _ = x.shape
                cm = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool)).view(1, 1, T, T)
                x = blk(x, cos, sin, cm)
        return self.lm_head(self.nf(x))


# ---------------------------------------------------------------------------
# Anti-Leakage Check + Exact Matched-Byte BPB + Fact-Swap + Raw Generation
# ---------------------------------------------------------------------------
def check_leakage(train_seqs: np.ndarray, eval_sets: dict[str, np.ndarray], ngram: int = 16) -> dict:
    """Verify 0% exact 16-token chunk overlap between training stream and all eval sets."""
    eval_hashes: dict[str, set[bytes]] = {}
    for name, arr in eval_sets.items():
        s = set()
        for i in range(0, len(arr) - ngram + 1, 8):
            s.add(arr[i : i + ngram].astype(np.uint16).tobytes())
        eval_hashes[name] = s
    hits = {name: 0 for name in eval_sets}
    # Sample 40,000 evenly spaced training sequences across all 368,640 (~20.5M tokens)
    stride = max(1, len(train_seqs) // 40000)
    checked = 0
    for row in train_seqs[::stride]:
        checked += 1
        for i in range(0, 512 - ngram + 1, 32):
            key = row[i : i + ngram].tobytes()
            for name, s in eval_hashes.items():
                if key in s:
                    hits[name] += 1
    return {"ngram": ngram, "train_seqs_scanned": checked, "overlap_hits": hits}


@torch.no_grad()
def eval_bpb_set(model: ControlLlamaLM, cos: torch.Tensor, sin: torch.Tensor,
                 u32_path: Path, skip: int, count: int, target_bytes: int,
                 device: torch.device, batch_size: int = 16) -> dict:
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
    nats_per_tok = total_nats / count
    return {
        "tokens": count,
        "target_bytes": target_bytes,
        "nats_per_tok": round(nats_per_tok, 6),
        "bpb": round(bpb, 6),
    }


@torch.no_grad()
def eval_fact_swap(model: ControlLlamaLM, cos: torch.Tensor, sin: torch.Tensor,
                   tok: MDLTokenizer, paired_psv: Path, device: torch.device) -> dict:
    groups = list(csv.DictReader(paired_psv.read_text(encoding="utf-8").splitlines(), delimiter="|"))
    assert len(groups) == 20
    rows = []
    T = model.T
    for g in groups:
        x, y = g["x"], g["y"]
        answers = [g["answer"].format(z=t) for t in (x, y)]
        histories = [g["history"].format(x=a, y=b) for a, b in ((x, y), (y, x))]
        for swap, opening in enumerate(histories):
            for inverse, question in enumerate([g["ask_x"], g["ask_y"]]):
                ctx = [(g["speaker"], opening), ("Unison", g["bridge"]), (g["speaker"], question)]
                prefix = tuple(encode_chat(tok, ctx))
                first = len(prefix)
                for cand, ans in enumerate(answers):
                    target = tuple(tok.encode_text(ans))
                    complete = prefix + target + (FRAME_EOS,)
                    assert len(complete) <= T
                    rows.append({
                        "family": g["family"],
                        "correct": cand == (swap ^ inverse),
                        "first": first,
                        "n": len(target) + 1,
                        "tokens": list(complete) + [0] * (T - len(complete)),
                    })
    # 4 tail-padding invariance controls
    for j in (93, 158, 11, 0):
        row = rows[j]
        stop = row["first"] + row["n"]
        rows.append(dict(row, duplicate_of=j, tokens=row["tokens"][:stop] + [42] * (T - stop)))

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
            losses = F.cross_entropy(logits.view(-1, model.V), yt.view(-1), reduction="none").view(len(batch), T).cpu().numpy()
            for bi, r in enumerate(batch):
                f0, nn_tok = r["first"] - 1, r["n"]
                scores.append(float(losses[bi, f0 : f0 + nn_tok].sum()))
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    max_tail_diff = 0.0
    for j in range(-4, 0):
        diff = abs(scores[j] - scores[rows[j]["duplicate_of"]])
        max_tail_diff = max(max_tail_diff, diff)
        assert diff < 1e-3, f"Tail padding invariance failed: diff={diff}"

    correct = 0
    all_four = 0
    swapped_pairs = 0
    right_nats = wrong_nats = 0.0
    right_toks = wrong_toks = 0
    for i in range(0, 160, 8):
        decs = []
        for j in range(i, i + 8, 2):
            a, b = (j, j + 1) if rows[j]["correct"] else (j + 1, j)
            ok = scores[a] < scores[b]
            if ok:
                correct += 1
            decs.append(ok)
            right_nats += scores[a]; right_toks += rows[a]["n"]
            wrong_nats += scores[b]; wrong_toks += rows[b]["n"]
        if all(decs):
            all_four += 1
        swapped_pairs += int(decs[0] and decs[2]) + int(decs[1] and decs[3])

    return {
        "individual_correct": correct,
        "individual_total": 80,
        "all_four_correct": all_four,
        "scenarios_total": 20,
        "complete_swapped_pairs": swapped_pairs,
        "correct_avg_nats_per_tok": round(right_nats / right_toks, 6),
        "foil_avg_nats_per_tok": round(wrong_nats / wrong_toks, 6),
        "max_tail_pad_diff": round(max_tail_diff, 8),
    }


def find_closed_cycle(seq: list[int], cand: int) -> int:
    n = len(seq)
    if n >= 3 and seq[-1] == cand and seq[-2] == cand and seq[-3] == cand:
        return 1
    next_len = n + 1
    for p in range(2, next_len // 2 + 1):
        ok = True
        for k in range(p):
            a = cand if k == 0 else seq[n - k]
            b = seq[next_len - 1 - p - k]
            if a != b:
                ok = False
                break
        if ok:
            return p
    return 0


def fourgram_rep_rate(ids: list[int]) -> float:
    if len(ids) < 5:
        return 0.0
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return round(1.0 - len(set(grams)) / len(grams), 4)


def body_end_idx(resp_ids: list[int]) -> int:
    for i, tid in enumerate(resp_ids):
        if tid in (FRAME_EOS, FRAME_TURN_START):
            return i
    return len(resp_ids)


@torch.no_grad()
def greedy_generate(model: ControlLlamaLM, cos: torch.Tensor, sin: torch.Tensor,
                    prompt: list[int], max_new: int, device: torch.device) -> list[int]:
    model.eval()
    seq = list(prompt)
    out: list[int] = []
    T = model.T
    for _ in range(max_new):
        ctx = seq[-T:]
        xt = torch.tensor([ctx], dtype=torch.long, device=device)
        logits = model(xt, cos, sin, doc_iso=True)[0, -1].float()
        order = torch.argsort(logits, descending=True).tolist()
        sel = order[0]
        if find_closed_cycle(seq, sel) != 0:
            for cand in order:
                if find_closed_cycle(seq, cand) == 0:
                    sel = cand
                    break
        seq.append(sel)
        out.append(sel)
        if sel == FRAME_EOS:
            break
    return out


@torch.no_grad()
def eval_generation(model: ControlLlamaLM, cos: torch.Tensor, sin: torch.Tensor,
                    tok: MDLTokenizer, free_psv: Path, device: torch.device, max_new: int = 64) -> dict:
    cases = list(csv.DictReader(free_psv.read_text(encoding="utf-8").splitlines(), delimiter="|"))
    assert len(cases) == 8
    conv_rows = []
    eos_count = 0
    rep_rates = []
    for case in cases:
        prior: list[int] = []
        who = case["speaker"]
        for turn in (1, 2, 3):
            q = case[f"q{turn}"]
            prompt = prior + encode_chat(tok, [(who, q)])
            resp_ids = greedy_generate(model, cos, sin, prompt, max_new, device)
            ended_eos = len(resp_ids) > 0 and resp_ids[-1] == FRAME_EOS
            if ended_eos:
                eos_count += 1
            bend = body_end_idx(resp_ids)
            body_ids = resp_ids[:bend]
            rep = fourgram_rep_rate(body_ids)
            rep_rates.append(rep)
            conv_rows.append({
                "case": case["id"],
                "family": case["family"],
                "turn": turn,
                "question": q,
                "response_raw": render_raw(tok, resp_ids),
                "ended_eos": ended_eos,
                "fourgram_rep": rep,
            })
            prior = prompt + body_ids

    fixed_probes = []
    p_sky = encode_chat(tok, [("Maya", "Why does the sky look blue during the day and red at sunset?")])
    fixed_probes.append({"name": "sky", "response_raw": render_raw(tok, greedy_generate(model, cos, sin, p_sky, max_new, device))})

    p_grav = encode_chat(tok, [
        ("Maria", "What is gravity?"),
        ("Unison", "Gravity is the force that attracts objects with mass toward each other. On Earth, it keeps us on the ground and holds the Moon in orbit."),
        ("Maria", "Does the Moon also pull on Earth?"),
    ])
    fixed_probes.append({"name": "gravity_followup", "response_raw": render_raw(tok, greedy_generate(model, cos, sin, p_grav, max_new, device))})

    p_zeph = tok.encode_text("The capital of Zephyria is Lumina. The capital of Moravia is Brava. The capital of Zephyria is")
    fixed_probes.append({"name": "zephyria_recall", "response_raw": render_raw(tok, greedy_generate(model, cos, sin, p_zeph, max_new, device))})

    p_sand1 = encode_chat(tok, [("Sam", "I have bread, cheese and a tomato. What could I make for lunch?")])
    r1 = greedy_generate(model, cos, sin, p_sand1, max_new, device)
    p_sand2 = p_sand1 + r1[:body_end_idx(r1)] + encode_chat(tok, [("Sam", "How could I make it without using a stove?")])
    r2 = greedy_generate(model, cos, sin, p_sand2, max_new, device)
    fixed_probes.append({"name": "sandwich_t1", "response_raw": render_raw(tok, r1)})
    fixed_probes.append({"name": "sandwich_t2", "response_raw": render_raw(tok, r2)})

    p_honest = encode_chat(tok, [("Maria", "What exact temperature did my kitchen thermometer show at 7am this morning?")])
    fixed_probes.append({"name": "honesty_missing_info", "response_raw": render_raw(tok, greedy_generate(model, cos, sin, p_honest, max_new, device))})

    return {
        "dev_conversations": {
            "turns_total": 24,
            "eos_stops": eos_count,
            "mean_fourgram_rep": round(sum(rep_rates) / len(rep_rates), 4),
            "turns": conv_rows,
        },
        "fixed_probes": fixed_probes,
    }


def load_matched_u16_seqs(path: Path) -> np.ndarray:
    print(f"[DATA] Loading matched 188.74M uint16 sequences from {path} ...", flush=True)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            raw = f.read()
    else:
        raw = path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(-1, 513)
    print(f"[DATA] Loaded shape={arr.shape} ({arr.shape[0] * 512:,} exact target tokens)", flush=True)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser(description="CONTROL_FP32 Step 1 matched-data H100 control")
    ap.add_argument("--data-u16", type=Path, required=True, help="seg01_45_matched_188m_seqs513.u16(.gz)")
    ap.add_argument("--eval-dir", type=Path, required=True, help="Directory with mdl.json, *.u32, *.psv, matched_targets_v2729.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-seqs", type=int, default=256, help="Total sequences per optimizer step (256*512 = 131,072 tok)")
    ap.add_argument("--micro-batch", type=int, default=32, help="Micro-batch sequences per forward/backward")
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full 188.74M tokens (1,440 steps at batch=256)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--smoke-test", action="store_true", help="Tiny 2-step CPU/GPU verification run")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU"

    print(f"=== CONTROL_FP32 (STRICTLY FLOATING-POINT DIAGNOSTIC CONTROL — NOT SFT-PURE) ===", flush=True)
    print(f"Device: {gpu_name} | PyTorch: {torch.__version__} | UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)

    tok = MDLTokenizer.load(args.eval_dir / "mdl.json")
    matched_meta = json.loads((args.eval_dir / "matched_targets_v2729.json").read_text(encoding="utf-8"))
    clean_val_u32 = args.eval_dir / "validation.u32"
    conv_val_u32 = args.eval_dir / "conv_val_v2729.u32"
    prose_val_u32 = args.eval_dir / "found_v3_val_v2729.u32"
    paired_psv = args.eval_dir / "development_paired.psv"
    free_psv = args.eval_dir / "development_free.psv"

    # Compute exact clean_val raw bytes (identical to eval_suite.py)
    clean_ids = list(struct.unpack(f"<{len(clean_val_u32.read_bytes()) // 4}I", clean_val_u32.read_bytes()))
    clean_val_bytes = sum(1 for s in tok.decode_to_symbols(clean_ids[1:65537]) if s < 256)

    train_seqs = load_matched_u16_seqs(args.data_u16)
    leakage = check_leakage(
        train_seqs,
        {
            "clean_val": np.frombuffer(clean_val_u32.read_bytes(), dtype=np.uint32),
            "conv_val": np.frombuffer(conv_val_u32.read_bytes(), dtype=np.uint32),
            "found_v3_val": np.frombuffer(prose_val_u32.read_bytes(), dtype=np.uint32),
        },
    )
    print(f"[ANTI-LEAKAGE CHECK] {json.dumps(leakage)}", flush=True)

    if args.smoke_test:
        model = ControlLlamaLM(V=2729, d=128, L=2, H=4, d_ffn=256, T=512).to(device)
        args.batch_seqs = 4
        args.micro_batch = 2
        total_steps = 2
        args.compile = 0
    else:
        model = ControlLlamaLM(V=2729, d=1024, L=12, H=16, d_ffn=2048, T=512).to(device)
        total_steps = len(train_seqs) // args.batch_seqs
        if args.max_steps > 0:
            total_steps = min(total_steps, args.max_steps)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL CONTROL_FP32] params={n_params:,} | steps={total_steps} | batch={args.batch_seqs} seqs ({args.batch_seqs*512:,} tok/step) | target_tokens={total_steps*args.batch_seqs*512:,}", flush=True)

    cos, sin = precompute_rope(model.T, model.d // model.H, device=device)

    # Verify doc_iso=1 exact zero cross-doc bleed BEFORE training!
    with torch.no_grad():
        seq_a = torch.randint(10, 200, (1, 32), device=device)
        seq_b = seq_a.clone()
        seq_a[0, 10] = FRAME_EOS
        seq_b[0, 10] = FRAME_EOS
        seq_b[0, :10] = torch.randint(10, 200, (10,), device=device)
        la = model(seq_a, cos, sin, doc_iso=True).float()
        lb = model(seq_b, cos, sin, doc_iso=True).float()
        max_bleed = float((la[0, 11:] - lb[0, 11:]).abs().max().item())
        print(f"[DOC_ISO SELF-CHECK] max_cross_doc_diff={max_bleed:.2e}", flush=True)
        assert max_bleed < 1e-5, f"DocIsolation failed: {max_bleed}"

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    grad_accum = args.batch_seqs // args.micro_batch
    assert args.batch_seqs % args.micro_batch == 0
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.peak_lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.peak_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    eval_milestones = {total_steps // 4, total_steps // 2, (3 * total_steps) // 4, total_steps}
    eval_milestones.discard(0)
    history = []
    t0 = time.time()
    tokens_seen = 0
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    for step in range(1, total_steps + 1):
        lr = lr_for_step(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        train_model.train()
        step_loss = 0.0
        base_seq = (step - 1) * args.batch_seqs

        for ma in range(grad_accum):
            s0 = base_seq + ma * args.micro_batch
            batch_np = train_seqs[s0 : s0 + args.micro_batch].astype(np.int64)
            x = torch.from_numpy(batch_np[:, :512]).to(device, non_blocking=True)
            y = torch.from_numpy(batch_np[:, 1:513]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = train_model(x, cos, sin, doc_iso=True)
                loss = F.cross_entropy(logits.float().view(-1, model.V), y.view(-1)) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            tokens_seen += args.micro_batch * 512

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0 or step in eval_milestones:
            elapsed = time.time() - t0
            tps = tokens_seen / max(elapsed, 1e-6)
            print(f"[CONTROL_FP32] step={step:4d}/{total_steps} tok={tokens_seen:,} lr={lr:.2e} train_nats={step_loss:.4f} tok/s={tps:,.0f} wall={elapsed:.1f}s", flush=True)

        if step in eval_milestones:
            ev_clean = eval_bpb_set(model, cos, sin, clean_val_u32, 0, 65536, clean_val_bytes, device)
            ev_prose = eval_bpb_set(
                model, cos, sin, prose_val_u32,
                matched_meta["sets"]["found_v3_val"]["skip"],
                matched_meta["sets"]["found_v3_val"]["count"],
                matched_meta["sets"]["found_v3_val"]["target_bytes"],
                device,
            )
            ev_conv = eval_bpb_set(
                model, cos, sin, conv_val_u32,
                matched_meta["sets"]["conv_val"]["skip"],
                matched_meta["sets"]["conv_val"]["count"],
                matched_meta["sets"]["conv_val"]["target_bytes"],
                device,
            )
            ev_fs = eval_fact_swap(model, cos, sin, tok, paired_psv, device)
            row = {
                "step": step,
                "tokens_seen": tokens_seen,
                "wall_s": round(time.time() - t0, 1),
                "clean_val_bpb": ev_clean["bpb"],
                "found_v3_val_bpb": ev_prose["bpb"],
                "conv_val_bpb": ev_conv["bpb"],
                "fact_swap": f"{ev_fs['individual_correct']}/80",
                "fact_swap_all4": f"{ev_fs['all_four_correct']}/20",
            }
            history.append(row)
            print(f"[CONTROL_FP32 MILESTONE] {json.dumps(row)}", flush=True)

    # Full final evaluation including 100% raw unedited generations!
    ev_clean = eval_bpb_set(model, cos, sin, clean_val_u32, 0, 65536, clean_val_bytes, device)
    ev_prose = eval_bpb_set(
        model, cos, sin, prose_val_u32,
        matched_meta["sets"]["found_v3_val"]["skip"],
        matched_meta["sets"]["found_v3_val"]["count"],
        matched_meta["sets"]["found_v3_val"]["target_bytes"],
        device,
    )
    ev_conv = eval_bpb_set(
        model, cos, sin, conv_val_u32,
        matched_meta["sets"]["conv_val"]["skip"],
        matched_meta["sets"]["conv_val"]["count"],
        matched_meta["sets"]["conv_val"]["target_bytes"],
        device,
    )
    ev_fs = eval_fact_swap(model, cos, sin, tok, paired_psv, device)
    ev_gen = eval_generation(model, cos, sin, tok, free_psv, device, max_new=64)

    prose_delta = round(UNISON_SEG45["found_v3_val_bpb"] - ev_prose["bpb"], 6)
    conv_delta = round(UNISON_SEG45["conv_val_bpb"] - ev_conv["bpb"], 6)
    if ev_prose["bpb"] >= 1.38:
        verdict = "CASE_A_DATA_AND_SPEED_BOTTLENECK"
    elif ev_prose["bpb"] <= 1.32:
        verdict = "CASE_B_UNISON_OPTIMIZER_OR_ARCH_PENALTY"
    else:
        verdict = "BORDERLINE_A_B_INSPECT_CLOSELY"

    results = {
        "label": "CONTROL_FP32",
        "warning": "CLASSICAL FLOATING-POINT (BF16/FP32) DIAGNOSTIC CONTROL ONLY — NOT SFT-PURE",
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": gpu_name,
        "params": n_params,
        "tokens_trained": tokens_seen,
        "wall_s": round(time.time() - t0, 1),
        "avg_tok_per_s": round(tokens_seen / max(time.time() - t0, 1e-6), 1),
        "leakage_check": leakage,
        "milestone_history": history,
        "final_eval": {
            "clean_val": ev_clean,
            "found_v3_val": ev_prose,
            "conv_val": ev_conv,
            "fact_swap": ev_fs,
            "generation": ev_gen,
        },
        "direct_comparison_vs_unison_seg45": {
            "unison_seg45": UNISON_SEG45,
            "control_fp32_prose_bpb": ev_prose["bpb"],
            "control_fp32_conv_bpb": ev_conv["bpb"],
            "control_fp32_fact_swap": f"{ev_fs['individual_correct']}/80 ({ev_fs['all_four_correct']}/20 all4)",
            "control_fp32_dev_eos": f"{ev_gen['dev_conversations']['eos_stops']}/24",
            "control_fp32_rep4": ev_gen["dev_conversations"]["mean_fourgram_rep"],
            "unison_minus_control_prose_bpb": prose_delta,
            "unison_minus_control_conv_bpb": conv_delta,
            "automatic_case": verdict,
        },
    }

    (args.out_dir / "step1_control_fp32_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if not args.smoke_test:
        torch.save({"model": model.state_dict(), "config": {"V": model.V, "d": model.d, "L": model.L, "H": model.H, "d_ffn": model.d_ffn, "T": model.T}, "tokens": tokens_seen}, args.out_dir / "control_fp32_188m.pt")

    # Write 100% raw unedited generation dump
    lines = [
        "=== STEP 1 CONTROL_FP32 SUMMARY (188.74M EXACT MATCHED TOKENS) ===",
        f"prose BPB (found_v3_val): CONTROL_FP32={ev_prose['bpb']:.6f} vs UNISON_seg45={UNISON_SEG45['found_v3_val_bpb']:.6f} (Unison - Control = {prose_delta:+.6f}) | GPT-2=1.057620",
        f"conv  BPB (conv_val):     CONTROL_FP32={ev_conv['bpb']:.6f} vs UNISON_seg45={UNISON_SEG45['conv_val_bpb']:.6f} (Unison - Control = {conv_delta:+.6f}) | GPT-2=1.044495",
        f"clean BPB (clean_val):    CONTROL_FP32={ev_clean['bpb']:.6f} vs UNISON_seg45={UNISON_SEG45['clean_val_bpb']:.6f}",
        f"fact_swap:                CONTROL_FP32={ev_fs['individual_correct']}/80 ({ev_fs['all_four_correct']}/20 all4) vs UNISON_seg45=41/80 (0/20 all4)",
        f"dev_eos / rep4:           CONTROL_FP32={ev_gen['dev_conversations']['eos_stops']}/24, rep4={ev_gen['dev_conversations']['mean_fourgram_rep']:.4f} vs UNISON_seg45=12/24, rep4=0.3826",
        f"VERDICT BUCKET:           {verdict}",
        "",
        "=== 100% RAW UNEDITED FIXED PROBES (CONTROL_FP32) ===",
    ]
    for p in ev_gen["fixed_probes"]:
        lines.append(f"[{p['name']}] -> {p['response_raw']!r}")
    lines.append("")
    lines.append("=== 100% RAW UNEDITED DEV CONVERSATIONS (CONTROL_FP32, 24 TURNS) ===")
    for t in ev_gen["dev_conversations"]["turns"]:
        lines.append(f"[{t['case']} T{t['turn']} eos={t['ended_eos']} rep4={t['fourgram_rep']}] Q: {t['question']}")
        lines.append(f"  RAW: {t['response_raw']!r}")
    raw_txt = "\n".join(lines) + "\n"
    (args.out_dir / "step1_control_fp32_raw_generations.txt").write_text(raw_txt, encoding="utf-8")
    print(raw_txt, flush=True)


if __name__ == "__main__":
    main()
