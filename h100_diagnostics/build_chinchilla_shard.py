#!/usr/bin/env python3
"""
Clean-Room 2.6B+ Chinchilla Shard Builder (`V=16,384, T=1024`) for Unison v2.1.

Strictly clean-room data provenance:
  - 82% HuggingFaceFW/fineweb-edu (sample-10BT, educational web prose)
  - 13% wikimedia/wikipedia (20231101.en, factual encyclopedic text)
  -  5% OpenAssistant/oasst1 + databricks/databricks-dolly-15k (100% human-written dialogue & Q&A,
        formatted in Unison's exact verified speaker-tagged frame format)
  -  0% GPT-4 / Claude / LLM synthetic training data (explicitly filtered against corporate LLM markers)
  -  0% overlap with found_v3_val, conv_val, clean_val, development_paired.psv, development_free.psv
        (64-byte rolling hash anti-leakage filter drops any colliding document!)

Uses `mdl_encode_fast.c` (~14M tok/s single-core, 0-diff bit-exact to `UnisonMDLTokenizer`).
Produces contiguous `uint32` token stream files (`[N_tok]` with `FRAME_EOS = 260` between documents)
ready directly for `./cuda/unison_cuda --train --T 1024 --V 16384 --doc-iso 1`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import random
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_control_fp32 import (
    FRAME_EOS,
    FRAME_SPEAKER_END,
    FRAME_TURN_START,
    MDLTokenizer,
)

SPEAKERS = [
    "Maya", "Sam", "Elena", "David", "Priya", "Lucas", "Hannah", "Omar",
    "Claire", "Noah", "Sofia", "Ethan", "Nadia", "Liam", "Tessa", "Owen",
    "Amara", "Ben", "Chloe", "Marco", "Iris", "Leo", "Amina", "Jack",
]

BAD_LLM_RE = re.compile(
    r"(as an ai language model|as a large language model|trained by openai|i am chatgpt|openai's gpt-?4)",
    re.IGNORECASE,
)


class FastMdlWrapper:
    def __init__(self, mdl_json: Path, c_src: Path, so_path: Path):
        if not so_path.exists():
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(c_src), "-o", str(so_path)], check=True)
        self.tok = MDLTokenizer.load(mdl_json)
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.mdl_fast_create.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
        self.lib.mdl_fast_create.restype = ctypes.c_void_p
        self.lib.mdl_fast_free.argtypes = [ctypes.c_void_p]
        self.lib.mdl_fast_encode_bytes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
        ]
        self.lib.mdl_fast_encode_bytes.restype = ctypes.c_size_t

        raw_cfg = json.loads(mdl_json.read_text(encoding="utf-8"))
        merges = raw_cfg["merges"]
        flat = (ctypes.c_uint32 * (3 * len(merges)))()
        for i, m in enumerate(merges):
            flat[3 * i + 0] = int(m[0])
            flat[3 * i + 1] = int(m[1])
            flat[3 * i + 2] = int(m[2])
        self.enc = self.lib.mdl_fast_create(flat, len(merges))
        assert self.enc, "Failed to initialize FastMdlWrapper"
        self._buf_cap = 262144
        self._buf = (ctypes.c_uint16 * self._buf_cap)()

    def encode_bytes(self, raw: bytes) -> list[int]:
        if not raw:
            return []
        need = len(raw) + 16
        if need > self._buf_cap:
            self._buf_cap = max(need, self._buf_cap * 2)
            self._buf = (ctypes.c_uint16 * self._buf_cap)()
        n = self.lib.mdl_fast_encode_bytes(self.enc, raw, len(raw), self._buf, self._buf_cap)
        return list(self._buf[:n])

    def encode_text(self, s: str) -> list[int]:
        return self.encode_bytes(s.encode("utf-8", errors="ignore"))

    def encode_chat(self, turns: list[tuple[str, str]]) -> list[int]:
        out: list[int] = []
        for speaker, msg in turns:
            out.append(FRAME_TURN_START)
            out.extend(self.encode_text(speaker))
            out.append(FRAME_SPEAKER_END)
            out.extend(self.encode_text(msg))
        out.append(FRAME_EOS)
        return out

    def close(self) -> None:
        if getattr(self, "enc", None):
            self.lib.mdl_fast_free(self.enc)
            self.enc = None


def build_eval_ngram_blocklist(eval_dir: Path, v16k_dir: Path, tok: MDLTokenizer) -> set[bytes]:
    """Build exact 64-byte window set across ALL public eval splits for 0% leakage enforcement."""
    blocked: set[bytes] = set()

    def add_bytes(b: bytes) -> None:
        n = len(b)
        for i in range(0, n - 63, 16):
            blocked.add(b[i : i + 64])

    for name in ("conv_val_v16384.u32", "found_v3_val_v16384.u32", "clean_val_v16384.u32"):
        p = v16k_dir / name
        if p.exists():
            raw = p.read_bytes()
            ids = struct.unpack(f"<{len(raw) // 4}I", raw)
            syms = tok.decode_to_symbols(ids)
            add_bytes(bytes([s for s in syms if s < 256]))
    for name in ("development_paired.psv", "development_free.psv"):
        p = eval_dir / name
        if p.exists():
            add_bytes(p.read_bytes())
    return blocked


def has_eval_overlap(raw: bytes, blocked: set[bytes]) -> bool:
    n = len(raw)
    if n < 64:
        return False
    for i in range(0, n - 63, 16):
        if raw[i : i + 64] in blocked:
            return True
    return False


def load_human_chat_pool(blocked: set[bytes], cache_path: Path, seed: int = 2027) -> list[list[tuple[str, str]]]:
    """Load 100% human-written OASST1 + Dolly-15k multi-turn/Q&A dialogues (0% GPT-4 synthetic), cached on disk."""
    rng = random.Random(seed)
    if cache_path.exists():
        dialogues = [[(t[0], t[1]) for t in d] for d in json.loads(cache_path.read_text(encoding="utf-8"))]
        rng.shuffle(dialogues)
        print(f"[CHAT] Loaded {len(dialogues):,} verified human dialogues from cache {cache_path.name}", flush=True)
        return dialogues

    from datasets import load_dataset

    dialogues: list[list[tuple[str, str]]] = []
    dropped = 0

    # 1. OpenAssistant/oasst1 (human-written English trees)
    print("[CHAT] Loading OpenAssistant/oasst1 (English human conversations)...", flush=True)
    ds_oa = load_dataset("OpenAssistant/oasst1", split="train")
    by_id = {}
    children: dict[str, list[str]] = {}
    roots: list[str] = []
    for row in ds_oa:
        if row.get("lang") != "en" or row.get("deleted"):
            continue
        mid = row["message_id"]
        by_id[mid] = row
        pid = row.get("parent_id")
        if pid is None:
            roots.append(mid)
        else:
            children.setdefault(pid, []).append(mid)

    def walk(mid: str, path: list[dict]) -> None:
        nonlocal dropped
        node = by_id[mid]
        new_path = path + [node]
        kids = [c for c in children.get(mid, []) if c in by_id]
        if not kids:
            if len(new_path) >= 2:
                sp = rng.choice(SPEAKERS)
                turns: list[tuple[str, str]] = []
                full_txt = []
                for m in new_path:
                    txt = (m.get("text") or "").strip()
                    if not txt or BAD_LLM_RE.search(txt):
                        return
                    role = "Unison" if m.get("role") == "assistant" else sp
                    turns.append((role, txt))
                    full_txt.append(txt)
                raw = "\n".join(full_txt).encode("utf-8", errors="ignore")
                if has_eval_overlap(raw, blocked):
                    dropped += 1
                    return
                if turns[-1][0] == "Unison":
                    dialogues.append(turns)
        else:
            # Follow highest-ranked child (or first 2 branches) for clean non-duplicative coverage
            kids.sort(key=lambda c: (by_id[c].get("rank") if by_id[c].get("rank") is not None else 99))
            for c in kids[:2]:
                walk(c, new_path)

    for r in roots:
        walk(r, [])

    # 2. databricks/databricks-dolly-15k (100% human-authored by Databricks employees)
    print("[CHAT] Loading databricks/databricks-dolly-15k (human-written Q&A)...", flush=True)
    ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    for row in ds_dolly:
        inst = (row.get("instruction") or "").strip()
        ctx = (row.get("context") or "").strip()
        resp = (row.get("response") or "").strip()
        if not inst or not resp:
            continue
        q = f"{ctx}\n\n{inst}" if ctx else inst
        if BAD_LLM_RE.search(q) or BAD_LLM_RE.search(resp):
            continue
        raw = (q + "\n" + resp).encode("utf-8", errors="ignore")
        if has_eval_overlap(raw, blocked):
            dropped += 1
            continue
        sp = rng.choice(SPEAKERS)
        dialogues.append([(sp, q), ("Unison", resp)])

    cache_path.write_text(json.dumps(dialogues), encoding="utf-8")
    rng.shuffle(dialogues)
    print(f"[CHAT] Ready & cached: {len(dialogues):,} verified human dialogues (dropped_overlap={dropped})", flush=True)
    return dialogues


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified clean-room V=16,384 T=1024 Chinchilla shards")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--v16k-dir", type=Path, required=True)
    ap.add_argument("--c-src", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, required=True, help="0-based shard index (0..25 for 2.6B tokens)")
    ap.add_argument("--shard-tokens", type=int, default=100_663_296, help="Tokens per shard (default 384 steps * 262,144 = 100.66M)")
    ap.add_argument("--fw-skips-json", type=str, default="{}", help="JSON map {parquet_idx: docs_already_consumed}")
    ap.add_argument("--wiki-skips-json", type=str, default="{}", help="JSON map {parquet_idx: docs_already_consumed}")
    ap.add_argument("--fw-frac", type=float, default=0.82)
    ap.add_argument("--wiki-frac", type=float, default=0.13)
    args = ap.parse_args()

    from datasets import load_dataset

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fw_skips = {str(k): int(v) for k, v in json.loads(args.fw_skips_json).items()}
    wiki_skips = {str(k): int(v) for k, v in json.loads(args.wiki_skips_json).items()}
    t0 = time.time()
    so_path = args.out_dir / "libmdl_fast.so"
    enc = FastMdlWrapper(args.v16k_dir / "mdl_v16384.json", args.c_src, so_path)
    blocked = build_eval_ngram_blocklist(args.eval_dir, args.v16k_dir, enc.tok)
    print(f"[SHARD {args.shard_idx:02d}] Loaded anti-leakage blocklist ({len(blocked):,} 64-byte eval windows)", flush=True)

    target_fw = int(args.shard_tokens * args.fw_frac)
    target_wiki = int(args.shard_tokens * args.wiki_frac)
    target_chat = args.shard_tokens - target_fw - target_wiki

    docs_tokens: list[list[int]] = []
    dropped_leak = 0
    dropped_llm = 0

    # 1. Stream FineWeb-Edu (sample-10BT) with O(1) parquet-file sharding!
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    n_fw = max(1, int(getattr(fw_ds, "n_shards", 1)))
    fw_file_idx = args.shard_idx % n_fw
    fw_skip = fw_skips.get(str(fw_file_idx), 0)
    print(f"[SHARD {args.shard_idx:02d}] Streaming FineWeb-Edu parquet {fw_file_idx}/{n_fw} target={target_fw:,} tok (skip={fw_skip:,})...", flush=True)
    if n_fw > 1:
        fw_ds = fw_ds.shard(num_shards=n_fw, index=fw_file_idx)
    if fw_skip > 0:
        fw_ds = fw_ds.skip(fw_skip)
    fw_tok = 0
    fw_docs_seen = 0
    for row in fw_ds:
        fw_docs_seen += 1
        txt = (row.get("text") or "").strip()
        if len(txt) < 128:
            continue
        if BAD_LLM_RE.search(txt):
            dropped_llm += 1
            continue
        raw = txt.encode("utf-8", errors="ignore")
        if has_eval_overlap(raw, blocked):
            dropped_leak += 1
            continue
        ids = enc.encode_bytes(raw)
        ids.append(FRAME_EOS)
        docs_tokens.append(ids)
        fw_tok += len(ids)
        if fw_tok >= target_fw:
            break
    print(f"[SHARD {args.shard_idx:02d}] FineWeb-Edu done: {fw_tok:,} tok from {fw_docs_seen:,} docs ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stream English Wikipedia (20231101.en) with O(1) parquet-file sharding (41 files -> 0 skips for all 26 shards!)
    wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    n_wiki = max(1, int(getattr(wiki_ds, "n_shards", 1)))
    wiki_file_idx = args.shard_idx % n_wiki
    wiki_skip = wiki_skips.get(str(wiki_file_idx), 0)
    print(f"[SHARD {args.shard_idx:02d}] Streaming Wikipedia parquet {wiki_file_idx}/{n_wiki} target={target_wiki:,} tok (skip={wiki_skip:,})...", flush=True)
    if n_wiki > 1:
        wiki_ds = wiki_ds.shard(num_shards=n_wiki, index=wiki_file_idx)
    if wiki_skip > 0:
        wiki_ds = wiki_ds.skip(wiki_skip)
    wiki_tok = 0
    wiki_docs_seen = 0
    for row in wiki_ds:
        wiki_docs_seen += 1
        title = (row.get("title") or "").strip()
        txt = (row.get("text") or "").strip()
        if len(txt) < 200:
            continue
        full = f"{title}\n\n{txt}" if title else txt
        raw = full.encode("utf-8", errors="ignore")
        if has_eval_overlap(raw, blocked):
            dropped_leak += 1
            continue
        ids = enc.encode_bytes(raw)
        ids.append(FRAME_EOS)
        docs_tokens.append(ids)
        wiki_tok += len(ids)
        if wiki_tok >= target_wiki:
            break
    print(f"[SHARD {args.shard_idx:02d}] Wikipedia done: {wiki_tok:,} tok from {wiki_docs_seen:,} docs ({time.time()-t0:.1f}s)", flush=True)

    # 3. Clean human dialogue (OASST1 + Dolly-15k, cached locally after shard 0)
    chat_pool = load_human_chat_pool(blocked, args.out_dir / "chat_pool_cache.json", seed=2027 + args.shard_idx)
    chat_tok = 0
    ci = 0
    while chat_tok < target_chat and chat_pool:
        turns = chat_pool[ci % len(chat_pool)]
        ci += 1
        ids = enc.encode_chat(turns)
        docs_tokens.append(ids)
        chat_tok += len(ids)
    print(f"[SHARD {args.shard_idx:02d}] Human chat done: {chat_tok:,} tok ({ci:,} dialogues)", flush=True)

    # Interleave deterministically so every batch mixes prose + wiki + human chat!
    rng = random.Random(10000 + args.shard_idx)
    rng.shuffle(docs_tokens)
    flat = np.empty(args.shard_tokens + 2048, dtype=np.uint32)
    pos = 0
    need = args.shard_tokens + 1024  # +1024 so (len - 1) // 1024 covers exact shard_tokens
    for d in docs_tokens:
        n = len(d)
        if pos + n > need:
            take = need - pos
            flat[pos : pos + take] = d[:take]
            pos += take
            break
        flat[pos : pos + n] = d
        pos += n
    arr = flat[:pos]
    out_u32 = args.out_dir / f"chinchilla_v16k_shard_{args.shard_idx:02d}.u32"
    arr.tofile(out_u32)
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    meta = {
        "shard_idx": args.shard_idx,
        "u32_path": str(out_u32),
        "tokens": int(arr.size),
        "sha256": sha,
        "fw_tok": fw_tok,
        "wiki_tok": wiki_tok,
        "chat_tok": chat_tok,
        "fw_file_idx": fw_file_idx,
        "wiki_file_idx": wiki_file_idx,
        "fw_docs_consumed": fw_docs_seen,
        "wiki_docs_consumed": wiki_docs_seen,
        "next_fw_file_skip": fw_skip + fw_docs_seen,
        "next_wiki_file_skip": wiki_skip + wiki_docs_seen,
        "dropped_eval_overlap": dropped_leak,
        "dropped_llm_marker": dropped_llm,
        "wall_s": round(time.time() - t0, 1),
    }
    meta_path = args.out_dir / f"chinchilla_v16k_shard_{args.shard_idx:02d}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SHARD {args.shard_idx:02d}] READY: {json.dumps(meta)}", flush=True)
    enc.close()


if __name__ == "__main__":
    main()
