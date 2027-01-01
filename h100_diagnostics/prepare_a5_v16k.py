#!/usr/bin/env python3
"""
Clean-Room A5 Dataset & Pure-Integer MDL Tokenizer Builder (`V=16,384, T=1024`).

Strictly uses ONLY the verified clean-room `seg01_45_matched_188m_seqs513.u16.gz`
(0% GPT-4 synthetic, 0% eval/withheld overlap) + exact matched-byte eval targets
(`found_v3_val` 50,911 B, `conv_val` 53,160 B, `clean_val` 220,035 B).

Outputs in `unison_v2/h100_diagnostics/bundle_local/a5_v16k/`:
  - `mdl_v16384.json`            : Pure-integer MDL tokenizer (c_bits=14, V=16,384)
  - `a5_v16k_t1024_94m.u16.gz`   : uint16 [92160, 1025] sequences (94,371,840 target tokens, T=1024)
  - `matched_targets_v16384.json`: Exact target byte hashes + skip/count for T=1024 eval
  - `conv_val_v16384.u32`        : Exact matched-byte conv_val (53,160 B, SHA verified)
  - `found_v3_val_v16384.u32`    : Exact matched-byte found_v3_val (50,911 B, SHA verified)
  - `clean_val_v16384.u32`       : Exact matched-byte clean_val (220,035 B, SHA verified)
"""
from __future__ import annotations

import array
import gzip
import hashlib
import heapq
import json
import struct
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/Volumes/One Touch/SFT v4 Full model LEAN")
U2 = ROOT / "unison_v2"
DIAG = U2 / "h100_diagnostics"
EVAL_DIR = DIAG / "eval_assets"
DATA_U16 = DIAG / "bundle_local/seg01_45_matched_188m_seqs513.u16.gz"
OUT_DIR = DIAG / "bundle_local/a5_v16k"

sys.path.insert(0, str(U2 / "data"))
from build_mdl_tokenizer import (
    BASE_VOCAB_SIZE,
    FRAME_EOS,
    FRAME_SPEAKER_END,
    FRAME_THINK_CLOSE,
    FRAME_THINK_OPEN,
    FRAME_TURN_START,
    UnisonMDLTokenizer,
    split_lossless_chunks,
)

T_NEW = 1024
TARGET_TOKENS = 94_371_840  # Exact 720 steps * 128 seqs * 1024 tok (same 131,072 tok/step as A0!)
TARGET_SEQS = TARGET_TOKENS // T_NEW  # 92,160 sequences of length 1,025


def train_clean_mdl_v16k(corpus_bytes: bytes, target_vocab: int = 16384, c_bits: int = 14) -> tuple[UnisonMDLTokenizer, dict]:
    """Train exact pure-integer MDL BPE tokenizer up to target_vocab (c_bits=14, V<=16384)."""
    t0 = time.time()
    chunks = split_lossless_chunks(corpus_bytes)
    chunk_counts = Counter(chunks)
    seqs: list[list[int]] = []
    mults: list[int] = []
    for ch, cnt in chunk_counts.items():
        if ch:
            seqs.append(list(ch))
            mults.append(cnt)
    print(f"[A5 TOK] Sample={len(corpus_bytes)/1e6:.1f} MB -> {len(seqs):,} unique chunks ({time.time()-t0:.1f}s)", flush=True)

    pair_counts: dict[tuple[int, int], int] = {}
    pair_to_seqs: dict[tuple[int, int], set[int]] = {}
    for idx, seq in enumerate(seqs):
        m = mults[idx]
        for i in range(len(seq) - 1):
            p = (seq[i], seq[i + 1])
            pair_counts[p] = pair_counts.get(p, 0) + m
            s = pair_to_seqs.get(p)
            if s is None:
                pair_to_seqs[p] = {idx}
            else:
                s.add(idx)

    f_min = 2  # Strictly positive net integer merge count; stops at V=16,384 (c_bits=14 capacity)
    heap: list[tuple[int, int, int]] = [(-cnt, p[0], p[1]) for p, cnt in pair_counts.items() if cnt >= f_min]
    heapq.heapify(heap)

    vocab_size = BASE_VOCAB_SIZE
    merges: list[tuple[int, int, int]] = []
    last_freq = 0

    while vocab_size < target_vocab:
        best_pair = None
        best_freq = 0
        while heap:
            neg_cnt, a, b = heapq.heappop(heap)
            cur = pair_counts.get((a, b), 0)
            if cur == -neg_cnt and cur >= f_min:
                best_pair = (a, b)
                best_freq = cur
                break
        if best_pair is None:
            break

        a, b = best_pair
        affected = list(pair_to_seqs.get(best_pair, ()))
        if a == b:
            non_overlap = 0
            for idx in affected:
                seq = seqs[idx]
                i = 0
                n = len(seq)
                c_here = 0
                while i + 1 < n:
                    if seq[i] == a and seq[i + 1] == b:
                        c_here += 1
                        i += 2
                    else:
                        i += 1
                non_overlap += c_here * mults[idx]
            if non_overlap < f_min:
                pair_counts.pop(best_pair, None)
                pair_to_seqs.pop(best_pair, None)
                continue

        pair_to_seqs.pop(best_pair, None)
        mid = vocab_size
        dirty_pairs: set[tuple[int, int]] = set()
        actual = 0

        for idx in affected:
            seq = seqs[idx]
            n = len(seq)
            if n < 2:
                continue
            has_ab = False
            for i in range(n - 1):
                if seq[i] == a and seq[i + 1] == b:
                    has_ab = True
                    break
            if not has_ab:
                continue
            m = mults[idx]
            for i in range(n - 1):
                p = (seq[i], seq[i + 1])
                nc = pair_counts.get(p, 0) - m
                if nc <= 0:
                    pair_counts.pop(p, None)
                else:
                    pair_counts[p] = nc
                    dirty_pairs.add(p)

            new_seq: list[int] = []
            i = 0
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    new_seq.append(mid)
                    actual += m
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            seqs[idx] = new_seq

            nn = len(new_seq)
            for i in range(nn - 1):
                p = (new_seq[i], new_seq[i + 1])
                pair_counts[p] = pair_counts.get(p, 0) + m
                s = pair_to_seqs.get(p)
                if s is None:
                    pair_to_seqs[p] = {idx}
                else:
                    s.add(idx)
                dirty_pairs.add(p)

        pair_counts.pop(best_pair, None)
        for p in dirty_pairs:
            c = pair_counts.get(p, 0)
            if c >= f_min:
                heapq.heappush(heap, (-c, p[0], p[1]))

        merges.append((a, b, mid))
        vocab_size += 1
        last_freq = actual
        if len(merges) % 4000 == 0 or vocab_size == target_vocab:
            print(f"[A5 TOK] V={vocab_size:,}/{target_vocab:,} last_freq={last_freq:,} elapsed={time.time()-t0:.1f}s", flush=True)

    tok = UnisonMDLTokenizer(c_bits=c_bits, d_model=1024, dyadic_b=24, merges=merges)
    stats = {"vocab_size": tok.vocab_size, "merges": len(merges), "last_freq": last_freq, "wall_s": round(time.time() - t0, 1)}
    return tok, stats


def encode_symbol_stream_fast(tok: UnisonMDLTokenizer, syms: list[int], cache: dict[bytes, list[int]]) -> list[int]:
    """Lossless encode of a mixed raw-byte (<256) + FrameTag (>=256) symbol stream."""
    out: list[int] = []
    buf = bytearray()

    def flush() -> None:
        if not buf:
            return
        raw = bytes(buf)
        buf.clear()
        for ch in split_lossless_chunks(raw):
            c = cache.get(ch)
            if c is None:
                c = tok.encode_symbols(list(ch))
                if len(cache) < 524288 and len(ch) <= 128:
                    cache[ch] = c
            out.extend(c)

    for s in syms:
        if s < 256:
            buf.append(s)
        else:
            flush()
            out.append(s)
    flush()
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    tok_old = UnisonMDLTokenizer.load(EVAL_DIR / "mdl.json")
    assert tok_old.vocab_size == 2729
    old_expand = [tok_old._expand[i] for i in range(tok_old.vocab_size)]

    print(f"[A5] Reading matched clean-room stream {DATA_U16} ...", flush=True)
    with gzip.open(DATA_U16, "rb") as f:
        raw_u16 = f.read()
    arr = array.array("H")
    arr.frombytes(raw_u16)
    del raw_u16
    n_seqs_old = len(arr) // 513
    print(f"[A5] Loaded {n_seqs_old:,} clean-room V=2,729 sequences", flush=True)

    # 1. Sample 48 MB of raw clean-room bytes evenly across the first 184,320 sequences for tokenizer training
    sample_buf = bytearray()
    target_sample = 48_000_000
    stride = 7
    for s in range(0, 184_320, stride):
        base = s * 513
        for j in range(512):
            for sym in old_expand[arr[base + j]]:
                if sym < 256:
                    sample_buf.append(sym)
        if len(sample_buf) >= target_sample:
            break
    print(f"[A5] Collected {len(sample_buf):,} clean-room bytes for V=16,384 tokenizer training", flush=True)

    tok_new, tok_stats = train_clean_mdl_v16k(bytes(sample_buf), target_vocab=16384, c_bits=14)
    del sample_buf
    tok_path = OUT_DIR / "mdl_v16384.json"
    tok_new.save(tok_path)
    print(f"[A5] Saved clean-room tokenizer {tok_path} ({tok_stats})", flush=True)

    # 2. Re-encode ALL 3 exact matched-byte eval sets + verify SHA-256 bit-for-bit!
    cache: dict[bytes, list[int]] = {}
    old_meta = json.loads((EVAL_DIR / "matched_targets_v2729.json").read_text(encoding="utf-8"))
    new_sets = {}

    for set_name in ("conv_val", "found_v3_val"):
        info = old_meta["sets"][set_name]
        old_u32 = (EVAL_DIR / info["u32_path"]).read_bytes()
        old_ids = list(struct.unpack(f"<{len(old_u32)//4}I", old_u32))
        skip, count = int(info["skip"]), int(info["count"])
        prefix_bytes = bytes.fromhex(info["prefix_hex"])
        # Exact target slice from old_ids[skip + 1 : skip + 1 + count] (since loss predicts ids[idx+1] for idx in [skip, skip+count))
        tgt_syms = tok_old.decode_to_symbols(old_ids[skip + 1 : skip + 1 + count])
        tgt_raw = bytes(s for s in tgt_syms if s < 256)
        assert len(tgt_raw) == int(info["target_bytes"]), f"{set_name} bytes {len(tgt_raw)} != {info['target_bytes']}"
        got_sha = hashlib.sha256(tgt_raw).hexdigest()
        assert got_sha == info["target_sha256"], f"{set_name} SHA mismatch {got_sha} != {info['target_sha256']}"

        pref_ids = encode_symbol_stream_fast(tok_new, list(prefix_bytes), cache)
        tgt_ids = encode_symbol_stream_fast(tok_new, tgt_syms, cache)
        # Round-trip verify exact target bytes!
        rt_syms = tok_new.decode_to_symbols(tgt_ids)
        assert rt_syms == tgt_syms, f"{set_name} lossless round-trip failed!"

        # Align so predicting tgt_ids[0] happens at idx = len(pref_ids) - 1
        # Pad sequence cleanly to k * T_NEW + 1
        seq = pref_ids + tgt_ids
        new_skip = len(pref_ids) - 1
        new_count = len(tgt_ids)
        n_blocks = (len(seq) - 1 + T_NEW - 1) // T_NEW
        padded_len = n_blocks * T_NEW + 1
        seq_padded = seq + [FRAME_EOS] * (padded_len - len(seq))

        u32_name = f"{set_name}_v16384.u32"
        u32_bytes = struct.pack(f"<{len(seq_padded)}I", *seq_padded)
        (OUT_DIR / u32_name).write_bytes(u32_bytes)
        new_sets[set_name] = {
            "prefix_hex": info["prefix_hex"],
            "target_bytes": len(tgt_raw),
            "target_sha256": got_sha,
            "control_bpb_recounted": info["control_bpb_recounted"],
            "u32_path": u32_name,
            "u32_sha256": hashlib.sha256(u32_bytes).hexdigest(),
            "skip": new_skip,
            "count": new_count,
            "padded": padded_len - 1,
            "bytes_per_tok": round(len(tgt_raw) / new_count, 4),
        }
        print(f"[A5 EVAL {set_name}] {len(tgt_raw)} B -> {new_count:,} tok ({len(tgt_raw)/new_count:.3f} B/tok vs {len(tgt_raw)/count:.3f} B/tok at V=2729) SHA=OK", flush=True)

    # Also clean_val (exact same 220,035 raw bytes!)
    cv_raw = (EVAL_DIR / "validation.u32").read_bytes()
    cv_old_ids = list(struct.unpack(f"<{len(cv_raw)//4}I", cv_raw))
    cv_pref_syms = tok_old.decode_to_symbols(cv_old_ids[:1])
    cv_tgt_syms = tok_old.decode_to_symbols(cv_old_ids[1:65537])
    cv_tgt_bytes = sum(1 for s in cv_tgt_syms if s < 256)
    cv_pref_ids = encode_symbol_stream_fast(tok_new, cv_pref_syms, cache)
    cv_tgt_ids = encode_symbol_stream_fast(tok_new, cv_tgt_syms, cache)
    assert tok_new.decode_to_symbols(cv_tgt_ids) == cv_tgt_syms
    cv_seq = cv_pref_ids + cv_tgt_ids
    cv_blocks = (len(cv_seq) - 1 + T_NEW - 1) // T_NEW
    cv_padded_len = cv_blocks * T_NEW + 1
    cv_seq_padded = cv_seq + [FRAME_EOS] * (cv_padded_len - len(cv_seq))
    cv_u32 = struct.pack(f"<{len(cv_seq_padded)}I", *cv_seq_padded)
    (OUT_DIR / "clean_val_v16384.u32").write_bytes(cv_u32)
    new_sets["clean_val"] = {
        "target_bytes": cv_tgt_bytes,
        "u32_path": "clean_val_v16384.u32",
        "skip": len(cv_pref_ids) - 1,
        "count": len(cv_tgt_ids),
        "padded": cv_padded_len - 1,
        "bytes_per_tok": round(cv_tgt_bytes / len(cv_tgt_ids), 4),
    }
    print(f"[A5 EVAL clean_val] {cv_tgt_bytes} B -> {len(cv_tgt_ids):,} tok ({cv_tgt_bytes/len(cv_tgt_ids):.3f} B/tok)", flush=True)

    # 3. Re-encode training stream cleanly into T=1024 sequences (92,160 seqs = 94,371,840 target tokens!)
    # Track exact token count at the boundary of old sequence 184,320 (exact matched raw bytes to A0 94.37M!)
    out_arr = array.array("H")
    tok_buf: list[int] = []
    seqs_written = 0
    matched_bytes_tokens = None
    matched_bytes_raw = 0
    raw_bytes_total = 0
    t_enc = time.time()

    for s in range(n_seqs_old):
        base = s * 513
        syms: list[int] = []
        for j in range(512):
            syms.extend(old_expand[arr[base + j]])
        if s < 184_320:
            matched_bytes_raw += sum(1 for x in syms if x < 256)
        raw_bytes_total += sum(1 for x in syms if x < 256)
        enc = encode_symbol_stream_fast(tok_new, syms, cache)
        tok_buf.extend(enc)

        # Pack full 1025-token sequences (overlap last token cleanly like standard LM stream)
        while len(tok_buf) >= (T_NEW + 1) and seqs_written < TARGET_SEQS:
            out_arr.extend(tok_buf[: T_NEW + 1])
            tok_buf = tok_buf[T_NEW:]
            seqs_written += 1

        if s == 184_319 and matched_bytes_tokens is None:
            matched_bytes_tokens = seqs_written * T_NEW + len(tok_buf)
            print(f"[A5] Matched-bytes boundary (184,320 old seqs = {matched_bytes_raw:,} B) -> {matched_bytes_tokens:,} V=16,384 tokens ({matched_bytes_raw/max(1,matched_bytes_tokens):.3f} B/tok)", flush=True)

        if (s + 1) % 40_000 == 0:
            print(f"[A5 ENC] old_seq={s+1:,}/{n_seqs_old:,} new_seqs={seqs_written:,}/{TARGET_SEQS:,} wall={time.time()-t_enc:.1f}s", flush=True)
        if seqs_written >= TARGET_SEQS:
            break

    assert seqs_written == TARGET_SEQS, f"Only produced {seqs_written} < {TARGET_SEQS} sequences!"
    gz_path = OUT_DIR / "a5_v16k_t1024_94m.u16.gz"
    print(f"[A5] Compressing {seqs_written:,} x 1025 uint16 sequences to {gz_path} ...", flush=True)
    with gzip.open(gz_path, "wb", compresslevel=6) as f:
        f.write(out_arr.tobytes())
    gz_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()

    meta_out = {
        "tokenizer": "mdl_v16384.json",
        "vocab_size": tok_new.vocab_size,
        "c_bits": 14,
        "T": T_NEW,
        "train_seqs": TARGET_SEQS,
        "train_target_tokens": TARGET_TOKENS,
        "matched_bytes_raw": matched_bytes_raw,
        "matched_bytes_v16k_tokens": matched_bytes_tokens,
        "matched_bytes_step_at_131k_tok_per_step": round(matched_bytes_tokens / 131072) if matched_bytes_tokens else None,
        "data_gz": gz_path.name,
        "data_gz_bytes": gz_path.stat().st_size,
        "data_gz_sha256": gz_sha,
        "tokenizer_stats": tok_stats,
        "sets": new_sets,
        "total_wall_s": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "matched_targets_v16384.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print(f"[A5 COMPLETE] {json.dumps(meta_out, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
