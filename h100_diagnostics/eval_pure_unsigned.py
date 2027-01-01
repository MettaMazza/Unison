#!/usr/bin/env python3
"""
Strictly UNISON_UNSIGNED_INT evaluator wrapping `./cuda/unison_cuda`.
ZERO floats, ZERO PyTorch inside model forward/scoring/generation —
every logit, loss bound, fact_swap score, and generated token is computed
by the pure-unsigned CUDA engine (`--eval-only`, `--score-rows`, `--interactive-gen`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step1_control_fp32 import (
    FRAME_EOS,
    MDLTokenizer,
    body_end_idx,
    encode_chat,
    fourgram_rep_rate,
    render_raw,
)

Q40 = float(1 << 40)


def eval_matched_bpb(
    bin_path: str,
    phase_dir: str,
    ckpt: str,
    val_u32: Path,
    skip: int,
    count: int,
    target_bytes: int,
    b_seq: int = 8,
    T_ctx: int = 512,
) -> dict:
    n_tok_u32 = val_u32.stat().st_size // 4
    n_seqs = max(1, (n_tok_u32 - 1) // T_ctx)
    b_seq_eff = 1
    for cand in range(min(b_seq, n_seqs), 0, -1):
        if n_seqs % cand == 0:
            b_seq_eff = cand
            break
    cmd = [
        bin_path,
        "--eval-only",
        "--phase-dir",
        phase_dir,
        "--ckpt",
        ckpt,
        "--val-data",
        str(val_u32),
        "--B-seq",
        str(b_seq_eff),
        "--eval-batches",
        "0",
        "--skip",
        str(skip),
        "--count",
        str(count),
    ]
    r = subprocess.run(cmd, text=True, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"--eval-only failed ({val_u32.name}):\n{r.stdout}\n{r.stderr}")
    m = re.search(r"MATCHED count=(\d+) lo=(\d+) hi=(\d+)", r.stdout)
    ef_m = re.search(r"ef=(\d+)", r.stdout)
    if not m or not ef_m:
        raise RuntimeError(f"Unparsed --eval-only output:\n{r.stdout}")
    cnt = int(m.group(1))
    lo_q40 = int(m.group(2))
    hi_q40 = int(m.group(3))
    ef = int(ef_m.group(1))
    assert cnt == count, f"Matched count {cnt} != {count}"
    assert ef == 0, f"Non-zero error flags ef={ef}!"
    bpb_lo = (lo_q40 / Q40) / (math.log(2.0) * target_bytes)
    bpb_hi = (hi_q40 / Q40) / (math.log(2.0) * target_bytes)
    return {
        "tokens": cnt,
        "target_bytes": target_bytes,
        "nats_per_tok_lo": round((lo_q40 / Q40) / cnt, 6),
        "nats_per_tok_hi": round((hi_q40 / Q40) / cnt, 6),
        "bpb": round(0.5 * (bpb_lo + bpb_hi), 6),
        "bpb_lo": round(bpb_lo, 6),
        "bpb_hi": round(bpb_hi, 6),
        "ef": ef,
    }


def eval_fact_swap_unsigned(
    bin_path: str,
    phase_dir: str,
    ckpt: str,
    tok: MDLTokenizer,
    paired_psv: Path,
    T: int = 512,
    b_seq: int = 8,
) -> dict:
    groups = list(csv.DictReader(paired_psv.read_text(encoding="utf-8").splitlines(), delimiter="|"))
    rows = []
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
                    assert len(complete) <= T, f"fact_swap row too long: {len(complete)}"
                    padded = list(complete) + [0] * (T - len(complete))
                    rows.append({"correct": cand == (swap ^ inverse), "first": first, "n": len(target) + 1, "tokens": padded})

    with tempfile.NamedTemporaryFile(suffix=".u32", delete=False) as tf:
        rows_path = Path(tf.name)
        for r in rows:
            tf.write(struct.pack(f"<{T + 2}I", r["first"], r["n"], *r["tokens"]))
    try:
        cmd = [
            bin_path,
            "--score-rows",
            "--phase-dir",
            phase_dir,
            "--ckpt",
            ckpt,
            "--rows-file",
            str(rows_path),
            "--B-seq",
            str(b_seq),
        ]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"--score-rows failed:\n{res.stdout}\n{res.stderr}")
    finally:
        rows_path.unlink(missing_ok=True)

    scores_lo = {}
    scores_hi = {}
    for line in res.stdout.splitlines():
        if line.startswith("ROW "):
            parts = line.split()
            idx = int(parts[1])
            scores_lo[idx] = int(parts[2])
            scores_hi[idx] = int(parts[3])
    assert len(scores_lo) == len(rows) == 160, f"Expected 160 rows, got {len(scores_lo)}"

    correct = 0
    all_four = 0
    for i in range(0, 160, 8):
        decs = []
        for j in range(i, i + 8, 2):
            a, b = (j, j + 1) if rows[j]["correct"] else (j + 1, j)
            ok = scores_hi[a] < scores_lo[b] or (scores_lo[a] + scores_hi[a]) < (scores_lo[b] + scores_hi[b])
            if ok:
                correct += 1
            decs.append(ok)
        if all(decs):
            all_four += 1
    return {
        "individual_correct": correct,
        "individual_total": 80,
        "all_four_correct": all_four,
        "scenarios_total": 20,
    }


def eval_generation_unsigned(
    bin_path: str,
    phase_dir: str,
    ckpt: str,
    tok: MDLTokenizer,
    free_psv: Path,
    max_new: int = 64,
) -> dict:
    proc = subprocess.Popen(
        [
            bin_path,
            "--interactive-gen",
            "--phase-dir",
            phase_dir,
            "--ckpt",
            ckpt,
            "--max-new",
            str(max_new),
            "--eos-id",
            str(FRAME_EOS),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    ready = proc.stdout.readline().strip()
    if not ready.startswith("READY"):
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"--interactive-gen failed to start: {ready} | {err}")

    def gen(prompt_ids: list[int]) -> list[int]:
        proc.stdin.write(",".join(str(x) for x in prompt_ids) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline().strip()
        if not line:
            return []
        return [int(x) for x in line.split(",") if x]

    try:
        cases = list(csv.DictReader(free_psv.read_text(encoding="utf-8").splitlines(), delimiter="|"))
        conv_rows = []
        eos_count = 0
        rep_rates = []
        for case in cases:
            prior: list[int] = []
            who = case["speaker"]
            for turn in (1, 2, 3):
                q = case[f"q{turn}"]
                prompt = prior + encode_chat(tok, [(who, q)])
                resp_ids = gen(prompt)
                ended_eos = len(resp_ids) > 0 and resp_ids[-1] == FRAME_EOS
                if ended_eos:
                    eos_count += 1
                bend = body_end_idx(resp_ids)
                body_ids = resp_ids[:bend]
                rep = fourgram_rep_rate(body_ids)
                rep_rates.append(rep)
                conv_rows.append(
                    {
                        "case": case["id"],
                        "family": case["family"],
                        "turn": turn,
                        "question": q,
                        "response_raw": render_raw(tok, resp_ids),
                        "ended_eos": ended_eos,
                        "fourgram_rep": rep,
                    }
                )
                prior = prompt + body_ids

        fixed_probes = {}
        p_sky = encode_chat(tok, [("Maya", "Why does the sky look blue during the day and red at sunset?")])
        fixed_probes["sky"] = render_raw(tok, gen(p_sky))

        p_grav = encode_chat(
            tok,
            [
                ("Maria", "What is gravity?"),
                ("Unison", "Gravity is the force that attracts objects with mass toward each other. On Earth, it keeps us on the ground and holds the Moon in orbit."),
                ("Maria", "Does the Moon also pull on Earth?"),
            ],
        )
        fixed_probes["gravity_followup"] = render_raw(tok, gen(p_grav))

        p_zeph = tok.encode_text("The capital of Zephyria is Lumina. The capital of Moravia is Brava. The capital of Zephyria is")
        fixed_probes["zephyria_recall"] = render_raw(tok, gen(p_zeph))

        p_sand1 = encode_chat(tok, [("Sam", "I have bread, cheese and a tomato. What could I make for lunch?")])
        r1 = gen(p_sand1)
        p_sand2 = p_sand1 + r1[: body_end_idx(r1)] + encode_chat(tok, [("Sam", "How could I make it without using a stove?")])
        r2 = gen(p_sand2)
        fixed_probes["sandwich_t1"] = render_raw(tok, r1)
        fixed_probes["sandwich_t2"] = render_raw(tok, r2)

        p_honest = encode_chat(tok, [("Maria", "What exact temperature did my kitchen thermometer show at 7am this morning?")])
        fixed_probes["honesty_missing_info"] = render_raw(tok, gen(p_honest))

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    finally:
        proc.wait(timeout=30)

    if proc.returncode != 0:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"--interactive-gen exited with rc={proc.returncode}: {err}")

    return {
        "dev_conversations": {
            "turns_total": 24,
            "eos_stops": eos_count,
            "mean_fourgram_rep": round(sum(rep_rates) / max(1, len(rep_rates)), 4),
            "turns": conv_rows,
        },
        "fixed_probes_raw": fixed_probes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly pure-unsigned UNISON_UNSIGNED_INT evaluator")
    ap.add_argument("--bin", required=True, help="Path to unison_cuda binary")
    ap.add_argument("--phase-dir", required=True, help="Path to Lean phase_tables dir")
    ap.add_argument("--ckpt", required=True, help="Path to .u2ckpt file")
    ap.add_argument("--eval-dir", type=Path, required=True, help="Path to eval_assets dir (psv + v2729 files)")
    ap.add_argument("--v16k-dir", type=Path, default=None, help="Optional eval_assets_v16k dir for V=16,384 T=1024 models")
    ap.add_argument("--label", default="UNISON_UNSIGNED_INT")
    ap.add_argument("--b-seq", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.v16k_dir is not None:
        tok = MDLTokenizer.load(args.v16k_dir / "mdl_v16384.json")
        matched = json.loads((args.v16k_dir / "matched_targets_v16384.json").read_text(encoding="utf-8"))
        eval_base = args.v16k_dir
        T_ctx = int(matched.get("T", 1024))
        clean_info = matched["sets"]["clean_val"]
        clean_u32 = eval_base / clean_info["u32_path"]
        clean_skip = int(clean_info["skip"])
        clean_count = int(clean_info["count"])
        clean_bytes = int(clean_info["target_bytes"])
    else:
        tok = MDLTokenizer.load(args.eval_dir / "mdl.json")
        matched = json.loads((args.eval_dir / "matched_targets_v2729.json").read_text(encoding="utf-8"))
        eval_base = args.eval_dir
        T_ctx = 512
        clean_u32 = args.eval_dir / "validation.u32"
        clean_ids = list(struct.unpack(f"<{len(clean_u32.read_bytes()) // 4}I", clean_u32.read_bytes()))
        clean_skip = 0
        clean_count = 65536
        clean_bytes = sum(1 for s in tok.decode_to_symbols(clean_ids[1:65537]) if s < 256)

    ev_clean = eval_matched_bpb(args.bin, args.phase_dir, args.ckpt, clean_u32, clean_skip, clean_count, clean_bytes, args.b_seq, T_ctx)
    ev_prose = eval_matched_bpb(
        args.bin,
        args.phase_dir,
        args.ckpt,
        eval_base / matched["sets"]["found_v3_val"]["u32_path"],
        matched["sets"]["found_v3_val"]["skip"],
        matched["sets"]["found_v3_val"]["count"],
        matched["sets"]["found_v3_val"]["target_bytes"],
        args.b_seq,
        T_ctx,
    )
    ev_conv = eval_matched_bpb(
        args.bin,
        args.phase_dir,
        args.ckpt,
        eval_base / matched["sets"]["conv_val"]["u32_path"],
        matched["sets"]["conv_val"]["skip"],
        matched["sets"]["conv_val"]["count"],
        matched["sets"]["conv_val"]["target_bytes"],
        args.b_seq,
        T_ctx,
    )
    ev_fs = eval_fact_swap_unsigned(args.bin, args.phase_dir, args.ckpt, tok, args.eval_dir / "development_paired.psv", T_ctx, args.b_seq)
    ev_gen = eval_generation_unsigned(args.bin, args.phase_dir, args.ckpt, tok, args.eval_dir / "development_free.psv", 64)

    res = {
        "label": args.label,
        "purity": "UNISON_UNSIGNED_INT (0 floats, 0 signed C++ types in model)",
        "ckpt": args.ckpt,
        "clean_val": ev_clean,
        "found_v3_val": ev_prose,
        "conv_val": ev_conv,
        "fact_swap": ev_fs,
        "dev_eos": f"{ev_gen['dev_conversations']['eos_stops']}/24",
        "rep4": ev_gen["dev_conversations"]["mean_fourgram_rep"],
        "fixed_probes_raw": ev_gen["fixed_probes_raw"],
    }

    print(f"\n=== [{args.label}] PURE-UNSIGNED EVAL ({args.ckpt}) ===", flush=True)
    print(
        f"  clean_val={ev_clean['bpb']:.6f} BPB | found_v3_val={ev_prose['bpb']:.6f} BPB "
        f"(seg45=1.4410, CTRL=1.2682) | conv_val={ev_conv['bpb']:.6f} BPB (seg45=1.5122, CTRL=1.3202)",
        flush=True,
    )
    print(
        f"  fact_swap={ev_fs['individual_correct']}/80 (all4={ev_fs['all_four_correct']}/20) | "
        f"dev_eos={res['dev_eos']} | rep4={res['rep4']:.4f} | ef=0",
        flush=True,
    )
    if ev_fs["individual_correct"] <= 52:
        print("  CHAT/FACT VERDICT: IT IS STILL FAILING fact_swap & chat (expected at <=188M tokens; 2.6B+ Chinchilla still required).", flush=True)
    print("  --- 100% RAW UNEDITED FIXED PROBES ---", flush=True)
    for k, v in ev_gen["fixed_probes_raw"].items():
        print(f"    [{k}]: {v!r}", flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
