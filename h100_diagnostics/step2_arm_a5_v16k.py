#!/usr/bin/env python3
"""
Step 2 Arm A5 — Clean-Room Vocab & Context Ablation (`V=16,384, T=1024` vs `V=2,729, T=512`).

STRICT LABELING:
  Diagnostic PyTorch BF16/FP32 ablation (`ABLATION_A5_V16K_T1024` — NOT SFT-pure).
  Trains the exact same 12-layer Llama architecture (`d=1024, L=12, H=16, d_ffn=2048`,
  now `V=16,384, T=1024`, ~159.4M params with untied embed/lm_head) on the EXACT SAME
  clean-room source bytes (`281.34M` raw bytes -> `66.54M` tokens at step 508, plus
  continuation to `94.37M` tokens at step 720) with the exact same `131,072` tok/step
  (`batch_seqs=128 * T=1024`) and cosine LR schedule as A0 (`CONTROL_FP32`).

Reports BOTH:
  1. Exact Matched-Bytes BPB at step 508 (identical 281.34M raw bytes to A0 at 94.37M V=2729 tokens!)
  2. Exact Matched-Tokens BPB at step 720 (94.37M V=16,384 tokens = 1.42x more text per compute!)
  3. Exact 80-question `fact_swap` + 100% raw unedited generations!
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import step1_control_fp32 as s1

A0_REF_94M = {"clean_val_bpb": 1.411798, "found_v3_val_bpb": 1.368733, "conv_val_bpb": 1.432469}


def load_u16_t1024(path: Path) -> np.ndarray:
    print(f"[A5 DATA] Loading {path} ...", flush=True)
    with gzip.open(path, "rb") as f:
        raw = f.read()
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(-1, 1025)
    print(f"[A5 DATA] Loaded shape={arr.shape} ({arr.shape[0]*1024:,} target tokens, T=1024)", flush=True)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2 Arm A5: V=16,384, T=1024 clean-room ablation")
    ap.add_argument("--data-u16", type=Path, required=True)
    ap.add_argument("--eval-dir-v16k", type=Path, required=True)
    ap.add_argument("--eval-dir-psv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-seqs", type=int, default=128, help="128 * 1024 = 131,072 tok/step (matches A0!)")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--lr-schedule-steps", type=int, default=1440)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", type=int, default=1)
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

    meta = json.loads((args.eval_dir_v16k / "matched_targets_v16384.json").read_text(encoding="utf-8"))
    tok = s1.MDLTokenizer.load(args.eval_dir_v16k / "mdl_v16384.json")
    assert tok.vocab_size == 16384
    matched_bytes_step = int(meta["matched_bytes_step_at_131k_tok_per_step"])

    train_seqs = load_u16_t1024(args.data_u16)
    model = s1.ControlLlamaLM(V=16384, d=1024, L=12, H=16, d_ffn=2048, T=1024).to(device)
    cos, sin = s1.precompute_rope(1024, 64, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== STEP 2 ARM A5 (V=16,384, T=1024 — DIAGNOSTIC PYTORCH, NOT SFT-PURE) ===", flush=True)
    print(f"Device: {gpu_name} | params={n_params:,} | matched_bytes_step={matched_bytes_step} | total_steps={args.steps}", flush=True)

    decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"),
    )

    train_model = torch.compile(model) if (args.compile == 1 and device.type == "cuda") else model
    grad_accum = args.batch_seqs // args.micro_batch
    assert args.batch_seqs % args.micro_batch == 0
    warmup_steps = max(1, int(args.lr_schedule_steps * 0.02))
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    def cosine_lr(step0: int) -> float:
        if step0 < warmup_steps:
            return args.peak_lr * (step0 + 1) / warmup_steps
        prog = (step0 - warmup_steps) / max(1, args.lr_schedule_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.peak_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    milestones = {360, matched_bytes_step, args.steps}
    history = []
    t0 = time.time()
    tokens_seen = 0

    clean_info = meta["sets"]["clean_val"]
    prose_info = meta["sets"]["found_v3_val"]
    conv_info = meta["sets"]["conv_val"]
    paired_psv = args.eval_dir_psv / "development_paired.psv"
    free_psv = args.eval_dir_psv / "development_free.psv"

    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        train_model.train()
        step_loss = 0.0
        base_seq = (step - 1) * args.batch_seqs
        for ma in range(grad_accum):
            s0 = base_seq + ma * args.micro_batch
            bnp = train_seqs[s0 : s0 + args.micro_batch].astype(np.int64)
            x = torch.from_numpy(bnp[:, :1024]).to(device, non_blocking=True)
            y = torch.from_numpy(bnp[:, 1:1025]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = train_model(x, cos, sin, doc_iso=True)
                loss = F.cross_entropy(logits.float().view(-1, model.V), y.view(-1)) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            tokens_seen += args.micro_batch * 1024

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 60 == 0 or step in milestones:
            el = time.time() - t0
            print(f"[A5] step={step:3d}/{args.steps} tok={tokens_seen:,} lr={lr:.2e} train_nats={step_loss:.4f} tok/s={tokens_seen/max(el,1e-6):,.0f} wall={el:.1f}s", flush=True)

        if step in milestones:
            ev_clean = s1.eval_bpb_set(model, cos, sin, args.eval_dir_v16k / clean_info["u32_path"], clean_info["skip"], clean_info["count"], clean_info["target_bytes"], device, batch_size=8)
            ev_prose = s1.eval_bpb_set(model, cos, sin, args.eval_dir_v16k / prose_info["u32_path"], prose_info["skip"], prose_info["count"], prose_info["target_bytes"], device, batch_size=8)
            ev_conv = s1.eval_bpb_set(model, cos, sin, args.eval_dir_v16k / conv_info["u32_path"], conv_info["skip"], conv_info["count"], conv_info["target_bytes"], device, batch_size=8)
            ev_fs = s1.eval_fact_swap(model, cos, sin, tok, paired_psv, device)
            tag = "MATCHED_BYTES" if step == matched_bytes_step else ("MATCHED_TOKENS_94M" if step == args.steps else "HALF_47M")
            row = {
                "tag": tag,
                "step": step,
                "tokens_seen": tokens_seen,
                "wall_s": round(time.time() - t0, 1),
                "clean_val_bpb": ev_clean["bpb"],
                "found_v3_val_bpb": ev_prose["bpb"],
                "conv_val_bpb": ev_conv["bpb"],
                "delta_vs_A0_94m_prose": round(ev_prose["bpb"] - A0_REF_94M["found_v3_val_bpb"], 6),
                "delta_vs_A0_94m_conv": round(ev_conv["bpb"] - A0_REF_94M["conv_val_bpb"], 6),
                "fact_swap": f"{ev_fs['individual_correct']}/80",
                "fact_swap_all4": f"{ev_fs['all_four_correct']}/20",
            }
            history.append(row)
            print(f"[A5 MILESTONE {tag}] {json.dumps(row)}", flush=True)

    ev_gen = s1.eval_generation(model, cos, sin, tok, free_psv, device, max_new=64)
    res = {
        "arm": "A5_V16K_T1024",
        "warning": "DIAGNOSTIC PYTORCH ABLATION ONLY — NOT SFT-PURE",
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": gpu_name,
        "params": n_params,
        "history": history,
        "dev_eos": f"{ev_gen['dev_conversations']['eos_stops']}/24",
        "rep4": ev_gen["dev_conversations"]["mean_fourgram_rep"],
        "fixed_probes": ev_gen["fixed_probes"],
    }
    (args.out_dir / "step2_arm_A5.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[A5 DONE] dev_eos={res['dev_eos']} rep4={res['rep4']}", flush=True)
    for p in ev_gen["fixed_probes"]:
        print(f"  [A5 PROBE {p['name']}] -> {p['response_raw']!r}", flush=True)


if __name__ == "__main__":
    main()
