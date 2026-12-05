from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from prelude_decision.checkpoint import load_checkpoint
from prelude_decision.data import build_calibration_subset
from prelude_decision.eval_suites import build_european_suite, build_noreval_suite
from prelude_decision.evaluate import score_records
from prelude_decision.metrics import summarize_rows, weighted_source_ece
from prelude_decision.quant import (
    collect_activation_hessian_diag,
    load_quantized_checkpoint,
    quantize_backbone_inplace,
    save_quantized_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--calib-jsonl", default=None)
    parser.add_argument("--quantize-attn", action="store_true")
    parser.add_argument("--eval-limit", type=int, default=80)
    parser.add_argument("--eval-dir", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model, tok, _ = load_checkpoint(args.checkpoint, device=args.device, dtype=torch.bfloat16)
    model.merge_lora()
    if args.calib_jsonl:
        calib_recs = [json.loads(l) for l in Path(args.calib_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()][: args.calib_samples]
    else:
        calib_recs = build_calibration_subset(n_samples=args.calib_samples, seed=42)
    hessians = collect_activation_hessian_diag(model, tok, calib_recs, quantize_attn=args.quantize_attn)
    replaced = quantize_backbone_inplace(
        model.lm,
        scheme="w4a16",
        group_size=args.group_size,
        quantize_attn=args.quantize_attn,
        hessian_diags=hessians,
    )
    out = save_quantized_checkpoint(
        model,
        tok,
        args.out,
        scheme="w4a16",
        group_size=args.group_size,
        quantize_attn=args.quantize_attn,
        extra_meta={"quantized_layers": replaced, "calib_samples": len(calib_recs)},
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qmodel, qtok, _ = load_quantized_checkpoint(out, device=args.device)
    if args.eval_dir:
        ed = Path(args.eval_dir)
        recs = [json.loads(l) for l in (ed / "noreval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        recs += [json.loads(l) for l in (ed / "european.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        tv4_path = ed / "transfer_v4_test.jsonl"
        tv4_recs = [json.loads(l) for l in tv4_path.read_text(encoding="utf-8").splitlines() if l.strip()] if tv4_path.exists() else []
    else:
        recs = build_noreval_suite(limit_per_task=args.eval_limit) + build_european_suite(limit_per_source=args.eval_limit)
        tv4_recs = []
    rows, _ = score_records(qmodel, qtok, recs, calibration_mode="dynamic")
    tv4_rows, _ = score_records(qmodel, qtok, tv4_recs, calibration_mode="dynamic") if tv4_recs else ([], None)
    gib = sum(f.stat().st_size for f in Path(out).rglob("*") if f.is_file()) / (1024**3)
    vram = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "scheme": "w4a16",
        "group_size": args.group_size,
        "quantized_layers": replaced,
        "disk_gib": round(gib, 2),
        "vram_gib": round(vram, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "metrics": summarize_rows(rows),
        "weighted_source_ece": weighted_source_ece(rows),
    }
    if tv4_rows:
        summary["transfer_v4_test"] = summarize_rows(tv4_rows)
    (Path(out) / "quant_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
