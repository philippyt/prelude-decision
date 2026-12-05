from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_markdown(
    eval_rep: dict[str, Any] | None,
    layer_rep: dict[str, Any] | None,
    fp8_rep: dict[str, Any] | None,
    w4_rep: dict[str, Any] | None,
    bench_bf16: dict[str, Any] | None,
    bench_fp8: dict[str, Any] | None,
    bench_w4: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    if eval_rep:
        lines.append("## Evaluation Summary")
        lines.append("")
        lines.append("| Suite | N | Acc | Brier | NLL | ECE | Src-ECE | Auto@5 | AURC |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name in ("noreval", "european", "false_friends", "transfer_v4_dev", "transfer_v4_test", "when2call"):
            if name not in eval_rep:
                continue
            sec = eval_rep[name]
            m = sec["overall"]
            sece = sec.get("weighted_source_ece", m["ece"])
            lines.append(
                f"| {name} | {m['n']} | {m['acc']:.4f} | {m['brier']:.4f} | {m['nll']:.4f} | "
                f"{m['ece']:.4f} | {sece:.4f} | {m['auto_at_5']:.4f} | {m['aurc']:.4f} |"
            )
        lines.append("")
        cal = eval_rep["calibration_oof"]
        lines.append("## Calibration Ablation (5-Fold OOF)")
        lines.append("")
        lines.append("| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm_name in ("raw", "static_oof", "dynamic_oof"):
            a = cal["arms"][arm_name]
            lines.append(
                f"| {arm_name} | {a['acc']:.4f} | {a['brier']:.4f} | {a['nll']:.4f} | "
                f"{a['ece']:.4f} | {a['weighted_source_ece']:.4f} | {a['auto_at_5']:.4f} | {a['aurc']:.4f} |"
            )
        lines.append("")
        lines.append("## Stress Tests")
        lines.append("")
        of = eval_rep["order_flips"]
        inj = eval_rep["injection"]
        lines.append(
            f"- Order flips (n={of['n']}): reverse={of['reverse_flip_rate']:.4f}, "
            f"random={of['random_flip_rate']:.4f}, max_abs_prob_diff={of['max_abs_prob_diff']:.6f}"
        )
        lines.append(
            f"- Prompt injection (n={inj['n']}): clean_acc={inj['clean_acc']:.4f}, "
            f"attacked_acc={inj['attacked_acc']:.4f}, planted_follow={inj['planted_follow_rate']:.4f}"
        )
        lines.append("")

    if layer_rep:
        lines.append("## Layer-Depth Probe")
        lines.append("")
        lines.append("| Layer | Acc | Brier | ECE | Src-ECE | Auto@5 |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for layer_k in sorted(layer_rep.keys(), key=int):
            m = layer_rep[layer_k]["overall"]
            sece = layer_rep[layer_k]["weighted_source_ece"]
            lines.append(
                f"| {layer_k} | {m['acc']:.4f} | {m['brier']:.4f} | {m['ece']:.4f} | {sece:.4f} | {m['auto_at_5']:.4f} |"
            )
        lines.append("")

    q_rows = []
    if eval_rep and bench_bf16:
        m = eval_rep["calibration_oof"]["arms"]["dynamic_oof"]
        q_rows.append(("BF16", "-", bench_bf16["vram_gib"], m["acc"], m["brier"], m["weighted_source_ece"], bench_bf16["cases"][0]["cold_p50_ms"], bench_bf16["cases"][1]["warm_prefix_p50_ms"]))
    if fp8_rep:
        m = fp8_rep["metrics"]
        c0 = bench_fp8["cases"][0]["cold_p50_ms"] if bench_fp8 else "-"
        c1 = bench_fp8["cases"][1]["warm_prefix_p50_ms"] if bench_fp8 else "-"
        q_rows.append(("FP8", fp8_rep["disk_gib"], fp8_rep["vram_gib"], m["acc"], m["brier"], fp8_rep["weighted_source_ece"], c0, c1))
    if w4_rep:
        m = w4_rep["metrics"]
        c0 = bench_w4["cases"][0]["cold_p50_ms"] if bench_w4 else "-"
        c1 = bench_w4["cases"][1]["warm_prefix_p50_ms"] if bench_w4 else "-"
        q_rows.append(("W4A16-g64", w4_rep["disk_gib"], w4_rep["vram_gib"], m["acc"], m["brier"], w4_rep["weighted_source_ece"], c0, c1))
    if q_rows:
        lines.append("## Quantization & Serving")
        lines.append("")
        lines.append("| Build | Disk GiB | VRAM GiB | Acc | Brier | Src-ECE | Short p50 ms | Long Warm p50 ms |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in q_rows:
            lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.4f} | {r[4]:.4f} | {r[5]:.4f} | {r[6]} | {r[7]} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", default=None)
    parser.add_argument("--layer-json", default=None)
    parser.add_argument("--fp8-json", default=None)
    parser.add_argument("--w4-json", default=None)
    parser.add_argument("--bench-bf16", default=None)
    parser.add_argument("--bench-fp8", default=None)
    parser.add_argument("--bench-w4", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    md = build_markdown(
        _load(args.eval_json),
        _load(args.layer_json),
        _load(args.fp8_json),
        _load(args.w4_json),
        _load(args.bench_bf16),
        _load(args.bench_fp8),
        _load(args.bench_w4),
    )
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
