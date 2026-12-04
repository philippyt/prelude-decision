from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint
from .eval_suites import build_european_suite, build_noreval_suite
from .head import DecisionHead
from .metrics import summarize_by_key, summarize_rows, weighted_source_ece


def fit_probe_head(
    h_dec: torch.Tensor,
    h_opts: list[torch.Tensor],
    labels: list[int],
    pointer_dim: int = 256,
    steps: int = 250,
    lr: float = 3e-3,
    device: str | torch.device = "cuda",
) -> DecisionHead:
    dev = torch.device(device)
    head = DecisionHead(h_dec.shape[-1], pointer_dim=pointer_dim).to(device=dev, dtype=torch.float32)
    head.train()
    hd = h_dec.to(device=dev, dtype=torch.float32)
    ho_list = [x.to(device=dev, dtype=torch.float32) for x in h_opts]
    y_t = torch.tensor(labels, dtype=torch.long, device=dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        losses = []
        for i in range(len(labels)):
            z = head.raw_logits(hd[i], ho_list[i])
            losses.append(F.cross_entropy(z[None], y_t[i : i + 1]))
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()
    head.eval()
    return head


@torch.no_grad()
def collect_layer_states(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    layers: list[int],
) -> tuple[dict[int, tuple[torch.Tensor, list[torch.Tensor]]], list[dict[str, Any]]]:
    store_d: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    store_o: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    meta_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        enc = model.encode(tok, rec, strict=False)
        _, all_hs = model.hidden_batch([enc], output_hidden_states=True)
        for q_idx, (q, d, oi) in enumerate(zip(rec["questions"], enc["decide_idx"], enc["opt_idx"])):
            meta_rows.append(
                {
                    "record_id": rec.get("id", f"rec_{idx}"),
                    "question_idx": q_idx,
                    "source": rec.get("source", "unknown"),
                    "task_group": rec.get("task_group", "unknown"),
                    "lang": rec.get("lang", "unknown"),
                    "label": int(q["label"]),
                }
            )
            oi_t = torch.tensor(oi, dtype=torch.long, device=model.device)
            for l in layers:
                hl = all_hs[l][0].float()
                store_d[l].append(hl[d].cpu())
                store_o[l].append(hl[oi_t].cpu())
    packed = {l: (torch.stack(store_d[l], dim=0), store_o[l]) for l in layers}
    return packed, meta_rows


def run_layer_probe(args: argparse.Namespace) -> dict[str, Any]:
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tok, _ = load_checkpoint(args.checkpoint, device=args.device, dtype=dtype)
    layers = [int(x) for x in args.layers.split(",")]
    if args.eval_dir:
        ed = Path(args.eval_dir)
        nr = [json.loads(l) for l in (ed / "noreval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        eu = [json.loads(l) for l in (ed / "european.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        records = nr[: args.limit * 5] + eu[: args.limit * 5]
    else:
        records = build_noreval_suite(limit_per_task=args.limit) + build_european_suite(limit_per_source=args.limit)
    packed, meta_rows = collect_layer_states(model, tok, records, layers)
    n = len(meta_rows)
    split = int(0.6 * n)
    results: dict[str, Any] = {}
    for l in layers:
        hd_all, ho_all = packed[l]
        tr_d, va_d = hd_all[:split], hd_all[split:]
        tr_o, va_o = ho_all[:split], ho_all[split:]
        tr_y = [m["label"] for m in meta_rows[:split]]
        probe = fit_probe_head(tr_d, tr_o, tr_y, pointer_dim=256, steps=args.steps, device=args.device)
        eval_rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for i, m in enumerate(meta_rows[split:]):
                z = probe.raw_logits(
                    va_d[i].to(args.device),
                    va_o[i].to(args.device),
                )
                p = F.softmax(z, dim=-1).cpu().tolist()
                eval_rows.append({**m, "probs": p})
        results[str(l)] = {
            "overall": summarize_rows(eval_rows),
            "weighted_source_ece": weighted_source_ece(eval_rows),
            "by_task_group": summarize_by_key(eval_rows, "task_group"),
        }
        print(f"layer {l}: {json.dumps(results[str(l)]['overall'])}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layers", default="12,18,24,28,32,36")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--eval-dir", default=None)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_layer_probe(args)


if __name__ == "__main__":
    main()
