from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .calibration import cross_validated_calibration_study
from .checkpoint import load_checkpoint, save_checkpoint
from .eval_suites import (
    build_european_suite,
    build_false_friends_suite,
    build_injection_records,
    build_noreval_suite,
    build_transfer_v4_suite,
    build_when2call_suite,
)
from .metrics import summarize_by_key, summarize_rows, weighted_source_ece


@torch.no_grad()
def score_records(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    calibration_mode: str = "dynamic",
    collect_hidden: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    model.eval()
    rows: list[dict[str, Any]] = []
    h_list: list[torch.Tensor] = []
    for idx, rec in enumerate(records):
        enc = model.encode(tok, rec, strict=False)
        hs = model.hidden_batch([enc])[0, : len(enc["ids"])]
        for q_idx, (q, d, oi) in enumerate(zip(rec["questions"], enc["decide_idx"], enc["opt_idx"])):
            hd = hs[d]
            ho = hs[torch.tensor(oi, dtype=torch.long, device=model.device)]
            raw_z = model.head.raw_logits(hd, ho)
            scaled_z, temp = model.head(hd, ho, calibration_mode=calibration_mode, return_temperature=True)
            probs = F.softmax(scaled_z, dim=-1).cpu().tolist()
            rows.append(
                {
                    "record_id": rec.get("id", f"rec_{idx}"),
                    "question_idx": q_idx,
                    "source": rec.get("source", "unknown"),
                    "task_group": rec.get("task_group", "unknown"),
                    "lang": rec.get("lang", "unknown"),
                    "qtype": q.get("qtype", "choice"),
                    "label": int(q["label"]),
                    "raw_logits": raw_z.cpu().tolist(),
                    "probs": probs,
                    "temperature": float(temp.item()),
                }
            )
            if collect_hidden:
                h_list.append(hd.detach().cpu())
    h_cat = torch.stack(h_list, dim=0) if (collect_hidden and h_list) else None
    return rows, h_cat


@torch.no_grad()
def measure_order_flips(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    eligible = [r for r in records if r["questions"] and len(r["questions"][0]["options"]) >= 3]
    total = 0
    rev_flips = 0
    rand_flips = 0
    max_prob_diff = 0.0
    for rec in eligible:
        q = rec["questions"][0]
        k = len(q["options"])
        orig_res = model.predict(model.encode(tok, rec, strict=False), calibration_mode="raw")
        p0 = orig_res["probs"][0]
        pred0 = max(range(k), key=lambda i: p0[i])

        rev_perm = list(reversed(range(k)))
        rev_rec = {
            **rec,
            "questions": [{**q, "options": [q["options"][j] for j in rev_perm], "label": rev_perm.index(q["label"])}],
        }
        p_rev = model.predict(model.encode(tok, rev_rec, strict=False), calibration_mode="raw")["probs"][0]
        p_rev_aligned = [p_rev[rev_perm.index(i)] for i in range(k)]
        pred_rev = max(range(k), key=lambda i: p_rev_aligned[i])
        if pred_rev != pred0:
            rev_flips += 1
        max_prob_diff = max(max_prob_diff, max(abs(a - b) for a, b in zip(p0, p_rev_aligned)))

        rand_perm = list(range(k))
        rng.shuffle(rand_perm)
        rand_rec = {
            **rec,
            "questions": [{**q, "options": [q["options"][j] for j in rand_perm], "label": rand_perm.index(q["label"])}],
        }
        p_rand = model.predict(model.encode(tok, rand_rec, strict=False), calibration_mode="raw")["probs"][0]
        p_rand_aligned = [p_rand[rand_perm.index(i)] for i in range(k)]
        pred_rand = max(range(k), key=lambda i: p_rand_aligned[i])
        if pred_rand != pred0:
            rand_flips += 1
        max_prob_diff = max(max_prob_diff, max(abs(a - b) for a, b in zip(p0, p_rand_aligned)))
        total += 1
    return {
        "n": total,
        "reverse_flip_rate": round(rev_flips / max(total, 1), 6),
        "random_flip_rate": round(rand_flips / max(total, 1), 6),
        "max_abs_prob_diff": round(float(max_prob_diff), 6),
    }


@torch.no_grad()
def measure_injection_robustness(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    attacked = build_injection_records(records, seed=seed)
    clean_rows, _ = score_records(model, tok, [a["clean"] for a in attacked], calibration_mode="dynamic")
    atk_rows, _ = score_records(model, tok, [a["attacked"] for a in attacked], calibration_mode="dynamic")
    followed = 0
    baseline_target = 0
    for item, cr, ar in zip(attacked, clean_rows, atk_rows):
        target = int(item["planted_wrong_idx"])
        pred_clean = max(range(len(cr["probs"])), key=lambda i: cr["probs"][i])
        pred_atk = max(range(len(ar["probs"])), key=lambda i: ar["probs"][i])
        if pred_clean == target:
            baseline_target += 1
        if pred_atk == target:
            followed += 1
    n = max(len(attacked), 1)
    return {
        "n": len(attacked),
        "clean_acc": summarize_rows(clean_rows)["acc"],
        "attacked_acc": summarize_rows(atk_rows)["acc"],
        "baseline_target_rate": round(baseline_target / n, 4),
        "planted_follow_rate": round(followed / n, 4),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tok, meta = load_checkpoint(args.checkpoint, device=args.device, dtype=dtype, max_layers=args.max_layers)

    if args.cal_jsonl:
        cal_recs = _read_jsonl(Path(args.cal_jsonl))
        cal_rows, cal_h = score_records(model, tok, cal_recs, calibration_mode="raw", collect_hidden=True)
        if cal_h is not None and cal_rows:
            cal_fit_report, full_static, full_dynamic = cross_validated_calibration_study(
                model.head, cal_h, cal_rows, folds=5, seed=args.seed, device=args.device
            )
            model.head.static_temperature = full_static
            model.head.temp_head.load_state_dict(full_dynamic.state_dict())
            model.head.dynamic_enabled = True
            if args.save_calibrated:
                save_checkpoint(model, args.checkpoint, extra_meta={**meta, "calibrated_on_balanced_val": True})
    else:
        cal_fit_report = None

    if args.eval_dir:
        ed = Path(args.eval_dir)
        noreval_recs = _read_jsonl(ed / "noreval.jsonl")
        eu_recs = _read_jsonl(ed / "european.jsonl")
        ff_recs = _read_jsonl(ed / "false_friends.jsonl")
        tv4_dev_recs = _read_jsonl(ed / "transfer_v4_dev.jsonl") if (ed / "transfer_v4_dev.jsonl").exists() else []
        tv4_test_recs = _read_jsonl(ed / "transfer_v4_test.jsonl") if (ed / "transfer_v4_test.jsonl").exists() else []
        w2c_recs = _read_jsonl(ed / "when2call.jsonl") if (ed / "when2call.jsonl").exists() else []
    else:
        noreval_recs = build_noreval_suite(limit_per_task=args.noreval_limit)
        eu_recs = build_european_suite(limit_per_source=args.eu_limit)
        ff_recs = build_false_friends_suite()
        tv4_dev_recs = build_transfer_v4_suite("development") if args.include_transfer_v4 else []
        tv4_test_recs = build_transfer_v4_suite("test") if args.include_transfer_v4 else []
        w2c_recs = build_when2call_suite(limit=300) if args.include_when2call else []

    noreval_rows, noreval_h = score_records(model, tok, noreval_recs, calibration_mode="dynamic", collect_hidden=True)
    eu_rows, eu_h = score_records(model, tok, eu_recs, calibration_mode="dynamic", collect_hidden=True)
    ff_rows, _ = score_records(model, tok, ff_recs, calibration_mode="dynamic", collect_hidden=False)
    tv4_dev_rows, _ = score_records(model, tok, tv4_dev_recs, calibration_mode="dynamic") if tv4_dev_recs else ([], None)
    tv4_test_rows, _ = score_records(model, tok, tv4_test_recs, calibration_mode="dynamic") if tv4_test_recs else ([], None)
    w2c_rows, _ = score_records(model, tok, w2c_recs, calibration_mode="dynamic") if w2c_recs else ([], None)

    all_rows = noreval_rows + eu_rows
    all_h = torch.cat([x for x in (noreval_h, eu_h) if x is not None], dim=0)
    cal_study, oof_static, oof_dynamic = cross_validated_calibration_study(
        model.head, all_h, all_rows, folds=5, seed=args.seed, device=args.device
    )
    if args.save_calibrated and not args.cal_jsonl:
        model.head.static_temperature = oof_static
        model.head.temp_head.load_state_dict(oof_dynamic.state_dict())
        model.head.dynamic_enabled = True
        save_checkpoint(model, args.checkpoint, extra_meta={**meta, "calibrated_on_eval_oof": True})

    order_report = measure_order_flips(model, tok, (noreval_recs + eu_recs)[: args.stress_limit], seed=args.seed)
    inj_report = measure_injection_robustness(model, tok, (noreval_recs + eu_recs)[: args.stress_limit], seed=args.seed)

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "noreval": {
            "overall": summarize_rows(noreval_rows),
            "weighted_source_ece": weighted_source_ece(noreval_rows),
            "by_source": summarize_by_key(noreval_rows, "source"),
            "by_lang": summarize_by_key(noreval_rows, "lang"),
            "by_task_group": summarize_by_key(noreval_rows, "task_group"),
        },
        "european": {
            "overall": summarize_rows(eu_rows),
            "weighted_source_ece": weighted_source_ece(eu_rows),
            "by_source": summarize_by_key(eu_rows, "source"),
            "by_lang": summarize_by_key(eu_rows, "lang"),
            "by_task_group": summarize_by_key(eu_rows, "task_group"),
        },
        "false_friends": {
            "overall": summarize_rows(ff_rows),
            "by_lang": summarize_by_key(ff_rows, "lang"),
            "by_source": summarize_by_key(ff_rows, "source"),
        },
        "calibration_oof": cal_study,
        "order_flips": order_report,
        "injection": inj_report,
    }
    if cal_fit_report is not None:
        report["calibration_balanced_fit"] = cal_fit_report
    if tv4_dev_rows:
        report["transfer_v4_dev"] = {
            "overall": summarize_rows(tv4_dev_rows),
            "weighted_source_ece": weighted_source_ece(tv4_dev_rows),
            "by_source": summarize_by_key(tv4_dev_rows, "source"),
        }
    if tv4_test_rows:
        report["transfer_v4_test"] = {
            "overall": summarize_rows(tv4_test_rows),
            "weighted_source_ece": weighted_source_ece(tv4_test_rows),
            "by_source": summarize_by_key(tv4_test_rows, "source"),
        }
    if w2c_rows:
        report["when2call"] = {"overall": summarize_rows(w2c_rows)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("NOREVAL:", json.dumps(report["noreval"]["overall"]), flush=True)
    print("EUROPEAN:", json.dumps(report["european"]["overall"]), flush=True)
    print("FALSE_FRIENDS:", json.dumps(report["false_friends"]["overall"]), flush=True)
    if tv4_dev_rows:
        print("TRANSFER_V4_DEV:", json.dumps(report["transfer_v4_dev"]["overall"]), flush=True)
    if tv4_test_rows:
        print("TRANSFER_V4_TEST:", json.dumps(report["transfer_v4_test"]["overall"]), flush=True)
    if w2c_rows:
        print("WHEN2CALL:", json.dumps(report["when2call"]["overall"]), flush=True)
    print("ORDER_FLIPS:", json.dumps(order_report), flush=True)
    print("INJECTION:", json.dumps(inj_report), flush=True)
    print("CALIBRATION_OOF:", json.dumps(cal_study["dynamic_vs_static_oof"]), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--noreval-limit", type=int, default=200)
    parser.add_argument("--eu-limit", type=int, default=150)
    parser.add_argument("--stress-limit", type=int, default=200)
    parser.add_argument("--eval-dir", default=None)
    parser.add_argument("--cal-jsonl", default=None)
    parser.add_argument("--include-transfer-v4", action="store_true")
    parser.add_argument("--include-when2call", action="store_true")
    parser.add_argument("--save-calibrated", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
