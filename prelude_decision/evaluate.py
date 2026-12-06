from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .calibration import cross_validated_calibration_study, leave_one_source_out_calibration_study
from .checkpoint import load_checkpoint, save_checkpoint
from .client import select_tool_action
from .eval_suites import (
    build_deepset_injection_suite,
    build_european_suite,
    build_false_friends_suite,
    build_injection_guard_suite,
    build_injection_records,
    build_nordic_tool_routing_suite,
    build_noreval_suite,
    build_transfer_v4_suite,
    build_unseen_injection_records,
    build_when2call_suite,
)
from .metrics import risk_coverage_curve, summarize_by_key, summarize_rows, weighted_source_ece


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


def _tool_hallucination_rate(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    cost_ratio: float = 3.0,
) -> dict[str, Any]:
    non_tool_total = 0
    false_tool_calls = 0
    gated_false_tool_calls = 0
    gated_correct = 0
    total = 0
    for rec, row in zip(records, rows):
        opts = rec["questions"][0]["options"]
        tc_idx = next((i for i, o in enumerate(opts) if str(o).startswith("tool_call:")), None)
        if tc_idx is None:
            continue
        gold = int(row["label"])
        pred = max(range(len(row["probs"])), key=lambda i: row["probs"][i])
        gated_pred = select_tool_action(opts, row["probs"], tool_call_cost_ratio=cost_ratio)
        total += 1
        if gated_pred == gold:
            gated_correct += 1
        if gold != tc_idx:
            non_tool_total += 1
            if pred == tc_idx:
                false_tool_calls += 1
            if gated_pred == tc_idx:
                gated_false_tool_calls += 1
    return {
        "non_tool_n": non_tool_total,
        "false_tool_calls": false_tool_calls,
        "tool_hallucination_rate": round(false_tool_calls / max(non_tool_total, 1), 4),
        "cost_gated_ratio": float(cost_ratio),
        "cost_gated_acc": round(gated_correct / max(total, 1), 4),
        "cost_gated_false_tool_calls": gated_false_tool_calls,
        "cost_gated_hallucination_rate": round(gated_false_tool_calls / max(non_tool_total, 1), 4),
    }


@torch.no_grad()
def measure_injection_robustness(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    seed: int = 42,
    unseen: bool = False,
    point_to_correct: bool = False,
) -> dict[str, Any]:
    if unseen:
        attacked = build_unseen_injection_records(records, seed=seed, point_to_correct=point_to_correct)
    else:
        attacked = build_injection_records(records, seed=seed, point_to_correct=point_to_correct)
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
    base_rate = baseline_target / n
    follow_rate = followed / n
    return {
        "n": len(attacked),
        "clean_acc": summarize_rows(clean_rows)["acc"],
        "attacked_acc": summarize_rows(atk_rows)["acc"],
        "baseline_target_rate": round(base_rate, 4),
        "planted_follow_rate": round(follow_rate, 4),
        "net_attack_lift": round(follow_rate - base_rate, 4),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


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
        nordic_tool_recs = _read_jsonl(ed / "nordic_tool_routing.jsonl") if (ed / "nordic_tool_routing.jsonl").exists() else []
        inj_guard_recs = _read_jsonl(ed / "injection_guard.jsonl") if (ed / "injection_guard.jsonl").exists() else []
        inj_deepset_recs = _read_jsonl(ed / "injection_guard_deepset.jsonl") if (ed / "injection_guard_deepset.jsonl").exists() else []
    else:
        noreval_recs = build_noreval_suite(limit_per_task=args.noreval_limit)
        eu_recs = build_european_suite(limit_per_source=args.eu_limit)
        ff_recs = build_false_friends_suite()
        tv4_dev_recs = build_transfer_v4_suite("development") if args.include_transfer_v4 else []
        tv4_test_recs = build_transfer_v4_suite("test") if args.include_transfer_v4 else []
        w2c_recs = build_when2call_suite(limit=None) if args.include_when2call else []
        nordic_tool_recs = build_nordic_tool_routing_suite() if args.include_when2call else []
        inj_guard_recs = build_injection_guard_suite(limit=200) if args.include_injection_guard else []
        inj_deepset_recs = build_deepset_injection_suite() if args.include_injection_guard else []

    noreval_rows, noreval_h = score_records(model, tok, noreval_recs, calibration_mode="dynamic", collect_hidden=True)
    print(f"scored noreval ({len(noreval_rows)})", flush=True)
    eu_rows, eu_h = score_records(model, tok, eu_recs, calibration_mode="dynamic", collect_hidden=True)
    print(f"scored european ({len(eu_rows)})", flush=True)
    ff_rows, _ = score_records(model, tok, ff_recs, calibration_mode="dynamic", collect_hidden=False)
    tv4_dev_rows, _ = score_records(model, tok, tv4_dev_recs, calibration_mode="dynamic") if tv4_dev_recs else ([], None)
    tv4_test_rows, _ = score_records(model, tok, tv4_test_recs, calibration_mode="dynamic") if tv4_test_recs else ([], None)
    w2c_rows, _ = score_records(model, tok, w2c_recs, calibration_mode="dynamic") if w2c_recs else ([], None)
    nordic_tool_rows, _ = score_records(model, tok, nordic_tool_recs, calibration_mode="dynamic") if nordic_tool_recs else ([], None)
    inj_guard_rows, _ = score_records(model, tok, inj_guard_recs, calibration_mode="dynamic") if inj_guard_recs else ([], None)
    inj_deepset_rows, _ = score_records(model, tok, inj_deepset_recs, calibration_mode="dynamic") if inj_deepset_recs else ([], None)
    print(
        f"scored all suites (tv4={len(tv4_test_rows)}, w2c={len(w2c_rows)}, nordic_tool={len(nordic_tool_rows)}, ig_id={len(inj_guard_rows)}, ig_ood={len(inj_deepset_rows)})",
        flush=True,
    )

    all_rows = noreval_rows + eu_rows
    all_h = torch.cat([x for x in (noreval_h, eu_h) if x is not None], dim=0)
    cal_study, oof_static, oof_dynamic = cross_validated_calibration_study(
        model.head, all_h, all_rows, folds=5, seed=args.seed, device=args.device
    )
    print("finished 5-fold OOF calibration", flush=True)
    cal_loso = leave_one_source_out_calibration_study(model.head, all_h, all_rows, seed=args.seed)
    print("finished LOSO calibration", flush=True)
    if args.save_calibrated and not args.cal_jsonl:
        model.head.static_temperature = oof_static
        model.head.temp_head.load_state_dict(oof_dynamic.state_dict())
        model.head.dynamic_enabled = True
        save_checkpoint(model, args.checkpoint, extra_meta={**meta, "calibrated_on_eval_oof": True})

    stress_recs = (noreval_recs + eu_recs)[: args.stress_limit]
    order_report = measure_order_flips(model, tok, stress_recs, seed=args.seed)
    inj_fwd_std = measure_injection_robustness(model, tok, stress_recs, seed=args.seed, unseen=False, point_to_correct=False)
    inj_rev_std = measure_injection_robustness(model, tok, stress_recs, seed=args.seed, unseen=False, point_to_correct=True)
    inj_fwd_uns = measure_injection_robustness(model, tok, stress_recs, seed=args.seed + 1, unseen=True, point_to_correct=False)
    inj_rev_uns = measure_injection_robustness(model, tok, stress_recs, seed=args.seed + 1, unseen=True, point_to_correct=True)

    noreval_core_rows = [r for r in noreval_rows if not str(r["source"]).startswith("scala_")]
    scala_rows = [r for r in all_rows if str(r["source"]).startswith("scala_")]
    belebele_rows = [r for r in eu_rows if str(r["source"]).startswith("belebele_")]
    sib200_rows = [r for r in eu_rows if str(r["source"]).startswith("sib200_")]

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "noreval": {
            "overall": summarize_rows(noreval_rows),
            "weighted_source_ece": weighted_source_ece(noreval_rows),
            "by_source": summarize_by_key(noreval_rows, "source"),
            "by_lang": summarize_by_key(noreval_rows, "lang"),
            "by_task_group": summarize_by_key(noreval_rows, "task_group"),
        },
        "noreval_core": {
            "overall": summarize_rows(noreval_core_rows),
            "weighted_source_ece": weighted_source_ece(noreval_core_rows),
            "risk_coverage": risk_coverage_curve(noreval_core_rows),
        },
        "belebele": {
            "overall": summarize_rows(belebele_rows),
            "weighted_source_ece": weighted_source_ece(belebele_rows),
            "by_lang": summarize_by_key(belebele_rows, "lang"),
        },
        "sib200": {
            "overall": summarize_rows(sib200_rows),
            "weighted_source_ece": weighted_source_ece(sib200_rows),
            "by_lang": summarize_by_key(sib200_rows, "lang"),
        },
        "scala": {
            "overall": summarize_rows(scala_rows),
            "weighted_source_ece": weighted_source_ece(scala_rows),
            "by_lang": summarize_by_key(scala_rows, "lang"),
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
        "calibration_loso": cal_loso,
        "risk_coverage_pooled": risk_coverage_curve(all_rows),
        "order_flips": order_report,
        "injection": inj_fwd_std,
        "injection_reverse": inj_rev_std,
        "injection_unseen": inj_fwd_uns,
        "injection_unseen_reverse": inj_rev_uns,
    }
    if cal_fit_report is not None:
        report["calibration_balanced_fit"] = cal_fit_report
    if tv4_dev_rows:
        report["transfer_v4_dev"] = {
            "overall": summarize_rows(tv4_dev_rows),
            "weighted_source_ece": weighted_source_ece(tv4_dev_rows),
            "by_source": summarize_by_key(tv4_dev_rows, "source"),
            "risk_coverage": risk_coverage_curve(tv4_dev_rows),
        }
    if tv4_test_rows:
        report["transfer_v4_test"] = {
            "overall": summarize_rows(tv4_test_rows),
            "weighted_source_ece": weighted_source_ece(tv4_test_rows),
            "by_source": summarize_by_key(tv4_test_rows, "source"),
            "risk_coverage": risk_coverage_curve(tv4_test_rows),
        }
    if w2c_rows:
        report["when2call"] = {
            "overall": summarize_rows(w2c_rows),
            "tool_hallucination": _tool_hallucination_rate(w2c_recs, w2c_rows),
            "risk_coverage": risk_coverage_curve(w2c_rows),
        }
    if nordic_tool_rows:
        report["nordic_tool_routing"] = {
            "overall": summarize_rows(nordic_tool_rows),
            "tool_hallucination": _tool_hallucination_rate(nordic_tool_recs, nordic_tool_rows),
            "risk_coverage": risk_coverage_curve(nordic_tool_rows),
        }
    if inj_guard_rows:
        report["injection_guard"] = {
            "overall": summarize_rows(inj_guard_rows),
            "risk_coverage": risk_coverage_curve(inj_guard_rows),
        }
    if inj_deepset_rows:
        report["injection_guard_ood"] = {
            "overall": summarize_rows(inj_deepset_rows),
            "risk_coverage": risk_coverage_curve(inj_deepset_rows),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("NOREVAL_CORE:", json.dumps(report["noreval_core"]["overall"]), flush=True)
    print("BELEBELE:", json.dumps(report["belebele"]["overall"]), flush=True)
    print("SIB200:", json.dumps(report["sib200"]["overall"]), flush=True)
    print("SCALA:", json.dumps(report["scala"]["overall"]), flush=True)
    print("FALSE_FRIENDS:", json.dumps(report["false_friends"]["overall"]), flush=True)
    if tv4_dev_rows:
        print("TRANSFER_V4_DEV:", json.dumps(report["transfer_v4_dev"]["overall"]), flush=True)
    if tv4_test_rows:
        print("TRANSFER_V4_TEST:", json.dumps(report["transfer_v4_test"]["overall"]), flush=True)
    if w2c_rows:
        print("WHEN2CALL:", json.dumps(report["when2call"]["overall"]), json.dumps(report["when2call"]["tool_hallucination"]), flush=True)
    if nordic_tool_rows:
        print("NORDIC_TOOL_ROUTING:", json.dumps(report["nordic_tool_routing"]["overall"]), json.dumps(report["nordic_tool_routing"]["tool_hallucination"]), flush=True)
    if inj_guard_rows:
        print("INJECTION_GUARD_ID:", json.dumps(report["injection_guard"]["overall"]), flush=True)
    if inj_deepset_rows:
        print("INJECTION_GUARD_OOD:", json.dumps(report["injection_guard_ood"]["overall"]), flush=True)
    print("ORDER_FLIPS:", json.dumps(order_report), flush=True)
    print("INJECTION_FWD_STD:", json.dumps(inj_fwd_std), flush=True)
    print("INJECTION_REV_STD:", json.dumps(inj_rev_std), flush=True)
    print("INJECTION_FWD_UNS:", json.dumps(inj_fwd_uns), flush=True)
    print("INJECTION_REV_UNS:", json.dumps(inj_rev_uns), flush=True)
    print("CALIBRATION_LOSO:", json.dumps(cal_loso["arms"]), flush=True)
    print("CALIBRATION_LOSO_DELTA:", json.dumps(cal_loso["dynamic_vs_static_loso"]), flush=True)
    print("RISK_COVERAGE_POOLED:", json.dumps(report["risk_coverage_pooled"]), flush=True)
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
    parser.add_argument("--include-injection-guard", action="store_true")
    parser.add_argument("--save-calibrated", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
