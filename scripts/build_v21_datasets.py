from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prelude_decision.data_v11 import _ngrams
from prelude_decision.data_v2 import build_clean_ood_calibration_suite


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _collect_eval_ngrams(eval_paths: list[Path], n: int = 8) -> dict[str, set[tuple[str, ...]]]:
    out: dict[str, set[tuple[str, ...]]] = {}
    for p in eval_paths:
        if not p.exists():
            continue
        ngs: set[tuple[str, ...]] = set()
        for r in _read_jsonl(p):
            st = str(r.get("state", ""))
            if p.name == "when2call.jsonl":
                st = st.split("\n\nAvailable tools:")[0]
            ngs |= _ngrams(st, n)
        out[p.name] = ngs
    return out


def _decontaminate(
    rows: list[dict[str, Any]],
    eval_ngs: dict[str, set[tuple[str, ...]]],
    n: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    removed: Counter[str] = Counter()
    for r in rows:
        st = str(r.get("state", ""))
        if r.get("task_group") == "tool_use":
            st = st.split("\n\nAvailable tools:")[0]
        r_ng = _ngrams(st, n)
        hit = None
        for ename, eng in eval_ngs.items():
            if r_ng & eng:
                hit = ename
                break
        if hit is not None:
            removed[hit] += 1
        else:
            kept.append(r)
    return kept, dict(removed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2b-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--add-jsonls", nargs="*", default=[])
    parser.add_argument("--cap-per-source", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    v2b_dir = Path(args.v2b_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_names = [
        "noreval.jsonl",
        "european.jsonl",
        "false_friends.jsonl",
        "transfer_v4_dev.jsonl",
        "transfer_v4_test.jsonl",
        "when2call.jsonl",
        "nordic_tool_routing.jsonl",
        "injection_guard.jsonl",
        "injection_guard_deepset.jsonl",
    ]
    copied: list[Path] = []
    for name in eval_names:
        src = v2b_dir / name
        dst = out_dir / name
        if src.exists():
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied.append(dst)

    base_train = _read_jsonl(v2b_dir / "train_v2.jsonl")
    base_val = _read_jsonl(v2b_dir / "val_v2.jsonl")

    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in base_train:
        by_src[str(r.get("source", "unknown"))].append(r)
    train_rows: list[dict[str, Any]] = []
    for src in sorted(by_src):
        items = by_src[src]
        rng.shuffle(items)
        cap = 1400 if src in ("ask_gec_train", "mnli_norwegian", "when2call_pref") else args.cap_per_source
        train_rows.extend(items[:cap])

    val_rows = list(base_val)
    for ap in args.add_jsonls:
        p = Path(ap)
        if not p.exists():
            continue
        items = _read_jsonl(p)
        rng.shuffle(items)
        v_n = min(100, max(20, len(items) // 12))
        val_rows.extend(items[:v_n])
        train_rows.extend(items[v_n:])
        print(f"added {p.name}: train={len(items)-v_n} val={v_n}", flush=True)

    eval_ngs = _collect_eval_ngrams(copied, n=8)
    train_clean, rm_tr = _decontaminate(train_rows, eval_ngs, n=8)
    val_clean, rm_va = _decontaminate(val_rows, eval_ngs, n=8)
    rng.shuffle(train_clean)
    rng.shuffle(val_clean)
    _write_jsonl(out_dir / "train_v21.jsonl", train_clean)
    _write_jsonl(out_dir / "val_v21.jsonl", val_clean)

    cal_ood = build_clean_ood_calibration_suite(out_dir / "val_v21.jsonl", seed=args.seed)
    cal_clean, rm_cal = _decontaminate(cal_ood, eval_ngs, n=8)
    _write_jsonl(out_dir / "cal_ood_v21.jsonl", cal_clean)

    tv4_dev = _read_jsonl(out_dir / "transfer_v4_dev.jsonl") if (out_dir / "transfer_v4_dev.jsonl").exists() else []
    ood_only_cal = [r for r in cal_clean if str(r.get("source", "")).startswith("cal_") or r.get("source") == "ask_gec_validation"]
    rng.shuffle(ood_only_cal)
    select_ood = tv4_dev + ood_only_cal[:400]
    rng.shuffle(select_ood)
    _write_jsonl(out_dir / "select_ood_v21.jsonl", select_ood)

    summary = {
        "train_n": len(train_clean),
        "val_n": len(val_clean),
        "cal_ood_n": len(cal_clean),
        "select_ood_n": len(select_ood),
        "train_sources_n": len({str(r.get("source", "")) for r in train_clean}),
        "removed_train_8gram": rm_tr,
        "removed_val_8gram": rm_va,
        "removed_cal_8gram": rm_cal,
        "train_langs": dict(Counter(str(r.get("lang", "unknown")) for r in train_clean).most_common()),
    }
    (out_dir / "v21_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
