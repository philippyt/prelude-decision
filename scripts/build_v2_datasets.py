from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from prelude_decision.data_v11 import _ngrams
from prelude_decision.data_v2 import build_clean_ood_calibration_suite, build_v2_corpus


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
    parser.add_argument("--v12-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--synth", nargs="*", default=[])
    parser.add_argument("--max-en-per-source", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    v12_dir = Path(args.v12_dir)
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
        src = v12_dir / name
        dst = out_dir / name
        if src.exists():
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied.append(dst)

    train_v2, val_v2 = build_v2_corpus(
        base_train_jsonl=v12_dir / "train_v12.jsonl",
        base_val_jsonl=v12_dir / "val_v12.jsonl",
        synthetic_jsonls=[Path(s) for s in args.synth],
        max_en_per_source=args.max_en_per_source,
        seed=args.seed,
    )

    eval_ngs = _collect_eval_ngrams(copied, n=8)
    train_clean, rm_tr = _decontaminate(train_v2, eval_ngs, n=8)
    val_clean, rm_va = _decontaminate(val_v2, eval_ngs, n=8)
    _write_jsonl(out_dir / "train_v2.jsonl", train_clean)
    _write_jsonl(out_dir / "val_v2.jsonl", val_clean)

    cal_ood = build_clean_ood_calibration_suite(out_dir / "val_v2.jsonl", seed=args.seed)
    cal_clean, rm_cal = _decontaminate(cal_ood, eval_ngs, n=8)
    _write_jsonl(out_dir / "cal_ood_v2.jsonl", cal_clean)

    lang_counts = Counter(str(r.get("lang", "unknown")) for r in train_clean)
    src_counts = Counter(str(r.get("source", "unknown")) for r in train_clean)
    cal_srcs = Counter(str(r.get("source", "unknown")) for r in cal_clean)
    summary = {
        "train_n": len(train_clean),
        "val_n": len(val_clean),
        "cal_ood_n": len(cal_clean),
        "removed_train_8gram": rm_tr,
        "removed_val_8gram": rm_va,
        "removed_cal_8gram": rm_cal,
        "train_langs": dict(lang_counts.most_common()),
        "train_sources_n": len(src_counts),
        "cal_ood_sources": dict(cal_srcs.most_common(12)),
    }
    (out_dir / "v2_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
