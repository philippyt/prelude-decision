from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

import numpy as np


def softmax_np(logits: list[float] | np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def compute_ece(confs: np.ndarray, corrects: np.ndarray, n_bins: int = 15) -> float:
    if len(confs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(confs[mask])) - float(np.mean(corrects[mask])))
    return float(ece)


def compute_auto_at_budget(confs: np.ndarray, corrects: np.ndarray, budget: float = 0.05) -> float:
    n = len(confs)
    if n == 0:
        return 0.0
    order = np.argsort(-confs, kind="mergesort")
    errs = 1.0 - corrects[order]
    cum_err = np.cumsum(errs) / np.arange(1, n + 1, dtype=np.float64)
    ok = np.where(cum_err <= budget + 1e-12)[0]
    return float((int(ok[-1]) + 1) / n) if len(ok) > 0 else 0.0


def compute_aurc(confs: np.ndarray, corrects: np.ndarray) -> float:
    n = len(confs)
    if n == 0:
        return 0.0
    order = np.argsort(-confs, kind="mergesort")
    errs = 1.0 - corrects[order]
    risks = np.cumsum(errs) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(risks))


def risk_coverage_curve(
    rows: list[dict[str, Any]],
    coverages: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> dict[str, float]:
    if not rows:
        return {f"err@{int(c * 100)}": 0.0 for c in coverages}
    confs = []
    corrects = []
    for r in rows:
        p = np.asarray(r["probs"], dtype=np.float64)
        p = np.clip(p, 1e-9, 1.0)
        p = p / np.sum(p)
        pred = int(np.argmax(p))
        confs.append(float(p[pred]))
        corrects.append(1.0 if pred == int(r["label"]) else 0.0)
    c_arr = np.asarray(confs, dtype=np.float64)
    y_arr = np.asarray(corrects, dtype=np.float64)
    order = np.argsort(-c_arr, kind="mergesort")
    errs = 1.0 - y_arr[order]
    n = len(rows)
    out: dict[str, float] = {}
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        out[f"err@{int(cov * 100)}"] = round(float(np.mean(errs[:k])), 4)
    return out


def summarize_rows(rows: list[dict[str, Any]], n_bins: int = 15) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "acc": 0.0,
            "brier": 0.0,
            "nll": 0.0,
            "ece": 0.0,
            "mean_conf": 0.0,
            "conf_gap": 0.0,
            "auto_at_5": 0.0,
            "aurc": 0.0,
            "chance_corrected_skill": 0.0,
        }
    confs = []
    corrects = []
    briers = []
    nlls = []
    chances = []
    for r in rows:
        p = np.asarray(r["probs"], dtype=np.float64)
        p = np.clip(p, 1e-9, 1.0)
        p = p / np.sum(p)
        y = int(r["label"])
        pred = int(np.argmax(p))
        confs.append(float(p[pred]))
        corrects.append(1.0 if pred == y else 0.0)
        onehot = np.zeros_like(p)
        onehot[y] = 1.0
        briers.append(float(np.sum((p - onehot) ** 2)))
        nlls.append(float(-math.log(float(p[y]))))
        chances.append(1.0 / len(p))
    c_arr = np.asarray(confs, dtype=np.float64)
    y_arr = np.asarray(corrects, dtype=np.float64)
    acc = float(np.mean(y_arr))
    mean_conf = float(np.mean(c_arr))
    chance = float(np.mean(chances))
    skill = (acc - chance) / max(1.0 - chance, 1e-9)
    return {
        "n": len(rows),
        "acc": round(acc, 4),
        "brier": round(float(np.mean(briers)), 4),
        "nll": round(float(np.mean(nlls)), 4),
        "ece": round(compute_ece(c_arr, y_arr, n_bins=n_bins), 4),
        "mean_conf": round(mean_conf, 4),
        "conf_gap": round(mean_conf - acc, 4),
        "auto_at_5": round(compute_auto_at_budget(c_arr, y_arr, budget=0.05), 4),
        "aurc": round(compute_aurc(c_arr, y_arr), 4),
        "chance_corrected_skill": round(skill, 4),
    }


def summarize_by_key(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key, "unknown"))].append(r)
    return {k: summarize_rows(v) for k, v in sorted(groups.items())}


def weighted_source_ece(rows: list[dict[str, Any]], source_key: str = "source") -> float:
    by_src = summarize_by_key(rows, source_key)
    if not by_src:
        return 0.0
    total = sum(v["n"] for v in by_src.values())
    if total == 0:
        return 0.0
    return round(float(sum(v["ece"] * v["n"] for v in by_src.values()) / total), 4)


def paired_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str = "ece",
    samples: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    if len(rows_a) != len(rows_b) or not rows_a:
        raise ValueError("paired_bootstrap requires equal non-empty row lists")
    rng = random.Random(seed)
    n = len(rows_a)
    base_a = summarize_rows(rows_a)[metric]
    base_b = summarize_rows(rows_b)[metric]
    deltas: list[float] = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [rows_a[i] for i in idx]
        sb = [rows_b[i] for i in idx]
        deltas.append(summarize_rows(sa)[metric] - summarize_rows(sb)[metric])
    deltas.sort()
    lo = deltas[int(0.025 * samples)]
    hi = deltas[min(samples - 1, int(0.975 * samples))]
    return {
        "delta": round(float(base_a - base_b), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }
