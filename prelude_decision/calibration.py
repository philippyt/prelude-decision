from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize, minimize_scalar

from .head import DecisionHead, DynamicTemperatureHead
from .metrics import paired_bootstrap, softmax_np, summarize_by_key, summarize_rows, weighted_source_ece


def fit_static_temperature(
    rows: list[dict[str, Any]],
    t_min: float = 0.25,
    t_max: float = 4.0,
) -> float:
    logits_list = [np.asarray(r["raw_logits"], dtype=np.float64) for r in rows]
    labels = [int(r["label"]) for r in rows]

    def nll(temp: float) -> float:
        total = 0.0
        for z, y in zip(logits_list, labels):
            p = softmax_np(z, temperature=temp)
            total -= float(np.log(max(float(p[y]), 1e-12)))
        return total / max(len(labels), 1)

    res = minimize_scalar(nll, bounds=(t_min, t_max), method="bounded")
    return float(res.x)


def apply_temperature_rows(
    rows: list[dict[str, Any]],
    temps: list[float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r, t in zip(rows, temps):
        p = softmax_np(r["raw_logits"], temperature=t).tolist()
        out.append({**r, "probs": p, "temperature": float(t)})
    return out


def _group_weights(rows: list[dict[str, Any]], key: str = "task_group") -> torch.Tensor:
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[str(r.get(key, "default"))] += 1
    n_groups = max(len(counts), 1)
    weights = [1.0 / (n_groups * counts[str(r.get(key, "default"))]) for r in rows]
    w = torch.tensor(weights, dtype=torch.float32)
    return w * (len(rows) / w.sum().clamp_min(1e-9))


def _row_stats_np(raw_logits: list[float]) -> np.ndarray:
    z = np.asarray(raw_logits, dtype=np.float64)
    k = len(z)
    p = softmax_np(z, temperature=1.0)
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
    norm_ent = ent / math.log(max(k, 2))
    if k >= 2:
        s = np.sort(z)
        margin = float(s[-1] - s[-2])
        std = float(np.std(z))
    else:
        margin, std = 0.0, 0.0
    return np.asarray([norm_ent, margin, std, math.log(max(k, 1))], dtype=np.float64)


def fit_lowrank_dynamic_calibrator(
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    init_temp: float = 1.0,
    rank: int = 16,
    l2_reg: float = 1.0,
    t_min: float = 0.25,
    t_max: float = 4.0,
) -> dict[str, Any]:
    h_t = h_decides.detach().cpu().float()
    mean_t = h_t.mean(dim=0, keepdim=True)
    hc_t = h_t - mean_t
    r = min(rank, hc_t.shape[0], hc_t.shape[1])
    if min(hc_t.shape) > r + 8:
        _, _, v_t = torch.svd_lowrank(hc_t, q=min(r + 8, min(hc_t.shape)), niter=4)
        basis = v_t[:, :r].T.numpy().astype(np.float64)
    else:
        _, _, vt = np.linalg.svd(hc_t.numpy().astype(np.float64), full_matrices=False)
        basis = vt[:r]
    mean_h = mean_t.numpy().astype(np.float64)
    hc = hc_t.numpy().astype(np.float64)
    proj = hc @ basis.T
    proj_std = proj.std(axis=0, keepdims=True) + 1e-6
    proj_n = proj / proj_std
    stats = np.stack([_row_stats_np(x["raw_logits"]) for x in rows], axis=0)
    stats_mean = stats.mean(axis=0, keepdims=True)
    stats_std = stats.std(axis=0, keepdims=True) + 1e-6
    stats_n = (stats - stats_mean) / stats_std
    feats = np.concatenate([proj_n, stats_n], axis=1)

    k_max = max(len(x["raw_logits"]) for x in rows)
    n = len(rows)
    z_pad = torch.full((n, k_max), -1e9, dtype=torch.float64)
    v_mask = torch.zeros((n, k_max), dtype=torch.bool)
    for i, x in enumerate(rows):
        zi = x["raw_logits"]
        z_pad[i, : len(zi)] = torch.tensor(zi, dtype=torch.float64)
        v_mask[i, : len(zi)] = True
    labels_t = torch.tensor([int(x["label"]) for x in rows], dtype=torch.long)
    weights_t = _group_weights(rows, key="task_group").to(torch.float64)
    feats_t = torch.tensor(feats, dtype=torch.float64)
    log_min = math.log(t_min)
    log_max = math.log(t_max)
    log_t0 = math.log(max(min(init_temp, t_max - 1e-3), t_min + 1e-3))

    def obj_and_grad(params_np: np.ndarray) -> tuple[float, np.ndarray]:
        p_t = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
        w_p = p_t[:-1]
        b_p = p_t[-1]
        log_t = torch.clamp(feats_t @ w_p + b_p, log_min, log_max)
        temps = torch.exp(log_t)
        scaled = (z_pad / temps.unsqueeze(-1)).masked_fill(~v_mask, -1e9)
        nll_vec = F.cross_entropy(scaled, labels_t, reduction="none")
        loss = (weights_t * nll_vec).mean() + 0.5 * l2_reg * (w_p * w_p).sum() / max(n, 1)
        loss.backward()
        assert p_t.grad is not None
        return float(loss.item()), p_t.grad.detach().numpy().astype(np.float64)

    init_params = np.zeros((feats.shape[1] + 1,), dtype=np.float64)
    init_params[-1] = log_t0
    res = minimize(obj_and_grad, init_params, method="BFGS", jac=True, options={"maxiter": 80})
    return {
        "mean_h": mean_h,
        "basis": basis,
        "proj_std": proj_std,
        "stats_mean": stats_mean,
        "stats_std": stats_std,
        "w": res.x[:-1],
        "b": float(res.x[-1]),
        "t_min": t_min,
        "t_max": t_max,
    }


def predict_lowrank_dynamic_temperatures(
    cal: dict[str, Any],
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
) -> list[float]:
    h_np = h_decides.detach().cpu().float().numpy().astype(np.float64)
    proj = ((h_np - cal["mean_h"]) @ cal["basis"].T) / cal["proj_std"]
    stats = np.stack([_row_stats_np(x["raw_logits"]) for x in rows], axis=0)
    stats_n = (stats - cal["stats_mean"]) / cal["stats_std"]
    feats = np.concatenate([proj, stats_n], axis=1)
    log_t = np.clip(feats @ cal["w"] + cal["b"], math.log(cal["t_min"]), math.log(cal["t_max"]))
    return [float(t) for t in np.exp(log_t)]


def fit_dynamic_temperature_head(
    temp_head: DynamicTemperatureHead,
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    steps: int = 160,
    lr: float = 8e-4,
    weight_decay: float = 2.0,
    brier_weight: float = 0.25,
    reg_weight: float = 0.2,
    init_temp: float = 1.0,
    device: str | torch.device = "cuda",
) -> DynamicTemperatureHead:
    dev = torch.device(device)
    head = copy.deepcopy(temp_head).to(device=dev, dtype=torch.float32)
    head.train()
    with torch.no_grad():
        init_p = min(max((init_temp - head.t_min) / (head.t_max - head.t_min), 0.02), 0.98)
        head.mlp[-1].bias.fill_(math.log(init_p / (1.0 - init_p)))
    h = h_decides.to(device=dev, dtype=torch.float32)
    k_max = max(len(r["raw_logits"]) for r in rows)
    n = len(rows)
    padded_z = torch.full((n, k_max), -1e9, dtype=torch.float32, device=dev)
    valid_mask = torch.zeros((n, k_max), dtype=torch.float32, device=dev)
    stats_list: list[torch.Tensor] = []
    for i, r in enumerate(rows):
        zi = torch.tensor(r["raw_logits"], dtype=torch.float32, device=dev)
        k = zi.shape[0]
        padded_z[i, :k] = zi
        valid_mask[i, :k] = 1.0
        stats_list.append(DynamicTemperatureHead.logit_stats(zi))
    labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long, device=dev)
    oh_all = F.one_hot(labels, k_max).to(torch.float32)
    weights = _group_weights(rows, key="task_group").to(dev)
    stats_all = torch.stack(stats_list, dim=0)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    target_t = torch.tensor(float(init_temp), dtype=torch.float32, device=dev)
    drop = nn.Dropout(0.35)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        feat = drop(F.silu(head.proj(head.norm(h))))
        x = torch.cat([feat, stats_all], dim=-1)
        sig = torch.sigmoid(head.mlp(x).squeeze(-1))
        temps = head.t_min + (head.t_max - head.t_min) * sig
        scaled = padded_z / temps.unsqueeze(-1)
        scaled = scaled.masked_fill(valid_mask == 0, -1e9)
        nll_vec = F.cross_entropy(scaled, labels, reduction="none")
        probs = F.softmax(scaled, dim=-1)
        brier_vec = ((probs - oh_all).square() * valid_mask).sum(dim=-1)
        reg = (temps.log() - target_t.log()).square().mean()
        loss = (weights * nll_vec).mean() + brier_weight * (weights * brier_vec).mean() + reg_weight * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
    head.eval()
    return head


def distill_lowrank_to_temp_head(
    temp_head: DynamicTemperatureHead,
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    target_temps: list[float],
    steps: int = 200,
    lr: float = 2e-3,
    device: str | torch.device = "cuda",
) -> DynamicTemperatureHead:
    dev = torch.device(device)
    head = copy.deepcopy(temp_head).to(device=dev, dtype=torch.float32)
    head.train()
    h = h_decides.to(device=dev, dtype=torch.float32)
    stats_all = torch.stack(
        [DynamicTemperatureHead.logit_stats(torch.tensor(r["raw_logits"], dtype=torch.float32, device=dev)) for r in rows],
        dim=0,
    )
    y_t = torch.tensor(target_temps, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.5)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        feat = F.silu(head.proj(head.norm(h)))
        x = torch.cat([feat, stats_all], dim=-1)
        sig = torch.sigmoid(head.mlp(x).squeeze(-1))
        pred_t = head.t_min + (head.t_max - head.t_min) * sig
        loss = (pred_t.log() - y_t.log()).square().mean()
        loss.backward()
        opt.step()
    head.eval()
    return head


@torch.no_grad()
def predict_dynamic_temperatures(
    temp_head: DynamicTemperatureHead,
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    device: str | torch.device = "cuda",
) -> list[float]:
    dev = torch.device(device)
    temp_head.eval()
    h = h_decides.to(device=dev, dtype=torch.float32)
    temps: list[float] = []
    for i, r in enumerate(rows):
        z = torch.tensor(r["raw_logits"], dtype=torch.float32, device=dev)
        temps.append(float(temp_head(h[i], z).item()))
    return temps


def cross_validated_calibration_study(
    decision_head: DecisionHead,
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    folds: int = 5,
    seed: int = 42,
    device: str | torch.device = "cuda",
) -> tuple[dict[str, Any], float, DynamicTemperatureHead]:
    rng = random.Random(seed)
    by_rec: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_rec[str(r.get("record_id", idx))].append(idx)
    rec_ids = list(by_rec.keys())
    rng.shuffle(rec_ids)
    fold_ids = [0] * len(rows)
    for k, rid in enumerate(rec_ids):
        for idx in by_rec[rid]:
            fold_ids[idx] = k % folds

    oof_static_temps = [1.0] * len(rows)
    oof_svd_temps = [1.0] * len(rows)
    oof_mlp_temps = [1.0] * len(rows)
    fold_static: list[float] = []
    for f in range(folds):
        tr_idx = [i for i, fi in enumerate(fold_ids) if fi != f]
        va_idx = [i for i, fi in enumerate(fold_ids) if fi == f]
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        t_stat = fit_static_temperature(tr_rows)
        fold_static.append(t_stat)
        for i in va_idx:
            oof_static_temps[i] = t_stat
        tr_h = h_decides[tr_idx]
        va_h = h_decides[va_idx]
        svd_cal = fit_lowrank_dynamic_calibrator(
            tr_h,
            tr_rows,
            init_temp=t_stat,
            rank=16,
            l2_reg=25.0,
            t_min=decision_head.temp_head.t_min,
            t_max=decision_head.temp_head.t_max,
        )
        va_svd = predict_lowrank_dynamic_temperatures(svd_cal, va_h, va_rows)
        for i, tv in zip(va_idx, va_svd):
            oof_svd_temps[i] = tv
        fresh = DynamicTemperatureHead(
            hidden_size=decision_head.hidden_size,
            bottleneck=decision_head.temp_head.proj.out_features,
            t_min=decision_head.temp_head.t_min,
            t_max=decision_head.temp_head.t_max,
        )
        fitted = fit_dynamic_temperature_head(fresh, tr_h, tr_rows, init_temp=t_stat, device=device)
        va_mlp = predict_dynamic_temperatures(fitted, va_h, va_rows, device=device)
        for i, tv in zip(va_idx, va_mlp):
            oof_mlp_temps[i] = tv

    full_static = fit_static_temperature(rows)
    full_svd = fit_lowrank_dynamic_calibrator(
        h_decides,
        rows,
        init_temp=full_static,
        rank=16,
        l2_reg=25.0,
        t_min=decision_head.temp_head.t_min,
        t_max=decision_head.temp_head.t_max,
    )
    full_svd_targets = predict_lowrank_dynamic_temperatures(full_svd, h_decides, rows)
    full_fresh = DynamicTemperatureHead(
        hidden_size=decision_head.hidden_size,
        bottleneck=decision_head.temp_head.proj.out_features,
        t_min=decision_head.temp_head.t_min,
        t_max=decision_head.temp_head.t_max,
    )
    full_dynamic = distill_lowrank_to_temp_head(full_fresh, h_decides, rows, full_svd_targets, device=device)

    raw_rows = apply_temperature_rows(rows, [1.0] * len(rows))
    static_rows = apply_temperature_rows(rows, oof_static_temps)
    dynamic_rows = apply_temperature_rows(rows, oof_svd_temps)
    mlp_rows = apply_temperature_rows(rows, oof_mlp_temps)

    temp_by_task: dict[str, list[float]] = defaultdict(list)
    for r, t in zip(rows, oof_svd_temps):
        temp_by_task[str(r.get("task_group", "default"))].append(t)

    report = {
        "n": len(rows),
        "full_static_temperature": round(full_static, 4),
        "fold_static_temperatures": [round(x, 4) for x in fold_static],
        "mean_dynamic_temperature_by_task": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(temp_by_task.items())
        },
        "arms": {
            "raw": {
                **summarize_rows(raw_rows),
                "weighted_source_ece": weighted_source_ece(raw_rows),
                "by_task_group": summarize_by_key(raw_rows, "task_group"),
            },
            "static_oof": {
                **summarize_rows(static_rows),
                "weighted_source_ece": weighted_source_ece(static_rows),
                "by_task_group": summarize_by_key(static_rows, "task_group"),
            },
            "dynamic_oof": {
                **summarize_rows(dynamic_rows),
                "weighted_source_ece": weighted_source_ece(dynamic_rows),
                "by_task_group": summarize_by_key(dynamic_rows, "task_group"),
            },
            "dynamic_mlp_oof": {
                **summarize_rows(mlp_rows),
                "weighted_source_ece": weighted_source_ece(mlp_rows),
                "by_task_group": summarize_by_key(mlp_rows, "task_group"),
            },
        },
        "dynamic_vs_static_oof": {
            m: paired_bootstrap(dynamic_rows, static_rows, metric=m, samples=500, seed=seed)
            for m in ("ece", "brier", "nll", "auto_at_5", "aurc")
        },
    }
    return report, full_static, full_dynamic


def leave_one_source_out_calibration_study(
    decision_head: DecisionHead,
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    sources = sorted({str(r.get("source", "unknown")) for r in rows})
    loso_static_temps = [1.0] * len(rows)
    loso_svd_temps = [1.0] * len(rows)
    for src in sources:
        tr_idx = [i for i, r in enumerate(rows) if str(r.get("source", "unknown")) != src]
        va_idx = [i for i, r in enumerate(rows) if str(r.get("source", "unknown")) == src]
        if not tr_idx or not va_idx:
            continue
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        t_stat = fit_static_temperature(tr_rows)
        for i in va_idx:
            loso_static_temps[i] = t_stat
        svd_cal = fit_lowrank_dynamic_calibrator(
            h_decides[tr_idx],
            tr_rows,
            init_temp=t_stat,
            rank=16,
            l2_reg=25.0,
            t_min=decision_head.temp_head.t_min,
            t_max=decision_head.temp_head.t_max,
        )
        va_svd = predict_lowrank_dynamic_temperatures(svd_cal, h_decides[va_idx], va_rows)
        for i, tv in zip(va_idx, va_svd):
            loso_svd_temps[i] = tv

    raw_rows = apply_temperature_rows(rows, [1.0] * len(rows))
    shipped_rows = rows
    static_rows = apply_temperature_rows(rows, loso_static_temps)
    dynamic_rows = apply_temperature_rows(rows, loso_svd_temps)
    return {
        "n": len(rows),
        "n_sources": len(sources),
        "arms": {
            "raw": {**summarize_rows(raw_rows), "weighted_source_ece": weighted_source_ece(raw_rows)},
            "shipped": {**summarize_rows(shipped_rows), "weighted_source_ece": weighted_source_ece(shipped_rows)},
            "static_loso": {**summarize_rows(static_rows), "weighted_source_ece": weighted_source_ece(static_rows)},
            "dynamic_loso": {**summarize_rows(dynamic_rows), "weighted_source_ece": weighted_source_ece(dynamic_rows)},
        },
        "dynamic_vs_static_loso": {
            m: paired_bootstrap(dynamic_rows, static_rows, metric=m, samples=500, seed=seed)
            for m in ("ece", "brier", "nll", "auto_at_5", "aurc")
        },
        "shipped_vs_raw": {
            m: paired_bootstrap(shipped_rows, raw_rows, metric=m, samples=500, seed=seed)
            for m in ("ece", "brier", "nll", "auto_at_5", "aurc")
        },
    }
