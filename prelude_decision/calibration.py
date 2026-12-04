from __future__ import annotations

import copy
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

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


def fit_dynamic_temperature_head(
    temp_head: DynamicTemperatureHead,
    h_decides: torch.Tensor,
    rows: list[dict[str, Any]],
    steps: int = 350,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    brier_weight: float = 0.5,
    reg_weight: float = 0.02,
    init_temp: float = 1.0,
    device: str | torch.device = "cuda",
) -> DynamicTemperatureHead:
    dev = torch.device(device)
    head = copy.deepcopy(temp_head).to(device=dev, dtype=torch.float32)
    head.train()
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
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        feat = F.silu(head.proj(head.norm(h)))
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
    oof_dynamic_temps = [1.0] * len(rows)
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
        fresh = DynamicTemperatureHead(
            hidden_size=decision_head.hidden_size,
            bottleneck=decision_head.temp_head.proj.out_features,
            t_min=decision_head.temp_head.t_min,
            t_max=decision_head.temp_head.t_max,
        )
        fitted = fit_dynamic_temperature_head(
            fresh, tr_h, tr_rows, init_temp=t_stat, device=device
        )
        va_t = predict_dynamic_temperatures(fitted, va_h, va_rows, device=device)
        for i, tv in zip(va_idx, va_t):
            oof_dynamic_temps[i] = tv

    full_static = fit_static_temperature(rows)
    full_fresh = DynamicTemperatureHead(
        hidden_size=decision_head.hidden_size,
        bottleneck=decision_head.temp_head.proj.out_features,
        t_min=decision_head.temp_head.t_min,
        t_max=decision_head.temp_head.t_max,
    )
    full_dynamic = fit_dynamic_temperature_head(
        full_fresh, h_decides, rows, init_temp=full_static, device=device
    )

    raw_rows = apply_temperature_rows(rows, [1.0] * len(rows))
    static_rows = apply_temperature_rows(rows, oof_static_temps)
    dynamic_rows = apply_temperature_rows(rows, oof_dynamic_temps)

    temp_by_task: dict[str, list[float]] = defaultdict(list)
    for r, t in zip(rows, oof_dynamic_temps):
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
        },
        "dynamic_vs_static_oof": {
            m: paired_bootstrap(dynamic_rows, static_rows, metric=m, samples=500, seed=seed)
            for m in ("ece", "brier", "nll", "auto_at_5", "aurc")
        },
    }
    return report, full_static, full_dynamic
