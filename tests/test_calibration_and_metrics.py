from __future__ import annotations

import math
import random

import torch

from prelude_decision.calibration import cross_validated_calibration_study
from prelude_decision.head import DecisionHead
from prelude_decision.metrics import summarize_rows


def test_dynamic_temperature_beats_static_on_mixed_task_calibration() -> None:
    rng = random.Random(7)
    torch.manual_seed(7)
    d = 32
    head = DecisionHead(hidden_size=d, pointer_dim=16, temp_bottleneck=16)
    h_list = []
    rows = []
    know_dir = torch.randn(d)
    acc_dir = -know_dir

    for i in range(160):
        is_know = i < 80
        scale = 3.2 if is_know else 0.45
        h = (know_dir if is_know else acc_dir) + 0.15 * torch.randn(d)
        true_p = 0.72 if is_know else 0.78
        y = 0 if rng.random() < true_p else 1
        base_logit = 1.1 if y == 0 else -1.1
        z0 = base_logit * scale
        raw = [z0, -z0]
        p0 = 1.0 / (1.0 + math.exp(-(raw[0] - raw[1])))
        h_list.append(h)
        rows.append(
            {
                "record_id": f"r_{i}",
                "source": "knowledge_src" if is_know else "acceptability_src",
                "task_group": "knowledge" if is_know else "acceptability",
                "label": 0,
                "raw_logits": raw,
                "probs": [p0, 1.0 - p0],
            }
        )

    h_all = torch.stack(h_list, dim=0)
    report, _, _ = cross_validated_calibration_study(head, h_all, rows, folds=4, seed=7, device="cpu")
    static_ece = report["arms"]["static_oof"]["weighted_source_ece"]
    dynamic_ece = report["arms"]["dynamic_oof"]["weighted_source_ece"]
    assert dynamic_ece < static_ece
    t_know = report["mean_dynamic_temperature_by_task"]["knowledge"]
    t_acc = report["mean_dynamic_temperature_by_task"]["acceptability"]
    assert t_know > t_acc


def test_metrics_basic() -> None:
    rows = [
        {"probs": [0.9, 0.1], "label": 0},
        {"probs": [0.8, 0.2], "label": 0},
        {"probs": [0.3, 0.7], "label": 1},
        {"probs": [0.6, 0.4], "label": 1},
    ]
    m = summarize_rows(rows)
    assert m["n"] == 4
    assert m["acc"] == 0.75
    assert 0.0 <= m["ece"] <= 1.0
    assert 0.0 <= m["auto_at_5"] <= 1.0
