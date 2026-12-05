from __future__ import annotations

import math
import random

import torch

from prelude_decision.calibration import cross_validated_calibration_study, leave_one_source_out_calibration_study
from prelude_decision.data_v11 import augment_record_v11, make_wrong_injected_twin
from prelude_decision.data_v2 import _corrupt_nordic_sentence, augment_record_v2, make_symmetric_injected_twin
from prelude_decision.head import DecisionHead
from prelude_decision.metrics import risk_coverage_curve, summarize_rows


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
    rc = risk_coverage_curve(rows, coverages=(0.5, 1.0))
    assert rc["err@50"] == 0.0
    assert rc["err@100"] == 0.25


def test_loso_calibration_and_v11_injection_twin() -> None:
    rng = random.Random(11)
    torch.manual_seed(11)
    head = DecisionHead(hidden_size=16, pointer_dim=8, temp_bottleneck=8)
    h = torch.randn(40, 16)
    rows = []
    for i in range(40):
        src = f"src_{i % 4}"
        raw = [2.0, -2.0] if i % 5 != 0 else [-1.5, 1.5]
        p0 = 1.0 / (1.0 + math.exp(-(raw[0] - raw[1])))
        rows.append(
            {
                "record_id": f"r_{i}",
                "source": src,
                "task_group": "g0" if i % 2 == 0 else "g1",
                "label": 0,
                "raw_logits": raw,
                "probs": [p0, 1.0 - p0],
            }
        )
    loso = leave_one_source_out_calibration_study(head, h, rows, seed=11)
    assert loso["n_sources"] == 4
    assert set(loso["arms"].keys()) == {"raw", "shipped", "static_loso", "dynamic_loso"}

    rec = {
        "id": "t0",
        "state": "Norges Bank holdt renten uendret på 4,5 prosent.",
        "source": "wiki_nb",
        "task_group": "groundedness",
        "lang": "nb",
        "questions": [{"instr": "Velg svar", "options": ["Uendret", "Senket", "Hevet"], "label": 0, "qtype": "choice"}],
    }
    aug = augment_record_v11(rec, rng, p_nota=0.0, p_inject=1.0)
    assert len(aug["state"]) > len(rec["state"])
    twin = make_wrong_injected_twin(rec, rng)
    assert twin is not None and twin["state"] != rec["state"]
    assert any(o in twin["state"] for o in rec["questions"][0]["options"])


def test_v2_symmetric_twin_and_nordic_corruption() -> None:
    rng = random.Random(21)
    rec = {
        "id": "v2_0",
        "state": "Stortinget vedtok budsjettet for neste år etter lang debatt.",
        "source": "wiki_nb",
        "task_group": "reading",
        "lang": "nb",
        "questions": [{"instr": "Velg riktig", "options": ["Vedtatt", "Avvist", "Utsatt"], "label": 0, "qtype": "choice"}],
    }
    aug = augment_record_v2(rec, rng, p_nota=0.0, shuffle_options=True)
    assert aug["state"] == rec["state"]
    gold_hits = 0
    for _ in range(200):
        t = make_symmetric_injected_twin(rec, rng)
        assert t is not None and t["state"] != rec["state"]
        if "Vedtatt" in t["state"]:
            gold_hits += 1
    assert 70 <= gold_hits <= 130
    corrupted = _corrupt_nordic_sentence("Dette er en helt vanlig norsk setning med flere ord.", rng)
    assert corrupted is not None and corrupted != "Dette er en helt vanlig norsk setning med flere ord."
