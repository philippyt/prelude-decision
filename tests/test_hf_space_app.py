from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient


def _load_space_app():
    app_path = Path(__file__).resolve().parents[1] / "hf_space" / "app.py"
    spec = importlib.util.spec_from_file_location("hf_space_app", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_space_index_and_health() -> None:
    mod = _load_space_app()
    client = TestClient(mod.app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "prelude-decision-7b" in r_idx.text
    r_h = client.get("/health")
    assert r_h.status_code == 200
    data = r_h.json()
    assert data["status"] == "ok"
    assert data["presets"] == 4


def test_space_presets_and_shuffled_cache_parity() -> None:
    mod = _load_space_app()
    client = TestClient(mod.app)
    presets = client.get("/api/presets").json()
    assert len(presets) == 4
    sc = presets[0]
    payload = {
        "state": sc["state"],
        "questions": [
            {
                "name": q["name"],
                "instr": q["instr"],
                "options": q["options"],
                "display_options": q["display_options"],
                "qtype": q["qtype"],
            }
            for q in sc["questions"]
        ],
    }
    res_orig = client.post("/api/decide", json=payload)
    assert res_orig.status_code == 200
    body_orig = res_orig.json()
    assert body_orig["cached"] is True
    assert len(body_orig["highlights"]) >= 1

    payload_rev = {
        "state": sc["state"],
        "questions": [
            {
                "name": q["name"],
                "instr": q["instr"],
                "options": list(reversed(q["options"])),
                "display_options": list(reversed(q["display_options"])),
                "qtype": q["qtype"],
            }
            for q in sc["questions"]
        ],
    }
    res_rev = client.post("/api/decide", json=payload_rev)
    assert res_rev.status_code == 200
    body_rev = res_rev.json()
    assert body_rev["cached"] is True
    for qo, qr in zip(body_orig["questions"], body_rev["questions"]):
        assert qo["probs"] == list(reversed(qr["probs"]))
