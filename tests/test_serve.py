from __future__ import annotations

from fastapi.testclient import TestClient

from prelude_decision.serve import create_app
from tests.test_model_and_head import _tiny_model


def test_systemone_endpoint_and_prefix_cache() -> None:
    model, tok = _tiny_model(option_isolation=True)
    app = create_app(model, tok, served_model_name="prelude-test", cache_min_tokens=4)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["option_isolation"] is True

    payload = {
        "state": "Kunden ønsker å klage på dobbel faktura for april 2026 og forsinket levering.",
        "model": "prelude-test",
        "return_evidence": True,
        "return_calibration": True,
        "questions": {
            "avdeling": {
                "type": "choice",
                "instructions": "Velg ansvarlig team",
                "criteria": {"faktura": "Betaling og faktura", "levering": "Frakt og levering"},
            },
            "haster": {"type": "noul", "instructions": "Trenger rask oppfolging?"},
            "alvor": {"type": "score", "instructions": "Alvorlighet", "criteria": ["Lav", "Middels", "Hoy"]},
        },
    }
    r1 = client.post("/v1/systemone", json=payload)
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["usage"]["prefix_cache_hit"] is False
    assert "evidence_spans" in body1["answers"]["avdeling"]
    assert "temperature" in body1["answers"]["avdeling"]

    r2 = client.post("/v1/systemone", json=payload)
    assert r2.status_code == 200
    assert r2.json()["usage"]["prefix_cache_hit"] is True
