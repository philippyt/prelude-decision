from __future__ import annotations

import asyncio

import httpx
from fastapi.testclient import TestClient

from prelude_decision.serve import create_app
from tests.test_model_and_head import _tiny_model


def test_systemone_endpoint_and_prefix_cache() -> None:
    model, tok = _tiny_model(option_isolation=True)
    app = create_app(model, tok, served_model_name="prelude-test", cache_min_tokens=4)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["option_isolation"] is True
        assert h.json()["max_batch_size"] == 32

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


def test_dynamic_microbatching_coalesces_concurrent_requests() -> None:
    model, tok = _tiny_model(option_isolation=True)
    app = create_app(
        model,
        tok,
        served_model_name="prelude-test",
        cache_entries=0,
        max_batch_size=4,
        max_batch_wait_ms=25.0,
    )
    payload = {
        "state": "Kort testdokument for samtidig mikrobatching.",
        "questions": {
            "tema": {
                "type": "choice",
                "instructions": "Velg kategori",
                "criteria": {"a": "Alternativ A", "b": "Alternativ B"},
            }
        },
    }

    async def _run() -> list[dict]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resps = await asyncio.gather(*(client.post("/v1/systemone", json=payload) for _ in range(4)))
            assert all(r.status_code == 200 for r in resps)
            return [r.json() for r in resps]

    bodies = asyncio.run(_run())
    assert len(bodies) == 4
    assert max(b["usage"]["batch_size"] for b in bodies) >= 2
    ref_probs = bodies[0]["answers"]["tema"]["probabilities"]
    for b in bodies[1:]:
        for k, v in ref_probs.items():
            assert abs(b["answers"]["tema"]["probabilities"][k] - v) < 1e-4
