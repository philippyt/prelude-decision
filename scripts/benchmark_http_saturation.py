from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 2)


def _short_payload() -> dict[str, Any]:
    return {
        "state": "Pakken min kom to uker for sent i feil størrelse, og jeg ble trukket dobbelt på kortet.",
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Hvilken avdeling skal håndtere henvendelsen?",
                "criteria": {
                    "faktura": "Betaling, dobbeltrekk, faktura",
                    "retur": "Feil vare, bytte, retur",
                    "levering": "Forsinket eller tapt pakke",
                },
            },
            "eskaler": {"type": "noul", "instructions": "Trenger saken rask menneskelig oppfølging?"},
            "frustrasjon": {
                "type": "score",
                "instructions": "Hvor frustrert er kunden?",
                "criteria": ["Rolig", "Lett irritert", "Svært frustrert"],
            },
        },
        "return_evidence": True,
        "return_calibration": True,
    }


async def _run_http_load(
    base_url: str,
    concurrencies: list[int],
    requests_per_level: int = 128,
) -> list[dict[str, Any]]:
    payload = _short_payload()
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
    out: list[dict[str, Any]] = []
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, limits=limits) as client:
        for _ in range(3):
            r = await client.post("/v1/systemone", json=payload)
            assert r.status_code == 200
        for conc in concurrencies:
            total = max(requests_per_level, conc * 2)
            sem = asyncio.Semaphore(conc)
            lats: list[float] = []
            bsizes: list[int] = []

            async def _one() -> None:
                async with sem:
                    t0 = time.perf_counter()
                    r = await client.post("/v1/systemone", json=payload)
                    assert r.status_code == 200
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    bsizes.append(int(r.json()["usage"]["batch_size"]))

            t_all = time.perf_counter()
            await asyncio.gather(*(_one() for _ in range(total)))
            elapsed = time.perf_counter() - t_all
            out.append(
                {
                    "concurrency": conc,
                    "total_requests": len(lats),
                    "throughput_req_s": round(len(lats) / max(elapsed, 1e-6), 2),
                    "mean_batch_size": round(float(statistics.mean(bsizes)), 2),
                    "p50_ms": _pct(lats, 50),
                    "p95_ms": _pct(lats, 95),
                    "p99_ms": _pct(lats, 99),
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--max-batch-wait-ms", type=float, default=2.0)
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "-m",
        "prelude_decision.serve",
        "--checkpoint",
        args.checkpoint,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--cache-entries",
        "0",
        "--max-batch-size",
        str(args.max_batch_size),
        "--max-batch-wait-ms",
        str(args.max_batch_wait_ms),
    ]
    if args.quantized:
        cmd.append("--quantized")
    if args.compile:
        cmd.append("--compile")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        ready = False
        for _ in range(120):
            try:
                r = httpx.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    health = r.json()
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("server failed to start")
        levels = asyncio.run(_run_http_load(base_url, [1, 4, 8, 16, 32, 64], requests_per_level=128))
        payload = {
            "checkpoint": args.checkpoint,
            "quantized": args.quantized,
            "max_batch_size": args.max_batch_size,
            "max_batch_wait_ms": args.max_batch_wait_ms,
            "health": health,
            "levels": levels,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
