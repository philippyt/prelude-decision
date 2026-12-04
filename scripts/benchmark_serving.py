from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from prelude_decision.api import SystemOneRequest, prepare_request, to_record
from prelude_decision.checkpoint import load_checkpoint
from prelude_decision.quant import load_quantized_checkpoint


def _sample_requests() -> list[SystemOneRequest]:
    long_doc = (
        "Søknad om dagpenger ved permittering i henhold til folketrygdloven kapittel 4. "
        "Arbeidsgiver bekrefter at arbeidstaker har vært permittert 100 prosent fra 15. mars 2026 "
        "grunnet akutt ordresvikt ved verftet i Ålesund. Arbeidsinntekten siste tolv måneder "
        "utgjør 620 000 kroner, og arbeidstaker er registrert som arbeidssøker hos NAV. "
    ) * 18
    return [
        SystemOneRequest(
            state="Pakken min kom to uker for sent i feil størrelse, og jeg ble trukket dobbelt på kortet.",
            questions={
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
            return_evidence=True,
            return_calibration=True,
        ),
        SystemOneRequest(
            state=long_doc,
            questions={
                "vilkar": {"type": "noul", "instructions": "Oppfyller dokumentasjonen kravet om registrert arbeidssøker?"},
                "tema": {
                    "type": "choice",
                    "instructions": "Hvilken ytelse gjelder dokumentet?",
                    "criteria": {
                        "dagpenger": "Dagpenger ved arbeidsledighet eller permittering",
                        "sykepenger": "Sykepenger ved sykdom",
                        "foreldrepenger": "Foreldrepenger ved fødsel",
                        "uforetrygd": "Uføretrygd ved varig nedsatt inntektsevne",
                    },
                },
            },
            return_evidence=True,
            return_calibration=True,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.quantized:
        model, tok, _ = load_quantized_checkpoint(args.checkpoint, device=args.device)
    else:
        model, tok, _ = load_checkpoint(args.checkpoint, device=args.device, dtype=torch.bfloat16)

    reqs = _sample_requests()
    results = []
    for idx, req in enumerate(reqs):
        rec, _ = to_record(prepare_request(req))
        enc = model.admit(tok, rec, with_offsets=req.return_evidence)
        for _ in range(3):
            _ = model.predict(enc, return_evidence=req.return_evidence)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cold_ms = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            _ = model.predict(enc, return_evidence=req.return_evidence)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
        first = model.predict(enc, keep_prefix=True, return_evidence=req.return_evidence)
        prefix = first["prefix"]
        warm_ms = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            _ = model.predict(enc, prefix=prefix, return_evidence=req.return_evidence)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            warm_ms.append((time.perf_counter() - t0) * 1000.0)
        results.append(
            {
                "case": idx,
                "state_tokens": enc["seg"].count(0),
                "total_tokens": len(enc["ids"]),
                "cold_p50_ms": round(statistics.median(cold_ms), 2),
                "warm_prefix_p50_ms": round(statistics.median(warm_ms), 2),
                "speedup_x": round(statistics.median(cold_ms) / max(statistics.median(warm_ms), 1e-6), 2),
            }
        )
    vram = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    payload = {"checkpoint": args.checkpoint, "vram_gib": round(vram, 2), "cases": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
