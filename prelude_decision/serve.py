from __future__ import annotations

import argparse
import asyncio
import hashlib
import time
import uuid
from collections import OrderedDict
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException

from .api import SystemOneRequest, output_tokens, prepare_request, to_answers, to_record
from .checkpoint import load_checkpoint
from .encoder import ContextOverflow
from .model import DecisionModel


class PrefixCache:
    def __init__(self, max_entries: int = 16, min_tokens: int = 256):
        self.max_entries = max_entries
        self.min_tokens = min_tokens
        self._store: OrderedDict[str, Any] = OrderedDict()

    @staticmethod
    def key_for(state_ids: list[int]) -> str:
        return hashlib.blake2b(bytes(str(state_ids), "utf-8"), digest_size=16).hexdigest()

    def get(self, key: str) -> Any | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: Any) -> None:
        if self.max_entries <= 0:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


def create_app(
    model: DecisionModel,
    tok: Any,
    served_model_name: str = "prelude-9b-decision",
    enable_date_facts: bool = False,
    cache_entries: int = 16,
    cache_min_tokens: int = 256,
) -> FastAPI:
    app = FastAPI(title="prelude-decision", version="0.1.0")
    lock = asyncio.Lock()
    prefix_cache = PrefixCache(max_entries=cache_entries, min_tokens=cache_min_tokens)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        return {
            "status": "ok",
            "model": served_model_name,
            "base_model": model.base_model,
            "option_isolation": model.option_isolation,
            "static_temperature": round(float(model.head.static_temperature), 4),
            "dynamic_calibration": bool(model.head.dynamic_enabled),
            "cached_prefixes": len(prefix_cache),
            "vram_gb": vram_gb,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": served_model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "prelude-decision",
                }
            ],
        }

    def _run_sync(req: SystemOneRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        prepared = prepare_request(req, enable_date_facts=enable_date_facts)
        rec, meta = to_record(prepared)
        enc = model.admit(tok, rec, truncate=False, with_offsets=req.return_evidence)
        ls = enc["seg"].count(0)
        cache_key = PrefixCache.key_for(enc["ids"][:ls]) if ls >= prefix_cache.min_tokens else None
        cached = prefix_cache.get(cache_key) if cache_key else None
        keep = cache_key is not None and cached is None
        res = model.predict(
            enc,
            prefix=cached,
            keep_prefix=keep,
            calibration_mode=req.calibration_mode,
            return_evidence=req.return_evidence,
            evidence_top_k=req.evidence_top_k,
        )
        if keep and res["prefix"] is not None and cache_key is not None:
            prefix_cache.put(cache_key, res["prefix"])
        answers = to_answers(
            res["probs"],
            meta,
            evidence=res["evidence"] if req.return_evidence else None,
            temperatures=res["temperatures"] if req.return_calibration else None,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "id": f"sys1-{uuid.uuid4().hex[:24]}",
            "object": "systemone.response",
            "created": int(time.time()),
            "model": served_model_name,
            "answers": answers,
            "usage": {
                "input_tokens": len(enc["ids"]),
                "state_tokens": ls,
                "output_tokens": output_tokens(tok, answers),
                "prefix_cache_hit": cached is not None,
                "latency_ms": elapsed_ms,
            },
        }

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest) -> dict[str, Any]:
        try:
            async with lock:
                return await asyncio.to_thread(_run_sync, req)
        except ContextOverflow as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--served-model-name", default="prelude-9b-decision")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--date-facts", action="store_true")
    parser.add_argument("--cache-entries", type=int, default=16)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8009)
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tok, _ = load_checkpoint(args.checkpoint, device=args.device, dtype=dtype, max_layers=args.max_layers)
    app = create_app(
        model,
        tok,
        served_model_name=args.served_model_name,
        enable_date_facts=args.date_facts,
        cache_entries=args.cache_entries,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
