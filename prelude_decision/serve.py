from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException

from .api import SystemOneRequest, prepare_request, to_answers, to_record
from .attribution import spans_from_token_scores
from .checkpoint import load_checkpoint
from .encoder import ContextOverflow
from .model import DecisionModel
from .quant import load_quantized_checkpoint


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


class DynamicMicroBatcher:
    def __init__(
        self,
        model: DecisionModel,
        tok: Any,
        prefix_cache: PrefixCache,
        served_model_name: str,
        enable_date_facts: bool,
        max_batch_size: int = 32,
        max_batch_wait_ms: float = 2.0,
    ):
        self.model = model
        self.tok = tok
        self.prefix_cache = prefix_cache
        self.served_model_name = served_model_name
        self.enable_date_facts = enable_date_facts
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_batch_wait_s = max(0.0, float(max_batch_wait_ms) / 1000.0)
        self._queue: asyncio.Queue[tuple[SystemOneRequest, dict[str, Any], asyncio.Future[tuple[dict[str, Any], bool, int, bool]]]] | None = None
        self._worker: asyncio.Task[None] | None = None
        self._gpu_exec = ThreadPoolExecutor(max_workers=1)

    def _ensure_started(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
        self._worker = None
        self._gpu_exec.shutdown(wait=False)

    def _admit_sync(self, req: SystemOneRequest) -> tuple[dict[str, Any], Any]:
        prepared = prepare_request(req, enable_date_facts=self.enable_date_facts)
        rec, meta = to_record(prepared)
        enc = self.model.admit(self.tok, rec, truncate=False, with_offsets=req.return_evidence)
        return enc, meta

    def _finalize_sync(
        self,
        req: SystemOneRequest,
        enc: dict[str, Any],
        meta: Any,
        res: dict[str, Any],
        t_submit: float,
        cache_hit: bool,
        batch_size: int,
        deferred_ev: bool,
    ) -> dict[str, Any]:
        ls = enc["seg"].count(0)
        ev_payload = res["evidence"]
        if req.return_evidence and deferred_ev and ev_payload is not None:
            state_text = enc.get("state_text") or ""
            state_offsets = enc.get("state_offsets") or []
            ev_payload = [
                spans_from_token_scores(row_sc, state_text, state_offsets, top_k=req.evidence_top_k)
                for row_sc in ev_payload
            ]
        answers = to_answers(
            res["probs"],
            meta,
            evidence=ev_payload if req.return_evidence else None,
            temperatures=res["temperatures"] if req.return_calibration else None,
        )
        elapsed_ms = round((time.perf_counter() - t_submit) * 1000.0, 2)
        return {
            "id": f"sys1-{uuid.uuid4().hex[:24]}",
            "object": "systemone.response",
            "created": int(time.time()),
            "model": self.served_model_name,
            "answers": answers,
            "usage": {
                "input_tokens": len(enc["ids"]),
                "state_tokens": ls,
                "output_tokens": max(1, len(json.dumps(answers, ensure_ascii=False)) // 4),
                "prefix_cache_hit": cache_hit,
                "batch_size": batch_size,
                "latency_ms": elapsed_ms,
            },
        }

    async def submit(self, req: SystemOneRequest) -> dict[str, Any]:
        t_sub = time.perf_counter()
        enc, meta = self._admit_sync(req)
        self._ensure_started()
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[dict[str, Any], bool, int, bool]] = loop.create_future()
        await self._queue.put((req, enc, fut))
        res, cache_hit, batch_size, deferred_ev = await fut
        return self._finalize_sync(
            req,
            enc,
            meta,
            res,
            t_sub,
            cache_hit,
            batch_size,
            deferred_ev,
        )

    def _execute_gpu_batch(
        self,
        items: list[tuple[SystemOneRequest, dict[str, Any], asyncio.Future[tuple[dict[str, Any], bool, int, bool]]]],
    ) -> list[tuple[asyncio.Future[tuple[dict[str, Any], bool, int, bool]], tuple[dict[str, Any], bool, int, bool] | None, Exception | None]]:
        results: list[tuple[asyncio.Future[tuple[dict[str, Any], bool, int, bool]], tuple[dict[str, Any], bool, int, bool] | None, Exception | None]] = [
            (fut, None, None) for _, _, fut in items
        ]
        batchable: list[tuple[int, SystemOneRequest, dict[str, Any]]] = []
        solo: list[tuple[int, SystemOneRequest, dict[str, Any], str | None, Any, bool]] = []

        for idx, (req, enc, _) in enumerate(items):
            ls = enc["seg"].count(0)
            cache_key = PrefixCache.key_for(enc["ids"][:ls]) if ls >= self.prefix_cache.min_tokens else None
            cached = self.prefix_cache.get(cache_key) if cache_key else None
            keep = cache_key is not None and cached is None
            if cached is not None or keep or self.model._use_rows_form(enc):
                solo.append((idx, req, enc, cache_key, cached, keep))
            else:
                batchable.append((idx, req, enc))

        if batchable:
            try:
                encs = [x[2] for x in batchable]
                modes = [x[1].calibration_mode for x in batchable]
                evs = [x[1].return_evidence for x in batchable]
                tks = [x[1].evidence_top_k for x in batchable]
                b_res = self.model.predict_batch(
                    encs, modes, evs, tks, defer_evidence_spans=True
                )
                bsz = len(batchable)
                for (idx, _, _), res in zip(batchable, b_res):
                    results[idx] = (items[idx][2], (res, False, bsz, True), None)
            except Exception as exc:
                for idx, *_ in batchable:
                    results[idx] = (items[idx][2], None, exc)

        for idx, req, enc, cache_key, cached, keep in solo:
            try:
                res = self.model.predict(
                    enc,
                    prefix=cached,
                    keep_prefix=keep,
                    calibration_mode=req.calibration_mode,
                    return_evidence=req.return_evidence,
                    evidence_top_k=req.evidence_top_k,
                )
                if keep and res["prefix"] is not None and cache_key is not None:
                    self.prefix_cache.put(cache_key, res["prefix"])
                results[idx] = (items[idx][2], (res, cached is not None, 1, False), None)
            except Exception as exc:
                results[idx] = (items[idx][2], None, exc)

        return results

    async def _loop(self) -> None:
        assert self._queue is not None
        while True:
            first = await self._queue.get()
            batch = [first]
            while len(batch) < self.max_batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            if len(batch) < self.max_batch_size and self.max_batch_wait_s > 0:
                deadline = time.perf_counter() + self.max_batch_wait_s
                while len(batch) < self.max_batch_size:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self._queue.get(), timeout=rem)
                        batch.append(nxt)
                    except asyncio.TimeoutError:
                        break
            loop = asyncio.get_running_loop()
            resolved = await loop.run_in_executor(self._gpu_exec, self._execute_gpu_batch, batch)
            for fut, payload, exc in resolved:
                if fut.done():
                    continue
                if exc is not None:
                    fut.set_exception(exc)
                else:
                    assert payload is not None
                    fut.set_result(payload)


def create_app(
    model: DecisionModel,
    tok: Any,
    served_model_name: str = "prelude-9b-decision",
    enable_date_facts: bool = False,
    cache_entries: int = 16,
    cache_min_tokens: int = 256,
    max_batch_size: int = 32,
    max_batch_wait_ms: float = 2.0,
) -> FastAPI:
    prefix_cache = PrefixCache(max_entries=cache_entries, min_tokens=cache_min_tokens)
    batcher = DynamicMicroBatcher(
        model=model,
        tok=tok,
        prefix_cache=prefix_cache,
        served_model_name=served_model_name,
        enable_date_facts=enable_date_facts,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await batcher.stop()

    app = FastAPI(title="prelude-decision", version="2.0.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        return {
            "status": "ok",
            "model": served_model_name,
            "base_model": model.base_model,
            "num_hidden_layers": int(model.lm.config.num_hidden_layers),
            "option_isolation": model.option_isolation,
            "static_temperature": round(float(model.head.static_temperature), 4),
            "dynamic_calibration": bool(model.head.dynamic_enabled),
            "cached_prefixes": len(prefix_cache),
            "max_batch_size": batcher.max_batch_size,
            "max_batch_wait_ms": round(batcher.max_batch_wait_s * 1000.0, 2),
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

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest) -> dict[str, Any]:
        try:
            return await batcher.submit(req)
        except ContextOverflow as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def _warmup_compiled(model: DecisionModel, tok: Any) -> None:
    torch._dynamo.config.cache_size_limit = 64
    sample = SystemOneRequest(
        state="Warmup request for compiled backbone layers.",
        questions={
            "q": {
                "type": "choice",
                "instructions": "Select option",
                "criteria": {"a": "Option A", "b": "Option B"},
            }
        },
    )
    rec, _ = to_record(prepare_request(sample))
    enc = model.admit(tok, rec)
    for bsz in (1, 2, 8, 16):
        _ = model.predict_batch([enc] * bsz, ["dynamic"] * bsz, [False] * bsz, [3] * bsz)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.environ.get("PRELUDE_CHECKPOINT"))
    parser.add_argument("--quantized", action="store_true", default=os.environ.get("PRELUDE_QUANTIZED", "").lower() in ("1", "true", "yes"))
    parser.add_argument("--compile", action="store_true", default=os.environ.get("PRELUDE_COMPILE", "").lower() in ("1", "true", "yes"))
    parser.add_argument("--served-model-name", default=os.environ.get("PRELUDE_MODEL_NAME", "prelude-9b-decision"))
    parser.add_argument("--device", default=os.environ.get("PRELUDE_DEVICE", "cuda"))
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--date-facts", action="store_true")
    parser.add_argument("--cache-entries", type=int, default=int(os.environ.get("PRELUDE_CACHE_ENTRIES", "16")))
    parser.add_argument("--max-batch-size", type=int, default=int(os.environ.get("PRELUDE_MAX_BATCH_SIZE", "32")))
    parser.add_argument("--max-batch-wait-ms", type=float, default=float(os.environ.get("PRELUDE_MAX_BATCH_WAIT_MS", "2.0")))
    parser.add_argument("--host", default=os.environ.get("PRELUDE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PRELUDE_PORT", "8009")))
    args = parser.parse_args()
    if not args.checkpoint:
        raise ValueError("--checkpoint or PRELUDE_CHECKPOINT is required")

    if args.quantized:
        model, tok, _ = load_quantized_checkpoint(args.checkpoint, device=args.device)
    else:
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        model, tok, _ = load_checkpoint(args.checkpoint, device=args.device, dtype=dtype, max_layers=args.max_layers)
    if args.compile:
        model.compile_layers(dynamic=True)
        _warmup_compiled(model, tok)
    app = create_app(
        model,
        tok,
        served_model_name=args.served_model_name,
        enable_date_facts=args.date_facts,
        cache_entries=args.cache_entries,
        max_batch_size=args.max_batch_size,
        max_batch_wait_ms=args.max_batch_wait_ms,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
