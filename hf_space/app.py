import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from prelude_decision.attribution import compute_state_token_scores
from prelude_decision.quant import load_quantized_checkpoint

_WORD_RE = re.compile(r"[0-9A-Za-zÆØÅæøåÄÖäöÜüÉé_-]+")
_BASE_DIR = Path(__file__).resolve().parent
_PRESETS_PATH = _BASE_DIR / "presets.json"
_STATIC_DIR = _BASE_DIR / "static"


class QuestionInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=160)
    instr: str = Field(..., min_length=1, max_length=600)
    options: list[str] = Field(..., min_length=2, max_length=12)
    display_options: list[str] | None = None
    qtype: str = "choice"
    is_tool: bool = False
    is_block: bool = False


class DecideRequest(BaseModel):
    state: str = Field(..., min_length=1, max_length=4000)
    questions: list[QuestionInput] = Field(..., min_length=1, max_length=6)


def _top_word_spans(
    tok_scores: list[float],
    state_text: str,
    state_offsets: list[tuple[int, int]],
    top_k_words: int = 4,
    max_spans: int = 3,
) -> list[dict[str, Any]]:
    offsets = state_offsets[1:]
    words: list[tuple[float, int, int]] = []
    for m in _WORD_RE.finditer(state_text):
        ws, we = m.start(), m.end()
        if we - ws <= 1:
            continue
        vals = [
            float(tok_scores[i])
            for i, (ts, te) in enumerate(offsets)
            if i > 0 and i < len(tok_scores) and te > ws and ts < we and ts >= 0
        ]
        if vals:
            words.append((max(vals), ws, we))
    if not words:
        return []
    hot = sorted(words, key=lambda x: x[0], reverse=True)[:top_k_words]
    hot.sort(key=lambda x: x[1])
    merged: list[tuple[int, int, float]] = []
    for sc, ws, we in hot:
        if merged and ws <= merged[-1][1] + 2:
            merged[-1] = (merged[-1][0], we, max(merged[-1][2], sc))
        else:
            merged.append((ws, we, sc))
    merged.sort(key=lambda x: x[2], reverse=True)
    kept = sorted(merged[:max_spans], key=lambda x: x[0])
    return [{"start": int(s), "end": int(e), "text": state_text[s:e]} for s, e, _ in kept]


class _Runtime:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._tok: Any = None
        self._meta: dict[str, Any] = {}
        self._presets: list[dict[str, Any]] = (
            json.loads(_PRESETS_PATH.read_text(encoding="utf-8")) if _PRESETS_PATH.exists() else []
        )

    @property
    def presets(self) -> list[dict[str, Any]]:
        return self._presets

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _resolve_checkpoint_dir(self) -> Path:
        local_dir = os.environ.get("PRELUDE_CHECKPOINT", "").strip()
        if local_dir and Path(local_dir).exists():
            return Path(local_dir)
        repo_id = os.environ.get("HF_MODEL_REPO", "").strip()
        if not repo_id:
            raise RuntimeError("Set PRELUDE_CHECKPOINT or HF_MODEL_REPO to enable live inference.")
        sub = os.environ.get("HF_MODEL_SUBDIR", "w4a16").strip().strip("/")
        from huggingface_hub import snapshot_download

        allow = [f"{sub}/*"] if sub else None
        root = Path(snapshot_download(repo_id=repo_id, allow_patterns=allow))
        return root / sub if sub else root

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is None:
            ckpt = self._resolve_checkpoint_dir()
            device = os.environ.get("PRELUDE_DEVICE", "cpu")
            self._model, self._tok, self._meta = load_quantized_checkpoint(ckpt, device=device)
        return self._model, self._tok

    def match_preset(self, req: DecideRequest) -> dict[str, Any] | None:
        req_state = req.state.strip()
        for p in self._presets:
            if p["state"].strip() != req_state or len(p["questions"]) != len(req.questions):
                continue
            out_qs: list[dict[str, Any]] = []
            ok = True
            for rq, pq in zip(req.questions, p["questions"]):
                if rq.instr.strip() != pq["instr"].strip():
                    ok = False
                    break
                if len(rq.options) != len(pq["options"]):
                    ok = False
                    break
                perm: list[int] = []
                for opt in rq.options:
                    if opt not in pq["options"]:
                        ok = False
                        break
                    perm.append(pq["options"].index(opt))
                if not ok or len(set(perm)) != len(perm):
                    ok = False
                    break
                disp = rq.display_options if rq.display_options and len(rq.display_options) == len(rq.options) else [pq["display_options"][i] for i in perm]
                out_qs.append(
                    {
                        "name": rq.name,
                        "options": rq.options,
                        "display_options": disp,
                        "probs": [pq["probs"][i] for i in perm],
                        "is_tool": rq.is_tool or pq.get("is_tool", False),
                        "is_block": rq.is_block or pq.get("is_block", False),
                    }
                )
            if ok:
                return {
                    "cached": True,
                    "latency_ms": 0.0,
                    "state": p["state"],
                    "highlights": p.get("highlights", []),
                    "questions": out_qs,
                }
        return None

    def infer(self, req: DecideRequest) -> dict[str, Any]:
        cached = self.match_preset(req)
        if cached is not None:
            return cached
        with self._lock:
            model, tok = self._ensure_loaded()
            t0 = time.perf_counter()
            rec = {
                "id": "live",
                "state": req.state,
                "questions": [
                    {"instr": q.instr, "options": q.options, "qtype": q.qtype}
                    for q in req.questions
                ],
            }
            enc = model.encode(tok, rec, strict=False, with_offsets=True)
            with torch.no_grad():
                hs = model.hidden_batch([enc])[0, : len(enc["ids"])]
                ls = enc["seg"].count(0)
                h_state = hs[:ls]
                h_dec = torch.stack([hs[d] for d in enc["decide_idx"]], dim=0)
                h_opts = [hs[torch.tensor(oi, dtype=torch.long, device=model.device)] for oi in enc["opt_idx"]]
                probs_list: list[torch.Tensor] = []
                out_qs: list[dict[str, Any]] = []
                for qi, (q, hd, ho) in enumerate(zip(req.questions, h_dec, h_opts)):
                    z = model.head(hd, ho, calibration_mode="static")
                    pr = torch.softmax(z, dim=-1)
                    probs_list.append(pr)
                    disp = q.display_options if q.display_options and len(q.display_options) == len(q.options) else q.options
                    out_qs.append(
                        {
                            "name": q.name,
                            "options": q.options,
                            "display_options": disp,
                            "probs": [round(float(x), 4) for x in pr.cpu().tolist()],
                            "is_tool": q.is_tool,
                            "is_block": q.is_block,
                        }
                    )
                tok_scores_mat = compute_state_token_scores(model.head, h_state, h_dec, h_opts, probs_list)
                highlights = _top_word_spans(
                    tok_scores_mat[0].cpu().tolist(),
                    enc["state_text"] or req.state,
                    enc["state_offsets"] or [],
                )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "cached": False,
                "latency_ms": dt_ms,
                "state": enc["state_text"] or req.state,
                "highlights": highlights,
                "questions": out_qs,
            }


runtime = _Runtime()
app = FastAPI(title="prelude-decision-7b")
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(_STATIC_DIR / "index.html"))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": "prelude-decision-7b",
        "device": os.environ.get("PRELUDE_DEVICE", "cpu"),
        "loaded": runtime.loaded,
        "presets": len(runtime.presets),
    }


@app.get("/api/presets")
def get_presets() -> list[dict[str, Any]]:
    return runtime.presets


@app.post("/api/decide")
def post_decide(req: DecideRequest) -> dict[str, Any]:
    try:
        return runtime.infer(req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
