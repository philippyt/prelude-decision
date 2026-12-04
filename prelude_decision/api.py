from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, model_validator

JSONContent = Union[str, dict, list, int, float, bool, None]
MAX_OPTIONS = 255
MAX_DEPTH = 32
MAX_DATES = 128

_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "januar": 1, "februar": 2, "mars": 3, "mai": 5, "juni": 6,
    "juli": 7, "oktober": 10, "desember": 12,
}
_EN_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_NO_MONTHS = "januar|februar|mars|april|mai|juni|juli|august|september|oktober|november|desember"
_DATE_RE = re.compile(
    rf"\b(?:{_EN_MONTHS})\s+\d{{1,2}},\s*\d{{4}}\b"
    rf"|\b\d{{1,2}}\.\s*(?:{_NO_MONTHS})\s+\d{{4}}\b"
    rf"|\b\d{{4}}-\d{{2}}-\d{{2}}\b",
    re.IGNORECASE,
)


class Noul(BaseModel):
    type: Literal["noul"]
    instructions: JSONContent = None
    criteria: dict[str, JSONContent] | None = None


class Choice(BaseModel):
    type: Literal["choice"]
    instructions: JSONContent = None
    criteria: dict[str, JSONContent]

    @model_validator(mode="after")
    def _check(self) -> Choice:
        if not 1 <= len(self.criteria) <= MAX_OPTIONS:
            raise ValueError(f"criteria must have 1..{MAX_OPTIONS} options")
        return self


class Score(BaseModel):
    type: Literal["score"]
    instructions: JSONContent = None
    criteria: list[JSONContent] = Field(min_length=1, max_length=MAX_OPTIONS)


Question = Union[Noul, Choice, Score]


class SystemOneRequest(BaseModel):
    state: JSONContent
    model: str = "prelude-9b-decision"
    questions: dict[str, Question] = Field(min_length=1)
    return_evidence: bool = False
    evidence_top_k: int = Field(default=3, ge=1, le=10)
    return_calibration: bool = False
    calibration_mode: Literal["dynamic", "static", "raw"] = "dynamic"


def render(v: JSONContent, indent: int = 0) -> str:
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    if isinstance(v, list):
        return "\n".join(
            f"{pad}- {x if isinstance(x, str) else render(x, indent + 1).lstrip()}"
            for x in v
        )
    return "\n".join(
        f"{pad}{k}:\n{render(x, indent + 1)}"
        if isinstance(x, (dict, list))
        else f"{pad}{k}: {render(x)}"
        for k, x in v.items()
    )


def option_text(name: str, desc: JSONContent) -> str:
    return name if desc is None or desc == "" else f"{name}: {render(desc)}"


def _parse_date(raw: str) -> datetime | None:
    s = raw.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        try:
            return datetime.strptime(s, "%Y-%m-%d")
        except ValueError:
            return None
    m_no = re.match(r"^(\d{1,2})\.\s*([A-Za-z]+)\s+(\d{4})$", s)
    if m_no:
        month = _MONTH_MAP.get(m_no.group(2).lower())
        if month:
            try:
                return datetime(int(m_no.group(3)), month, int(m_no.group(1)))
            except ValueError:
                return None
    m_en = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})$", s)
    if m_en:
        month = _MONTH_MAP.get(m_en.group(1).lower())
        if month:
            try:
                return datetime(int(m_en.group(3)), month, int(m_en.group(2)))
            except ValueError:
                return None
    return None


def date_facts(text: str, max_dates: int | None = None) -> str:
    seen: set[str] = set()
    found: list[tuple[str, datetime]] = []
    for m in _DATE_RE.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        d = _parse_date(raw)
        if d is None:
            continue
        found.append((raw, d))
        if max_dates is not None and len(found) > max_dates:
            raise ValueError(f"state exceeds {max_dates} distinct dates")
    facts: list[str] = []
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            n = (found[j][1] - found[i][1]).days
            if n == 0:
                facts.append(f"{found[j][0]} is the same day as {found[i][0]}.")
            else:
                unit = "day" if abs(n) == 1 else "days"
                rel = "after" if n > 0 else "before"
                facts.append(f"{found[j][0]} is {abs(n)} {unit} {rel} {found[i][0]}.")
    return " ".join(facts)


def with_date_facts(state: JSONContent, max_dates: int | None = None) -> JSONContent:
    facts = date_facts(render(state), max_dates)
    if not facts:
        return state
    if isinstance(state, dict):
        return {**state, "date_facts": facts}
    if isinstance(state, list):
        return state + [{"date_facts": facts}]
    return f"{state}\n\ndate_facts: {facts}"


def _depth(v: Any) -> int:
    best = 0
    stack: list[tuple[Any, int]] = [(v, 0)]
    while stack:
        x, d = stack.pop()
        if isinstance(x, (dict, list)):
            d += 1
            if d > best:
                best = d
            vals = x.values() if isinstance(x, dict) else x
            stack.extend((w, d) for w in vals)
    return best


def prepare_request(req: SystemOneRequest, enable_date_facts: bool = False) -> SystemOneRequest:
    fields: list[tuple[str, Any]] = [("state", req.state)]
    for qid, q in req.questions.items():
        fields.append((f"question {qid!r} instructions", q.instructions))
        if q.type == "score":
            fields.extend((f"question {qid!r} criterion {i}", c) for i, c in enumerate(q.criteria))
        else:
            fields.extend((f"question {qid!r} criterion {k!r}", v) for k, v in (q.criteria or {}).items())
    for name, v in fields:
        if _depth(v) > MAX_DEPTH:
            raise ValueError(f"{name} exceeds max nesting depth {MAX_DEPTH}")
    if enable_date_facts:
        return req.model_copy(update={"state": with_date_facts(req.state, MAX_DATES)})
    return req


def question_keys(qtype: str, criteria: Any) -> list[str]:
    if qtype == "choice":
        return list(criteria)
    if qtype == "noul":
        return ["false", "true"]
    return [str(i) for i in range(len(criteria))]


def to_record(req: SystemOneRequest) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    qs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for qid, q in req.questions.items():
        m: dict[str, Any] = {"id": qid, "type": q.type, "keys": question_keys(q.type, q.criteria)}
        if q.type == "noul":
            c = q.criteria or {}
            opts = [option_text("no", c.get("false")), option_text("yes", c.get("true"))]
        elif q.type == "choice":
            opts = [option_text(k, v) for k, v in q.criteria.items()]
        else:
            opts = [render(x) for x in q.criteria]
            m["legend"] = dict(zip(m["keys"], opts))
        qs.append({"instr": render(q.instructions), "options": opts, "label": 0, "qtype": q.type, "keys": m["keys"]})
        meta.append(m)
    return {"state": render(req.state), "questions": qs}, meta


def _normalize(p: list[float]) -> list[float]:
    t = sum(p)
    return [1.0 / len(p)] * len(p) if t == 0 else [x / t for x in p]


def choice_confidence(p: list[float]) -> float:
    k = len(p)
    return 1.0 if k == 1 else (max(_normalize(p)) - 1.0 / k) / (1.0 - 1.0 / k)


def score_confidence(p: list[float]) -> float:
    n = len(p)
    if n == 1:
        return 1.0
    pn = _normalize(p)
    mode = max(range(n), key=pn.__getitem__)
    denom = sum(abs(i - (n - 1) / 2.0) for i in range(n)) / n
    return max(0.0, 1.0 - sum(pi * abs(i - mode) for i, pi in enumerate(pn)) / denom)


def round_prob(x: float) -> float:
    return round(float(x), 4)


def to_answers(
    probs: list[list[float]],
    meta: list[dict[str, Any]],
    evidence: list[list[dict[str, Any]]] | None = None,
    temperatures: list[float] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, (p, m) in enumerate(zip(probs, meta)):
        if m["type"] == "noul":
            entry: dict[str, Any] = {"type": "noul", "noul": round_prob(p[1])}
        elif m["type"] == "choice":
            dist = {k: round_prob(v) for k, v in zip(m["keys"], p)}
            best = max(range(len(p)), key=lambda i: p[i])
            entry = {
                "type": "choice",
                "choice": m["keys"][best],
                "confidence": round_prob(choice_confidence(p)),
                "probabilities": dist,
            }
        else:
            score = sum(i * pi for i, pi in enumerate(p))
            entry = {
                "type": "score",
                "score": round_prob(score),
                "legend": m["legend"],
                "probabilities": {str(i): round_prob(v) for i, v in enumerate(p)},
                "confidence": round_prob(score_confidence(p)),
            }
        if evidence is not None:
            entry["evidence_spans"] = evidence[idx]
        if temperatures is not None:
            entry["temperature"] = round(float(temperatures[idx]), 4)
        out[m["id"]] = entry
    return out


def output_tokens(tok: Any, answers: dict[str, Any]) -> int:
    return len(tok(json.dumps(answers, ensure_ascii=False), add_special_tokens=False).input_ids)
