from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F

from .head import DecisionHead
from .kernels.pointer import triton_span_scores

_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    if not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SPLIT_RE.finditer(text):
        end = m.start()
        if end > start and text[start:end].strip():
            spans.append((start, end))
        start = m.end()
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    if not spans:
        spans.append((0, len(text)))
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if e - s <= 280:
            merged.append((s, e))
        else:
            for chunk_s in range(s, e, 240):
                chunk_e = min(e, chunk_s + 240)
                if text[chunk_s:chunk_e].strip():
                    merged.append((chunk_s, chunk_e))
    return merged


def spans_from_token_scores(
    tok_scores: list[float],
    state_text: str,
    state_offsets: list[tuple[int, int]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    if not tok_scores or not state_text:
        return []
    offsets = state_offsets[1:]
    spans = _sentence_spans(state_text)
    scored: list[tuple[float, int, int]] = []
    for s, e in spans:
        vals = [
            tok_scores[i]
            for i, (ts, te) in enumerate(offsets)
            if i < len(tok_scores) and te > s and ts < e and ts >= 0
        ]
        if not vals:
            continue
        vals_sorted = sorted(vals, reverse=True)
        k_top = max(1, min(6, len(vals_sorted)))
        score = float(sum(vals_sorted[:k_top]) / k_top)
        scored.append((score, s, e))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]
    if not top:
        return []
    max_s = max(abs(x[0]) for x in top) or 1.0
    return [
        {
            "text": state_text[s:e].strip(),
            "start": int(s),
            "end": int(e),
            "score": round(float(sc / max_s), 4),
        }
        for sc, s, e in top
    ]


def compute_state_token_scores(
    head: DecisionHead,
    h_state: torch.Tensor,
    h_decides: torch.Tensor,
    h_opts_list: list[torch.Tensor],
    probs_list: list[torch.Tensor],
) -> torch.Tensor:
    if h_state.shape[0] <= 1 or not h_opts_list:
        return h_state.new_empty((len(h_opts_list), 0))
    contrasts: list[torch.Tensor] = []
    for q_idx, (ho, probs) in enumerate(zip(h_opts_list, probs_list)):
        if ho.shape[0] >= 2:
            top2 = torch.topk(probs, 2).indices
            contrast_opt = ho[top2[0]] - ho[top2[1]]
        else:
            contrast_opt = ho[0]
        c = F.normalize(contrast_opt.float(), dim=-1) + 0.35 * F.normalize(h_decides[q_idx].float(), dim=-1)
        contrasts.append(F.normalize(c, dim=-1))
    c_mat = torch.stack(contrasts, dim=0)
    tok_h = F.normalize(head.norm_k(h_state[1:].float()), dim=-1)
    return torch.matmul(c_mat, tok_h.t())


def extract_evidence_spans(
    head: DecisionHead,
    h_state: torch.Tensor,
    h_decide: torch.Tensor,
    h_opts: torch.Tensor,
    probs: torch.Tensor,
    state_text: str,
    state_offsets: list[tuple[int, int]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    if h_state.shape[0] <= 1 or not state_text:
        return []
    with torch.no_grad():
        win_idx = int(torch.argmax(probs).item())
        if h_opts.shape[0] >= 2:
            masked = probs.clone()
            masked[win_idx] = -1.0
            alt_idx = int(torch.argmax(masked).item())
            contrast_opt = h_opts[win_idx] - h_opts[alt_idx]
        else:
            contrast_opt = h_opts[win_idx]
        contrast = F.normalize(contrast_opt.float(), dim=-1) + 0.35 * F.normalize(h_decide.float(), dim=-1)
        contrast = F.normalize(contrast, dim=-1)
        tok_h = F.normalize(head.norm_k(h_state[1:].float()), dim=-1)
        tok_scores = triton_span_scores(tok_h, contrast).cpu().tolist()
    return spans_from_token_scores(tok_scores, state_text, state_offsets, top_k=top_k)
