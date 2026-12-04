from __future__ import annotations

import re
from typing import Any

import torch

SPECIAL_TOKENS = ("<unused_0>", "<unused_1>", "<unused_2>", "<unused_3>", "<unused_4>")
FALLBACK_SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")

MAX_STATE = 1024
MAX_BRANCH = 2048
MAX_PACKED = 3072
SERVE_MAX_STATE = 65536
SERVE_MAX_BRANCH = SERVE_MAX_STATE + 8192
ROW_PASS_TOKENS = 16384

OPT_NONE = -1
OPT_DECIDE = -2

_ESCAPE_RE = re.compile(r"<(\|?[A-Za-z0-9_]+\|?)>")


class ContextOverflow(ValueError):
    def __init__(self, message: str, state_tokens: int | None = None, max_state: int | None = None):
        super().__init__(message)
        self.state_tokens = state_tokens
        self.max_state = max_state


def resolve_control_tokens(tok: Any) -> tuple[str, str, str, str, str]:
    ids = [tok.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS]
    unk = getattr(tok, "unk_token_id", None)
    if all(i is not None and i != unk and i >= 0 for i in ids):
        return SPECIAL_TOKENS
    fb_ids = [tok.convert_tokens_to_ids(t) for t in FALLBACK_SPECIAL]
    if all(i is not None and i != unk and i >= 0 for i in fb_ids):
        return FALLBACK_SPECIAL
    raise ValueError("tokenizer does not provide required control tokens")


def control_token_ids(tok: Any) -> list[int]:
    return [int(tok.convert_tokens_to_ids(t)) for t in resolve_control_tokens(tok)]


def pad_id(tok: Any) -> int:
    return int(tok.pad_token_id) if tok.pad_token_id is not None else 0


def sanitize_user_text(text: str) -> str:
    return _ESCAPE_RE.sub(r"‹\1›", text)


def user_tokens(tok: Any, text: str) -> list[int]:
    return tok(sanitize_user_text(text), add_special_tokens=False).input_ids


def user_tokens_with_offsets(tok: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    clean = sanitize_user_text(text)
    try:
        out = tok(clean, add_special_tokens=False, return_offsets_mapping=True)
        return out.input_ids, [tuple(pair) for pair in out.offset_mapping]
    except Exception:
        ids = tok(clean, add_special_tokens=False).input_ids
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for tid in ids:
            piece = tok.decode([tid], skip_special_tokens=False)
            pos = clean.find(piece, cursor) if piece else cursor
            if pos < 0:
                pos = cursor
            end = min(len(clean), pos + len(piece))
            offsets.append((pos, end))
            cursor = end
        return ids, offsets


def encode(
    tok: Any,
    rec: dict[str, Any],
    max_state: int = MAX_STATE,
    max_branch: int = MAX_BRANCH,
    strict: bool = False,
    option_isolation: bool = True,
    with_offsets: bool = False,
) -> dict[str, Any]:
    s_id, q_id, o_id, c_id, d_id = control_token_ids(tok)
    state_text = rec["state"]
    if with_offsets:
        raw_state_ids, raw_offsets = user_tokens_with_offsets(tok, state_text)
    else:
        raw_state_ids, raw_offsets = user_tokens(tok, state_text), []
    if strict and len(raw_state_ids) + 1 > max_state:
        raise ContextOverflow(
            f"state exceeds {max_state} tokens: {len(raw_state_ids) + 1}",
            state_tokens=len(raw_state_ids) + 1,
            max_state=max_state,
        )
    kept_state = raw_state_ids[: max_state - 1]
    state_offsets = [(-1, -1)] + raw_offsets[: max_state - 1] if with_offsets else None
    s_tokens = [s_id] + kept_state
    ids = list(s_tokens)
    seg = [0] * len(s_tokens)
    pos = list(range(len(s_tokens)))
    opt = [OPT_NONE] * len(s_tokens)
    decide_idx: list[int] = []
    opt_idx: list[list[int]] = []
    for k, q in enumerate(rec["questions"], start=1):
        instr = [q_id] + user_tokens(tok, q["instr"])
        spans = [[o_id] + user_tokens(tok, o) + [c_id] for o in q["options"]]
        br = instr + [t for sp in spans for t in sp] + [d_id]
        if len(br) > max_branch - len(s_tokens):
            raise ContextOverflow(f"branch exceeds row limit {max_branch}")
        base = len(ids)
        p0 = len(s_tokens)
        br_opt = [OPT_NONE] * len(instr) + [j for j, sp in enumerate(spans) for _ in sp] + [OPT_DECIDE]
        if option_isolation:
            longest = max(len(sp) for sp in spans)
            br_pos = (
                list(range(p0, p0 + len(instr)))
                + [p0 + len(instr) + i for sp in spans for i in range(len(sp))]
                + [p0 + len(instr) + longest]
            )
        else:
            br_pos = list(range(p0, p0 + len(br)))
        ends: list[int] = []
        cursor = len(instr)
        for sp in spans:
            cursor += len(sp)
            ends.append(cursor - 1)
        ids.extend(br)
        seg.extend([k] * len(br))
        pos.extend(br_pos)
        opt.extend(br_opt)
        decide_idx.append(base + len(br) - 1)
        opt_idx.append([base + e for e in ends])
    return {
        "ids": ids,
        "seg": seg,
        "pos": pos,
        "opt": opt,
        "option_isolation": option_isolation,
        "decide_idx": decide_idx,
        "opt_idx": opt_idx,
        "labels": [q.get("label", 0) for q in rec["questions"]],
        "state_tokens": len(raw_state_ids) + 1,
        "state_truncated": len(raw_state_ids) + 1 > max_state,
        "state_text": sanitize_user_text(state_text) if with_offsets else None,
        "state_offsets": state_offsets,
    }


def fits(
    rec: dict[str, Any],
    tok: Any,
    max_state: int = MAX_STATE,
    max_branch: int = MAX_BRANCH,
    max_packed: int = MAX_PACKED,
) -> bool:
    try:
        enc = encode(tok, rec, max_state=max_state, max_branch=max_branch, strict=True)
        return len(enc["ids"]) <= max_packed
    except ValueError:
        return False


def branch_mask_batch(
    segs: list[list[int]],
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    opts: list[list[int]] | None = None,
    length: int | None = None,
) -> torch.Tensor:
    max_len = max(max(len(s) for s in segs), length or 0)
    s = torch.full((len(segs), max_len), -1, dtype=torch.long, device=device)
    for b, seg in enumerate(segs):
        s[b, : len(seg)] = torch.tensor(seg, dtype=torch.long, device=device)
    causal = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool, device=device))
    same = (s[:, None, :] == s[:, :, None]) | (s[:, None, :] == 0)
    valid_key = (s != -1)[:, None, :]
    allow = causal[None] & same & valid_key
    if opts is not None:
        o = torch.full((len(segs), max_len), OPT_NONE, dtype=torch.long, device=device)
        for b, op in enumerate(opts):
            o[b, : len(op)] = torch.tensor(op, dtype=torch.long, device=device)
        key_is_option = o[:, None, :] >= 0
        query_is_decide = o[:, :, None] == OPT_DECIDE
        same_option = o[:, None, :] == o[:, :, None]
        allow = allow & (~key_is_option | query_is_decide | same_option)
    allow = allow | torch.eye(max_len, dtype=torch.bool, device=device)[None]
    return torch.zeros(len(segs), max_len, max_len, dtype=dtype, device=device).masked_fill(
        ~allow, torch.finfo(dtype).min
    )[:, None]


def rows_of(enc: dict[str, Any]) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    seg = enc["seg"]
    ls = seg.count(0)
    rows: list[dict[str, Any]] = []
    start = ls
    for k, (d, oi) in enumerate(zip(enc["decide_idx"], enc["opt_idx"]), start=1):
        end = d + 1
        if seg[start] != k or seg[end - 1] != k:
            raise ValueError("branch layout mismatch")
        rows.append(
            {
                "ids": enc["ids"][start:end],
                "pos": enc["pos"][start:end],
                "opt": enc["opt"][start:end],
                "decide": d - start,
                "opts": [o - start for o in oi],
            }
        )
        start = end
    return enc["ids"][:ls], enc["pos"][:ls], rows
