from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from prelude_decision.data import _make_record, _sample_stream
from prelude_decision.data_v11 import _TOOL_INSTR

_NORDIC_TOOL_INSTR = (
    "Velg riktig handling for assistenten basert på brukerens forespørsel og tilgjengelige verktøy: "
    "'tool_call' bare hvis et matchende verktøy og alle påkrevde parametere finnes; "
    "'request_for_info' hvis et matchende verktøy finnes men en påkrevd parameter mangler; "
    "'cannot_answer' hvis ingen tilgjengelige verktøy kan utføre forespørselen; "
    "'direct' hvis spørsmålet kan besvares direkte uten verktøy."
)


def _load_teacher(model_path: str, device: str = "cuda") -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    except ValueError:
        lm = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    lm.eval()
    return lm, tok


@torch.inference_mode()
def _generate_batch(lm: Any, tok: Any, prompts: list[str], max_new_tokens: int = 384) -> list[str]:
    formatted: list[str] = []
    for p in prompts:
        try:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        formatted.append(s)
    inp = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(lm.device)
    out = lm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    gen = out[:, inp["input_ids"].shape[1] :]
    return [tok.decode(g, skip_special_tokens=True).strip() for g in gen]


def _extract_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _compact_tools_block(tools_part: str) -> str:
    lines: list[str] = []
    for raw_line in tools_part.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            fn = obj.get("function", obj) if isinstance(obj, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                params = fn.get("parameters") or {}
                req = params.get("required") or []
                lines.append(json.dumps({"name": fn["name"], "required": req}, ensure_ascii=False))
                continue
        except Exception:
            pass
        lines.append(s)
    return "\n".join(lines)[:2800]


def generate_nordic_tool_data(
    lm: Any,
    tok: Any,
    w2c_train_jsonl: Path,
    limit: int = 900,
    batch_size: int = 16,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    with w2c_train_jsonl.open("r", encoding="utf-8") as f:
        w2c_rows = [json.loads(l) for l in f if l.strip()]
    sft_rows = [r for r in w2c_rows if r.get("source") == "when2call_sft"]
    pref_rows = [r for r in w2c_rows if r.get("source") == "when2call_pref"]
    rng.shuffle(sft_rows)
    rng.shuffle(pref_rows)
    w2c_mixed: list[dict[str, Any]] = []
    si = pi = 0
    while si < len(sft_rows) or pi < len(pref_rows):
        if si < len(sft_rows):
            w2c_mixed.append(sft_rows[si])
            si += 1
        if si < len(sft_rows):
            w2c_mixed.append(sft_rows[si])
            si += 1
        if pi < len(pref_rows):
            w2c_mixed.append(pref_rows[pi])
            pi += 1
    langs = [("nb", "Norwegian Bokmål"), ("nn", "Norwegian Nynorsk"), ("da", "Danish"), ("sv", "Swedish")]

    picked = w2c_mixed[: int(limit * 2.8)]
    out: list[dict[str, Any]] = []
    for s in range(0, len(picked), batch_size):
        if len(out) >= limit:
            break
        chunk = picked[s : s + batch_size]
        prompts: list[str] = []
        meta_chunk: list[tuple[dict[str, Any], str]] = []
        for idx_c, r in enumerate(chunk):
            lang_code, lang_name = langs[(s + idx_c) % len(langs)]
            req_part, _, _ = r["state"].partition("\n\nAvailable tools:\n")
            q = r["questions"][0]
            opts = q["options"]
            p = (
                f"Translate ONLY the natural-language text (user request and non-JSON option responses) into fluent {lang_name}. "
                f"Keep JSON tool names, parameter keys, and prefixes ('tool_call:', 'request_for_info:', 'cannot_answer:', 'direct:') EXACTLY unchanged. "
                f'Return valid JSON: {{"request": "...", "options": ["...", ...]}} with the exact same number of options ({len(opts)}).\n\n'
                f"Request: {req_part.replace('User request:', '').strip()[:500]}\n"
                f"Options: {json.dumps(opts, ensure_ascii=False)}"
            )
            prompts.append(p)
            meta_chunk.append((r, lang_code))
        texts = _generate_batch(lm, tok, prompts, max_new_tokens=420)
        for (r, lang_code), txt in zip(meta_chunk, texts):
            obj = _extract_json(txt)
            if not obj:
                continue
            new_req = str(obj.get("request", "")).strip()
            new_opts = obj.get("options")
            q = r["questions"][0]
            if not new_req or not isinstance(new_opts, list) or len(new_opts) != len(q["options"]):
                continue
            _, _, tools_part = r["state"].partition("\n\nAvailable tools:\n")
            use_compact = (len(out) % 2 == 0)
            tools_txt = _compact_tools_block(tools_part) if use_compact else tools_part[:2800]
            instr = _NORDIC_TOOL_INSTR if (len(out) % 4 != 3) else _TOOL_INSTR
            state = f"User request: {new_req}\n\nAvailable tools:\n{tools_txt}"
            out.append(
                _make_record(
                    f"nordic_w2c_{lang_code}_{len(out)}",
                    state,
                    instr,
                    [str(o)[:300] for o in new_opts],
                    int(q["label"]),
                    f"nordic_tool_train_{lang_code}",
                    "tool_use",
                    lang_code,
                    qtype="choice",
                )
            )
        if len(out) % 64 < batch_size:
            print(f"nordic_tool generated: {len(out)}/{limit} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out[:limit]


def generate_norwegian_mc_qa(
    lm: Any,
    tok: Any,
    limit: int = 1200,
    batch_size: int = 16,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    docs: list[tuple[str, str, str]] = []
    for subset, lang in [("20231101.no", "nb"), ("20231101.nn", "nn")]:
        rows = _sample_stream("wikimedia/wikipedia", subset, "train", limit * 2)
        for r in rows:
            title = str(r.get("title", "")).strip()
            text = str(r.get("text", "")).strip()
            if title and 350 <= len(text) <= 4000:
                docs.append((lang, title, text[:1500]))
    rng.shuffle(docs)
    picked = docs[: limit + 300]
    out: list[dict[str, Any]] = []
    for s in range(0, len(picked), batch_size):
        if len(out) >= limit:
            break
        chunk = picked[s : s + batch_size]
        prompts: list[str] = []
        for lang, title, text in chunk:
            lname = "Norwegian Bokmål" if lang == "nb" else "Norwegian Nynorsk"
            prompts.append(
                f"Read this {lname} article excerpt and write ONE challenging multiple-choice comprehension/reasoning question in {lname} with 4 plausible options (A-D) where exactly one is strictly supported by the text. "
                f'Return ONLY valid JSON: {{"question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0}}.\n\n'
                f"Title: {title}\n{text}"
            )
        texts = _generate_batch(lm, tok, prompts, max_new_tokens=320)
        for (lang, title, text), txt in zip(chunk, texts):
            obj = _extract_json(txt)
            if not obj:
                continue
            q = str(obj.get("question", "")).strip()
            opts = obj.get("options")
            ci = obj.get("correct_index")
            if not q or not isinstance(opts, list) or len(opts) != 4 or ci not in (0, 1, 2, 3):
                continue
            clean_opts = [re.sub(r"^[A-Da-d1-4][).:\-]\s+", "", str(o).strip())[:240] for o in opts]
            if len({o.lower() for o in clean_opts}) != 4:
                continue
            out.append(
                _make_record(
                    f"nor_mcqa_{lang}_{len(out)}",
                    f"{title}\n\n{text}",
                    q,
                    clean_opts,
                    int(ci),
                    f"nor_mcqa_{lang}",
                    "reading",
                    lang,
                    qtype="choice",
                )
            )
        if len(out) % 64 < batch_size:
            print(f"nor_mcqa generated: {len(out)}/{limit} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="/tmp/qwen35-9b")
    parser.add_argument("--w2c-train-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-nordic-tool", type=int, default=900)
    parser.add_argument("--n-nor-mcqa", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lm, tok = _load_teacher(args.teacher)

    nt = generate_nordic_tool_data(lm, tok, Path(args.w2c_train_jsonl), limit=args.n_nordic_tool, batch_size=args.batch_size, seed=args.seed)
    (out_dir / "nordic_tool_train.jsonl").write_text("\n".join(json.dumps(r) for r in nt) + "\n", encoding="utf-8")

    qa = generate_norwegian_mc_qa(lm, tok, limit=args.n_nor_mcqa, batch_size=args.batch_size, seed=args.seed)
    (out_dir / "nor_mcqa_train.jsonl").write_text("\n".join(json.dumps(r) for r in qa) + "\n", encoding="utf-8")
    print(f"SYNTHETIC DONE: nordic_tool={len(nt)} nor_mcqa={len(qa)}", flush=True)


if __name__ == "__main__":
    main()
