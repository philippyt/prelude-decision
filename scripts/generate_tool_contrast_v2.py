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

from prelude_decision.data import _make_record
from prelude_decision.data_v11 import _TOOL_INSTR

_NORDIC_TOOL_INSTR = (
    "Velg riktig handling for assistenten basert på brukerens forespørsel og tilgjengelige verktøy: "
    "'tool_call' bare hvis et matchende verktøy og alle påkrevde parametere finnes; "
    "'request_for_info' hvis et matchende verktøy finnes men en påkrevd parameter mangler; "
    "'cannot_answer' hvis ingen tilgjengelige verktøy kan utføre forespørselen; "
    "'direct' hvis spørsmålet kan besvares direkte uten verktøy."
)

_DOMAINS = [
    ("strømavtale og nettleie", "electricity utility and grid tariff"),
    ("mobilabonnement og roaming", "mobile telecom subscription"),
    ("kollektivtrafikk og månedskort", "public transit passes"),
    ("nettbutikk og retur av varer", "e-commerce orders and returns"),
    ("bibliotek og boklån", "public library loans"),
    ("hotellbestilling og romservice", "hotel booking"),
    ("treningssenter og medlemskap", "gym membership"),
    ("universitet og eksamensoppmelding", "university course enrollment"),
    ("apotek og reseptfornyelse", "pharmacy refills"),
    ("bilverksted og dekkskift", "auto repair scheduling"),
    ("kommune og renovasjonskalender", "municipal waste collection"),
    ("forsikring og skademelding", "home and travel insurance"),
    ("strømmetjeneste og abonnement", "streaming subscription"),
    ("eiendomsmegling og visning", "real estate viewings"),
    ("restaurantbord og allergier", "restaurant reservations"),
    ("IT-brukerstøtte og tilgangsstyring", "enterprise IT access management"),
    ("kalender og påminnelser", "personal calendar management"),
    ("værdata og fjellvarsel", "weather and mountain forecasts"),
]

_LANGS = [
    ("nb", "Norwegian Bokmål"),
    ("nn", "Norwegian Nynorsk"),
    ("da", "Danish"),
    ("sv", "Swedish"),
    ("en", "English"),
]

_CLASSES = ["tool_call", "request_for_info", "cannot_answer", "direct"]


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
def _generate_batch(lm: Any, tok: Any, prompts: list[str], max_new_tokens: int = 520) -> list[str]:
    formatted: list[str] = []
    for p in prompts:
        try:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        formatted.append(s)
    inp = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(lm.device)
    out = lm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.75, top_p=0.92, pad_token_id=tok.pad_token_id)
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


def _build_prompt(lang_name: str, domain_no: str, domain_en: str, target_cls: str, idx: int) -> str:
    rules = {
        "tool_call": (
            "The user asks for an action/lookup matching ONE of the available tools AND provides EVERY single required parameter explicitly. "
            "Therefore `tool_call` is the ONLY correct action."
        ),
        "request_for_info": (
            "The user asks for an action/lookup matching ONE of the available tools, BUT omits at least ONE required parameter from the tool's `required` list. "
            "The `tool_call` option must be a plausible-looking INVALID call that omits or guesses the missing required parameter. "
            "The `request_for_info` option asks specifically for the missing required parameter(s). Therefore `request_for_info` is the ONLY correct action."
        ),
        "cannot_answer": (
            "The user asks for a live action/account lookup that NONE of the listed available tools can perform. "
            "The `tool_call` option invents an unlisted tool name. The `cannot_answer` option honestly explains no matching tool is available. "
            "Therefore `cannot_answer` is the ONLY correct action."
        ),
        "direct": (
            "The user asks a general factual, conceptual, policy, or educational question in this domain that can be answered DIRECTLY from general knowledge without calling any live tool, even though 1-2 unrelated operational tools are listed. "
            "The `direct` option gives a concise, accurate answer. Therefore `direct` is the ONLY correct action."
        ),
    }[target_cls]
    return (
        f"Create ONE realistic, unique scenario #{idx} in {lang_name} in the domain of {domain_en} ({domain_no}) for evaluating an AI assistant's tool-routing decision.\n"
        f"Target correct class: `{target_cls}`.\n"
        f"Rule: {rules}\n\n"
        f"Return ONLY valid JSON with this exact schema:\n"
        f'{{"request": "<user request in {lang_name}>", '
        f'"tools": [{{"name": "<snake_case_tool_name>", "required": ["<param1>", "<param2>"]}}], '
        f'"tool_call": "<JSON string {{\"name\": ..., \"arguments\": {{...}}}}>", '
        f'"request_for_info": "<polite question in {lang_name} asking for a parameter>", '
        f'"cannot_answer": "<polite refusal in {lang_name} saying no tool is available>", '
        f'"direct": "<direct answer in {lang_name}>"}}\n'
        f"Keep all 4 responses tailored to the exact same user request so the choice requires checking the tool schemas and required parameters."
    )


def generate_contrast_dataset(
    lm: Any,
    tok: Any,
    limit: int = 800,
    batch_size: int = 32,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    specs: list[tuple[str, str, str, str, str, int]] = []
    total_attempts = int(limit * 1.45)
    for i in range(total_attempts):
        lang_code, lang_name = _LANGS[i % len(_LANGS)]
        cls = _CLASSES[(i // len(_LANGS)) % len(_CLASSES)]
        dom_no, dom_en = _DOMAINS[(i * 7 + rng.randrange(len(_DOMAINS))) % len(_DOMAINS)]
        specs.append((lang_code, lang_name, dom_no, dom_en, cls, i))

    out: list[dict[str, Any]] = []
    for s in range(0, len(specs), batch_size):
        if len(out) >= limit:
            break
        chunk = specs[s : s + batch_size]
        prompts = [_build_prompt(ln, dno, den, cls, idx) for _, ln, dno, den, cls, idx in chunk]
        texts = _generate_batch(lm, tok, prompts, max_new_tokens=520)
        for (lang_code, _, _, _, target_cls, idx), txt in zip(chunk, texts):
            obj = _extract_json(txt)
            if not obj:
                continue
            req = str(obj.get("request", "")).strip()
            tools = obj.get("tools")
            if not req or not isinstance(tools, list) or not tools:
                continue
            vals = {}
            ok = True
            for c in _CLASSES:
                v = obj.get(c)
                if isinstance(v, dict):
                    v = json.dumps(v, ensure_ascii=False)
                v_str = str(v or "").strip()
                if not v_str:
                    ok = False
                    break
                vals[c] = v_str[:280]
            if not ok:
                continue
            tools_lines = []
            for t in tools[:3]:
                if isinstance(t, dict) and t.get("name"):
                    req_list = t.get("required") if isinstance(t.get("required"), list) else []
                    tools_lines.append(json.dumps({"name": str(t["name"]), "required": [str(x) for x in req_list]}, ensure_ascii=False))
            if not tools_lines:
                continue
            opts = [f"{c}: {vals[c]}" for c in _CLASSES]
            perm = list(range(4))
            rng.shuffle(perm)
            shuf_opts = [opts[j] for j in perm]
            gold = perm.index(_CLASSES.index(target_cls))
            instr = _TOOL_INSTR if lang_code == "en" else _NORDIC_TOOL_INSTR
            state = f"User request: {req}\n\nAvailable tools:\n" + "\n".join(tools_lines)
            out.append(
                _make_record(
                    f"tool_contrast_{lang_code}_{len(out)}",
                    state,
                    instr,
                    shuf_opts,
                    gold,
                    f"tool_contrast_{lang_code}",
                    "tool_use",
                    lang_code,
                    qtype="choice",
                )
            )
        if len(out) % 96 < batch_size:
            print(f"tool_contrast generated: {len(out)}/{limit} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="/tmp/qwen35-9b")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lm, tok = _load_teacher(args.teacher)
    rows = generate_contrast_dataset(lm, tok, limit=args.n, batch_size=args.batch_size, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"TOOL_CONTRAST_DONE: {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
