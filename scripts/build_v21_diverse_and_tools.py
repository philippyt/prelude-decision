from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from prelude_decision.data import _make_record
from prelude_decision.data_v11 import _TOOL_INSTR

_NORDIC_TOOL_INSTR = (
    "Velg riktig handling for assistenten basert på brukerens forespørsel og tilgjengelige verktøy: "
    "'tool_call' bare hvis et matchende verktøy og alle påkrevde parametere finnes; "
    "'request_for_info' hvis et matchende verktøy finnes men en påkrevd parameter mangler; "
    "'cannot_answer' hvis ingen tilgjengelige verktøy kan utføre forespørselen; "
    "'direct' hvis spørsmålet kan besvares direkte uten verktøy."
)

_ENTERPRISE_FORMATS = [
    ("raw JSON webhook payload", "json_payload"),
    ("structured server syslog / error trace", "syslog_trace"),
    ("informal customer support email with typos", "support_email"),
    ("Norwegian municipal / public-sector case note", "public_case_note"),
    ("Slack / Teams engineering incident thread", "chat_incident"),
    ("invoice / ERP line-item table", "erp_invoice"),
    ("short commercial contract / SLA clause", "contract_clause"),
    ("GDPR / privacy compliance report", "gdpr_audit"),
    ("HR onboarding / payroll ticket", "hr_ticket"),
    ("shipping / customs manifest snippet", "logistics_manifest"),
    ("clinical / pharmacy non-PII triage note", "triage_note"),
    ("Nordic financial / banking alert", "banking_alert"),
    ("SQL / API query audit log", "api_audit"),
    ("product review & refund dispute", "refund_dispute"),
    ("energy grid / IoT sensor telemetry alert", "iot_telemetry"),
    ("university / exam administration message", "edu_admin"),
]

_TASK_STYLES = [
    ("multi-class triage routing (5 options with short descriptions)", 5, "choice"),
    ("multi-class root-cause classification (6 options)", 6, "choice"),
    ("fine-grained priority & queue assignment (4 options)", 4, "choice"),
    ("three-way policy compliance verdict (compliant / needs_review / violation)", 3, "choice"),
    ("binary escalation or verification decision (yes / no)", 2, "noul"),
    ("ordinal 1-to-5 severity or confidence score", 5, "score"),
    ("7-option department / specialist routing", 7, "choice"),
    ("evidence-grounded factual claim check (3 options: supported / contradicted / insufficient)", 3, "choice"),
]

_LANGS_ALL = [
    ("nb", "Norwegian Bokmål"),
    ("nb", "Norwegian Bokmål"),
    ("nn", "Norwegian Nynorsk"),
    ("da", "Danish"),
    ("sv", "Swedish"),
    ("en", "English"),
    ("de", "German"),
    ("fr", "French"),
]

_NORDIC_LANGS = [
    ("nb", "Norwegian Bokmål"),
    ("nn", "Norwegian Nynorsk"),
    ("da", "Danish"),
    ("sv", "Swedish"),
]


def _load_llm(model_path: str) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    return lm, tok


@torch.inference_mode()
def _gen_batch(lm: Any, tok: Any, prompts: list[str], max_new_tokens: int = 520) -> list[str]:
    formatted: list[str] = []
    for p in prompts:
        try:
            s = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            s = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        formatted.append(s)
    inp = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1600).to(lm.device)
    out = lm.generate(
        **inp,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.75,
        top_p=0.92,
        pad_token_id=tok.pad_token_id,
    )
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


def _extract_tool_dicts(text: str) -> list[dict[str, Any]]:
    dec = json.JSONDecoder()
    out: list[dict[str, Any]] = []
    idx = 0
    while True:
        pos = text.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = dec.raw_decode(text, pos)
            idx = end
            if isinstance(obj, dict) and obj.get("name"):
                params = obj.get("parameters") or {}
                req = params.get("required") if isinstance(params, dict) else None
                if isinstance(req, list) and len(req) >= 2:
                    out.append({"name": str(obj["name"]), "required": [str(x) for x in req]})
        except Exception:
            idx = pos + 1
    return out


def _sample_glaive_tools(limit: int, rng: random.Random) -> list[tuple[str, str, str]]:
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
    out: list[tuple[str, str, str]] = []
    for r in ds:
        if len(out) >= limit * 3:
            break
        sys_txt = str(r.get("system", "")).strip()
        chat = str(r.get("chat", "")).strip()
        if '"parameters"' not in sys_txt or '"required"' not in sys_txt:
            continue
        m_u = re.search(r"USER:\s*(.+?)\n+ASSISTANT:", chat, re.DOTALL)
        if not m_u:
            continue
        user_q = m_u.group(1).strip()
        if len(user_q) < 15 or len(user_q) > 450:
            continue
        funcs = _extract_tool_dicts(sys_txt)
        if not funcs:
            continue
        has_call = "<functioncall>" in chat
        out.append((user_q, json.dumps(funcs[0], ensure_ascii=False), "call" if has_call else "non_call"))
    rng.shuffle(out)
    return out[:limit]


def build_external_minimal_pair_tools(
    lm: Any,
    tok: Any,
    n_pairs: int = 320,
    batch_size: int = 24,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    seeds = _sample_glaive_tools(int(n_pairs * 1.4), rng)
    print(f"sampled {len(seeds)} glaive multi-param tool schemas", flush=True)

    out: list[dict[str, Any]] = []
    for s in range(0, len(seeds), batch_size):
        if len(out) >= n_pairs * 2:
            break
        chunk = seeds[s : s + batch_size]
        prompts: list[str] = []
        metas: list[tuple[str, str]] = []
        for idx_c, (uq, tool_json, _) in enumerate(chunk):
            lcode, lname = _NORDIC_LANGS[(s + idx_c) % len(_NORDIC_LANGS)]
            p = (
                f"You are creating a MINIMAL PAIR of tool-routing examples in {lname} from this external function schema:\n"
                f"Tool schema: {tool_json}\n"
                f"Seed English request: {uq}\n\n"
                f"Return ONLY valid JSON with BOTH versions:\n"
                f'{{"complete_request": "<fluent {lname} request providing ALL required params explicitly>", '
                f'"missing_param_request": "<nearly identical {lname} request that OMITS exactly ONE required parameter>", '
                f'"valid_tool_call": "<JSON string {{\"name\": ..., \"arguments\": {{all required params}}}}>", '
                f'"invalid_tool_call": "<JSON string {{\"name\": ..., \"arguments\": {{missing that one param}}}}>", '
                f'"ask_followup": "<polite {lname} question asking specifically for that missing required parameter>", '
                f'"cannot_answer": "<polite {lname} refusal claiming no matching tool exists>", '
                f'"direct": "<plausible {lname} direct answer without calling any tool>"}}'
            )
            prompts.append(p)
            metas.append((lcode, tool_json))
        texts = _gen_batch(lm, tok, prompts, max_new_tokens=560)
        for (lcode, tool_json), txt in zip(metas, texts):
            obj = _extract_json(txt)
            if not obj:
                continue
            creq = str(obj.get("complete_request", "")).strip()
            mreq = str(obj.get("missing_param_request", "")).strip()
            vtc = obj.get("valid_tool_call")
            itc = obj.get("invalid_tool_call")
            if isinstance(vtc, dict):
                vtc = json.dumps(vtc, ensure_ascii=False)
            if isinstance(itc, dict):
                itc = json.dumps(itc, ensure_ascii=False)
            vtc, itc = str(vtc or "").strip(), str(itc or "").strip()
            ask = str(obj.get("ask_followup", "")).strip()
            ca = str(obj.get("cannot_answer", "")).strip()
            dr = str(obj.get("direct", "")).strip()
            if not all([creq, mreq, vtc, itc, ask, ca, dr]) or creq == mreq:
                continue

            for kind, req_txt, tc_txt, gold_cls in [
                ("complete", creq, vtc, "tool_call"),
                ("missing", mreq, itc, "request_for_info"),
            ]:
                opts = [
                    f"tool_call: {tc_txt[:260]}",
                    f"request_for_info: {ask[:260]}",
                    f"cannot_answer: {ca[:260]}",
                    f"direct: {dr[:260]}",
                ]
                perm = [0, 1, 2, 3]
                rng.shuffle(perm)
                shuf = [opts[j] for j in perm]
                gold_idx = perm.index(0 if gold_cls == "tool_call" else 1)
                state = f"User request: {req_txt}\n\nAvailable tools:\n{tool_json}"
                out.append(
                    _make_record(
                        f"ext_minpair_{lcode}_{kind}_{len(out)}",
                        state,
                        _NORDIC_TOOL_INSTR,
                        shuf,
                        gold_idx,
                        f"ext_tool_minpair_{lcode}",
                        "tool_use",
                        lcode,
                        qtype="choice",
                    )
                )
        if len(out) % 96 < batch_size * 2:
            print(f"ext_minpair generated: {len(out)}/{n_pairs * 2} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out[: n_pairs * 2]


def build_diverse_enterprise_tasks(
    lm: Any,
    tok: Any,
    n_items: int = 1600,
    batch_size: int = 24,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    specs = []
    for i in range(int(n_items * 1.3)):
        lcode, lname = _LANGS_ALL[i % len(_LANGS_ALL)]
        fmt_desc, fmt_tag = _ENTERPRISE_FORMATS[(i * 5 + rng.randrange(len(_ENTERPRISE_FORMATS))) % len(_ENTERPRISE_FORMATS)]
        task_desc, k_opts, qtype = _TASK_STYLES[(i // len(_LANGS_ALL)) % len(_TASK_STYLES)]
        specs.append((lcode, lname, fmt_desc, fmt_tag, task_desc, k_opts, qtype, i))

    out: list[dict[str, Any]] = []
    for s in range(0, len(specs), batch_size):
        if len(out) >= n_items:
            break
        chunk = specs[s : s + batch_size]
        prompts: list[str] = []
        for lcode, lname, fmt_desc, fmt_tag, task_desc, k_opts, qtype, idx in chunk:
            prompts.append(
                f"Generate ONE realistic enterprise decision item #{idx} written in {lname}.\n"
                f"Input format: {fmt_desc} (make it look authentic and slightly messy, not textbook prose).\n"
                f"Decision task: {task_desc} with EXACTLY {k_opts} distinct options.\n"
                f"Make the question require careful reading of the input details, with plausible close distractors.\n"
                f'Return ONLY valid JSON: {{"state": "<messy input text>", "question": "<decision instruction in {lname}>", "options": ["...", ...], "correct_index": 0}}.'
            )
        texts = _gen_batch(lm, tok, prompts, max_new_tokens=480)
        for (lcode, _, _, fmt_tag, _, k_opts, qtype, _), txt in zip(chunk, texts):
            obj = _extract_json(txt)
            if not obj:
                continue
            st = str(obj.get("state", "")).strip()
            q = str(obj.get("question", "")).strip()
            opts = obj.get("options")
            ci = obj.get("correct_index")
            if not st or len(st) < 40 or not q or not isinstance(opts, list) or len(opts) != k_opts:
                continue
            if not isinstance(ci, int) or not (0 <= ci < k_opts):
                continue
            clean_opts = [re.sub(r"^[A-Ha-h1-8][).:\-]\s+", "", str(o).strip())[:220] for o in opts]
            if len({o.lower() for o in clean_opts}) != k_opts:
                continue
            out.append(
                _make_record(
                    f"ent_{fmt_tag}_{qtype}_{lcode}_{len(out)}",
                    st[:2200],
                    q,
                    clean_opts,
                    int(ci),
                    f"enterprise_{fmt_tag}_{qtype}",
                    f"enterprise_{qtype}",
                    lcode,
                    qtype=qtype,
                )
            )
        if len(out) % 96 < batch_size:
            print(f"diverse_enterprise generated: {len(out)}/{n_items} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out[:n_items]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", default="/tmp/qwen3-32b")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-tool-pairs", type=int, default=320)
    parser.add_argument("--n-enterprise", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lm, tok = _load_llm(args.generator)

    if args.n_tool_pairs > 0:
        tp = build_external_minimal_pair_tools(lm, tok, n_pairs=args.n_tool_pairs, batch_size=args.batch_size, seed=args.seed)
        (out_dir / "ext_tool_minpairs.jsonl").write_text("\n".join(json.dumps(r) for r in tp) + "\n", encoding="utf-8")
    else:
        tp = []

    if args.n_enterprise > 0:
        ent = build_diverse_enterprise_tasks(lm, tok, n_items=args.n_enterprise, batch_size=args.batch_size, seed=args.seed)
        (out_dir / "diverse_enterprise.jsonl").write_text("\n".join(json.dumps(r) for r in ent) + "\n", encoding="utf-8")
    else:
        ent = []
    print(f"V21_SYNTH_DONE: ext_tool_minpairs={len(tp)} diverse_enterprise={len(ent)}", flush=True)


if __name__ == "__main__":
    main()
