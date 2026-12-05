from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from prelude_decision.evaluate import _tool_hallucination_rate
from prelude_decision.metrics import risk_coverage_curve, summarize_by_key, summarize_rows, weighted_source_ece

_LETTERS = "ABCDEFGHIJKLMNOP"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@torch.no_grad()
def score_letter_records(
    lm: Any,
    tok: Any,
    records: list[dict[str, Any]],
    device: str = "cuda",
    max_prompt_tokens: int = 1536,
) -> list[dict[str, Any]]:
    lm.eval()
    letter_ids: list[int] = []
    for ch in _LETTERS:
        ids = tok(ch, add_special_tokens=False).input_ids
        letter_ids.append(int(ids[-1]))
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        state = rec["state"]
        for q_idx, q in enumerate(rec["questions"]):
            opts = q["options"]
            k = min(len(opts), len(_LETTERS))
            opts_block = "\n".join(f"{_LETTERS[i]}. {opts[i]}" for i in range(k))
            user_msg = (
                f"Document:\n{state}\n\n"
                f"Question:\n{q['instr']}\n\n"
                f"Options:\n{opts_block}\n\n"
                f"Reply with only the single option letter ({_LETTERS[0]}..{_LETTERS[k - 1]})."
            )
            if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
                try:
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": user_msg}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": user_msg}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            else:
                prompt = user_msg + "\nAnswer: "
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            if len(p_ids) > max_prompt_tokens:
                p_ids = p_ids[:max_prompt_tokens]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            out = lm(input_ids=p_t, use_cache=False)
            last_logits = out.logits[0, -1].float()
            sel = torch.tensor(letter_ids[:k], dtype=torch.long, device=device)
            z = last_logits[sel]
            probs = F.softmax(z, dim=-1).cpu().tolist()
            rows.append(
                {
                    "record_id": rec.get("id", f"rec_{idx}"),
                    "question_idx": q_idx,
                    "source": rec.get("source", "unknown"),
                    "task_group": rec.get("task_group", "unknown"),
                    "lang": rec.get("lang", "unknown"),
                    "qtype": q.get("qtype", "choice"),
                    "label": int(q["label"]),
                    "raw_logits": z.cpu().tolist(),
                    "probs": probs,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    try:
        lm = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(args.device)
    except ValueError:
        lm = AutoModelForImageTextToText.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(args.device)
    lm.eval()

    ed = Path(args.eval_dir)
    suites = {
        "noreval": ed / "noreval.jsonl",
        "european": ed / "european.jsonl",
        "false_friends": ed / "false_friends.jsonl",
        "transfer_v4_test": ed / "transfer_v4_test.jsonl",
        "when2call": ed / "when2call.jsonl",
        "nordic_tool_routing": ed / "nordic_tool_routing.jsonl",
        "injection_guard_ood": ed / "injection_guard_deepset.jsonl",
    }
    report: dict[str, Any] = {"model": args.model}
    all_nr_eu: list[dict[str, Any]] = []
    for name, path in suites.items():
        if not path.exists():
            continue
        recs = _read_jsonl(path)
        rows = score_letter_records(lm, tok, recs, device=args.device)
        sec: dict[str, Any] = {
            "overall": summarize_rows(rows),
            "weighted_source_ece": weighted_source_ece(rows),
            "by_source": summarize_by_key(rows, "source"),
            "risk_coverage": risk_coverage_curve(rows),
        }
        if name in ("when2call", "nordic_tool_routing"):
            sec["tool_hallucination"] = _tool_hallucination_rate(recs, rows)
        report[name] = sec
        if name in ("noreval", "european"):
            all_nr_eu.extend(rows)
        print(f"LETTER_{name.upper()}:", json.dumps(sec["overall"]), flush=True)

    if all_nr_eu:
        nr_core = [r for r in all_nr_eu if not str(r["source"]).startswith(("scala_", "belebele_", "sib200_"))]
        scala = [r for r in all_nr_eu if str(r["source"]).startswith("scala_")]
        belebele = [r for r in all_nr_eu if str(r["source"]).startswith("belebele_")]
        sib200 = [r for r in all_nr_eu if str(r["source"]).startswith("sib200_")]
        report["noreval_core"] = {"overall": summarize_rows(nr_core), "weighted_source_ece": weighted_source_ece(nr_core)}
        report["belebele"] = {"overall": summarize_rows(belebele), "weighted_source_ece": weighted_source_ece(belebele)}
        report["sib200"] = {"overall": summarize_rows(sib200), "weighted_source_ece": weighted_source_ece(sib200)}
        report["scala"] = {"overall": summarize_rows(scala), "weighted_source_ece": weighted_source_ece(scala)}
        report["pooled_2592"] = {"overall": summarize_rows(all_nr_eu), "weighted_source_ece": weighted_source_ece(all_nr_eu)}
        print("LETTER_NOREVAL_CORE:", json.dumps(report["noreval_core"]["overall"]), flush=True)
        print("LETTER_BELEBELE:", json.dumps(report["belebele"]["overall"]), flush=True)
        print("LETTER_SIB200:", json.dumps(report["sib200"]["overall"]), flush=True)
        print("LETTER_SCALA:", json.dumps(report["scala"]["overall"]), flush=True)
        print("LETTER_POOLED_2592:", json.dumps(report["pooled_2592"]["overall"]), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
