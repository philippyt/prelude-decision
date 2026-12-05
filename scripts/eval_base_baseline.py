from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from prelude_decision.metrics import summarize_by_key, summarize_rows, weighted_source_ece
from prelude_decision.model import load_tokenizer


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.no_grad()
def score_ll_records(
    lm: Any,
    tok: Any,
    records: list[dict[str, Any]],
    device: str = "cuda",
    max_prompt_tokens: int = 1536,
) -> list[dict[str, Any]]:
    lm.eval()
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        state = rec["state"]
        for q_idx, q in enumerate(rec["questions"]):
            prompt = f"{state}\n\n{q['instr']}\nAnswer:"
            p_ids = tok(prompt, add_special_tokens=True).input_ids
            if len(p_ids) > max_prompt_tokens:
                p_ids = p_ids[:max_prompt_tokens]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_p = lm(input_ids=p_t, use_cache=True)
            base_kv = out_p.past_key_values
            first_logp = F.log_softmax(out_p.logits[0, -1].float(), dim=-1)

            opt_scores: list[float] = []
            for opt_text in q["options"]:
                o_ids = tok(" " + opt_text.strip(), add_special_tokens=False).input_ids[:128]
                if not o_ids:
                    opt_scores.append(-100.0)
                    continue
                total_lp = float(first_logp[o_ids[0]].item())
                if len(o_ids) > 1:
                    o_t = torch.tensor([o_ids[:-1]], dtype=torch.long, device=device)
                    kv_copy = copy.deepcopy(base_kv)
                    out_o = lm(input_ids=o_t, past_key_values=kv_copy, use_cache=False)
                    lp_rest = F.log_softmax(out_o.logits[0].float(), dim=-1)
                    targets = torch.tensor(o_ids[1:], dtype=torch.long, device=device)
                    total_lp += float(lp_rest[torch.arange(len(targets), device=device), targets].sum().item())
                opt_scores.append(total_lp / max(len(o_ids), 1))

            z = torch.tensor(opt_scores, dtype=torch.float32)
            probs = F.softmax(z, dim=-1).tolist()
            rows.append(
                {
                    "record_id": rec.get("id", f"rec_{idx}"),
                    "question_idx": q_idx,
                    "source": rec.get("source", "unknown"),
                    "task_group": rec.get("task_group", "unknown"),
                    "lang": rec.get("lang", "unknown"),
                    "qtype": q.get("qtype", "choice"),
                    "label": int(q["label"]),
                    "raw_logits": opt_scores,
                    "probs": probs,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="/tmp/prelude-base")
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    tok = load_tokenizer(args.base_model)
    lm = AutoModelForCausalLM.from_pretrained(
        args.base_model,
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
    }
    report: dict[str, Any] = {"base_model": args.base_model}
    for name, path in suites.items():
        if not path.exists():
            continue
        recs = _read_jsonl(path)
        rows = score_ll_records(lm, tok, recs, device=args.device)
        report[name] = {
            "overall": summarize_rows(rows),
            "weighted_source_ece": weighted_source_ece(rows),
            "by_source": summarize_by_key(rows, "source"),
            "by_task_group": summarize_by_key(rows, "task_group"),
        }
        print(f"BASE_{name.upper()}:", json.dumps(report[name]["overall"]), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
