from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def _format_prompt(tok: Any, state: str, instr: str, opts: list[str]) -> str:
    opt_lines = "\n".join(f"{_LETTERS[i]}. {o}" for i, o in enumerate(opts))
    user = (
        f"Context:\n{state[:2200]}\n\n"
        f"Question: {instr}\n\n"
        f"Options:\n{opt_lines}\n\n"
        f"Reply with only the single letter ({_LETTERS[0]}-{_LETTERS[len(opts) - 1]}) of the best option."
    )
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )


@torch.inference_mode()
def _score_letter_logits(
    lm: Any,
    tok: Any,
    prompts: list[str],
    letter_ids: list[int],
    ks: list[int],
) -> list[torch.Tensor]:
    inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(lm.device)
    out = lm(**inp, use_cache=False)
    last_logits = out.logits[:, -1, :].float()
    lid = torch.tensor(letter_ids, dtype=torch.long, device=lm.device)
    picked = last_logits.index_select(dim=-1, index=lid)
    return [picked[i, : ks[i]].cpu() for i in range(len(ks))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="/tmp/qwen3-32b")
    parser.add_argument("--in-jsonl", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--temperature", type=float, default=1.6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-items", type=int, default=10000)
    parser.add_argument("--skip-groups", default="acceptability,safety,tool_use")
    args = parser.parse_args()

    skip_groups = {s.strip() for s in args.skip_groups.split(",") if s.strip()}
    with Path(args.in_jsonl).open("r", encoding="utf-8") as f:
        all_rows = [json.loads(l) for l in f if l.strip()]

    elig_idx: list[int] = []
    for i, r in enumerate(all_rows):
        if len(elig_idx) >= args.max_items:
            break
        if r.get("task_group") in skip_groups:
            continue
        qs = r.get("questions") or []
        if len(qs) != 1:
            continue
        opts = qs[0].get("options") or []
        if 2 <= len(opts) <= len(_LETTERS):
            elig_idx.append(i)

    print(f"distilling {len(elig_idx)}/{len(all_rows)} records with {args.teacher} (T={args.temperature})", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()

    letter_ids = [tok.encode(L, add_special_tokens=False)[-1] for L in _LETTERS]
    t0 = time.perf_counter()
    agree = 0
    total = 0

    for s in range(0, len(elig_idx), args.batch_size):
        chunk_ids = elig_idx[s : s + args.batch_size]
        fwd_prompts: list[str] = []
        rev_prompts: list[str] = []
        ks: list[int] = []
        for idx in chunk_ids:
            r = all_rows[idx]
            q = r["questions"][0]
            opts = q["options"]
            ks.append(len(opts))
            fwd_prompts.append(_format_prompt(tok, r["state"], q["instr"], opts))
            rev_prompts.append(_format_prompt(tok, r["state"], q["instr"], list(reversed(opts))))

        z_fwd = _score_letter_logits(lm, tok, fwd_prompts, letter_ids, ks)
        z_rev = _score_letter_logits(lm, tok, rev_prompts, letter_ids, ks)

        for idx, zf, zr in zip(chunk_ids, z_fwd, z_rev):
            zr_aligned = torch.flip(zr, dims=[0])
            z_avg = 0.5 * (zf + zr_aligned)
            soft_p = F.softmax(z_avg / args.temperature, dim=-1).tolist()
            q = all_rows[idx]["questions"][0]
            q["soft_probs"] = [round(float(p), 6) for p in soft_p]
            if int(z_avg.argmax().item()) == int(q["label"]):
                agree += 1
            total += 1

        if (s // args.batch_size) % 25 == 0 or s + args.batch_size >= len(elig_idx):
            dt = time.perf_counter() - t0
            print(f"distilled {total}/{len(elig_idx)} ({dt:.1f}s, teacher_label_agree={agree/max(total,1):.3f})", flush=True)

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DISTILL_DONE: total_soft={total} agree={agree/max(total,1):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
