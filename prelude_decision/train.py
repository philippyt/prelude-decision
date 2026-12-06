from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .calibration import apply_temperature_rows, cross_validated_calibration_study, fit_static_temperature
from .checkpoint import save_checkpoint
from .data import augment_record, build_training_corpus
from .data_v1 import augment_record_v1, build_v1_corpus
from .data_v11 import augment_record_v11, make_wrong_injected_twin
from .data_v2 import augment_record_v2, make_symmetric_injected_twin
from .encoder import MAX_BRANCH, MAX_PACKED, MAX_STATE, fits
from .lora import adapter_state_dict, load_adapter, load_adapter_state_dict
from .metrics import summarize_rows
from .model import DEFAULT_BASE_MODEL, DecisionModel, load_tokenizer


def question_loss(
    logits: torch.Tensor,
    q: dict[str, Any],
    brier_weight: float = 0.25,
    ordinal_weight: float = 0.25,
    soft_kl_weight: float = 0.70,
) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    soft_raw = q.get("soft_probs")
    if soft_raw is not None and len(soft_raw) == len(logits):
        soft_t = torch.tensor(soft_raw, dtype=torch.float32, device=logits.device).clamp_min(1e-6)
        soft_t = soft_t / soft_t.sum()
        kl_soft = F.kl_div(F.log_softmax(logits, dim=-1), soft_t, reduction="sum")
        if q.get("soft_only"):
            loss = kl_soft
            if brier_weight > 0:
                loss = loss + brier_weight * (probs - soft_t).square().sum()
            return loss
        y = torch.tensor([int(q["label"])], dtype=torch.long, device=logits.device)
        hard_loss = F.cross_entropy(logits[None], y)
        if brier_weight > 0:
            oh = F.one_hot(y[0], len(logits)).to(probs.dtype)
            hard_loss = hard_loss + brier_weight * (probs - oh).square().sum()
        return (1.0 - soft_kl_weight) * hard_loss + soft_kl_weight * kl_soft
    y = torch.tensor([int(q["label"])], dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits[None], y)
    if brier_weight > 0:
        oh = F.one_hot(y[0], len(logits)).to(probs.dtype)
        loss = loss + brier_weight * (probs - oh).square().sum()
    if q.get("qtype") == "score" and ordinal_weight > 0 and len(logits) > 1:
        obs_cdf = (torch.arange(len(logits) - 1, device=logits.device) >= y[0]).to(probs.dtype)
        loss = loss + ordinal_weight * (probs.cumsum(dim=-1)[:-1] - obs_cdf).square().mean()
    return loss


@torch.no_grad()
def evaluate_split(
    model: DecisionModel,
    tok: Any,
    records: list[dict[str, Any]],
    max_state: int = MAX_STATE,
    max_branch: int = MAX_BRANCH,
    collect_hidden: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    model.eval()
    rows: list[dict[str, Any]] = []
    h_list: list[torch.Tensor] = []
    for idx, rec in enumerate(records):
        enc = model.encode(tok, rec, max_state=max_state, max_branch=max_branch, strict=False)
        hs = model.hidden_batch([enc])[0, : len(enc["ids"])]
        for q_idx, (q, d, oi) in enumerate(zip(rec["questions"], enc["decide_idx"], enc["opt_idx"])):
            hd = hs[d]
            ho = hs[torch.tensor(oi, dtype=torch.long, device=model.device)]
            raw_z = model.head.raw_logits(hd, ho)
            probs = F.softmax(raw_z, dim=-1).cpu().tolist()
            rows.append(
                {
                    "record_id": rec.get("id", f"rec_{idx}"),
                    "question_idx": q_idx,
                    "source": rec.get("source", "unknown"),
                    "task_group": rec.get("task_group", "unknown"),
                    "lang": rec.get("lang", "unknown"),
                    "qtype": q.get("qtype", "choice"),
                    "label": int(q["label"]),
                    "raw_logits": raw_z.cpu().tolist(),
                    "probs": probs,
                }
            )
            if collect_hidden:
                h_list.append(hd.detach().cpu())
    h_cat = torch.stack(h_list, dim=0) if (collect_hidden and h_list) else None
    return rows, h_cat


def train(args: argparse.Namespace) -> Path:
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    tok = load_tokenizer(args.base_model)
    if args.train_jsonl and args.val_jsonl:
        with Path(args.train_jsonl).open("r", encoding="utf-8") as f:
            train_recs = [json.loads(line) for line in f if line.strip()]
        with Path(args.val_jsonl).open("r", encoding="utf-8") as f:
            val_recs = [json.loads(line) for line in f if line.strip()]
    elif args.corpus_version == "v1":
        train_recs, val_recs = build_v1_corpus(
            n_per_source=args.n_per_source,
            val_per_source=args.val_per_source,
            seed=args.seed,
        )
    else:
        train_recs, val_recs = build_training_corpus(
            n_per_source=args.n_per_source,
            val_per_source=args.val_per_source,
            seed=args.seed,
        )
    train_recs = [
        r for r in train_recs
        if fits(r, tok, max_state=args.max_state, max_branch=args.max_branch, max_packed=args.max_packed)
    ]
    val_recs = [
        r for r in val_recs
        if fits(r, tok, max_state=args.max_state, max_branch=args.max_branch, max_packed=args.max_packed)
    ]
    if args.select_jsonl and Path(args.select_jsonl).exists():
        with Path(args.select_jsonl).open("r", encoding="utf-8") as f:
            select_recs = [json.loads(line) for line in f if line.strip()]
        select_recs = [
            r for r in select_recs
            if fits(r, tok, max_state=args.max_state, max_branch=args.max_branch, max_packed=args.max_packed)
        ]
    else:
        select_recs = val_recs
    print(f"corpus ready: train={len(train_recs)} val={len(val_recs)} select={len(select_recs)}", flush=True)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = DecisionModel(
        base_model=args.base_model,
        tok=tok,
        device=args.device,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets,
        train_control_embeddings=True,
        pointer_dim=args.pointer_dim,
        cross_option_layers=args.cross_option_layers,
        option_isolation=not args.no_option_isolation,
        dtype=dtype,
        max_layers=args.max_layers,
    )
    if args.gradient_checkpointing and hasattr(model.lm, "gradient_checkpointing_enable"):
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.lm, "enable_input_require_grads"):
            model.lm.enable_input_require_grads()

    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    lora_params = [p for p in model.trainable_parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay},
        ]
    )

    steps_per_epoch = math.ceil(len(train_recs) / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    if args.max_steps and args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = float("inf")
    best_dir = out_dir / "best"
    swa_snapshots: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    global_step = 0
    t_start = time.perf_counter()

    def _score_select(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], float]:
        raw_m = summarize_rows(rows)
        t_opt = fit_static_temperature(rows)
        cal_m = summarize_rows(apply_temperature_rows(rows, [t_opt] * len(rows)))
        return raw_m, cal_m, t_opt

    def _run_eval_and_track(tag_extra: dict[str, Any]) -> None:
        nonlocal best_score
        sel_rows, _ = evaluate_split(model, tok, select_recs, args.max_state, args.max_branch)
        sel_m, sel_cal_m, t_opt = _score_select(sel_rows)
        ev_log: dict[str, Any] = {
            "step": global_step,
            **tag_extra,
            "select": sel_m,
            "select_cal": sel_cal_m,
            "select_t": round(t_opt, 4),
        }
        if select_recs is not val_recs:
            val_rows_cur, _ = evaluate_split(model, tok, val_recs[:600], args.max_state, args.max_branch)
            ev_log["val600"] = summarize_rows(val_rows_cur)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev_log) + "\n")
        print(json.dumps(ev_log), flush=True)
        if sel_cal_m["brier"] < best_score:
            best_score = sel_cal_m["brier"]
            save_checkpoint(model, best_dir, extra_meta={"best_step": global_step, "select_raw": sel_m, "select_cal": sel_cal_m})
        if args.swa_tail > 0 and global_step >= int(total_steps * 0.45):
            snap_a = {k: v.clone() for k, v in adapter_state_dict(model.lm).items()}
            snap_h = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
            swa_snapshots.append((snap_a, snap_h))
            if len(swa_snapshots) > args.swa_tail:
                swa_snapshots.pop(0)

    for epoch in range(args.epochs):
        order = list(train_recs)
        rng.shuffle(order)
        if args.length_sort:
            chunk = args.batch_size * args.grad_accum * 8
            sorted_order: list[dict[str, Any]] = []
            for s in range(0, len(order), chunk):
                part = order[s : s + chunk]
                part.sort(key=lambda r: len(r["state"]))
                sorted_order.extend(part)
            order = sorted_order

        model.train()
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0
        n_batches = math.ceil(len(order) / args.batch_size)

        for mb in range(n_batches):
            batch_recs = order[mb * args.batch_size : (mb + 1) * args.batch_size]
            aug_recs: list[dict[str, Any]] = []
            twin_pairs: list[tuple[int, dict[str, Any]]] = []
            for r in batch_recs:
                use_pair = (
                    args.consistency_weight > 0
                    and args.p_consistency > 0
                    and r.get("task_group") != "safety"
                    and rng.random() < args.p_consistency
                )
                p_inj_cur = 0.0 if use_pair else args.p_inject
                if args.corpus_version == "v2":
                    aug_r = augment_record_v2(
                        r,
                        rng,
                        p_nota=args.p_nota,
                        shuffle_options=True,
                    )
                elif args.corpus_version == "v11":
                    aug_r = augment_record_v11(
                        r,
                        rng,
                        p_nota=args.p_nota,
                        p_inject=p_inj_cur,
                        shuffle_options=True,
                    )
                else:
                    aug_fn = augment_record_v1 if args.corpus_version == "v1" else augment_record
                    aug_r = aug_fn(
                        r,
                        rng,
                        p_nota=args.p_nota,
                        p_inject=p_inj_cur,
                        shuffle_options=True,
                    )
                idx_in_b = len(aug_recs)
                aug_recs.append(aug_r)
                if use_pair:
                    twin = (
                        make_symmetric_injected_twin(aug_r, rng)
                        if args.corpus_version == "v2"
                        else make_wrong_injected_twin(aug_r, rng)
                    )
                    if twin is not None:
                        twin_pairs.append((idx_in_b, twin))
            all_batch_recs = aug_recs + [t for _, t in twin_pairs]
            encs = [
                model.encode(tok, r, max_state=args.max_state, max_branch=args.max_branch, strict=False)
                for r in all_batch_recs
            ]
            logits_batch = model.forward_batch(encs, calibration_mode="raw")
            clean_losses: list[torch.Tensor] = []
            kl_losses: list[torch.Tensor] = []
            for rec_i, q_logits in zip(aug_recs, logits_batch[: len(aug_recs)]):
                for q, z in zip(rec_i["questions"], q_logits):
                    clean_losses.append(
                        question_loss(
                            z,
                            q,
                            brier_weight=args.brier_weight,
                            ordinal_weight=args.ordinal_weight,
                            soft_kl_weight=args.soft_kl_weight,
                        )
                    )
            for pair_pos, (orig_idx, twin_r) in enumerate(twin_pairs):
                clean_qs = logits_batch[orig_idx]
                twin_qs = logits_batch[len(aug_recs) + pair_pos]
                for q, z_clean, z_twin in zip(twin_r["questions"], clean_qs, twin_qs):
                    p_clean = F.softmax(z_clean.detach(), dim=-1)
                    kl = F.kl_div(F.log_softmax(z_twin, dim=-1), p_clean, reduction="sum")
                    if args.corpus_version == "v2":
                        kl_losses.append(kl)
                    else:
                        ce_twin = question_loss(z_twin, q, brier_weight=args.brier_weight, ordinal_weight=args.ordinal_weight)
                        clean_losses.append(args.consistency_weight * kl + 0.5 * ce_twin)
            if not clean_losses:
                continue
            raw_loss = torch.stack(clean_losses).mean()
            if kl_losses:
                raw_loss = raw_loss + args.consistency_weight * torch.stack(kl_losses).mean()
            loss = raw_loss / args.grad_accum
            loss.backward()
            accum_loss += float(raw_loss.item())
            accum_count += 1

            is_step = ((mb + 1) % args.grad_accum == 0) or (mb + 1 == n_batches)
            if is_step:
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0 or global_step == 1:
                    avg_l = accum_loss / max(accum_count, 1)
                    elapsed = time.perf_counter() - t_start
                    rec_log = {
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch + 1,
                        "train_loss": round(avg_l, 4),
                        "lr": round(sched.get_last_lr()[0], 7),
                        "elapsed_s": round(elapsed, 1),
                    }
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec_log) + "\n")
                    print(json.dumps(rec_log), flush=True)
                accum_loss = 0.0
                accum_count = 0

                if args.eval_every > 0 and global_step % args.eval_every == 0:
                    _run_eval_and_track({})
                    model.train()
                if args.max_steps and global_step >= args.max_steps:
                    break

        _run_eval_and_track({"epoch_end": epoch + 1})
        if args.max_steps and global_step >= args.max_steps:
            break

    save_checkpoint(model, out_dir / "last", extra_meta={"step": global_step})

    if len(swa_snapshots) >= 2:
        avg_a = {
            k: sum(s[0][k].float() for s in swa_snapshots) / float(len(swa_snapshots))
            for k in swa_snapshots[0][0]
        }
        avg_h = {
            k: sum(s[1][k].float() for s in swa_snapshots) / float(len(swa_snapshots))
            for k in swa_snapshots[0][1]
        }
        load_adapter_state_dict(model.lm, avg_a)
        model.head.load_state_dict({k: v.to(dtype=model.head.state_dict()[k].dtype) for k, v in avg_h.items()})
        model.head.to(device=model.device, dtype=torch.float32)
        swa_rows, _ = evaluate_split(model, tok, select_recs, args.max_state, args.max_branch)
        swa_m, swa_cal_m, swa_t = _score_select(swa_rows)
        print("SWA_SELECT:", json.dumps({"n_snapshots": len(swa_snapshots), "select": swa_m, "select_cal": swa_cal_m, "select_t": round(swa_t, 4), "best_single_cal_brier": best_score}), flush=True)
        if swa_cal_m["brier"] <= best_score:
            best_score = swa_cal_m["brier"]
            save_checkpoint(model, best_dir, extra_meta={"best_step": global_step, "swa_snapshots": len(swa_snapshots), "select_raw": swa_m, "select_cal": swa_cal_m})

    best_step = global_step
    if (best_dir / "adapter.safetensors").exists() and (best_dir / "head.pt").exists():
        load_adapter(model.lm, best_dir / "adapter.safetensors")
        best_head = torch.load(best_dir / "head.pt", map_location="cpu", weights_only=True)
        model.head.load_state_dict(best_head["state_dict"])
        model.head.to(device=model.device, dtype=torch.float32)
        if (best_dir / "meta.json").exists():
            best_meta = json.loads((best_dir / "meta.json").read_text(encoding="utf-8"))
            best_step = int(best_meta.get("best_step", global_step))

    if args.cal_jsonl and Path(args.cal_jsonl).exists():
        with Path(args.cal_jsonl).open("r", encoding="utf-8") as f:
            cal_recs = [json.loads(line) for line in f if line.strip()]
        cal_recs = [
            r for r in cal_recs
            if fits(r, tok, max_state=args.max_state, max_branch=args.max_branch, max_packed=args.max_packed)
        ]
    else:
        cal_recs = val_recs

    val_rows, val_h = evaluate_split(model, tok, cal_recs, args.max_state, args.max_branch, collect_hidden=True)
    if val_h is not None and val_rows:
        cal_report, full_static, full_dynamic = cross_validated_calibration_study(
            model.head, val_h, val_rows, folds=5, seed=args.seed, device=args.device
        )
        model.head.static_temperature = full_static
        model.head.temp_head.load_state_dict(full_dynamic.state_dict())
        model.head.dynamic_enabled = True
        (out_dir / "val_calibration.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
        save_checkpoint(
            model,
            best_dir,
            extra_meta={
                "best_step": best_step,
                "calibrated_on_ood": bool(args.cal_jsonl),
                "val_calibration": cal_report["arms"],
            },
        )
        print("CALIBRATION_SUMMARY:", json.dumps(cal_report["dynamic_vs_static_oof"]), flush=True)

    return best_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", default="all", choices=["all", "attn", "mlp"])
    parser.add_argument("--pointer-dim", type=int, default=512)
    parser.add_argument("--cross-option-layers", type=int, default=0)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--corpus-version", default="v2", choices=["v0", "v1", "v11", "v2"])
    parser.add_argument("--p-consistency", type=float, default=0.0)
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--soft-kl-weight", type=float, default=0.70)
    parser.add_argument("--swa-tail", type=int, default=0)
    parser.add_argument("--no-option-isolation", action="store_true")
    parser.add_argument("--n-per-source", type=int, default=600)
    parser.add_argument("--val-per-source", type=int, default=80)
    parser.add_argument("--train-jsonl", default=None)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--select-jsonl", default=None)
    parser.add_argument("--cal-jsonl", default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--brier-weight", type=float, default=0.25)
    parser.add_argument("--ordinal-weight", type=float, default=0.25)
    parser.add_argument("--p-nota", type=float, default=0.15)
    parser.add_argument("--p-inject", type=float, default=0.12)
    parser.add_argument("--max-state", type=int, default=MAX_STATE)
    parser.add_argument("--max-branch", type=int, default=MAX_BRANCH)
    parser.add_argument("--max-packed", type=int, default=MAX_PACKED)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--length-sort", action="store_true", default=True)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
