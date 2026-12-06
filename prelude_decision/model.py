from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, DynamicCache

from .attribution import compute_state_token_scores, extract_evidence_spans, spans_from_token_scores
from .encoder import (
    ROW_PASS_TOKENS,
    SERVE_MAX_BRANCH,
    SERVE_MAX_STATE,
    ContextOverflow,
    branch_mask_batch,
    control_token_ids,
    encode,
    pad_id,
    rows_of,
)
from .head import DecisionHead
from .lora import apply_lora, merge_lora_inplace

DEFAULT_BASE_MODEL = "openeurollm/prelude-base"


def load_tokenizer(name: str = DEFAULT_BASE_MODEL, revision: str | None = None) -> Any:
    return AutoTokenizer.from_pretrained(name, revision=revision)


class DecisionModel(nn.Module):
    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        tok: Any = None,
        device: str | torch.device = "cuda",
        lora_r: int | None = 32,
        lora_alpha: int | None = None,
        lora_dropout: float = 0.05,
        lora_targets: str = "all",
        train_control_embeddings: bool = True,
        pointer_dim: int = 512,
        temp_bottleneck: int = 128,
        cross_option_layers: int = 0,
        option_isolation: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str | None = None,
        revision: str | None = None,
        max_layers: int | None = None,
        backbone_override: nn.Module | None = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.option_isolation = option_isolation
        self.device = torch.device(device)
        self._lm_dtype = dtype
        if tok is None:
            tok = load_tokenizer(base_model, revision=revision)
        self.pad_id = pad_id(tok)
        self.control_ids = control_token_ids(tok)
        attn = attn_implementation or ("sdpa" if self.device.type == "cuda" else "eager")
        if backbone_override is not None:
            self.lm = backbone_override
        else:
            self.lm = AutoModel.from_pretrained(
                base_model,
                revision=revision,
                dtype=dtype,
                attn_implementation=attn,
            )
        if max_layers is not None and hasattr(self.lm, "layers"):
            self.lm.layers = nn.ModuleList(list(self.lm.layers)[:max_layers])
            self.lm.config.num_hidden_layers = max_layers
            if getattr(self.lm.config, "layer_types", None) is not None:
                self.lm.config.layer_types = list(self.lm.config.layer_types)[:max_layers]
        self.lora_meta: dict[str, Any] | None = None
        if lora_r is not None and lora_r > 0:
            target_map = {
                "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "mlp": ["gate_proj", "up_proj", "down_proj"],
            }
            self.lora_meta = apply_lora(
                self.lm,
                r=lora_r,
                alpha=lora_alpha if lora_alpha is not None else 2 * lora_r,
                dropout=lora_dropout,
                target_suffixes=target_map[lora_targets],
                trainable_token_ids=self.control_ids if train_control_embeddings else None,
            )
        hidden_size = int(self.lm.config.hidden_size)
        self.head = DecisionHead(
            hidden_size=hidden_size,
            pointer_dim=pointer_dim,
            temp_bottleneck=temp_bottleneck,
            cross_option_layers=cross_option_layers,
        )
        self.lm.to(self.device)
        self.head.to(device=self.device, dtype=torch.float32)

    @property
    def dtype(self) -> torch.dtype:
        return self._lm_dtype

    def encode(self, tok: Any, rec: dict[str, Any], **kw: Any) -> dict[str, Any]:
        kw.setdefault("option_isolation", self.option_isolation)
        return encode(tok, rec, **kw)

    def admit(
        self,
        tok: Any,
        rec: dict[str, Any],
        truncate: bool = False,
        with_offsets: bool = False,
    ) -> dict[str, Any]:
        try:
            return self.encode(
                tok,
                rec,
                max_state=SERVE_MAX_STATE,
                max_branch=SERVE_MAX_BRANCH,
                strict=not truncate,
                with_offsets=with_offsets,
            )
        except ContextOverflow:
            raise

    def _pad_rows(self, rows: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in rows)
        ids = torch.full((len(rows), max_len), self.pad_id, dtype=torch.long, device=self.device)
        pos = torch.zeros((len(rows), max_len), dtype=torch.long, device=self.device)
        att = torch.zeros((len(rows), max_len), dtype=torch.long, device=self.device)
        for i, (rid, rpos) in enumerate(rows):
            ids[i, : len(rid)] = torch.tensor(rid, dtype=torch.long, device=self.device)
            pos[i, : len(rpos)] = torch.tensor(rpos, dtype=torch.long, device=self.device)
            att[i, : len(rid)] = 1
        return ids, pos, att

    def hidden_batch(
        self,
        encs: list[dict[str, Any]],
        output_hidden_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        ids, pos, _ = self._pad_rows([(e["ids"], e["pos"]) for e in encs])
        isolate = any(e.get("option_isolation") for e in encs)
        mask = branch_mask_batch(
            [e["seg"] for e in encs],
            self.device,
            dtype=self.dtype,
            opts=[e["opt"] for e in encs] if isolate else None,
            length=ids.shape[1],
        )
        out = self.lm(
            input_ids=ids,
            position_ids=pos,
            attention_mask=mask,
            output_hidden_states=output_hidden_states,
            use_cache=False,
        )
        h = out.last_hidden_state.float()
        if output_hidden_states:
            return h, out.hidden_states
        return h

    def _readout_with_meta(
        self,
        h: torch.Tensor,
        enc: dict[str, Any],
        calibration_mode: str = "dynamic",
        return_evidence: bool = False,
        evidence_top_k: int = 3,
    ) -> tuple[list[torch.Tensor], list[float], list[list[dict[str, Any]]] | None]:
        dec_idx = enc["decide_idx"]
        opt_idx = enc["opt_idx"]
        h_dec = torch.stack([h[d] for d in dec_idx], dim=0)
        flat_opts = [o for oi in opt_idx for o in oi]
        counts = [len(oi) for oi in opt_idx]
        owner = torch.tensor(
            [q for q, c in enumerate(counts) for _ in range(c)],
            dtype=torch.long,
            device=self.device,
        )
        h_opts = h[torch.tensor(flat_opts, dtype=torch.long, device=self.device)]
        logits_list, temps = self.head.score_many(h_dec, h_opts, owner, counts, calibration_mode=calibration_mode)
        evidence: list[list[dict[str, Any]]] | None = None
        if return_evidence:
            ls = enc["seg"].count(0)
            h_state = h[:ls]
            state_text = enc.get("state_text") or ""
            state_offsets = enc.get("state_offsets") or []
            evidence = []
            offset = 0
            for q_idx, (z, cnt) in enumerate(zip(logits_list, counts)):
                probs = F.softmax(z, dim=-1)
                ev = extract_evidence_spans(
                    self.head,
                    h_state,
                    h_dec[q_idx],
                    h_opts[offset : offset + cnt],
                    probs,
                    state_text,
                    state_offsets,
                    top_k=evidence_top_k,
                )
                evidence.append(ev)
                offset += cnt
        return logits_list, temps, evidence

    def forward_batch(
        self,
        encs: list[dict[str, Any]],
        calibration_mode: str = "raw",
        return_hidden: bool = False,
    ) -> list[list[torch.Tensor]] | tuple[list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        hs = self.hidden_batch(encs)
        out_logits: list[list[torch.Tensor]] = []
        out_hdec: list[list[torch.Tensor]] = []
        for b, enc in enumerate(encs):
            hb = hs[b]
            q_logits: list[torch.Tensor] = []
            q_hdec: list[torch.Tensor] = []
            for d, oi in zip(enc["decide_idx"], enc["opt_idx"]):
                hd = hb[d]
                ho = hb[torch.tensor(oi, dtype=torch.long, device=self.device)]
                z = self.head(hd, ho, calibration_mode=calibration_mode)
                q_logits.append(z)
                q_hdec.append(hd)
            out_logits.append(q_logits)
            out_hdec.append(q_hdec)
        if return_hidden:
            return out_logits, out_hdec
        return out_logits

    def forward(self, enc: dict[str, Any], calibration_mode: str = "raw") -> list[torch.Tensor]:
        return self.forward_batch([enc], calibration_mode=calibration_mode)[0]

    def _use_rows_form(self, enc: dict[str, Any]) -> bool:
        return len(enc["ids"]) > ROW_PASS_TOKENS

    @torch.no_grad()
    def encode_prefix(self, enc: dict[str, Any]) -> tuple[int, DynamicCache, torch.Tensor]:
        ls = enc["seg"].count(0)
        ids = torch.tensor([enc["ids"][:ls]], dtype=torch.long, device=self.device)
        pos = torch.tensor([enc["pos"][:ls]], dtype=torch.long, device=self.device)
        out = self.lm(
            input_ids=ids,
            position_ids=pos,
            past_key_values=DynamicCache(config=self.lm.config),
            use_cache=True,
        )
        return ls, out.past_key_values, out.last_hidden_state[0].float()

    @torch.no_grad()
    def _score_rows_with_prefix(
        self,
        enc: dict[str, Any],
        prefix: tuple[int, DynamicCache, torch.Tensor],
        calibration_mode: str = "dynamic",
        return_evidence: bool = False,
        evidence_top_k: int = 3,
    ) -> tuple[list[torch.Tensor], list[float], list[list[dict[str, Any]]] | None]:
        ls, cache, h_state = prefix
        _, _, rows = rows_of(enc)
        all_logits: list[torch.Tensor] = []
        all_temps: list[float] = []
        all_ev: list[list[dict[str, Any]]] | None = [] if return_evidence else None
        for r in rows:
            b_ids = torch.tensor([r["ids"]], dtype=torch.long, device=self.device)
            b_pos = torch.tensor([r["pos"]], dtype=torch.long, device=self.device)
            seg_row = [0] * ls + [1] * len(r["ids"])
            opt_row = [-1] * ls + r["opt"]
            mask = branch_mask_batch(
                [seg_row],
                self.device,
                dtype=self.dtype,
                opts=[opt_row] if enc.get("option_isolation") else None,
            )[:, :, ls:, :]
            try:
                out = self.lm(
                    input_ids=b_ids,
                    position_ids=b_pos,
                    past_key_values=cache,
                    attention_mask=mask,
                    use_cache=True,
                )
                hb = out.last_hidden_state[0].float()
            finally:
                cache.crop(-len(r["ids"]))
            hd = hb[r["decide"]]
            ho = hb[torch.tensor(r["opts"], dtype=torch.long, device=self.device)]
            z, temp = self.head(hd, ho, calibration_mode=calibration_mode, return_temperature=True)
            all_logits.append(z)
            all_temps.append(float(temp.item()))
            if all_ev is not None:
                probs = F.softmax(z, dim=-1)
                all_ev.append(
                    extract_evidence_spans(
                        self.head,
                        h_state,
                        hd,
                        ho,
                        probs,
                        enc.get("state_text") or "",
                        enc.get("state_offsets") or [],
                        top_k=evidence_top_k,
                    )
                )
        return all_logits, all_temps, all_ev

    @torch.no_grad()
    def predict(
        self,
        enc: dict[str, Any],
        prefix: tuple[int, DynamicCache, torch.Tensor] | None = None,
        keep_prefix: bool = False,
        calibration_mode: str = "dynamic",
        return_evidence: bool = False,
        evidence_top_k: int = 3,
    ) -> dict[str, Any]:
        ls = enc["seg"].count(0)
        new_prefix: tuple[int, DynamicCache, torch.Tensor] | None = None
        if prefix is not None:
            if prefix[0] != ls:
                raise ValueError("prefix length mismatch")
            if self._use_rows_form(enc):
                logits_list, temps, ev = self._score_rows_with_prefix(
                    enc, prefix, calibration_mode, return_evidence, evidence_top_k
                )
            else:
                _, cache, h_state = prefix
                b_ids = torch.tensor([enc["ids"][ls:]], dtype=torch.long, device=self.device)
                b_pos = torch.tensor([enc["pos"][ls:]], dtype=torch.long, device=self.device)
                mask = branch_mask_batch(
                    [enc["seg"]],
                    self.device,
                    dtype=self.dtype,
                    opts=[enc["opt"]] if enc.get("option_isolation") else None,
                )[:, :, ls:, :]
                try:
                    out = self.lm(
                        input_ids=b_ids,
                        position_ids=b_pos,
                        past_key_values=cache,
                        attention_mask=mask,
                        use_cache=True,
                    )
                    h = torch.cat([h_state, out.last_hidden_state[0].float()], dim=0)
                finally:
                    cache.crop(-(len(enc["ids"]) - ls))
                logits_list, temps, ev = self._readout_with_meta(
                    h, enc, calibration_mode, return_evidence, evidence_top_k
                )
        elif self._use_rows_form(enc):
            made = self.encode_prefix(enc)
            logits_list, temps, ev = self._score_rows_with_prefix(
                enc, made, calibration_mode, return_evidence, evidence_top_k
            )
            new_prefix = made if keep_prefix else None
        elif keep_prefix:
            ids = torch.tensor([enc["ids"]], dtype=torch.long, device=self.device)
            pos = torch.tensor([enc["pos"]], dtype=torch.long, device=self.device)
            mask = branch_mask_batch(
                [enc["seg"]],
                self.device,
                dtype=self.dtype,
                opts=[enc["opt"]] if enc.get("option_isolation") else None,
            )
            out = self.lm(
                input_ids=ids,
                position_ids=pos,
                attention_mask=mask,
                past_key_values=DynamicCache(config=self.lm.config),
                use_cache=True,
            )
            h = out.last_hidden_state[0].float()
            out.past_key_values.crop(-(len(enc["ids"]) - ls))
            new_prefix = (ls, out.past_key_values, h[:ls].clone())
            logits_list, temps, ev = self._readout_with_meta(
                h, enc, calibration_mode, return_evidence, evidence_top_k
            )
        else:
            h = self.hidden_batch([enc])[0, : len(enc["ids"])]
            logits_list, temps, ev = self._readout_with_meta(
                h, enc, calibration_mode, return_evidence, evidence_top_k
            )
        probs = [F.softmax(z, dim=-1).cpu().tolist() for z in logits_list]
        logits_cpu = [z.cpu().tolist() for z in logits_list]
        return {
            "probs": probs,
            "logits": logits_cpu,
            "temperatures": temps,
            "evidence": ev,
            "prefix": prefix or new_prefix,
        }

    @torch.inference_mode()
    def predict_batch(
        self,
        encs: list[dict[str, Any]],
        calibration_modes: list[str] | None = None,
        return_evidences: list[bool] | None = None,
        evidence_top_ks: list[int] | None = None,
        defer_evidence_spans: bool = False,
    ) -> list[dict[str, Any]]:
        if not encs:
            return []
        modes = calibration_modes or ["dynamic"] * len(encs)
        ev_flags = return_evidences or [False] * len(encs)
        top_ks = evidence_top_ks or [3] * len(encs)
        hs = self.hidden_batch(encs)

        dec_b: list[int] = []
        dec_pos: list[int] = []
        opt_b: list[int] = []
        opt_pos: list[int] = []
        counts: list[int] = []
        q_modes: list[str] = []
        q_per_req: list[int] = []
        for b, enc in enumerate(encs):
            q_cnt = len(enc["decide_idx"])
            q_per_req.append(q_cnt)
            for d, oi in zip(enc["decide_idx"], enc["opt_idx"]):
                dec_b.append(b)
                dec_pos.append(d)
                counts.append(len(oi))
                q_modes.append(modes[b])
                for o in oi:
                    opt_b.append(b)
                    opt_pos.append(o)

        h_dec_all = hs[
            torch.tensor(dec_b, dtype=torch.long, device=self.device),
            torch.tensor(dec_pos, dtype=torch.long, device=self.device),
        ]
        h_opt_all = hs[
            torch.tensor(opt_b, dtype=torch.long, device=self.device),
            torch.tensor(opt_pos, dtype=torch.long, device=self.device),
        ]
        owner = torch.tensor(
            [q for q, c in enumerate(counts) for _ in range(c)],
            dtype=torch.long,
            device=self.device,
        )
        scaled_flat, temps_vec = self.head.score_many_tensors(
            h_dec_all, h_opt_all, owner, counts, modes=q_modes
        )
        logits_split = scaled_flat.split(counts)
        probs_split = [F.softmax(z, dim=-1) for z in logits_split]

        ev_score_tensors: list[torch.Tensor | None] = [None] * len(encs)
        q_cursor = 0
        o_cursor = 0
        for b, enc in enumerate(encs):
            q_cnt = q_per_req[b]
            req_counts = counts[q_cursor : q_cursor + q_cnt]
            if ev_flags[b]:
                ls = enc["seg"].count(0)
                req_h_dec = h_dec_all[q_cursor : q_cursor + q_cnt]
                req_h_opts = list(h_opt_all[o_cursor : o_cursor + sum(req_counts)].split(req_counts))
                req_probs = probs_split[q_cursor : q_cursor + q_cnt]
                ev_score_tensors[b] = compute_state_token_scores(
                    self.head, hs[b, :ls], req_h_dec, req_h_opts, req_probs
                )
            q_cursor += q_cnt
            o_cursor += sum(req_counts)

        scaled_cpu = scaled_flat.detach().cpu()
        probs_cpu = torch.cat(probs_split, dim=0).detach().cpu()
        temps_cpu = temps_vec.detach().cpu().tolist()
        ev_scores_cpu = [t.detach().cpu().tolist() if t is not None else None for t in ev_score_tensors]

        out: list[dict[str, Any]] = []
        q_cursor = 0
        o_cursor = 0
        for b, enc in enumerate(encs):
            q_cnt = q_per_req[b]
            req_counts = counts[q_cursor : q_cursor + q_cnt]
            req_probs_list: list[list[float]] = []
            req_logits_list: list[list[float]] = []
            for c in req_counts:
                req_probs_list.append(probs_cpu[o_cursor : o_cursor + c].tolist())
                req_logits_list.append(scaled_cpu[o_cursor : o_cursor + c].tolist())
                o_cursor += c
            req_temps = [float(t) for t in temps_cpu[q_cursor : q_cursor + q_cnt]]
            q_cursor += q_cnt
            raw_ev = ev_scores_cpu[b]
            ev_out: Any = None
            if ev_flags[b] and raw_ev is not None:
                if defer_evidence_spans:
                    ev_out = raw_ev
                else:
                    state_text = enc.get("state_text") or ""
                    state_offsets = enc.get("state_offsets") or []
                    ev_out = [
                        spans_from_token_scores(row_sc, state_text, state_offsets, top_k=top_ks[b])
                        for row_sc in raw_ev
                    ]
            out.append(
                {
                    "probs": req_probs_list,
                    "logits": req_logits_list,
                    "temperatures": req_temps,
                    "evidence": ev_out,
                    "prefix": None,
                }
            )
        return out

    def compile_layers(self, dynamic: bool = True) -> None:
        if hasattr(self.lm, "layers"):
            for i in range(len(self.lm.layers)):
                self.lm.layers[i] = torch.compile(self.lm.layers[i], dynamic=dynamic)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def merge_lora(self) -> None:
        merge_lora_inplace(self.lm)
        self.lora_meta = None
