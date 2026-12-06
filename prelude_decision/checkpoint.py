from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel

from .lora import apply_lora, load_adapter, save_adapter
from .model import DEFAULT_BASE_MODEL, DecisionModel, load_tokenizer


def save_checkpoint(
    model: DecisionModel,
    out_dir: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if model.lora_meta is not None:
        save_adapter(model.lm, out / "adapter.safetensors")
    head_payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "hidden_size": model.head.hidden_size,
        "pointer_dim": model.head.pointer_dim,
        "cross_option_layers": int(model.head.cross_option_layers),
        "static_temperature": float(model.head.static_temperature),
        "dynamic_enabled": bool(model.head.dynamic_enabled),
        "t_min": float(model.head.temp_head.t_min),
        "t_max": float(model.head.temp_head.t_max),
    }
    torch.save(head_payload, out / "head.pt")
    meta: dict[str, Any] = {
        "base_model": model.base_model,
        "option_isolation": bool(model.option_isolation),
        "pointer_dim": int(model.head.pointer_dim),
        "num_hidden_layers": int(model.lm.config.num_hidden_layers),
        "static_temperature": float(model.head.static_temperature),
        "dynamic_enabled": bool(model.head.dynamic_enabled),
        "lora_meta": model.lora_meta,
    }
    if extra_meta:
        meta.update(extra_meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def save_merged_backbone(model: DecisionModel, tok: Any, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.merge_lora()
    model.lm.save_pretrained(str(out / "backbone"), safe_serialization=True)
    tok.save_pretrained(str(out / "backbone"))
    head_payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "hidden_size": model.head.hidden_size,
        "pointer_dim": model.head.pointer_dim,
        "cross_option_layers": int(model.head.cross_option_layers),
        "static_temperature": float(model.head.static_temperature),
        "dynamic_enabled": bool(model.head.dynamic_enabled),
        "t_min": float(model.head.temp_head.t_min),
        "t_max": float(model.head.temp_head.t_max),
    }
    torch.save(head_payload, out / "head.pt")
    meta = {
        "base_model": model.base_model,
        "merged_backbone": True,
        "option_isolation": bool(model.option_isolation),
        "pointer_dim": int(model.head.pointer_dim),
        "num_hidden_layers": int(model.lm.config.num_hidden_layers),
        "static_temperature": float(model.head.static_temperature),
        "dynamic_enabled": bool(model.head.dynamic_enabled),
        "lora_meta": None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_checkpoint(
    ckpt_dir: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    max_layers: int | None = None,
) -> tuple[DecisionModel, Any, dict[str, Any]]:
    ckpt = Path(ckpt_dir)
    meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
    base_model = meta.get("base_model", DEFAULT_BASE_MODEL)
    head_payload = torch.load(ckpt / "head.pt", map_location="cpu", weights_only=True)
    backbone_dir = ckpt / "backbone"
    adapter_file = ckpt / "adapter.safetensors"
    attn = "sdpa" if str(device).startswith("cuda") else "eager"
    if backbone_dir.exists():
        tok = load_tokenizer(str(backbone_dir))
        backbone = AutoModel.from_pretrained(str(backbone_dir), dtype=dtype, attn_implementation=attn)
        model = DecisionModel(
            base_model=base_model,
            tok=tok,
            device=device,
            lora_r=None,
            pointer_dim=int(head_payload["pointer_dim"]),
            cross_option_layers=int(head_payload.get("cross_option_layers", 0)),
            option_isolation=bool(meta.get("option_isolation", True)),
            dtype=dtype,
            max_layers=max_layers,
            backbone_override=backbone,
        )
    else:
        tok = load_tokenizer(base_model)
        backbone = AutoModel.from_pretrained(base_model, dtype=dtype, attn_implementation=attn)
        target_layers = max_layers if max_layers is not None else meta.get("num_hidden_layers")
        if target_layers is not None and hasattr(backbone, "layers") and int(target_layers) < len(backbone.layers):
            backbone.layers = torch.nn.ModuleList(list(backbone.layers)[: int(target_layers)])
            backbone.config.num_hidden_layers = int(target_layers)
            if getattr(backbone.config, "layer_types", None) is not None:
                backbone.config.layer_types = list(backbone.config.layer_types)[: int(target_layers)]
        lora_meta = meta.get("lora_meta")
        if lora_meta and adapter_file.exists():
            apply_lora(
                backbone,
                r=int(lora_meta["r"]),
                alpha=int(lora_meta["alpha"]),
                dropout=0.0,
                target_suffixes=list(lora_meta["target_suffixes"]),
                trainable_token_ids=list(lora_meta.get("trainable_token_ids") or []),
            )
            load_adapter(backbone, adapter_file)
        model = DecisionModel(
            base_model=base_model,
            tok=tok,
            device=device,
            lora_r=None,
            pointer_dim=int(head_payload["pointer_dim"]),
            cross_option_layers=int(head_payload.get("cross_option_layers", 0)),
            option_isolation=bool(meta.get("option_isolation", True)),
            dtype=dtype,
            backbone_override=backbone,
        )
        model.lora_meta = lora_meta
    model.head.load_state_dict(head_payload["state_dict"])
    model.head.static_temperature = float(head_payload.get("static_temperature", 1.0))
    model.head.dynamic_enabled = bool(head_payload.get("dynamic_enabled", False))
    model.head.to(device=model.device, dtype=torch.float32)
    model.eval()
    return model, tok, meta
