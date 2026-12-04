from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel

from .checkpoint import load_checkpoint
from .model import DEFAULT_BASE_MODEL, DecisionModel, load_tokenizer


class FP8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_fp8", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> FP8Linear:
        w = linear.weight.detach().float()
        max_val = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        scale = max_val / 448.0
        w_q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        mod = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        mod.weight_fp8.copy_(w_q)
        mod.weight_scale.copy_(scale)
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.bfloat16))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.weight_fp8.to(torch.float32) * self.weight_scale).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class W4A16Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, group_size: int = 64, has_bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.padded_in = math.ceil(in_features / group_size) * group_size
        n_groups = self.padded_in // group_size
        self.register_buffer("qweight", torch.empty((out_features, self.padded_in // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, n_groups), dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 64,
        hessian_diag: torch.Tensor | None = None,
    ) -> W4A16Linear:
        w = linear.weight.detach().float()
        out_f, in_f = w.shape
        padded_in = math.ceil(in_f / group_size) * group_size
        if padded_in > in_f:
            w = F.pad(w, (0, padded_in - in_f))
        if hessian_diag is not None:
            hd = hessian_diag.detach().float().to(w.device)
            if len(hd) < padded_in:
                hd = F.pad(hd, (0, padded_in - len(hd)), value=1.0)
            imp = hd.clamp_min(1e-6).sqrt().unsqueeze(0)
        else:
            imp = None
        wg = w.view(out_f, -1, group_size)
        if imp is not None:
            ig = imp.view(1, -1, group_size)
            best_scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
            best_err = torch.full_like(best_scale, float("inf"))
            for mult in (0.85, 0.9, 0.95, 1.0):
                sc = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * mult) / 7.0
                q_try = (wg / sc).round().clamp(-8, 7)
                err = ((wg - q_try * sc) * ig).square().sum(dim=-1, keepdim=True)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, sc, best_scale)
            scale = best_scale
        else:
            scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = (wg / scale).round().clamp(-8, 7).to(torch.int16) + 8
        q_flat = q.view(out_f, padded_in).to(torch.uint8)
        packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
        mod = cls(in_f, out_f, group_size=group_size, has_bias=linear.bias is not None)
        mod.qweight.copy_(packed)
        mod.scales.copy_(scale.squeeze(-1).to(torch.float16))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.bfloat16))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lo = (self.qweight & 0x0F).to(torch.int16) - 8
        hi = ((self.qweight >> 4) & 0x0F).to(torch.int16) - 8
        q = torch.stack([lo, hi], dim=-1).view(self.out_features, -1, self.group_size)
        w = (q.to(torch.float16) * self.scales.unsqueeze(-1)).view(self.out_features, self.padded_in)
        if self.padded_in != self.in_features:
            w = w[:, : self.in_features]
        w = w.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _should_quantize(name: str, quantize_attn: bool = False) -> bool:
    if "embed_tokens" in name or "lm_head" in name or "norm" in name:
        return False
    if not quantize_attn and "self_attn" in name:
        return False
    return True


def collect_activation_hessian_diag(
    model: DecisionModel,
    tok: Any,
    records: list[dict[str, Any]],
    quantize_attn: bool = False,
) -> dict[str, torch.Tensor]:
    acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def make_hook(mod_name: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            sq = x.square().mean(dim=0).cpu()
            if mod_name not in acc:
                acc[mod_name] = sq
                counts[mod_name] = 1
            else:
                acc[mod_name] += sq
                counts[mod_name] += 1
        return _hook

    for name, mod in model.lm.named_modules():
        if isinstance(mod, nn.Linear) and _should_quantize(name, quantize_attn=quantize_attn):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    model.eval()
    with torch.no_grad():
        for rec in records:
            enc = model.encode(tok, rec, strict=False)
            _ = model.hidden_batch([enc])

    for h in hooks:
        h.remove()
    return {k: acc[k] / max(counts[k], 1) for k in acc}


def quantize_backbone_inplace(
    backbone: nn.Module,
    scheme: str,
    group_size: int = 64,
    quantize_attn: bool = False,
    hessian_diags: dict[str, torch.Tensor] | None = None,
) -> int:
    replaced = 0
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Linear) and _should_quantize(name, quantize_attn=quantize_attn):
            parts = name.rsplit(".", 1)
            parent = backbone.get_submodule(parts[0]) if len(parts) == 2 else backbone
            attr = parts[-1]
            targets.append((parent, attr, name, mod))
    for parent, attr, full_name, linear in targets:
        if scheme == "fp8":
            qmod: nn.Module = FP8Linear.from_linear(linear)
        elif scheme == "w4a16":
            hd = hessian_diags.get(full_name) if hessian_diags else None
            qmod = W4A16Linear.from_linear(linear, group_size=group_size, hessian_diag=hd)
        else:
            raise ValueError(f"unsupported quant scheme: {scheme}")
        setattr(parent, attr, qmod.to(linear.weight.device))
        replaced += 1
    return replaced


def save_quantized_checkpoint(
    model: DecisionModel,
    tok: Any,
    out_dir: str | Path,
    scheme: str,
    group_size: int = 64,
    quantize_attn: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.lm.config.save_pretrained(str(out / "backbone_config"))
    tok.save_pretrained(str(out / "backbone_config"))
    sd = {k: v.detach().cpu() for k, v in model.lm.state_dict().items()}
    save_file(sd, str(out / "quant_backbone.safetensors"))
    head_payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "hidden_size": model.head.hidden_size,
        "pointer_dim": model.head.pointer_dim,
        "static_temperature": float(model.head.static_temperature),
        "dynamic_enabled": bool(model.head.dynamic_enabled),
        "t_min": float(model.head.temp_head.t_min),
        "t_max": float(model.head.temp_head.t_max),
    }
    torch.save(head_payload, out / "head.pt")
    meta: dict[str, Any] = {
        "base_model": model.base_model,
        "quant_scheme": scheme,
        "group_size": int(group_size),
        "quantize_attn": bool(quantize_attn),
        "option_isolation": bool(model.option_isolation),
        "pointer_dim": int(model.head.pointer_dim),
        "num_hidden_layers": int(model.lm.config.num_hidden_layers),
        "static_temperature": float(model.head.static_temperature),
        "dynamic_enabled": bool(model.head.dynamic_enabled),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_quantized_checkpoint(
    ckpt_dir: str | Path,
    device: str | torch.device = "cuda",
) -> tuple[DecisionModel, Any, dict[str, Any]]:
    ckpt = Path(ckpt_dir)
    meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
    scheme = meta["quant_scheme"]
    group_size = int(meta.get("group_size", 64))
    quantize_attn = bool(meta.get("quantize_attn", False))
    tok = load_tokenizer(str(ckpt / "backbone_config"))
    cfg = AutoConfig.from_pretrained(str(ckpt / "backbone_config"))
    attn = "sdpa" if str(device).startswith("cuda") else "eager"
    cfg._attn_implementation = attn
    with torch.device("meta"):
        backbone = AutoModel.from_config(cfg, dtype=torch.bfloat16)
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Linear) and _should_quantize(name, quantize_attn=quantize_attn):
            parts = name.rsplit(".", 1)
            parent = backbone.get_submodule(parts[0]) if len(parts) == 2 else backbone
            targets.append((parent, parts[-1], mod))
    for parent, attr, linear in targets:
        if scheme == "fp8":
            qmod: nn.Module = FP8Linear(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        else:
            qmod = W4A16Linear(linear.in_features, linear.out_features, group_size=group_size, has_bias=linear.bias is not None)
        setattr(parent, attr, qmod)
    backbone = backbone.to_empty(device="cpu")
    sd = load_file(str(ckpt / "quant_backbone.safetensors"), device="cpu")
    backbone.load_state_dict(sd, strict=True)
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = type(backbone.rotary_emb)(config=cfg)
    head_payload = torch.load(ckpt / "head.pt", map_location="cpu", weights_only=True)
    model = DecisionModel(
        base_model=meta.get("base_model", DEFAULT_BASE_MODEL),
        tok=tok,
        device=device,
        lora_r=None,
        pointer_dim=int(head_payload["pointer_dim"]),
        option_isolation=bool(meta.get("option_isolation", True)),
        dtype=torch.bfloat16,
        backbone_override=backbone,
    )
    model.head.load_state_dict(head_payload["state_dict"])
    model.head.static_temperature = float(head_payload.get("static_temperature", 1.0))
    model.head.dynamic_enabled = bool(head_payload.get("dynamic_enabled", False))
    model.head.to(device=model.device, dtype=torch.float32)
    model.eval()
    return model, tok, meta
