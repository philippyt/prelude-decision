from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_d = self.dropout(x).to(torch.float32)
        delta = F.linear(F.linear(x_d, self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


class SparseTokenEmbedding(nn.Module):
    def __init__(self, base: nn.Embedding, token_ids: list[int]):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.token_ids = [int(i) for i in token_ids]
        self.register_buffer("id_tensor", torch.tensor(self.token_ids, dtype=torch.long))
        self.delta = nn.Parameter(torch.zeros((len(self.token_ids), base.embedding_dim), dtype=torch.float32))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.base(input_ids)
        matches = input_ids.unsqueeze(-1) == self.id_tensor
        if not matches.any():
            return out
        weights = matches.to(torch.float32)
        upd = torch.einsum("...k,kd->...d", weights, self.delta)
        return out + upd.to(out.dtype)

    @torch.no_grad()
    def merged_embedding(self) -> nn.Embedding:
        self.base.weight.index_add_(0, self.id_tensor, self.delta.to(self.base.weight.dtype))
        return self.base


def apply_lora(
    backbone: nn.Module,
    r: int,
    alpha: int,
    dropout: float,
    target_suffixes: list[str],
    trainable_token_ids: list[int] | None = None,
) -> dict[str, Any]:
    for p in backbone.parameters():
        p.requires_grad = False
    replaced: list[str] = []
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(s) for s in target_suffixes):
            parts = name.rsplit(".", 1)
            parent = backbone.get_submodule(parts[0]) if len(parts) == 2 else backbone
            targets.append((parent, parts[-1], name, mod))
    for parent, attr, full_name, linear in targets:
        setattr(parent, attr, LoRALinear(linear, r=r, alpha=alpha, dropout=dropout))
        replaced.append(full_name)
    if trainable_token_ids and hasattr(backbone, "embed_tokens") and isinstance(backbone.embed_tokens, nn.Embedding):
        backbone.embed_tokens = SparseTokenEmbedding(backbone.embed_tokens, trainable_token_ids)
    return {
        "r": int(r),
        "alpha": int(alpha),
        "dropout": float(dropout),
        "target_suffixes": list(target_suffixes),
        "trainable_token_ids": list(trainable_token_ids or []),
        "adapted_modules": len(replaced),
    }


def merge_lora_inplace(backbone: nn.Module) -> None:
    targets: list[tuple[nn.Module, str, LoRALinear]] = []
    for name, mod in backbone.named_modules():
        if isinstance(mod, LoRALinear):
            parts = name.rsplit(".", 1)
            parent = backbone.get_submodule(parts[0]) if len(parts) == 2 else backbone
            targets.append((parent, parts[-1], mod))
    for parent, attr, lmod in targets:
        setattr(parent, attr, lmod.merged_linear())
    if hasattr(backbone, "embed_tokens") and isinstance(backbone.embed_tokens, SparseTokenEmbedding):
        backbone.embed_tokens = backbone.embed_tokens.merged_embedding()


def adapter_state_dict(backbone: nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, mod in backbone.named_modules():
        if isinstance(mod, LoRALinear):
            out[f"{name}.lora_a"] = mod.lora_a.detach().cpu()
            out[f"{name}.lora_b"] = mod.lora_b.detach().cpu()
        elif isinstance(mod, SparseTokenEmbedding):
            out[f"{name}.delta"] = mod.delta.detach().cpu()
    return out


def save_adapter(backbone: nn.Module, out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file(adapter_state_dict(backbone), str(p))
    return p


def load_adapter_state_dict(backbone: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, mod in backbone.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_a.copy_(sd[f"{name}.lora_a"].to(mod.lora_a.device, dtype=mod.lora_a.dtype))
                mod.lora_b.copy_(sd[f"{name}.lora_b"].to(mod.lora_b.device, dtype=mod.lora_b.dtype))
            elif isinstance(mod, SparseTokenEmbedding):
                mod.delta.copy_(sd[f"{name}.delta"].to(mod.delta.device, dtype=mod.delta.dtype))


def load_adapter(backbone: nn.Module, adapter_path: str | Path) -> None:
    load_adapter_state_dict(backbone, load_file(str(adapter_path), device="cpu"))
