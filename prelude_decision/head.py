from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels.pointer import triton_pointer_scores


class DynamicTemperatureHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        bottleneck: int = 128,
        t_min: float = 0.25,
        t_max: float = 4.0,
    ):
        super().__init__()
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, bottleneck)
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck + 4, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        init_p = (1.0 - self.t_min) / (self.t_max - self.t_min)
        init_bias = math.log(init_p / (1.0 - init_p))
        nn.init.constant_(self.mlp[-1].bias, init_bias)

    @staticmethod
    def logit_stats(logits: torch.Tensor) -> torch.Tensor:
        k = logits.shape[0]
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * probs.clamp_min(1e-9).log()).sum()
        norm_ent = entropy / math.log(max(k, 2))
        if k >= 2:
            top2 = torch.topk(logits, 2).values
            margin = top2[0] - top2[1]
        else:
            margin = logits.new_zeros(())
        std = logits.std(unbiased=False) if k >= 2 else logits.new_zeros(())
        log_k = logits.new_tensor(math.log(max(k, 1)))
        return torch.stack([norm_ent, margin, std, log_k])

    def forward(self, h_decide: torch.Tensor, raw_logits: torch.Tensor) -> torch.Tensor:
        feat = F.silu(self.proj(self.norm(h_decide)))
        stats = self.logit_stats(raw_logits.detach())
        x = torch.cat([feat, stats], dim=-1)
        sig = torch.sigmoid(self.mlp(x).squeeze(-1))
        return self.t_min + (self.t_max - self.t_min) * sig


class DecisionHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        pointer_dim: int = 512,
        temp_bottleneck: int = 128,
        t_min: float = 0.25,
        t_max: float = 4.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.pointer_dim = pointer_dim
        self.norm_q = nn.LayerNorm(hidden_size)
        self.norm_k = nn.LayerNorm(hidden_size)
        self.q = nn.Linear(hidden_size, pointer_dim)
        self.k = nn.Linear(hidden_size, pointer_dim)
        self.scale = 1.0 / math.sqrt(pointer_dim)
        self.temp_head = DynamicTemperatureHead(hidden_size, temp_bottleneck, t_min, t_max)
        self.static_temperature = 1.0
        self.dynamic_enabled = False

    def raw_logits(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
        qv = self.q(self.norm_q(h_decide))
        kv = self.k(self.norm_k(h_opts))
        return (kv @ qv) * self.scale

    def temperature_for(
        self,
        h_decide: torch.Tensor,
        raw_logits: torch.Tensor,
        mode: str = "dynamic",
    ) -> torch.Tensor:
        if mode == "raw":
            return raw_logits.new_tensor(1.0)
        if mode == "static" or (mode == "dynamic" and not self.dynamic_enabled):
            return raw_logits.new_tensor(float(self.static_temperature))
        return self.temp_head(h_decide, raw_logits)

    def forward(
        self,
        h_decide: torch.Tensor,
        h_opts: torch.Tensor,
        calibration_mode: str = "dynamic",
        return_temperature: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        raw = self.raw_logits(h_decide, h_opts)
        if self.training and calibration_mode == "raw":
            temp = raw.new_tensor(1.0)
            return (raw, temp) if return_temperature else raw
        temp = self.temperature_for(h_decide, raw, mode=calibration_mode)
        scaled = raw / temp
        return (scaled, temp) if return_temperature else scaled

    def score_many(
        self,
        h_decide: torch.Tensor,
        h_opts: torch.Tensor,
        owner: torch.Tensor,
        counts: list[int],
        calibration_mode: str = "dynamic",
    ) -> tuple[list[torch.Tensor], list[float]]:
        qv = self.q(self.norm_q(h_decide))
        kv = self.k(self.norm_k(h_opts))
        ones = torch.ones((h_decide.shape[0],), dtype=torch.float32, device=h_decide.device)
        raw_flat = triton_pointer_scores(qv, kv, owner, ones, self.scale)
        raw_split = list(raw_flat.split(counts))
        temps_t: list[torch.Tensor] = []
        for idx, raw_q in enumerate(raw_split):
            temps_t.append(self.temperature_for(h_decide[idx], raw_q, mode=calibration_mode))
        temps_vec = torch.stack(temps_t)
        scaled_flat = triton_pointer_scores(qv, kv, owner, temps_vec, self.scale)
        return list(scaled_flat.split(counts)), [float(x) for x in temps_vec.detach().cpu()]
