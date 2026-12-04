from __future__ import annotations

import math

import pytest
import torch

from prelude_decision.kernels.pointer import triton_available, triton_pointer_scores, triton_span_scores


@pytest.mark.skipif(not triton_available(), reason="CUDA Triton not available")
def test_triton_pointer_and_span_parity() -> None:
    torch.manual_seed(0)
    q = torch.randn((8, 512), device="cuda", dtype=torch.float32)
    counts = [2, 4, 7, 3, 12, 5, 255, 6]
    owner = torch.tensor([i for i, c in enumerate(counts) for _ in range(c)], device="cuda", dtype=torch.long)
    k = torch.randn((len(owner), 512), device="cuda", dtype=torch.float32)
    temps = torch.linspace(0.5, 2.5, steps=8, device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(512)

    got = triton_pointer_scores(q, k, owner, temps, scale)
    ref = ((k * q[owner]).sum(dim=-1) * scale) / temps[owner]
    assert (got - ref).abs().max().item() < 1e-4

    h_state = torch.randn((2048, 4096), device="cuda", dtype=torch.float32)
    direction = torch.randn((4096,), device="cuda", dtype=torch.float32)
    got_span = triton_span_scores(h_state, direction)
    ref_span = h_state @ direction
    assert (got_span - ref_span).abs().max().item() < 1e-3
