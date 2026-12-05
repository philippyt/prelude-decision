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


@pytest.mark.skipif(not triton_available(), reason="CUDA Triton not available")
def test_fused_fp8_and_w4a16_gemm_parity() -> None:
    from prelude_decision.quant import FP8Linear, W4A16Linear

    torch.manual_seed(42)
    lin = torch.nn.Linear(4096, 12288, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn((128, 4096), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y_ref = lin(x).float()
        fp8 = FP8Linear.from_linear(lin).to("cuda")
        y_fp8 = fp8(x).float()
        rel_fp8 = (y_fp8 - y_ref).abs().mean().item() / y_ref.abs().mean().item()
        cos_fp8 = torch.nn.functional.cosine_similarity(y_fp8.flatten(), y_ref.flatten(), dim=0).item()
        assert rel_fp8 < 0.05
        assert cos_fp8 > 0.998

        w4 = W4A16Linear.from_linear(lin, group_size=64).to("cuda")
        y_w4 = w4(x).float()
        rel_w4 = (y_w4 - y_ref).abs().mean().item() / y_ref.abs().mean().item()
        cos_w4 = torch.nn.functional.cosine_similarity(y_w4.flatten(), y_ref.flatten(), dim=0).item()
        assert rel_w4 < 0.09
        assert cos_w4 > 0.994
