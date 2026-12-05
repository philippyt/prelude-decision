from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _fp8_tensorcore_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9 and hasattr(torch, "_scaled_mm")


if _HAS_TRITON:

    @triton.jit
    def _quantize_fp8_rowwise_singlepass_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        stride_xm,
        stride_qm,
        M,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_K)
        mask = cols < K
        if row >= M:
            tl.store(s_ptr + row, 1.0)
            tl.store(q_ptr + row * stride_qm + cols, tl.zeros((BLOCK_K,), dtype=tl.float8e4nv), mask=mask)
            return
        xv = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        max_val = tl.max(tl.abs(xv), axis=0)
        scale = tl.maximum(max_val / 448.0, 1e-8)
        tl.store(s_ptr + row, scale)
        qv = tl.clamp(xv * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * stride_qm + cols, qv, mask=mask)

    @triton.jit
    def _quantize_fp8_rowwise_multipass_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        stride_xm,
        stride_qm,
        M,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            tl.store(s_ptr + row, 1.0)
            for off in range(0, K, BLOCK_K):
                cols = off + tl.arange(0, BLOCK_K)
                mask = cols < K
                tl.store(q_ptr + row * stride_qm + cols, tl.zeros((BLOCK_K,), dtype=tl.float8e4nv), mask=mask)
            return
        max_val = tl.zeros((), dtype=tl.float32)
        for off in range(0, K, BLOCK_K):
            cols = off + tl.arange(0, BLOCK_K)
            mask = cols < K
            xv = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            max_val = tl.maximum(max_val, tl.max(tl.abs(xv), axis=0))
        scale = tl.maximum(max_val / 448.0, 1e-8)
        tl.store(s_ptr + row, scale)
        inv_scale = 1.0 / scale
        for off in range(0, K, BLOCK_K):
            cols = off + tl.arange(0, BLOCK_K)
            mask = cols < K
            xv = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_ptr + row * stride_qm + cols, qv, mask=mask)

    @triton.jit
    def _dequant_w4a16_kernel(
        qw_ptr,
        sc_ptr,
        w_ptr,
        N,
        HALF_K,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_sck,
        stride_wn,
        stride_wk,
        GROUP_SIZE: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_hg = tl.arange(0, HALF_GROUP)
        mask_n = offs_n < N
        k_half_offs = pid_g * HALF_GROUP + offs_hg
        mask_k = k_half_offs < HALF_K
        sc = tl.load(sc_ptr + offs_n * stride_scn + pid_g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
        packed = tl.load(
            qw_ptr + offs_n[:, None] * stride_qwn + k_half_offs[None, :] * stride_qwk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0,
        ).to(tl.int32)
        lo = ((packed & 0x0F) - 8).to(tl.float32) * sc[:, None]
        hi = (((packed >> 4) & 0x0F) - 8).to(tl.float32) * sc[:, None]
        w_tile = tl.interleave(lo, hi).to(tl.bfloat16)
        offs_k = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        tl.store(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            w_tile,
            mask=mask_n[:, None] & (offs_k[None, :] < (HALF_K * 2)),
        )


def quantize_fp8_rowwise(x_2d: torch.Tensor, pad_multiple: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x_2d.shape
    m_pad = ((m + pad_multiple - 1) // pad_multiple) * pad_multiple if pad_multiple > 1 else m
    if _HAS_TRITON and x_2d.is_cuda and not x_2d.requires_grad:
        xc = x_2d.contiguous()
        q = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=xc.device)
        s = torch.empty((m_pad, 1), dtype=torch.float32, device=xc.device)
        if k <= 4096:
            block_k = triton.next_power_of_2(k)
            _quantize_fp8_rowwise_singlepass_kernel[(m_pad,)](
                xc,
                q,
                s,
                xc.stride(0),
                q.stride(0),
                m,
                K=k,
                BLOCK_K=block_k,
                num_warps=8 if block_k >= 2048 else 4,
            )
        else:
            _quantize_fp8_rowwise_multipass_kernel[(m_pad,)](
                xc,
                q,
                s,
                xc.stride(0),
                q.stride(0),
                m,
                K=k,
                BLOCK_K=2048,
                num_warps=8,
            )
        return q, s
    xf = x_2d.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8)
    q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if m_pad > m:
        q = F.pad(q, (0, 0, 0, m_pad - m))
        s = F.pad(s, (0, 0, 0, m_pad - m), value=1.0)
    return q, s


def fp8_linear_forward(
    x: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    k = x.shape[-1]
    n = weight_fp8.shape[0]
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if _fp8_tensorcore_supported() and x.is_cuda and not x.requires_grad and k % 16 == 0 and n % 16 == 0:
        x_fp8, x_scale = quantize_fp8_rowwise(x_2d, pad_multiple=16)
        b_bf16 = bias.to(torch.bfloat16) if bias is not None else None
        out = torch._scaled_mm(
            x_fp8,
            weight_fp8.t(),
            scale_a=x_scale,
            scale_b=weight_scale.t(),
            bias=b_bf16,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        if out.shape[0] != m:
            out = out[:m]
        return out.to(x.dtype).view(*orig_shape, n)
    w = (weight_fp8.to(torch.float32) * weight_scale).to(x.dtype)
    b = bias.to(x.dtype) if bias is not None else None
    return F.linear(x, w, b)


def w4a16_linear_forward(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    out_features = qweight.shape[0]
    padded_in = qweight.shape[1] * 2
    if (
        _HAS_TRITON
        and x.is_cuda
        and not x.requires_grad
        and group_size in (32, 64, 128)
        and padded_in == in_features
        and in_features % group_size == 0
    ):
        n_groups = in_features // group_size
        w = torch.empty((out_features, in_features), dtype=torch.bfloat16, device=qweight.device)
        block_n = 32
        grid = (triton.cdiv(out_features, block_n), n_groups)
        _dequant_w4a16_kernel[grid](
            qweight,
            scales,
            w,
            out_features,
            in_features // 2,
            qweight.stride(0),
            qweight.stride(1),
            scales.stride(0),
            scales.stride(1),
            w.stride(0),
            w.stride(1),
            GROUP_SIZE=group_size,
            HALF_GROUP=group_size // 2,
            BLOCK_N=block_n,
            num_warps=4,
        )
        b = bias.to(w.dtype) if bias is not None else None
        out = F.linear(x.to(w.dtype), w, b)
        return out.to(x.dtype)
    lo = (qweight & 0x0F).to(torch.int16) - 8
    hi = ((qweight >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).view(out_features, -1, group_size)
    w = (q.to(torch.float16) * scales.unsqueeze(-1)).view(out_features, padded_in)
    if padded_in != in_features:
        w = w[:, :in_features]
    w = w.to(x.dtype)
    b = bias.to(x.dtype) if bias is not None else None
    return F.linear(x, w, b)
