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
    def _quantize_fp8_rowwise_kernel(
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
    def _w4a16_matmul_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_sck,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        half_k = BLOCK_K // 2
        offs_kh = tl.arange(0, half_k)
        for k_start in range(0, K, BLOCK_K):
            grp = k_start // GROUP_SIZE
            sc = tl.load(
                sc_ptr + offs_n * stride_scn + grp * stride_sck,
                mask=offs_n < N,
                other=0.0,
            ).to(tl.float32)
            packed = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + (k_start // 2 + offs_kh[None, :]) * stride_qwk,
                mask=(offs_n[:, None] < N) & ((k_start + 2 * offs_kh[None, :]) < K),
                other=0,
            ).to(tl.int32)
            lo = ((packed & 0x0F) - 8).to(tl.float32) * sc[:, None]
            hi = (((packed >> 4) & 0x0F) - 8).to(tl.float32) * sc[:, None]
            x_lo = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (k_start + 2 * offs_kh[None, :]) * stride_xk,
                mask=(offs_m[:, None] < M) & ((k_start + 2 * offs_kh[None, :]) < K),
                other=0.0,
            ).to(tl.bfloat16)
            x_hi = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (k_start + 2 * offs_kh[None, :] + 1) * stride_xk,
                mask=(offs_m[:, None] < M) & ((k_start + 2 * offs_kh[None, :] + 1) < K),
                other=0.0,
            ).to(tl.bfloat16)
            acc += tl.dot(x_lo, tl.trans(lo.to(tl.bfloat16)))
            acc += tl.dot(x_hi, tl.trans(hi.to(tl.bfloat16)))
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


def quantize_fp8_rowwise(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x_2d.shape
    if _HAS_TRITON and x_2d.is_cuda and not x_2d.requires_grad:
        xc = x_2d.contiguous()
        q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=xc.device)
        s = torch.empty((m, 1), dtype=torch.float32, device=xc.device)
        block_k = min(1024, triton.next_power_of_2(k))
        _quantize_fp8_rowwise_kernel[(m,)](
            xc,
            q,
            s,
            xc.stride(0),
            q.stride(0),
            m,
            K=k,
            BLOCK_K=block_k,
        )
        return q, s
    xf = x_2d.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-8)
    q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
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
        x_fp8, x_scale = quantize_fp8_rowwise(x_2d)
        pad_m = (16 - (m % 16)) % 16
        if pad_m:
            x_fp8 = F.pad(x_fp8, (0, 0, 0, pad_m))
            x_scale = F.pad(x_scale, (0, 0, 0, pad_m), value=1.0)
        b_bf16 = bias.to(torch.bfloat16) if bias is not None else None
        out = torch._scaled_mm(
            x_fp8,
            weight_fp8.t(),
            scale_a=x_scale,
            scale_b=weight_scale.t(),
            bias=b_bf16,
            out_dtype=torch.bfloat16,
        )
        if pad_m:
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
    orig_shape = x.shape[:-1]
    out_features = qweight.shape[0]
    padded_in = qweight.shape[1] * 2
    x_2d = x.reshape(-1, in_features)
    m = x_2d.shape[0]
    if (
        _HAS_TRITON
        and x.is_cuda
        and not x.requires_grad
        and group_size == 64
        and padded_in == in_features
        and in_features % 64 == 0
        and m >= 16
    ):
        xc = x_2d.contiguous().to(torch.bfloat16)
        out = torch.empty((m, out_features), dtype=torch.bfloat16, device=xc.device)
        block_m = 64 if m >= 64 else 32 if m >= 32 else 16
        block_n = 64
        grid = (triton.cdiv(m, block_m), triton.cdiv(out_features, block_n))
        _w4a16_matmul_kernel[grid](
            xc,
            qweight,
            scales,
            out,
            m,
            out_features,
            in_features,
            xc.stride(0),
            xc.stride(1),
            qweight.stride(0),
            qweight.stride(1),
            scales.stride(0),
            scales.stride(1),
            out.stride(0),
            out.stride(1),
            GROUP_SIZE=64,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.to(x.dtype).view(*orig_shape, out_features)
    lo = (qweight & 0x0F).to(torch.int16) - 8
    hi = ((qweight >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).view(out_features, -1, group_size)
    w = (q.to(torch.float16) * scales.unsqueeze(-1)).view(out_features, padded_in)
    if padded_in != in_features:
        w = w[:, :in_features]
    w = w.to(x.dtype)
    b = bias.to(x.dtype) if bias is not None else None
    return F.linear(x, w, b)
