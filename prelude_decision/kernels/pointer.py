from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def triton_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:

    @triton.jit
    def _pointer_score_kernel(
        q_ptr,
        k_ptr,
        owner_ptr,
        temp_ptr,
        out_ptr,
        stride_qm,
        stride_km,
        n_opts,
        scale,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        opt_idx = tl.program_id(0)
        if opt_idx >= n_opts:
            return
        q_idx = tl.load(owner_ptr + opt_idx)
        temp = tl.load(temp_ptr + q_idx)
        acc = tl.zeros((), dtype=tl.float32)
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            qv = tl.load(q_ptr + q_idx * stride_qm + cols, mask=mask, other=0.0).to(tl.float32)
            kv = tl.load(k_ptr + opt_idx * stride_km + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(qv * kv, axis=0)
        tl.store(out_ptr + opt_idx, (acc * scale) / temp)

    @triton.jit
    def _span_score_kernel(
        h_ptr,
        dir_ptr,
        out_ptr,
        stride_hm,
        n_tokens,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok_idx = tl.program_id(0)
        if tok_idx >= n_tokens:
            return
        acc = tl.zeros((), dtype=tl.float32)
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            hv = tl.load(h_ptr + tok_idx * stride_hm + cols, mask=mask, other=0.0).to(tl.float32)
            dv = tl.load(dir_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(hv * dv, axis=0)
        tl.store(out_ptr + tok_idx, acc)


def triton_pointer_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    owner: torch.Tensor,
    temps: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if not triton_available() or not q.is_cuda or q.requires_grad or k.requires_grad or temps.requires_grad:
        raw = (k * q[owner]).sum(dim=-1) * scale
        return raw / temps[owner]
    qc = q.contiguous().float()
    kc = k.contiguous().float()
    own = owner.contiguous().to(torch.int32)
    tc = temps.contiguous().float()
    n_opts, d = kc.shape
    out = torch.empty((n_opts,), dtype=torch.float32, device=qc.device)
    block_d = min(256, triton.next_power_of_2(d))
    _pointer_score_kernel[(n_opts,)](
        qc,
        kc,
        own,
        tc,
        out,
        qc.stride(0),
        kc.stride(0),
        n_opts,
        scale,
        D=d,
        BLOCK_D=block_d,
    )
    return out


def triton_span_scores(h_state: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    if not triton_available() or not h_state.is_cuda or h_state.requires_grad or direction.requires_grad:
        return h_state.float() @ direction.float()
    hc = h_state.contiguous().float()
    dc = direction.contiguous().float()
    n_tokens, d = hc.shape
    out = torch.empty((n_tokens,), dtype=torch.float32, device=hc.device)
    block_d = min(512, triton.next_power_of_2(d))
    _span_score_kernel[(n_tokens,)](
        hc,
        dc,
        out,
        hc.stride(0),
        n_tokens,
        D=d,
        BLOCK_D=block_d,
    )
    return out
