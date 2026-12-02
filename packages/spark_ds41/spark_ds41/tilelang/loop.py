# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused PDL TileLang kernels for DeepSeek-V4.1 recurrent-depth stem looping.

Implements three kernel families on the decode PDL chain (``pdl.chain()``):

1. Fused two-kernel ``WorkspaceEntry`` (``entry_proj_a_kernel`` +
   ``entry_blend_b_kernel``): computes per-stream RMS statistics and the
   ``[ns, na] @ A`` projection without materializing a ``[T, hc, 2*D]`` tensor
   in DRAM, then applies ``B``, optional Birkhoff ``H_loop`` stream mixing in
   registers, and either v1 ``tanh`` or v2 ``rlt`` (sigmoid) gating.
2. Fused one-kernel ``loop_cd_kernel``: computes LoopCD-Hidden contrast and
   per-(token, stream) RMS matching in a single pass with zero FP32 DRAM
   temporaries.
3. PDL-chained LoRA add kernels (``lora_a_proj_kernel``,
   ``lora_mxfp8_a_proj_kernel``, ``lora_b_add_kernel``,
   ``lora_b_paired_add_kernel``): support FP32 or BF16 LoRA weights with FP32
   register accumulation, paired outputs (``wq_a+wkv``, ``w1+w3``), and direct
   MXFP8 (E4M3 + UE8M0) activation reads so ``shexp.w2`` and ``wo_b`` preserve
   upstream activation/WO-A fusion.

Every entry point provides an exact PyTorch/CPU fallback so host-side tests run
without CUDA or TileLang installed.
"""

# No `from __future__ import annotations`: TileLang reads the prim_func
# annotations eagerly, and the symbolic shape must resolve.
from functools import cache

import torch

try:
    import tilelang
    import tilelang.language as T

    from spark_ds41.tilelang import pdl, prepare

    _HAS_TILELANG = True
except ImportError:  # pragma: no cover - host-side fallback without tilelang/CUDA
    tilelang = None
    T = None
    pdl = None
    prepare = None
    _HAS_TILELANG = False

_ENTRY_EPS = 1e-6
_DUMMY_CACHE = {}


def is_tilelang_available() -> bool:
    """Whether TileLang loop kernels can run on CUDA in this environment."""
    return _HAS_TILELANG and torch.cuda.is_available()


def _dummy_tensor(device: torch.device, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    key = (device, shape, dtype)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.zeros(shape, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = t
    return t


def _w_dtype_str(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "float32"
    if dtype == torch.bfloat16:
        return "bfloat16"
    raise ValueError(f"unsupported LoRA weight dtype {dtype} (expected fp32 or bf16)")


def _out_dtype_str(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float32:
        return "float32"
    raise ValueError(f"unsupported LoRA output dtype {dtype} (expected bf16 or fp32)")


def dequantize_mxfp8(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    rows: int | None = None,
) -> torch.Tensor:
    """Dequantize block-32 MXFP8 ``(xq [Mq, K] E4M3, xsf [Mq, >=K//32] UE8M0)`` to FP32."""
    m = xq.shape[0] if rows is None else int(rows)
    k = xq.shape[1]
    if k % 32 != 0:
        raise ValueError(f"MXFP8 K={k} must be a multiple of 32")
    n_blocks = k // 32
    q = xq[:m].to(torch.float32)
    sf_u8 = xsf[:m, :n_blocks].view(torch.uint8)
    sf_f32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)
    return (q.reshape(m, n_blocks, 32) * sf_f32.unsqueeze(-1)).reshape(m, k)


def _rms_f32(x: torch.Tensor, eps: float = _ENTRY_EPS) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def _workspace_entry_torch(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs_eff: torch.Tensor,
    gm: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    rlt_mode: bool = False,
    h_loop: torch.Tensor | None = None,
    norm_s: torch.Tensor | None = None,
    norm_a: torch.Tensor | None = None,
    a_up: torch.Tensor | None = None,
    ortho_inj: bool = False,
    eps: float = _ENTRY_EPS,
) -> torch.Tensor:
    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms_f32(af, eps)
    rms_sf = _rms_f32(sf, eps)
    ns = sf / rms_sf
    na = af / rms_af
    if norm_s is not None:
        ns = ns * norm_s.to(torch.float32)
    if norm_a is not None:
        na = na * norm_a.to(torch.float32)
    s_hat = ns * (rms_af / _rms_f32(ns, eps))
    s_mixed = (
        torch.einsum("ij,tjd->tid", h_loop.to(torch.float32), s_hat)
        if h_loop is not None
        else s_hat
    )
    pair = torch.cat((ns, na), dim=-1)
    if a_up is not None:
        gate = torch.matmul(pair, a.to(torch.float32))
        up = torch.matmul(pair, a_up.to(torch.float32))
        mid = torch.nn.functional.silu(gate) * up
        delta = torch.matmul(mid, b.to(torch.float32))
    else:
        delta = torch.matmul(torch.matmul(pair, a.to(torch.float32)), b.to(torch.float32))
    if ortho_inj:
        proj_coeff = torch.sum(s_mixed * af, dim=-1, keepdim=True) / (
            torch.sum(af * af, dim=-1, keepdim=True) + eps
        )
        s_term = s_mixed - proj_coeff * af
    else:
        s_term = s_mixed - af
    if rlt_mode:
        alpha = torch.sigmoid(gs_eff.to(torch.float32))
        out = af + alpha * s_term + delta
    else:
        assert gm is not None
        out = af + torch.tanh(gs_eff.to(torch.float32)) * s_term + gm.to(torch.float32) * delta
    return out.to(anchor.dtype)


def _loop_cd_torch(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    eps: float = _ENTRY_EPS,
    *,
    omega_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    if omega_vec is None and omega == 0.0:
        return final
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    if omega_vec is not None:
        w = omega_vec.to(device=mf.device, dtype=torch.float32)
        while w.ndim < mf.ndim:
            w = w.unsqueeze(-1)
        pushed = mf + w * (mf - rf)
    else:
        pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms_f32(mf, eps) / _rms_f32(pushed, eps))
    return out.to(final.dtype)


def _apply_masked_add(
    y: torch.Tensor,
    z: torch.Tensor,
    token_mask: torch.Tensor | None,
) -> None:
    delta = z.to(y.dtype)
    if token_mask is not None:
        m = delta.shape[0]
        mask = token_mask[:m].to(dtype=torch.bool, device=y.device)
        while mask.ndim < delta.ndim:
            mask = mask.unsqueeze(-1)
        delta = torch.where(mask, delta, delta.new_zeros(()))
    y.add_(delta)


def _selective_loop_merge_cd_torch(
    s_curr: torch.Tensor,
    s_first: torch.Tensor,
    s_ref: torch.Tensor,
    pre_curr: torch.Tensor | None,
    pre_first: torch.Tensor | None,
    run_p1: torch.Tensor,
    omega: float,
    eps: float = _ENTRY_EPS,
    *,
    omega_vec: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    tokens = s_curr.shape[0]
    mask = run_p1[:tokens].to(dtype=torch.bool, device=s_curr.device)
    if omega_vec is not None:
        cd_out = _loop_cd_torch(
            s_curr, s_ref, omega, eps, omega_vec=omega_vec[:tokens]
        )
    else:
        cd_out = _loop_cd_torch(s_curr, s_ref, omega, eps) if omega != 0.0 else s_curr
    coda_in = torch.where(mask.view(tokens, 1, 1), cd_out, s_first)
    if pre_curr is None or pre_first is None:
        return coda_in, pre_first if pre_curr is None else pre_curr
    coda_pre = torch.where(mask.view(tokens, 1), pre_curr, pre_first)
    return coda_in, coda_pre


def _lora_add_torch(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    scale: float = 1.0,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    z = torch.matmul(
        torch.matmul(x.to(torch.float32), a.to(torch.float32)),
        b.to(torch.float32),
    )
    if scale != 1.0:
        z = z * float(scale)
    _apply_masked_add(y, z, token_mask)
    return y


def _lora_paired_add_torch(
    x: torch.Tensor,
    a_cat: torch.Tensor,
    split_r: int,
    b0: torch.Tensor,
    b1: torch.Tensor,
    y: torch.Tensor,
    n0: int,
    scale0: float = 1.0,
    scale1: float = 1.0,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    mid = torch.matmul(x.to(torch.float32), a_cat.to(torch.float32))
    z0 = torch.matmul(mid[..., :split_r], b0.to(torch.float32))
    z1 = torch.matmul(mid[..., split_r:], b1.to(torch.float32))
    if scale0 != 1.0:
        z0 = z0 * float(scale0)
    if scale1 != 1.0:
        z1 = z1 * float(scale1)
    _apply_masked_add(y[..., :n0], z0, token_mask)
    _apply_masked_add(y[..., n0:], z1, token_mask)
    return y


def _lora_mxfp8_add_torch(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    scale: float = 1.0,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    m = y.shape[0] if rows is None else int(rows)
    x_f32 = dequantize_mxfp8(xq, xsf, rows=m)
    z = torch.matmul(
        torch.matmul(x_f32, a.to(torch.float32)),
        b.to(torch.float32),
    )
    if scale != 1.0:
        z = z * float(scale)
    _apply_masked_add(y[:m], z, token_mask)
    return y


def _lora_mxfp8_paired_add_torch(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a_cat: torch.Tensor,
    split_r: int,
    b0: torch.Tensor,
    b1: torch.Tensor,
    y: torch.Tensor,
    n0: int,
    scale0: float = 1.0,
    scale1: float = 1.0,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    m = y.shape[0] if rows is None else int(rows)
    x_f32 = dequantize_mxfp8(xq, xsf, rows=m)
    mid = torch.matmul(x_f32, a_cat.to(torch.float32))
    z0 = torch.matmul(mid[..., :split_r], b0.to(torch.float32))
    z1 = torch.matmul(mid[..., split_r:], b1.to(torch.float32))
    if scale0 != 1.0:
        z0 = z0 * float(scale0)
    if scale1 != 1.0:
        z1 = z1 * float(scale1)
    _apply_masked_add(y[:m, :n0], z0, token_mask)
    _apply_masked_add(y[:m, n0:], z1, token_mask)
    return y


def _bora_add_torch(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    b_out, b_in, r = sigma.shape
    x_2d = x.reshape(-1, a.shape[0]).to(torch.float32)
    m = x_2d.shape[0]
    in_blk = a.shape[0] // b_in
    out_blk = b.shape[1] // b_out
    xb = x_2d.reshape(m, b_in, in_blk)
    ab = a.to(torch.float32).reshape(b_in, in_blk, r)
    bb = b.to(torch.float32).reshape(r, b_out, out_blk).permute(1, 0, 2)
    h = torch.einsum("tju,juk->tjk", xb, ab)
    z = torch.einsum("ijk,tjk->tik", sigma.to(torch.float32), h)
    out = torch.einsum("tik,ikv->tiv", z, bb).reshape(m, b_out * out_blk)
    if scale != 1.0:
        out = out * float(scale)
    _apply_masked_add(y.reshape(m, b_out * out_blk), out, token_mask)
    return y


def _bora_mxfp8_add_torch(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    m = y.shape[0] if rows is None else int(rows)
    x_f32 = dequantize_mxfp8(xq, xsf, rows=m)
    _bora_add_torch(
        x_f32,
        a,
        b,
        sigma,
        y[:m],
        scale=scale,
        token_mask=token_mask,
    )
    return y


def _loop_swiglu_add_torch(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    y: torch.Tensor,
    *,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    xf = x.reshape(-1, w_gate.shape[0]).to(torch.float32)
    gate = torch.matmul(xf, w_gate.to(torch.float32))
    up = torch.matmul(xf, w_up.to(torch.float32))
    mid = torch.nn.functional.silu(gate) * up
    out = torch.matmul(mid, w_down.to(torch.float32))
    _apply_masked_add(y.reshape(xf.shape[0], w_down.shape[1]), out, token_mask)
    return y


if _HAS_TILELANG:

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def entry_proj_a_kernel(
        hc: int,
        hidden: int,
        rank: int,
        has_norm_s: bool = False,
        has_norm_a: bool = False,
        eps: float = _ENTRY_EPS,
        block_r: int = 16,
        threads: int = 128,
    ):
        """WorkspaceEntry stage 1: per-(token, stream) RMS stats + ``[ns, na] @ A``.

        Eliminates the ``[T, hc, 2*D]`` FP32 concatenation buffer by computing
        ``ns`` and ``na`` in registers on the fly while streaming ``A`` with
        coalesced ``block_r``-wide loads.
        """
        assert threads % 32 == 0 and threads % block_r == 0
        warps = threads // 32
        k_workers = threads // block_r
        r_tiles = tilelang.cdiv(rank, block_r)
        norm_s_len = hidden if has_norm_s else 1
        norm_a_len = hidden if has_norm_a else 1
        tokens = T.dynamic("tokens")

        @T.prim_func
        def entry_proj_a(
            anchor: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s: T.Tensor((tokens, hc, hidden), T.bfloat16),
            A: T.Tensor((2 * hidden, rank), T.float32),
            norm_s: T.Tensor((norm_s_len,), T.float32),
            norm_a: T.Tensor((norm_a_len,), T.float32),
            mid: T.Tensor((tokens, hc, rank), T.float32),
            stats: T.Tensor((tokens, hc, 2), T.float32),
        ):
            with T.Kernel(r_tiles, tokens * hc, threads=threads) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                t = by // hc
                h = by % hc
                r0 = bx * block_r
                lane_r = tx % block_r
                k_worker = tx // block_r
                r_idx = r0 + lane_r

                warp_a2 = T.alloc_shared((warps,), T.float32)
                warp_s2 = T.alloc_shared((warps,), T.float32)
                warp_ns2 = T.alloc_shared((warps,), T.float32)
                s_scalars = T.alloc_shared((3,), T.float32)
                partial_r = T.alloc_shared((k_workers, block_r), T.float32)

                sa2 = T.alloc_var(T.float32, init=0.0)
                ss2 = T.alloc_var(T.float32, init=0.0)
                sns2 = T.alloc_var(T.float32, init=0.0)
                tot_a2 = T.alloc_var(T.float32, init=0.0)
                tot_s2 = T.alloc_var(T.float32, init=0.0)
                tot_ns2 = T.alloc_var(T.float32, init=0.0)
                acc = T.alloc_var(T.float32, init=0.0)

                for step in T.serial(T.ceildiv(hidden, threads)):
                    d = step * threads + tx
                    if d < hidden:
                        av = T.Cast(T.float32, anchor[t, h, d])
                        sv = T.Cast(T.float32, s[t, h, d])
                        sa2 = T.fma(av, av, sa2)
                        ss2 = T.fma(sv, sv, ss2)

                sa2 = T.warp_reduce_sum(sa2)
                ss2 = T.warp_reduce_sum(ss2)
                if tx % 32 == 0:
                    warp_a2[tx // 32] = sa2
                    warp_s2[tx // 32] = ss2
                T.sync_threads()

                if tx == 0:
                    for w in T.serial(warps):
                        tot_a2 = tot_a2 + warp_a2[w]
                        tot_s2 = tot_s2 + warp_s2[w]
                    rms_a = T.sqrt(tot_a2 / T.float32(hidden) + T.float32(eps))
                    rms_s = T.sqrt(tot_s2 / T.float32(hidden) + T.float32(eps))
                    inv_rms_a = T.float32(1.0) / rms_a
                    inv_rms_s = T.float32(1.0) / rms_s
                    s_scalars[0] = inv_rms_a
                    s_scalars[1] = inv_rms_s
                    if not has_norm_s:
                        rms_ns = T.sqrt(
                            (tot_s2 * inv_rms_s * inv_rms_s) / T.float32(hidden)
                            + T.float32(eps)
                        )
                        s_scalars[2] = rms_a / rms_ns
                    else:
                        s_scalars[2] = rms_a
                T.sync_threads()

                if has_norm_s:
                    inv_s = s_scalars[1]
                    for step in T.serial(T.ceildiv(hidden, threads)):
                        d = step * threads + tx
                        if d < hidden:
                            nsv = T.Cast(T.float32, s[t, h, d]) * inv_s * norm_s[d]
                            sns2 = T.fma(nsv, nsv, sns2)
                    sns2 = T.warp_reduce_sum(sns2)
                    if tx % 32 == 0:
                        warp_ns2[tx // 32] = sns2
                    T.sync_threads()
                    if tx == 0:
                        for w in T.serial(warps):
                            tot_ns2 = tot_ns2 + warp_ns2[w]
                        rms_ns = T.sqrt(
                            tot_ns2 / T.float32(hidden) + T.float32(eps)
                        )
                        s_scalars[2] = s_scalars[2] / rms_ns
                    T.sync_threads()

                if bx == 0 and tx == 0:
                    stats[t, h, 0] = s_scalars[1]
                    stats[t, h, 1] = s_scalars[2]

                inv_rms_a_reg = s_scalars[0]
                inv_rms_s_reg = s_scalars[1]

                for step in T.serial(T.ceildiv(hidden, k_workers)):
                    d = step * k_workers + k_worker
                    if d < hidden and r_idx < rank:
                        ns_val = T.Cast(T.float32, s[t, h, d]) * inv_rms_s_reg
                        if has_norm_s:
                            ns_val = ns_val * norm_s[d]
                        na_val = T.Cast(T.float32, anchor[t, h, d]) * inv_rms_a_reg
                        if has_norm_a:
                            na_val = na_val * norm_a[d]
                        acc = T.fma(ns_val, A[d, r_idx], acc)
                        acc = T.fma(na_val, A[hidden + d, r_idx], acc)

                partial_r[k_worker, lane_r] = acc
                T.sync_threads()

                if k_worker == 0 and r_idx < rank:
                    r_sum = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(k_workers):
                        r_sum = r_sum + partial_r[w, lane_r]
                    mid[t, h, r_idx] = r_sum

        return entry_proj_a

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def entry_blend_b_kernel(
        hc: int,
        hidden: int,
        rank: int,
        rlt_mode: bool = False,
        has_h_loop: bool = False,
        has_norm_s: bool = False,
        threads: int = 128,
    ):
        """WorkspaceEntry stage 2: ``mid @ B`` + optional Birkhoff ``H_loop`` + blend.

        Processes all ``hc`` streams for column ``d = bx * threads + tx`` in
        registers so ``H_loop`` stream mixing adds zero global memory traffic.
        """
        gm_hc = 1 if rlt_mode else hc
        gm_d = 1 if rlt_mode else hidden
        h_dim = hc if has_h_loop else 1
        norm_s_len = hidden if has_norm_s else 1
        tokens = T.dynamic("tokens")

        @T.prim_func
        def entry_blend_b(
            anchor: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s: T.Tensor((tokens, hc, hidden), T.bfloat16),
            mid: T.Tensor((tokens, hc, rank), T.float32),
            stats: T.Tensor((tokens, hc, 2), T.float32),
            B: T.Tensor((rank, hidden), T.float32),
            gs_eff: T.Tensor((hc, hidden), T.float32),
            gm: T.Tensor((gm_hc, gm_d), T.float32),
            h_loop: T.Tensor((h_dim, h_dim), T.float32),
            norm_s: T.Tensor((norm_s_len,), T.float32),
            out: T.Tensor((tokens, hc, hidden), T.bfloat16),
        ):
            with T.Kernel(T.ceildiv(hidden, threads), tokens, threads=threads) as (
                bx,
                t,
            ):
                pdl.chain()
                tx = T.get_thread_binding()
                col = bx * threads + tx

                mid_s = T.alloc_shared((hc, rank), T.float32)
                st_s = T.alloc_shared((hc, 2), T.float32)
                h_s = T.alloc_shared((h_dim, h_dim), T.float32)

                total_mid = hc * rank
                for step in T.serial(T.ceildiv(total_mid, threads)):
                    idx = step * threads + tx
                    if idx < total_mid:
                        mid_s[idx // rank, idx % rank] = mid[
                            t, idx // rank, idx % rank
                        ]
                if tx < hc * 2:
                    st_s[tx // 2, tx % 2] = stats[t, tx // 2, tx % 2]
                if has_h_loop and tx < hc * hc:
                    h_s[tx // hc, tx % hc] = h_loop[tx // hc, tx % hc]
                T.sync_threads()

                delta = T.alloc_local((hc,), T.float32)
                af = T.alloc_local((hc,), T.float32)
                s_hat = T.alloc_local((hc,), T.float32)
                s_mixed = T.alloc_local((hc,), T.float32)

                if col < hidden:
                    for h in T.unroll(hc):
                        delta[h] = T.float32(0.0)
                    for k in T.serial(rank):
                        b_val = B[k, col]
                        for h in T.unroll(hc):
                            delta[h] = T.fma(mid_s[h, k], b_val, delta[h])

                    ns_w = T.alloc_var(T.float32, init=1.0)
                    if has_norm_s:
                        ns_w = norm_s[col]

                    for h in T.unroll(hc):
                        af[h] = T.Cast(T.float32, anchor[t, h, col])
                        sf_h = T.Cast(T.float32, s[t, h, col])
                        ns_h = sf_h * st_s[h, 0]
                        if has_norm_s:
                            ns_h = ns_h * ns_w
                        s_hat[h] = ns_h * st_s[h, 1]

                    if has_h_loop:
                        for i in T.unroll(hc):
                            m_acc = T.alloc_var(T.float32, init=0.0)
                            for j in T.unroll(hc):
                                m_acc = T.fma(h_s[i, j], s_hat[j], m_acc)
                            s_mixed[i] = m_acc
                    else:
                        for i in T.unroll(hc):
                            s_mixed[i] = s_hat[i]

                    for h in T.unroll(hc):
                        g = gs_eff[h, col]
                        if rlt_mode:
                            alpha = T.float32(1.0) / (
                                T.float32(1.0) + T.exp(-g)
                            )
                            val = af[h] + alpha * (s_mixed[h] - af[h]) + delta[h]
                        else:
                            abs_g = T.abs(g)
                            e2 = T.exp(T.float32(-2.0) * abs_g)
                            mag = (T.float32(1.0) - e2) / (T.float32(1.0) + e2)
                            alpha = T.if_then_else(
                                abs_g < T.float32(1e-4),
                                g,
                                T.if_then_else(g >= T.float32(0.0), mag, -mag),
                            )
                            val = (
                                af[h]
                                + alpha * (s_mixed[h] - af[h])
                                + gm[h, col] * delta[h]
                            )
                        out[t, h, col] = T.Cast(T.bfloat16, val)

        return entry_blend_b

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def loop_cd_kernel(
        hidden: int,
        eps: float = _ENTRY_EPS,
        threads: int = 320,
        vec: int = 8,
    ):
        """Single-pass PDL LoopCD-Hidden contrast + per-(token, stream) RMS match."""
        assert hidden % vec == 0 and threads % 32 == 0
        warps = threads // 32
        chunks = tilelang.cdiv(hidden, threads * vec)
        rows = T.dynamic("rows")

        @T.prim_func
        def loop_cd_fused(
            final: T.Tensor((rows, hidden), T.bfloat16),
            ref: T.Tensor((rows, hidden), T.bfloat16),
            out: T.Tensor((rows, hidden), T.bfloat16),
            omega: T.float32,
        ):
            with T.Kernel(rows, threads=threads) as row:
                pdl.chain()
                tx = T.get_thread_binding()
                fv = T.alloc_local((vec,), T.bfloat16)
                rv = T.alloc_local((vec,), T.bfloat16)
                pv = T.alloc_local((chunks * vec,), T.float32)
                ov = T.alloc_local((vec,), T.bfloat16)
                warp_f = T.alloc_shared((warps,), T.float32)
                warp_p = T.alloc_shared((warps,), T.float32)
                scale_s = T.alloc_shared((1,), T.float32)

                sum_f = T.alloc_var(T.float32, init=0.0)
                sum_p = T.alloc_var(T.float32, init=0.0)

                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.vectorized(vec):
                            fv[v] = final[row, base + v]
                            rv[v] = ref[row, base + v]
                        for v in T.unroll(vec):
                            mf = T.Cast(T.float32, fv[v])
                            rf = T.Cast(T.float32, rv[v])
                            pushed = mf + omega * (mf - rf)
                            pv[c * vec + v] = pushed
                            sum_f = T.fma(mf, mf, sum_f)
                            sum_p = T.fma(pushed, pushed, sum_p)

                sum_f = T.warp_reduce_sum(sum_f)
                sum_p = T.warp_reduce_sum(sum_p)
                if tx % 32 == 0:
                    warp_f[tx // 32] = sum_f
                    warp_p[tx // 32] = sum_p
                T.sync_threads()

                if tx == 0:
                    tot_f = T.alloc_var(T.float32, init=0.0)
                    tot_p = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(warps):
                        tot_f = tot_f + warp_f[w]
                        tot_p = tot_p + warp_p[w]
                    scale_s[0] = T.sqrt(
                        tot_f / T.float32(hidden) + T.float32(eps)
                    ) * T.rsqrt(tot_p / T.float32(hidden) + T.float32(eps))
                T.sync_threads()

                sc = scale_s[0]
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.unroll(vec):
                            ov[v] = T.Cast(T.bfloat16, pv[c * vec + v] * sc)
                        for v in T.vectorized(vec):
                            out[row, base + v] = ov[v]

        return loop_cd_fused

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def selective_loop_merge_cd_kernel(
        hc: int,
        hidden: int,
        has_pre: bool = True,
        eps: float = _ENTRY_EPS,
        threads: int = 320,
        vec: int = 8,
    ):
        """Fused 1-kernel PDL selective Pass-0/Pass-1 merge + LoopCD-Hidden.

        For ``run_p1[t] == 0`` (halted): copies ``s_first[t]`` and ``pre_first[t]``
        bit-identically. For ``run_p1[t] != 0`` (looped): computes LoopCD contrast
        (or copies ``s_curr[t]`` when ``omega == 0``) and ``pre_curr[t]``.
        """
        assert hidden % vec == 0 and threads % 32 == 0
        warps = threads // 32
        chunks = tilelang.cdiv(hidden, threads * vec)
        tokens = T.dynamic("tokens")
        pre_t = tokens if has_pre else 1
        pre_hc = hc if has_pre else 1

        @T.prim_func
        def selective_loop_merge_cd_prim(
            s_curr: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s_first: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s_ref: T.Tensor((tokens, hc, hidden), T.bfloat16),
            pre_curr: T.Tensor((pre_t, pre_hc), T.float32),
            pre_first: T.Tensor((pre_t, pre_hc), T.float32),
            run_p1: T.Tensor((tokens,), T.uint8),
            out: T.Tensor((tokens, hc, hidden), T.bfloat16),
            pre_out: T.Tensor((pre_t, pre_hc), T.float32),
            omega: T.float32,
        ):
            with T.Kernel(tokens * hc, threads=threads) as row:
                pdl.chain()
                tx = T.get_thread_binding()
                t = row // hc
                h = row % hc

                fv = T.alloc_local((vec,), T.bfloat16)
                rv = T.alloc_local((vec,), T.bfloat16)
                pv = T.alloc_local((chunks * vec,), T.float32)
                ov = T.alloc_local((vec,), T.bfloat16)
                warp_f = T.alloc_shared((warps,), T.float32)
                warp_p = T.alloc_shared((warps,), T.float32)
                scale_s = T.alloc_shared((1,), T.float32)

                if run_p1[t] == T.uint8(0):
                    for c in T.unroll(chunks):
                        base = (c * threads + tx) * vec
                        if base < hidden:
                            for v in T.vectorized(vec):
                                fv[v] = s_first[t, h, base + v]
                            for v in T.vectorized(vec):
                                out[t, h, base + v] = fv[v]
                    if has_pre and h == 0 and tx < hc:
                        pre_out[t, tx] = pre_first[t, tx]
                    T.thread_return()

                if has_pre and h == 0 and tx < hc:
                    pre_out[t, tx] = pre_curr[t, tx]

                if omega == T.float32(0.0):
                    for c in T.unroll(chunks):
                        base = (c * threads + tx) * vec
                        if base < hidden:
                            for v in T.vectorized(vec):
                                fv[v] = s_curr[t, h, base + v]
                            for v in T.vectorized(vec):
                                out[t, h, base + v] = fv[v]
                    T.thread_return()

                sum_f = T.alloc_var(T.float32, init=0.0)
                sum_p = T.alloc_var(T.float32, init=0.0)
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.vectorized(vec):
                            fv[v] = s_curr[t, h, base + v]
                            rv[v] = s_ref[t, h, base + v]
                        for v in T.unroll(vec):
                            mf = T.Cast(T.float32, fv[v])
                            rf = T.Cast(T.float32, rv[v])
                            pushed = mf + omega * (mf - rf)
                            pv[c * vec + v] = pushed
                            sum_f = T.fma(mf, mf, sum_f)
                            sum_p = T.fma(pushed, pushed, sum_p)

                sum_f = T.warp_reduce_sum(sum_f)
                sum_p = T.warp_reduce_sum(sum_p)
                if tx % 32 == 0:
                    warp_f[tx // 32] = sum_f
                    warp_p[tx // 32] = sum_p
                T.sync_threads()

                if tx == 0:
                    tot_f = T.alloc_var(T.float32, init=0.0)
                    tot_p = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(warps):
                        tot_f = tot_f + warp_f[w]
                        tot_p = tot_p + warp_p[w]
                    scale_s[0] = T.sqrt(
                        tot_f / T.float32(hidden) + T.float32(eps)
                    ) * T.rsqrt(tot_p / T.float32(hidden) + T.float32(eps))
                T.sync_threads()

                sc = scale_s[0]
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.unroll(vec):
                            ov[v] = T.Cast(T.bfloat16, pv[c * vec + v] * sc)
                        for v in T.vectorized(vec):
                            out[t, h, base + v] = ov[v]

        return selective_loop_merge_cd_prim

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def lora_a_proj_kernel(
        k: int,
        r: int,
        w_dtype: str = "float32",
        block_m: int = 4,
        block_r: int = 16,
        threads: int = 128,
    ):
        """PDL-chained ``mid[M, r] = fp32(X[M, k]) @ fp32(A[k, r])``."""
        assert threads % block_r == 0
        k_workers = threads // block_r
        M, x_stride = T.dynamic("M, x_stride")

        @T.prim_func
        def lora_a_proj(
            X: T.StridedTensor((M, k), (x_stride, 1), T.bfloat16),
            A: T.Tensor((k, r), w_dtype),
            mid: T.Tensor((M, r), T.float32),
        ):
            with T.Kernel(
                T.ceildiv(r, block_r), T.ceildiv(M, block_m), threads=threads
            ) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                lane_r = tx % block_r
                k_worker = tx // block_r
                r_idx = bx * block_r + lane_r
                acc = T.alloc_local((block_m,), T.float32)
                partial = T.alloc_shared((k_workers, block_m, block_r), T.float32)
                for bm in T.unroll(block_m):
                    acc[bm] = T.float32(0.0)
                for step in T.serial(T.ceildiv(k, k_workers)):
                    k_idx = step * k_workers + k_worker
                    if k_idx < k and r_idx < r:
                        a_val = T.Cast(T.float32, A[k_idx, r_idx])
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            if m_idx < M:
                                acc[bm] = T.fma(
                                    T.Cast(T.float32, X[m_idx, k_idx]), a_val, acc[bm]
                                )
                for bm in T.unroll(block_m):
                    partial[k_worker, bm, lane_r] = acc[bm]
                T.sync_threads()
                if k_worker == 0 and r_idx < r:
                    for bm in T.unroll(block_m):
                        m_idx = by * block_m + bm
                        if m_idx < M:
                            total = T.alloc_var(T.float32, init=0.0)
                            for w in T.serial(k_workers):
                                total = total + partial[w, bm, lane_r]
                            mid[m_idx, r_idx] = total

        return lora_a_proj

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def lora_mxfp8_a_proj_kernel(
        k: int,
        r: int,
        w_dtype: str = "float32",
        block_m: int = 4,
        block_r: int = 16,
        threads: int = 128,
    ):
        """PDL-chained ``mid[M, r] = dequant_mxfp8(Xq, Xsf) @ fp32(A[k, r])``.

        Reads E4M3 ``Xq`` and UE8M0 ``Xsf`` directly in registers so ``shexp.w2``
        and ``wo_b`` preserve upstream fused MXFP8 casts without BF16 round-trips.
        """
        assert k % 32 == 0 and threads % block_r == 0
        k_workers = threads // block_r
        M, Mq, sf_width = T.dynamic("M, Mq, sf_width")

        @T.prim_func
        def lora_mxfp8_a_proj(
            Xq: T.Tensor((Mq, k), T.float8_e4m3fn),
            Xsf: T.Tensor((Mq, sf_width), T.uint8),
            A: T.Tensor((k, r), w_dtype),
            mid: T.Tensor((M, r), T.float32),
        ):
            with T.Kernel(
                T.ceildiv(r, block_r), T.ceildiv(M, block_m), threads=threads
            ) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                lane_r = tx % block_r
                k_worker = tx // block_r
                r_idx = bx * block_r + lane_r
                acc = T.alloc_local((block_m,), T.float32)
                partial = T.alloc_shared((k_workers, block_m, block_r), T.float32)
                for bm in T.unroll(block_m):
                    acc[bm] = T.float32(0.0)
                for step in T.serial(T.ceildiv(k, k_workers)):
                    k_idx = step * k_workers + k_worker
                    if k_idx < k and r_idx < r:
                        sf_col = k_idx // 32
                        a_val = T.Cast(T.float32, A[k_idx, r_idx])
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            if m_idx < M:
                                sf_u32 = T.shift_left(
                                    T.Cast(T.uint32, Xsf[m_idx, sf_col]), 23
                                )
                                sf_f32 = T.reinterpret(sf_u32, T.float32)
                                x_val = T.Cast(T.float32, Xq[m_idx, k_idx]) * sf_f32
                                acc[bm] = T.fma(x_val, a_val, acc[bm])
                for bm in T.unroll(block_m):
                    partial[k_worker, bm, lane_r] = acc[bm]
                T.sync_threads()
                if k_worker == 0 and r_idx < r:
                    for bm in T.unroll(block_m):
                        m_idx = by * block_m + bm
                        if m_idx < M:
                            total = T.alloc_var(T.float32, init=0.0)
                            for w in T.serial(k_workers):
                                total = total + partial[w, bm, lane_r]
                            mid[m_idx, r_idx] = total

        return lora_mxfp8_a_proj

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def lora_b_add_kernel(
        n: int,
        r: int,
        w_dtype: str = "float32",
        out_dtype: str = "bfloat16",
        has_mask: bool = False,
        block_m: int = 4,
        threads: int = 128,
    ):
        """PDL-chained ``Y[M, n] += cast_out(scale * (mid[M, r] @ fp32(B[r, n])))``.

        With ``has_mask=True``, skips halted tokens (``mask[m] == 0``) and early-exits
        entirely halted tiles with zero ``B`` loads.
        """
        M, y_stride = T.dynamic("M, y_stride")

        @T.macro
        def body(mid, B, Y, scale, mask):
            with T.Kernel(
                T.ceildiv(n, threads), T.ceildiv(M, block_m), threads=threads
            ) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                col = bx * threads + tx
                mid_s = T.alloc_shared((block_m, r), T.float32)
                mask_s = T.alloc_shared((block_m,), T.uint8)
                any_active = T.alloc_shared((1,), T.int32)
                acc = T.alloc_local((block_m,), T.float32)

                if has_mask:
                    if tx == 0:
                        flag = T.alloc_var(T.int32, init=0)
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            mv = T.if_then_else(
                                m_idx < M, mask[m_idx], T.uint8(0)
                            )
                            mask_s[bm] = mv
                            if mv != T.uint8(0):
                                flag = T.int32(1)
                        any_active[0] = flag
                    T.sync_threads()
                    if any_active[0] == T.int32(0):
                        T.thread_return()

                total_mid = block_m * r
                for step in T.serial(T.ceildiv(total_mid, threads)):
                    idx = step * threads + tx
                    if idx < total_mid:
                        bm = idx // r
                        rk = idx % r
                        m_idx = by * block_m + bm
                        mid_s[bm, rk] = T.if_then_else(
                            m_idx < M, mid[m_idx, rk], T.float32(0.0)
                        )
                T.sync_threads()

                if col < n:
                    for bm in T.unroll(block_m):
                        acc[bm] = T.float32(0.0)
                    for rk in T.serial(r):
                        b_val = T.Cast(T.float32, B[rk, col])
                        for bm in T.unroll(block_m):
                            acc[bm] = T.fma(mid_s[bm, rk], b_val, acc[bm])
                    for bm in T.unroll(block_m):
                        m_idx = by * block_m + bm
                        if m_idx < M and (
                            (not has_mask) or mask_s[bm] != T.uint8(0)
                        ):
                            if out_dtype == "bfloat16":
                                delta = T.Cast(T.bfloat16, acc[bm] * scale)
                                Y[m_idx, col] = T.Cast(
                                    T.bfloat16,
                                    T.Cast(T.float32, Y[m_idx, col])
                                    + T.Cast(T.float32, delta),
                                )
                            else:
                                Y[m_idx, col] = Y[m_idx, col] + acc[bm] * scale

        if has_mask:

            @T.prim_func
            def lora_b_add(
                mid: T.Tensor((M, r), T.float32),
                B: T.Tensor((r, n), w_dtype),
                Y: T.StridedTensor((M, n), (y_stride, 1), out_dtype),
                scale: T.float32,
                mask: T.Tensor((M,), T.uint8),
            ):
                body(mid, B, Y, scale, mask)

            return lora_b_add

        @T.prim_func
        def lora_b_add(
            mid: T.Tensor((M, r), T.float32),
            B: T.Tensor((r, n), w_dtype),
            Y: T.StridedTensor((M, n), (y_stride, 1), out_dtype),
            scale: T.float32,
        ):
            body(mid, B, Y, scale, None)

        return lora_b_add

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def lora_b_paired_add_kernel(
        n0: int,
        n1: int,
        r0: int,
        r1: int,
        w_dtype: str = "float32",
        out_dtype: str = "bfloat16",
        has_mask: bool = False,
        block_m: int = 4,
        threads: int = 128,
    ):
        """PDL-chained paired B add into ``Y[:, :n0]`` and ``Y[:, n0:n0+n1]``."""
        tiles0 = tilelang.cdiv(n0, threads)
        tiles1 = tilelang.cdiv(n1, threads)
        r_total = r0 + r1
        M, y_stride = T.dynamic("M, y_stride")

        @T.macro
        def body(mid, B0, B1, Y, scale0, scale1, mask):
            with T.Kernel(
                tiles0 + tiles1, T.ceildiv(M, block_m), threads=threads
            ) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                mid_s = T.alloc_shared((block_m, r_total), T.float32)
                mask_s = T.alloc_shared((block_m,), T.uint8)
                any_active = T.alloc_shared((1,), T.int32)
                acc = T.alloc_local((block_m,), T.float32)

                if has_mask:
                    if tx == 0:
                        flag = T.alloc_var(T.int32, init=0)
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            mv = T.if_then_else(
                                m_idx < M, mask[m_idx], T.uint8(0)
                            )
                            mask_s[bm] = mv
                            if mv != T.uint8(0):
                                flag = T.int32(1)
                        any_active[0] = flag
                    T.sync_threads()
                    if any_active[0] == T.int32(0):
                        T.thread_return()

                total_mid = block_m * r_total
                for step in T.serial(T.ceildiv(total_mid, threads)):
                    idx = step * threads + tx
                    if idx < total_mid:
                        bm = idx // r_total
                        rk = idx % r_total
                        m_idx = by * block_m + bm
                        mid_s[bm, rk] = T.if_then_else(
                            m_idx < M, mid[m_idx, rk], T.float32(0.0)
                        )
                T.sync_threads()

                if bx < tiles0:
                    col = bx * threads + tx
                    if col < n0:
                        for bm in T.unroll(block_m):
                            acc[bm] = T.float32(0.0)
                        for rk in T.serial(r0):
                            b_val = T.Cast(T.float32, B0[rk, col])
                            for bm in T.unroll(block_m):
                                acc[bm] = T.fma(mid_s[bm, rk], b_val, acc[bm])
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            if m_idx < M and (
                                (not has_mask) or mask_s[bm] != T.uint8(0)
                            ):
                                if out_dtype == "bfloat16":
                                    delta = T.Cast(T.bfloat16, acc[bm] * scale0)
                                    Y[m_idx, col] = T.Cast(
                                        T.bfloat16,
                                        T.Cast(T.float32, Y[m_idx, col])
                                        + T.Cast(T.float32, delta),
                                    )
                                else:
                                    Y[m_idx, col] = Y[m_idx, col] + acc[bm] * scale0
                else:
                    col1 = (bx - tiles0) * threads + tx
                    if col1 < n1:
                        for bm in T.unroll(block_m):
                            acc[bm] = T.float32(0.0)
                        for rk in T.serial(r1):
                            b_val = T.Cast(T.float32, B1[rk, col1])
                            for bm in T.unroll(block_m):
                                acc[bm] = T.fma(mid_s[bm, r0 + rk], b_val, acc[bm])
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            if m_idx < M and (
                                (not has_mask) or mask_s[bm] != T.uint8(0)
                            ):
                                if out_dtype == "bfloat16":
                                    delta = T.Cast(T.bfloat16, acc[bm] * scale1)
                                    Y[m_idx, n0 + col1] = T.Cast(
                                        T.bfloat16,
                                        T.Cast(T.float32, Y[m_idx, n0 + col1])
                                        + T.Cast(T.float32, delta),
                                    )
                                else:
                                    Y[m_idx, n0 + col1] = (
                                        Y[m_idx, n0 + col1] + acc[bm] * scale1
                                    )

        if has_mask:

            @T.prim_func
            def lora_b_paired_add(
                mid: T.Tensor((M, r_total), T.float32),
                B0: T.Tensor((r0, n0), w_dtype),
                B1: T.Tensor((r1, n1), w_dtype),
                Y: T.StridedTensor((M, n0 + n1), (y_stride, 1), out_dtype),
                scale0: T.float32,
                scale1: T.float32,
                mask: T.Tensor((M,), T.uint8),
            ):
                body(mid, B0, B1, Y, scale0, scale1, mask)

            return lora_b_paired_add

        @T.prim_func
        def lora_b_paired_add(
            mid: T.Tensor((M, r_total), T.float32),
            B0: T.Tensor((r0, n0), w_dtype),
            B1: T.Tensor((r1, n1), w_dtype),
            Y: T.StridedTensor((M, n0 + n1), (y_stride, 1), out_dtype),
            scale0: T.float32,
            scale1: T.float32,
        ):
            body(mid, B0, B1, Y, scale0, scale1, None)

        return lora_b_paired_add

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def entry_swiglu_proj_a_kernel(
        hc: int,
        hidden: int,
        rank: int,
        has_norm_s: bool = False,
        has_norm_a: bool = False,
        eps: float = _ENTRY_EPS,
        block_r: int = 16,
        threads: int = 128,
    ):
        """WorkspaceEntryV2 stage 1 (SwiGLU): RMS stats + ``silu([ns,na]@A) * ([ns,na]@A_up)``."""
        assert threads % 32 == 0 and threads % block_r == 0
        warps = threads // 32
        k_workers = threads // block_r
        r_tiles = tilelang.cdiv(rank, block_r)
        norm_s_len = hidden if has_norm_s else 1
        norm_a_len = hidden if has_norm_a else 1
        tokens = T.dynamic("tokens")

        @T.prim_func
        def entry_swiglu_proj_a(
            anchor: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s: T.Tensor((tokens, hc, hidden), T.bfloat16),
            A: T.Tensor((2 * hidden, rank), T.float32),
            A_up: T.Tensor((2 * hidden, rank), T.float32),
            norm_s: T.Tensor((norm_s_len,), T.float32),
            norm_a: T.Tensor((norm_a_len,), T.float32),
            mid: T.Tensor((tokens, hc, rank), T.float32),
            stats: T.Tensor((tokens, hc, 2), T.float32),
        ):
            with T.Kernel(r_tiles, tokens * hc, threads=threads) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                t = by // hc
                h = by % hc
                r0 = bx * block_r
                lane_r = tx % block_r
                k_worker = tx // block_r
                r_idx = r0 + lane_r

                warp_a2 = T.alloc_shared((warps,), T.float32)
                warp_s2 = T.alloc_shared((warps,), T.float32)
                warp_ns2 = T.alloc_shared((warps,), T.float32)
                s_scalars = T.alloc_shared((3,), T.float32)
                partial_g = T.alloc_shared((k_workers, block_r), T.float32)
                partial_u = T.alloc_shared((k_workers, block_r), T.float32)

                sa2 = T.alloc_var(T.float32, init=0.0)
                ss2 = T.alloc_var(T.float32, init=0.0)
                sns2 = T.alloc_var(T.float32, init=0.0)
                tot_a2 = T.alloc_var(T.float32, init=0.0)
                tot_s2 = T.alloc_var(T.float32, init=0.0)
                tot_ns2 = T.alloc_var(T.float32, init=0.0)
                acc_g = T.alloc_var(T.float32, init=0.0)
                acc_u = T.alloc_var(T.float32, init=0.0)

                for step in T.serial(T.ceildiv(hidden, threads)):
                    d = step * threads + tx
                    if d < hidden:
                        av = T.Cast(T.float32, anchor[t, h, d])
                        sv = T.Cast(T.float32, s[t, h, d])
                        sa2 = T.fma(av, av, sa2)
                        ss2 = T.fma(sv, sv, ss2)

                sa2 = T.warp_reduce_sum(sa2)
                ss2 = T.warp_reduce_sum(ss2)
                if tx % 32 == 0:
                    warp_a2[tx // 32] = sa2
                    warp_s2[tx // 32] = ss2
                T.sync_threads()

                if tx == 0:
                    for w in T.serial(warps):
                        tot_a2 = tot_a2 + warp_a2[w]
                        tot_s2 = tot_s2 + warp_s2[w]
                    rms_a = T.sqrt(tot_a2 / T.float32(hidden) + T.float32(eps))
                    rms_s = T.sqrt(tot_s2 / T.float32(hidden) + T.float32(eps))
                    inv_rms_a = T.float32(1.0) / rms_a
                    inv_rms_s = T.float32(1.0) / rms_s
                    s_scalars[0] = inv_rms_a
                    s_scalars[1] = inv_rms_s
                    if not has_norm_s:
                        rms_ns = T.sqrt(
                            (tot_s2 * inv_rms_s * inv_rms_s) / T.float32(hidden)
                            + T.float32(eps)
                        )
                        s_scalars[2] = rms_a / rms_ns
                    else:
                        s_scalars[2] = rms_a
                T.sync_threads()

                if has_norm_s:
                    inv_s = s_scalars[1]
                    for step in T.serial(T.ceildiv(hidden, threads)):
                        d = step * threads + tx
                        if d < hidden:
                            nsv = T.Cast(T.float32, s[t, h, d]) * inv_s * norm_s[d]
                            sns2 = T.fma(nsv, nsv, sns2)
                    sns2 = T.warp_reduce_sum(sns2)
                    if tx % 32 == 0:
                        warp_ns2[tx // 32] = sns2
                    T.sync_threads()
                    if tx == 0:
                        for w in T.serial(warps):
                            tot_ns2 = tot_ns2 + warp_ns2[w]
                        rms_ns = T.sqrt(
                            tot_ns2 / T.float32(hidden) + T.float32(eps)
                        )
                        s_scalars[2] = s_scalars[2] / rms_ns
                    T.sync_threads()

                if bx == 0 and tx == 0:
                    stats[t, h, 0] = s_scalars[1]
                    stats[t, h, 1] = s_scalars[2]

                inv_rms_a_reg = s_scalars[0]
                inv_rms_s_reg = s_scalars[1]

                for step in T.serial(T.ceildiv(hidden, k_workers)):
                    d = step * k_workers + k_worker
                    if d < hidden and r_idx < rank:
                        ns_val = T.Cast(T.float32, s[t, h, d]) * inv_rms_s_reg
                        if has_norm_s:
                            ns_val = ns_val * norm_s[d]
                        na_val = T.Cast(T.float32, anchor[t, h, d]) * inv_rms_a_reg
                        if has_norm_a:
                            na_val = na_val * norm_a[d]
                        acc_g = T.fma(ns_val, A[d, r_idx], acc_g)
                        acc_g = T.fma(na_val, A[hidden + d, r_idx], acc_g)
                        acc_u = T.fma(ns_val, A_up[d, r_idx], acc_u)
                        acc_u = T.fma(na_val, A_up[hidden + d, r_idx], acc_u)

                partial_g[k_worker, lane_r] = acc_g
                partial_u[k_worker, lane_r] = acc_u
                T.sync_threads()

                if k_worker == 0 and r_idx < rank:
                    g_sum = T.alloc_var(T.float32, init=0.0)
                    u_sum = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(k_workers):
                        g_sum = g_sum + partial_g[w, lane_r]
                        u_sum = u_sum + partial_u[w, lane_r]
                    silu_g = g_sum / (T.float32(1.0) + T.exp(-g_sum))
                    mid[t, h, r_idx] = silu_g * u_sum

        return entry_swiglu_proj_a

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def entry_ortho_proj_kernel(
        hc: int,
        hidden: int,
        has_h_loop: bool = False,
        has_norm_s: bool = False,
        eps: float = _ENTRY_EPS,
        threads: int = 256,
    ):
        """Compute per-(token, stream) ``dot(s_mixed, af) / (dot(af, af) + eps)``."""
        assert threads % 32 == 0
        warps = threads // 32
        h_dim = hc if has_h_loop else 1
        norm_s_len = hidden if has_norm_s else 1
        tokens = T.dynamic("tokens")

        @T.prim_func
        def entry_ortho_proj(
            anchor: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s: T.Tensor((tokens, hc, hidden), T.bfloat16),
            stats: T.Tensor((tokens, hc, 2), T.float32),
            h_loop: T.Tensor((h_dim, h_dim), T.float32),
            norm_s: T.Tensor((norm_s_len,), T.float32),
            ortho_coeff: T.Tensor((tokens, hc), T.float32),
        ):
            with T.Kernel(tokens, threads=threads) as t:
                pdl.chain()
                tx = T.get_thread_binding()
                st_s = T.alloc_shared((hc, 2), T.float32)
                h_s = T.alloc_shared((h_dim, h_dim), T.float32)
                warp_sa = T.alloc_shared((hc, warps), T.float32)
                warp_aa = T.alloc_shared((hc, warps), T.float32)

                if tx < hc * 2:
                    st_s[tx // 2, tx % 2] = stats[t, tx // 2, tx % 2]
                if has_h_loop and tx < hc * hc:
                    h_s[tx // hc, tx % hc] = h_loop[tx // hc, tx % hc]
                T.sync_threads()

                af = T.alloc_local((hc,), T.float32)
                s_hat = T.alloc_local((hc,), T.float32)
                s_mixed = T.alloc_local((hc,), T.float32)
                dot_sa = T.alloc_local((hc,), T.float32)
                dot_aa = T.alloc_local((hc,), T.float32)
                for h in T.unroll(hc):
                    dot_sa[h] = T.float32(0.0)
                    dot_aa[h] = T.float32(0.0)

                for step in T.serial(T.ceildiv(hidden, threads)):
                    d = step * threads + tx
                    if d < hidden:
                        ns_w = T.alloc_var(T.float32, init=1.0)
                        if has_norm_s:
                            ns_w = norm_s[d]
                        for h in T.unroll(hc):
                            af[h] = T.Cast(T.float32, anchor[t, h, d])
                            ns_h = T.Cast(T.float32, s[t, h, d]) * st_s[h, 0]
                            if has_norm_s:
                                ns_h = ns_h * ns_w
                            s_hat[h] = ns_h * st_s[h, 1]
                        if has_h_loop:
                            for i in T.unroll(hc):
                                m_acc = T.alloc_var(T.float32, init=0.0)
                                for j in T.unroll(hc):
                                    m_acc = T.fma(h_s[i, j], s_hat[j], m_acc)
                                s_mixed[i] = m_acc
                        else:
                            for i in T.unroll(hc):
                                s_mixed[i] = s_hat[i]
                        for h in T.unroll(hc):
                            dot_sa[h] = T.fma(s_mixed[h], af[h], dot_sa[h])
                            dot_aa[h] = T.fma(af[h], af[h], dot_aa[h])

                for h in T.unroll(hc):
                    v_sa = T.warp_reduce_sum(dot_sa[h])
                    v_aa = T.warp_reduce_sum(dot_aa[h])
                    if tx % 32 == 0:
                        warp_sa[h, tx // 32] = v_sa
                        warp_aa[h, tx // 32] = v_aa
                T.sync_threads()

                if tx < hc:
                    tot_sa = T.alloc_var(T.float32, init=0.0)
                    tot_aa = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(warps):
                        tot_sa = tot_sa + warp_sa[tx, w]
                        tot_aa = tot_aa + warp_aa[tx, w]
                    ortho_coeff[t, tx] = tot_sa / (tot_aa + T.float32(eps))

        return entry_ortho_proj

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def entry_blend_b_ortho_kernel(
        hc: int,
        hidden: int,
        rank: int,
        rlt_mode: bool = False,
        has_h_loop: bool = False,
        has_norm_s: bool = False,
        threads: int = 128,
    ):
        """WorkspaceEntryV2 stage 2 (OrthoInj): ``af + alpha * (s_mixed - proj*af) + delta``."""
        gm_hc = 1 if rlt_mode else hc
        gm_d = 1 if rlt_mode else hidden
        h_dim = hc if has_h_loop else 1
        norm_s_len = hidden if has_norm_s else 1
        tokens = T.dynamic("tokens")

        @T.prim_func
        def entry_blend_b_ortho(
            anchor: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s: T.Tensor((tokens, hc, hidden), T.bfloat16),
            mid: T.Tensor((tokens, hc, rank), T.float32),
            stats: T.Tensor((tokens, hc, 2), T.float32),
            ortho_coeff: T.Tensor((tokens, hc), T.float32),
            B: T.Tensor((rank, hidden), T.float32),
            gs_eff: T.Tensor((hc, hidden), T.float32),
            gm: T.Tensor((gm_hc, gm_d), T.float32),
            h_loop: T.Tensor((h_dim, h_dim), T.float32),
            norm_s: T.Tensor((norm_s_len,), T.float32),
            out: T.Tensor((tokens, hc, hidden), T.bfloat16),
        ):
            with T.Kernel(T.ceildiv(hidden, threads), tokens, threads=threads) as (
                bx,
                t,
            ):
                pdl.chain()
                tx = T.get_thread_binding()
                col = bx * threads + tx

                mid_s = T.alloc_shared((hc, rank), T.float32)
                st_s = T.alloc_shared((hc, 2), T.float32)
                oc_s = T.alloc_shared((hc,), T.float32)
                h_s = T.alloc_shared((h_dim, h_dim), T.float32)

                total_mid = hc * rank
                for step in T.serial(T.ceildiv(total_mid, threads)):
                    idx = step * threads + tx
                    if idx < total_mid:
                        mid_s[idx // rank, idx % rank] = mid[
                            t, idx // rank, idx % rank
                        ]
                if tx < hc * 2:
                    st_s[tx // 2, tx % 2] = stats[t, tx // 2, tx % 2]
                if tx < hc:
                    oc_s[tx] = ortho_coeff[t, tx]
                if has_h_loop and tx < hc * hc:
                    h_s[tx // hc, tx % hc] = h_loop[tx // hc, tx % hc]
                T.sync_threads()

                delta = T.alloc_local((hc,), T.float32)
                af = T.alloc_local((hc,), T.float32)
                s_hat = T.alloc_local((hc,), T.float32)
                s_mixed = T.alloc_local((hc,), T.float32)

                if col < hidden:
                    for h in T.unroll(hc):
                        delta[h] = T.float32(0.0)
                    for k in T.serial(rank):
                        b_val = B[k, col]
                        for h in T.unroll(hc):
                            delta[h] = T.fma(mid_s[h, k], b_val, delta[h])

                    ns_w = T.alloc_var(T.float32, init=1.0)
                    if has_norm_s:
                        ns_w = norm_s[col]

                    for h in T.unroll(hc):
                        af[h] = T.Cast(T.float32, anchor[t, h, col])
                        sf_h = T.Cast(T.float32, s[t, h, col])
                        ns_h = sf_h * st_s[h, 0]
                        if has_norm_s:
                            ns_h = ns_h * ns_w
                        s_hat[h] = ns_h * st_s[h, 1]

                    if has_h_loop:
                        for i in T.unroll(hc):
                            m_acc = T.alloc_var(T.float32, init=0.0)
                            for j in T.unroll(hc):
                                m_acc = T.fma(h_s[i, j], s_hat[j], m_acc)
                            s_mixed[i] = m_acc
                    else:
                        for i in T.unroll(hc):
                            s_mixed[i] = s_hat[i]

                    for h in T.unroll(hc):
                        s_orth = s_mixed[h] - oc_s[h] * af[h]
                        g = gs_eff[h, col]
                        if rlt_mode:
                            alpha = T.float32(1.0) / (
                                T.float32(1.0) + T.exp(-g)
                            )
                            val = af[h] + alpha * s_orth + delta[h]
                        else:
                            abs_g = T.abs(g)
                            e2 = T.exp(T.float32(-2.0) * abs_g)
                            mag = (T.float32(1.0) - e2) / (T.float32(1.0) + e2)
                            alpha = T.if_then_else(
                                abs_g < T.float32(1e-4),
                                g,
                                T.if_then_else(g >= T.float32(0.0), mag, -mag),
                            )
                            val = af[h] + alpha * s_orth + gm[h, col] * delta[h]
                        out[t, h, col] = T.Cast(T.bfloat16, val)

        return entry_blend_b_ortho

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def loop_cd_vec_kernel(
        hc: int,
        hidden: int,
        eps: float = _ENTRY_EPS,
        threads: int = 320,
        vec: int = 8,
    ):
        """Single-pass PDL LoopCD-Hidden with per-token ``omega_vec[t]``."""
        assert hidden % vec == 0 and threads % 32 == 0
        warps = threads // 32
        chunks = tilelang.cdiv(hidden, threads * vec)
        tokens = T.dynamic("tokens")

        @T.prim_func
        def loop_cd_vec(
            final: T.Tensor((tokens, hc, hidden), T.bfloat16),
            ref: T.Tensor((tokens, hc, hidden), T.bfloat16),
            omega_vec: T.Tensor((tokens,), T.float32),
            out: T.Tensor((tokens, hc, hidden), T.bfloat16),
        ):
            with T.Kernel(tokens * hc, threads=threads) as row:
                pdl.chain()
                tx = T.get_thread_binding()
                t = row // hc
                h = row % hc
                omega = omega_vec[t]

                fv = T.alloc_local((vec,), T.bfloat16)
                rv = T.alloc_local((vec,), T.bfloat16)
                pv = T.alloc_local((chunks * vec,), T.float32)
                ov = T.alloc_local((vec,), T.bfloat16)
                warp_f = T.alloc_shared((warps,), T.float32)
                warp_p = T.alloc_shared((warps,), T.float32)
                scale_s = T.alloc_shared((1,), T.float32)

                if omega == T.float32(0.0):
                    for c in T.unroll(chunks):
                        base = (c * threads + tx) * vec
                        if base < hidden:
                            for v in T.vectorized(vec):
                                fv[v] = final[t, h, base + v]
                            for v in T.vectorized(vec):
                                out[t, h, base + v] = fv[v]
                    T.thread_return()

                sum_f = T.alloc_var(T.float32, init=0.0)
                sum_p = T.alloc_var(T.float32, init=0.0)
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.vectorized(vec):
                            fv[v] = final[t, h, base + v]
                            rv[v] = ref[t, h, base + v]
                        for v in T.unroll(vec):
                            mf = T.Cast(T.float32, fv[v])
                            rf = T.Cast(T.float32, rv[v])
                            pushed = mf + omega * (mf - rf)
                            pv[c * vec + v] = pushed
                            sum_f = T.fma(mf, mf, sum_f)
                            sum_p = T.fma(pushed, pushed, sum_p)

                sum_f = T.warp_reduce_sum(sum_f)
                sum_p = T.warp_reduce_sum(sum_p)
                if tx % 32 == 0:
                    warp_f[tx // 32] = sum_f
                    warp_p[tx // 32] = sum_p
                T.sync_threads()

                if tx == 0:
                    tot_f = T.alloc_var(T.float32, init=0.0)
                    tot_p = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(warps):
                        tot_f = tot_f + warp_f[w]
                        tot_p = tot_p + warp_p[w]
                    scale_s[0] = T.sqrt(
                        tot_f / T.float32(hidden) + T.float32(eps)
                    ) * T.rsqrt(tot_p / T.float32(hidden) + T.float32(eps))
                T.sync_threads()

                sc = scale_s[0]
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.unroll(vec):
                            ov[v] = T.Cast(T.bfloat16, pv[c * vec + v] * sc)
                        for v in T.vectorized(vec):
                            out[t, h, base + v] = ov[v]

        return loop_cd_vec

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def selective_loop_merge_cd_vec_kernel(
        hc: int,
        hidden: int,
        has_pre: bool = True,
        eps: float = _ENTRY_EPS,
        threads: int = 320,
        vec: int = 8,
    ):
        """Fused 1-kernel PDL selective merge + per-token ``omega_vec[t]`` LoopCD."""
        assert hidden % vec == 0 and threads % 32 == 0
        warps = threads // 32
        chunks = tilelang.cdiv(hidden, threads * vec)
        tokens = T.dynamic("tokens")
        pre_t = tokens if has_pre else 1
        pre_hc = hc if has_pre else 1

        @T.prim_func
        def selective_loop_merge_cd_vec(
            s_curr: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s_first: T.Tensor((tokens, hc, hidden), T.bfloat16),
            s_ref: T.Tensor((tokens, hc, hidden), T.bfloat16),
            pre_curr: T.Tensor((pre_t, pre_hc), T.float32),
            pre_first: T.Tensor((pre_t, pre_hc), T.float32),
            run_p1: T.Tensor((tokens,), T.uint8),
            omega_vec: T.Tensor((tokens,), T.float32),
            out: T.Tensor((tokens, hc, hidden), T.bfloat16),
            pre_out: T.Tensor((pre_t, pre_hc), T.float32),
        ):
            with T.Kernel(tokens * hc, threads=threads) as row:
                pdl.chain()
                tx = T.get_thread_binding()
                t = row // hc
                h = row % hc

                fv = T.alloc_local((vec,), T.bfloat16)
                rv = T.alloc_local((vec,), T.bfloat16)
                pv = T.alloc_local((chunks * vec,), T.float32)
                ov = T.alloc_local((vec,), T.bfloat16)
                warp_f = T.alloc_shared((warps,), T.float32)
                warp_p = T.alloc_shared((warps,), T.float32)
                scale_s = T.alloc_shared((1,), T.float32)

                if run_p1[t] == T.uint8(0):
                    for c in T.unroll(chunks):
                        base = (c * threads + tx) * vec
                        if base < hidden:
                            for v in T.vectorized(vec):
                                fv[v] = s_first[t, h, base + v]
                            for v in T.vectorized(vec):
                                out[t, h, base + v] = fv[v]
                    if has_pre and h == 0 and tx < hc:
                        pre_out[t, tx] = pre_first[t, tx]
                    T.thread_return()

                if has_pre and h == 0 and tx < hc:
                    pre_out[t, tx] = pre_curr[t, tx]

                omega = omega_vec[t]
                if omega == T.float32(0.0):
                    for c in T.unroll(chunks):
                        base = (c * threads + tx) * vec
                        if base < hidden:
                            for v in T.vectorized(vec):
                                fv[v] = s_curr[t, h, base + v]
                            for v in T.vectorized(vec):
                                out[t, h, base + v] = fv[v]
                    T.thread_return()

                sum_f = T.alloc_var(T.float32, init=0.0)
                sum_p = T.alloc_var(T.float32, init=0.0)
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.vectorized(vec):
                            fv[v] = s_curr[t, h, base + v]
                            rv[v] = s_ref[t, h, base + v]
                        for v in T.unroll(vec):
                            mf = T.Cast(T.float32, fv[v])
                            rf = T.Cast(T.float32, rv[v])
                            pushed = mf + omega * (mf - rf)
                            pv[c * vec + v] = pushed
                            sum_f = T.fma(mf, mf, sum_f)
                            sum_p = T.fma(pushed, pushed, sum_p)

                sum_f = T.warp_reduce_sum(sum_f)
                sum_p = T.warp_reduce_sum(sum_p)
                if tx % 32 == 0:
                    warp_f[tx // 32] = sum_f
                    warp_p[tx // 32] = sum_p
                T.sync_threads()

                if tx == 0:
                    tot_f = T.alloc_var(T.float32, init=0.0)
                    tot_p = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(warps):
                        tot_f = tot_f + warp_f[w]
                        tot_p = tot_p + warp_p[w]
                    scale_s[0] = T.sqrt(
                        tot_f / T.float32(hidden) + T.float32(eps)
                    ) * T.rsqrt(tot_p / T.float32(hidden) + T.float32(eps))
                T.sync_threads()

                sc = scale_s[0]
                for c in T.unroll(chunks):
                    base = (c * threads + tx) * vec
                    if base < hidden:
                        for v in T.unroll(vec):
                            ov[v] = T.Cast(T.bfloat16, pv[c * vec + v] * sc)
                        for v in T.vectorized(vec):
                            out[t, h, base + v] = ov[v]

        return selective_loop_merge_cd_vec

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def bora_a_proj_kernel(
        b_in: int,
        in_blk: int,
        b_out: int,
        r: int,
        w_dtype: str = "float32",
        block_r: int = 16,
        threads: int = 128,
    ):
        """PDL-chained BoRA stage 1 (BF16 input): ``h[t,j,k]=x@A`` + ``z[t,i,k]=sum_j sigma*h``."""
        assert threads % block_r == 0
        k_workers = threads // block_r
        r_tiles = tilelang.cdiv(r, block_r)
        k_total = b_in * in_blk
        M, x_stride = T.dynamic("M, x_stride")

        @T.prim_func
        def bora_a_proj(
            X: T.StridedTensor((M, k_total), (x_stride, 1), T.bfloat16),
            A: T.Tensor((k_total, r), w_dtype),
            sigma: T.Tensor((b_out, b_in, r), T.float32),
            mid: T.Tensor((M, b_out, r), T.float32),
        ):
            with T.Kernel(r_tiles, M, threads=threads) as (bx, m):
                pdl.chain()
                tx = T.get_thread_binding()
                lane_r = tx % block_r
                k_worker = tx // block_r
                r_idx = bx * block_r + lane_r
                partial = T.alloc_shared((k_workers, block_r), T.float32)
                h_s = T.alloc_shared((b_in, block_r), T.float32)

                for j in T.serial(b_in):
                    acc = T.alloc_var(T.float32, init=0.0)
                    j_base = j * in_blk
                    for step in T.serial(T.ceildiv(in_blk, k_workers)):
                        u = step * k_workers + k_worker
                        if u < in_blk and r_idx < r:
                            acc = T.fma(
                                T.Cast(T.float32, X[m, j_base + u]),
                                T.Cast(T.float32, A[j_base + u, r_idx]),
                                acc,
                            )
                    partial[k_worker, lane_r] = acc
                    T.sync_threads()
                    if k_worker == 0 and r_idx < r:
                        s_val = T.alloc_var(T.float32, init=0.0)
                        for w in T.serial(k_workers):
                            s_val = s_val + partial[w, lane_r]
                        h_s[j, lane_r] = s_val
                    T.sync_threads()

                if k_worker == 0 and r_idx < r:
                    for i in T.serial(b_out):
                        z_acc = T.alloc_var(T.float32, init=0.0)
                        for j in T.serial(b_in):
                            z_acc = T.fma(sigma[i, j, r_idx], h_s[j, lane_r], z_acc)
                        mid[m, i, r_idx] = z_acc

        return bora_a_proj

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def bora_mxfp8_a_proj_kernel(
        b_in: int,
        in_blk: int,
        b_out: int,
        r: int,
        w_dtype: str = "float32",
        block_r: int = 16,
        threads: int = 128,
    ):
        """PDL-chained BoRA stage 1 (MXFP8 input): dequantizes E4M3+UE8M0 in registers."""
        assert in_blk % 32 == 0 and threads % block_r == 0
        k_workers = threads // block_r
        r_tiles = tilelang.cdiv(r, block_r)
        k_total = b_in * in_blk
        M, Mq, sf_stride = T.dynamic("M, Mq, sf_stride")

        @T.prim_func
        def bora_mxfp8_a_proj(
            Xq: T.Tensor((Mq, k_total), T.float8_e4m3fn),
            Xsf: T.StridedTensor((Mq, sf_stride), (sf_stride, 1), T.uint8),
            A: T.Tensor((k_total, r), w_dtype),
            sigma: T.Tensor((b_out, b_in, r), T.float32),
            mid: T.Tensor((M, b_out, r), T.float32),
        ):
            with T.Kernel(r_tiles, M, threads=threads) as (bx, m):
                pdl.chain()
                tx = T.get_thread_binding()
                lane_r = tx % block_r
                k_worker = tx // block_r
                r_idx = bx * block_r + lane_r
                partial = T.alloc_shared((k_workers, block_r), T.float32)
                h_s = T.alloc_shared((b_in, block_r), T.float32)

                for j in T.serial(b_in):
                    acc = T.alloc_var(T.float32, init=0.0)
                    j_base = j * in_blk
                    for step in T.serial(T.ceildiv(in_blk, k_workers)):
                        u = step * k_workers + k_worker
                        if u < in_blk and r_idx < r:
                            kk = j_base + u
                            exp_bits = T.Cast(T.int32, Xsf[m, kk >> 5]) << 23
                            scale_val = T.reinterpret(T.float32, exp_bits)
                            xv = T.Cast(T.float32, Xq[m, kk]) * scale_val
                            acc = T.fma(
                                xv, T.Cast(T.float32, A[kk, r_idx]), acc
                            )
                    partial[k_worker, lane_r] = acc
                    T.sync_threads()
                    if k_worker == 0 and r_idx < r:
                        s_val = T.alloc_var(T.float32, init=0.0)
                        for w in T.serial(k_workers):
                            s_val = s_val + partial[w, lane_r]
                        h_s[j, lane_r] = s_val
                    T.sync_threads()

                if k_worker == 0 and r_idx < r:
                    for i in T.serial(b_out):
                        z_acc = T.alloc_var(T.float32, init=0.0)
                        for j in T.serial(b_in):
                            z_acc = T.fma(sigma[i, j, r_idx], h_s[j, lane_r], z_acc)
                        mid[m, i, r_idx] = z_acc

        return bora_mxfp8_a_proj

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def bora_b_add_kernel(
        b_out: int,
        out_blk: int,
        r: int,
        w_dtype: str = "float32",
        out_dtype: str = "bfloat16",
        has_mask: bool = False,
        block_m: int = 4,
        threads: int = 128,
    ):
        """PDL-chained BoRA stage 2: ``Y[m, i*out_blk+v] += scale * sum_k mid[m, i, k] * B[k, col]``."""
        n_total = b_out * out_blk
        M, y_stride = T.dynamic("M, y_stride")

        @T.macro
        def body(mid, B, Y, scale, mask):
            with T.Kernel(
                T.ceildiv(n_total, threads), T.ceildiv(M, block_m), threads=threads
            ) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                col = bx * threads + tx
                mid_s = T.alloc_shared((block_m, b_out, r), T.float32)
                mask_s = T.alloc_shared((block_m,), T.uint8)
                any_active = T.alloc_shared((1,), T.int32)
                acc = T.alloc_local((block_m,), T.float32)

                if has_mask:
                    if tx == 0:
                        flag = T.alloc_var(T.int32, init=0)
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            mv = T.if_then_else(
                                m_idx < M, mask[m_idx], T.uint8(0)
                            )
                            mask_s[bm] = mv
                            if mv != T.uint8(0):
                                flag = T.int32(1)
                        any_active[0] = flag
                    T.sync_threads()
                    if any_active[0] == T.int32(0):
                        T.thread_return()

                total_mid = block_m * b_out * r
                br = b_out * r
                for step in T.serial(T.ceildiv(total_mid, threads)):
                    idx = step * threads + tx
                    if idx < total_mid:
                        bm = idx // br
                        rem = idx % br
                        bi = rem // r
                        rk = rem % r
                        m_idx = by * block_m + bm
                        mid_s[bm, bi, rk] = T.if_then_else(
                            m_idx < M, mid[m_idx, bi, rk], T.float32(0.0)
                        )
                T.sync_threads()

                if col < n_total:
                    bi = col // out_blk
                    for bm in T.unroll(block_m):
                        acc[bm] = T.float32(0.0)
                    for rk in T.serial(r):
                        b_val = T.Cast(T.float32, B[rk, col])
                        for bm in T.unroll(block_m):
                            acc[bm] = T.fma(mid_s[bm, bi, rk], b_val, acc[bm])
                    for bm in T.unroll(block_m):
                        m_idx = by * block_m + bm
                        if m_idx < M and (
                            (not has_mask) or mask_s[bm] != T.uint8(0)
                        ):
                            if out_dtype == "bfloat16":
                                delta = T.Cast(T.bfloat16, acc[bm] * scale)
                                Y[m_idx, col] = T.Cast(
                                    T.bfloat16,
                                    T.Cast(T.float32, Y[m_idx, col])
                                    + T.Cast(T.float32, delta),
                                )
                            else:
                                Y[m_idx, col] = Y[m_idx, col] + acc[bm] * scale

        if has_mask:

            @T.prim_func
            def bora_b_add(
                mid: T.Tensor((M, b_out, r), T.float32),
                B: T.Tensor((r, n_total), w_dtype),
                Y: T.StridedTensor((M, n_total), (y_stride, 1), out_dtype),
                scale: T.float32,
                mask: T.Tensor((M,), T.uint8),
            ):
                body(mid, B, Y, scale, mask)

            return bora_b_add

        @T.prim_func
        def bora_b_add(
            mid: T.Tensor((M, b_out, r), T.float32),
            B: T.Tensor((r, n_total), w_dtype),
            Y: T.StridedTensor((M, n_total), (y_stride, 1), out_dtype),
            scale: T.float32,
        ):
            body(mid, B, Y, scale, None)

        return bora_b_add

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def loop_swiglu_gate_up_kernel(
        k: int,
        d_mid: int,
        w_dtype: str = "float32",
        block_d: int = 16,
        threads: int = 128,
    ):
        """PDL-chained LoopSwiGLU stage 1: ``mid = silu(X @ W_gate) * (X @ W_up)``."""
        assert threads % block_d == 0
        k_workers = threads // block_d
        d_tiles = tilelang.cdiv(d_mid, block_d)
        M, x_stride = T.dynamic("M, x_stride")

        @T.prim_func
        def loop_swiglu_gate_up(
            X: T.StridedTensor((M, k), (x_stride, 1), T.bfloat16),
            W_gate: T.Tensor((k, d_mid), w_dtype),
            W_up: T.Tensor((k, d_mid), w_dtype),
            mid: T.Tensor((M, d_mid), T.float32),
        ):
            with T.Kernel(d_tiles, M, threads=threads) as (bx, m):
                pdl.chain()
                tx = T.get_thread_binding()
                lane_d = tx % block_d
                k_worker = tx // block_d
                d_idx = bx * block_d + lane_d
                partial_g = T.alloc_shared((k_workers, block_d), T.float32)
                partial_u = T.alloc_shared((k_workers, block_d), T.float32)

                acc_g = T.alloc_var(T.float32, init=0.0)
                acc_u = T.alloc_var(T.float32, init=0.0)
                for step in T.serial(T.ceildiv(k, k_workers)):
                    kk = step * k_workers + k_worker
                    if kk < k and d_idx < d_mid:
                        xv = T.Cast(T.float32, X[m, kk])
                        acc_g = T.fma(xv, T.Cast(T.float32, W_gate[kk, d_idx]), acc_g)
                        acc_u = T.fma(xv, T.Cast(T.float32, W_up[kk, d_idx]), acc_u)
                partial_g[k_worker, lane_d] = acc_g
                partial_u[k_worker, lane_d] = acc_u
                T.sync_threads()

                if k_worker == 0 and d_idx < d_mid:
                    g_sum = T.alloc_var(T.float32, init=0.0)
                    u_sum = T.alloc_var(T.float32, init=0.0)
                    for w in T.serial(k_workers):
                        g_sum = g_sum + partial_g[w, lane_d]
                        u_sum = u_sum + partial_u[w, lane_d]
                    mid[m, d_idx] = (
                        g_sum / (T.float32(1.0) + T.exp(-g_sum))
                    ) * u_sum

        return loop_swiglu_gate_up

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
    )
    def loop_swiglu_down_add_kernel(
        d_mid: int,
        n: int,
        w_dtype: str = "float32",
        out_dtype: str = "bfloat16",
        has_mask: bool = False,
        block_m: int = 4,
        chunk_d: int = 64,
        threads: int = 128,
    ):
        """PDL-chained LoopSwiGLU stage 2: tiled ``Y += cast(mid @ W_down)``."""
        M, y_stride = T.dynamic("M, y_stride")

        @T.macro
        def body(mid, W_down, Y, mask):
            with T.Kernel(
                T.ceildiv(n, threads), T.ceildiv(M, block_m), threads=threads
            ) as (bx, by):
                pdl.chain()
                tx = T.get_thread_binding()
                col = bx * threads + tx
                mid_s = T.alloc_shared((block_m, chunk_d), T.float32)
                mask_s = T.alloc_shared((block_m,), T.uint8)
                any_active = T.alloc_shared((1,), T.int32)
                acc = T.alloc_local((block_m,), T.float32)

                if has_mask:
                    if tx == 0:
                        flag = T.alloc_var(T.int32, init=0)
                        for bm in T.unroll(block_m):
                            m_idx = by * block_m + bm
                            mv = T.if_then_else(
                                m_idx < M, mask[m_idx], T.uint8(0)
                            )
                            mask_s[bm] = mv
                            if mv != T.uint8(0):
                                flag = T.int32(1)
                        any_active[0] = flag
                    T.sync_threads()
                    if any_active[0] == T.int32(0):
                        T.thread_return()

                for bm in T.unroll(block_m):
                    acc[bm] = T.float32(0.0)

                total_tile = block_m * chunk_d
                for d_tile in T.serial(T.ceildiv(d_mid, chunk_d)):
                    d0 = d_tile * chunk_d
                    for step in T.serial(T.ceildiv(total_tile, threads)):
                        idx = step * threads + tx
                        if idx < total_tile:
                            bm = idx // chunk_d
                            dc = idx % chunk_d
                            m_idx = by * block_m + bm
                            d_idx = d0 + dc
                            mid_s[bm, dc] = T.if_then_else(
                                (m_idx < M) and (d_idx < d_mid),
                                mid[m_idx, d_idx],
                                T.float32(0.0),
                            )
                    T.sync_threads()
                    if col < n:
                        for dc in T.serial(chunk_d):
                            d_idx = d0 + dc
                            if d_idx < d_mid:
                                w_val = T.Cast(T.float32, W_down[d_idx, col])
                                for bm in T.unroll(block_m):
                                    acc[bm] = T.fma(mid_s[bm, dc], w_val, acc[bm])
                    T.sync_threads()

                if col < n:
                    for bm in T.unroll(block_m):
                        m_idx = by * block_m + bm
                        if m_idx < M and (
                            (not has_mask) or mask_s[bm] != T.uint8(0)
                        ):
                            if out_dtype == "bfloat16":
                                delta = T.Cast(T.bfloat16, acc[bm])
                                Y[m_idx, col] = T.Cast(
                                    T.bfloat16,
                                    T.Cast(T.float32, Y[m_idx, col])
                                    + T.Cast(T.float32, delta),
                                )
                            else:
                                Y[m_idx, col] = Y[m_idx, col] + acc[bm]

        if has_mask:

            @T.prim_func
            def loop_swiglu_down_add(
                mid: T.Tensor((M, d_mid), T.float32),
                W_down: T.Tensor((d_mid, n), w_dtype),
                Y: T.StridedTensor((M, n), (y_stride, 1), out_dtype),
                mask: T.Tensor((M,), T.uint8),
            ):
                body(mid, W_down, Y, mask)

            return loop_swiglu_down_add

        @T.prim_func
        def loop_swiglu_down_add(
            mid: T.Tensor((M, d_mid), T.float32),
            W_down: T.Tensor((d_mid, n), w_dtype),
            Y: T.StridedTensor((M, n), (y_stride, 1), out_dtype),
        ):
            body(mid, W_down, Y, None)

        return loop_swiglu_down_add

    @cache
    def _entry_proj_a(hc: int, hidden: int, rank: int, has_norm_s: bool, has_norm_a: bool):
        return entry_proj_a_kernel(hc, hidden, rank, has_norm_s, has_norm_a)

    @cache
    def _entry_swiglu_proj_a(
        hc: int, hidden: int, rank: int, has_norm_s: bool, has_norm_a: bool
    ):
        return entry_swiglu_proj_a_kernel(hc, hidden, rank, has_norm_s, has_norm_a)

    @cache
    def _entry_ortho_proj(hc: int, hidden: int, has_h_loop: bool, has_norm_s: bool):
        return entry_ortho_proj_kernel(hc, hidden, has_h_loop, has_norm_s)

    @cache
    def _entry_blend_b(
        hc: int, hidden: int, rank: int, rlt_mode: bool, has_h_loop: bool, has_norm_s: bool
    ):
        return entry_blend_b_kernel(hc, hidden, rank, rlt_mode, has_h_loop, has_norm_s)

    @cache
    def _entry_blend_b_ortho(
        hc: int, hidden: int, rank: int, rlt_mode: bool, has_h_loop: bool, has_norm_s: bool
    ):
        return entry_blend_b_ortho_kernel(
            hc, hidden, rank, rlt_mode, has_h_loop, has_norm_s
        )

    @cache
    def _loop_cd(hidden: int):
        return loop_cd_kernel(hidden)

    @cache
    def _loop_cd_vec(hc: int, hidden: int):
        return loop_cd_vec_kernel(hc, hidden)

    @cache
    def _selective_merge_cd(hc: int, hidden: int, has_pre: bool):
        return selective_loop_merge_cd_kernel(hc, hidden, has_pre=has_pre)

    @cache
    def _selective_merge_cd_vec(hc: int, hidden: int, has_pre: bool):
        return selective_loop_merge_cd_vec_kernel(hc, hidden, has_pre=has_pre)

    @cache
    def _bora_a_proj(b_in: int, in_blk: int, b_out: int, r: int, w_dtype: str):
        return bora_a_proj_kernel(b_in, in_blk, b_out, r, w_dtype)

    @cache
    def _bora_mxfp8_a_proj(b_in: int, in_blk: int, b_out: int, r: int, w_dtype: str):
        return bora_mxfp8_a_proj_kernel(b_in, in_blk, b_out, r, w_dtype)

    @cache
    def _bora_b_add(
        b_out: int,
        out_blk: int,
        r: int,
        w_dtype: str,
        out_dtype: str,
        has_mask: bool = False,
    ):
        if has_mask:
            return bora_b_add_kernel(b_out, out_blk, r, w_dtype, out_dtype, has_mask=True)
        return bora_b_add_kernel(b_out, out_blk, r, w_dtype, out_dtype)

    @cache
    def _loop_swiglu_gate_up(k: int, d_mid: int, w_dtype: str):
        return loop_swiglu_gate_up_kernel(k, d_mid, w_dtype)

    @cache
    def _loop_swiglu_down_add(
        d_mid: int, n: int, w_dtype: str, out_dtype: str, has_mask: bool = False
    ):
        if has_mask:
            return loop_swiglu_down_add_kernel(
                d_mid, n, w_dtype, out_dtype, has_mask=True
            )
        return loop_swiglu_down_add_kernel(d_mid, n, w_dtype, out_dtype)

    @cache
    def _lora_a_proj(k: int, r: int, w_dtype: str):
        return lora_a_proj_kernel(k, r, w_dtype)

    @cache
    def _lora_mxfp8_a_proj(k: int, r: int, w_dtype: str):
        return lora_mxfp8_a_proj_kernel(k, r, w_dtype)

    @cache
    def _lora_b_add(n: int, r: int, w_dtype: str, out_dtype: str, has_mask: bool = False):
        if has_mask:
            return lora_b_add_kernel(n, r, w_dtype, out_dtype, has_mask=True)
        return lora_b_add_kernel(n, r, w_dtype, out_dtype)

    @cache
    def _lora_b_paired_add(
        n0: int,
        n1: int,
        r0: int,
        r1: int,
        w_dtype: str,
        out_dtype: str,
        has_mask: bool = False,
    ):
        if has_mask:
            return lora_b_paired_add_kernel(
                n0, n1, r0, r1, w_dtype, out_dtype, has_mask=True
            )
        return lora_b_paired_add_kernel(n0, n1, r0, r1, w_dtype, out_dtype)


def entry_calls(
    hc: int,
    hidden: int,
    rank: int,
    *,
    rlt_mode: bool = False,
    has_h_loop: bool = False,
    has_norm_s: bool = False,
    has_norm_a: bool = False,
    has_swiglu: bool = False,
    ortho_inj: bool = False,
) -> list:
    """``prepare.call``s for ``workspace_entry``."""
    if not _HAS_TILELANG:
        return []
    calls = [
        prepare.call(
            entry_swiglu_proj_a_kernel if has_swiglu else entry_proj_a_kernel,
            hc,
            hidden,
            rank,
            has_norm_s,
            has_norm_a,
        )
    ]
    if ortho_inj:
        calls.append(
            prepare.call(entry_ortho_proj_kernel, hc, hidden, has_h_loop, has_norm_s)
        )
        calls.append(
            prepare.call(
                entry_blend_b_ortho_kernel,
                hc,
                hidden,
                rank,
                rlt_mode,
                has_h_loop,
                has_norm_s,
            )
        )
    else:
        calls.append(
            prepare.call(
                entry_blend_b_kernel,
                hc,
                hidden,
                rank,
                rlt_mode,
                has_h_loop,
                has_norm_s,
            )
        )
    return calls


def loop_cd_call(hidden: int) -> list:
    """``prepare.call`` for ``loop_cd_fused``."""
    if not _HAS_TILELANG:
        return []
    return [prepare.call(loop_cd_kernel, hidden)]


def loop_cd_vec_call(hc: int, hidden: int) -> list:
    """``prepare.call`` for per-token adaptive/damped ``loop_cd_fused``."""
    if not _HAS_TILELANG:
        return []
    return [prepare.call(loop_cd_vec_kernel, hc, hidden)]


def selective_loop_merge_cd_call(
    hc: int, hidden: int, *, has_pre: bool = True
) -> list:
    """``prepare.call`` for ``selective_loop_merge_cd``."""
    if not _HAS_TILELANG:
        return []
    return [prepare.call(selective_loop_merge_cd_kernel, hc, hidden, has_pre=has_pre)]


def selective_loop_merge_cd_vec_call(
    hc: int, hidden: int, *, has_pre: bool = True
) -> list:
    """``prepare.call`` for per-token ``omega_vec`` ``selective_loop_merge_cd``."""
    if not _HAS_TILELANG:
        return []
    return [
        prepare.call(selective_loop_merge_cd_vec_kernel, hc, hidden, has_pre=has_pre)
    ]


def _bora_b_call(
    b_out: int, out_blk: int, r: int, wd: str, od: str, has_mask: bool
):
    if has_mask:
        return prepare.call(
            bora_b_add_kernel, b_out, out_blk, r, wd, od, has_mask=True
        )
    return prepare.call(bora_b_add_kernel, b_out, out_blk, r, wd, od)


def bora_add_calls(
    b_in: int,
    in_blk: int,
    b_out: int,
    out_blk: int,
    r: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``bora_bf16_add``."""
    if not _HAS_TILELANG:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    return [
        prepare.call(bora_a_proj_kernel, b_in, in_blk, b_out, r, wd),
        _bora_b_call(b_out, out_blk, r, wd, od, has_mask),
    ]


def bora_mxfp8_add_calls(
    b_in: int,
    in_blk: int,
    b_out: int,
    out_blk: int,
    r: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``bora_mxfp8_add``."""
    if not _HAS_TILELANG or in_blk % 32 != 0:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    return [
        prepare.call(bora_mxfp8_a_proj_kernel, b_in, in_blk, b_out, r, wd),
        _bora_b_call(b_out, out_blk, r, wd, od, has_mask),
    ]


def loop_swiglu_add_calls(
    k: int,
    d_mid: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``loop_swiglu_add``."""
    if not _HAS_TILELANG:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    down_call = (
        prepare.call(loop_swiglu_down_add_kernel, d_mid, k, wd, od, has_mask=True)
        if has_mask
        else prepare.call(loop_swiglu_down_add_kernel, d_mid, k, wd, od)
    )
    return [
        prepare.call(loop_swiglu_gate_up_kernel, k, d_mid, wd),
        down_call,
    ]


def _lora_b_call(n: int, r: int, wd: str, od: str, has_mask: bool):
    if has_mask:
        return prepare.call(lora_b_add_kernel, n, r, wd, od, has_mask=True)
    return prepare.call(lora_b_add_kernel, n, r, wd, od)


def _lora_b_paired_call(
    n0: int, n1: int, r0: int, r1: int, wd: str, od: str, has_mask: bool
):
    if has_mask:
        return prepare.call(
            lora_b_paired_add_kernel, n0, n1, r0, r1, wd, od, has_mask=True
        )
    return prepare.call(lora_b_paired_add_kernel, n0, n1, r0, r1, wd, od)


def lora_add_calls(
    k: int,
    n: int,
    r: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``lora_bf16_add``."""
    if not _HAS_TILELANG:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    return [
        prepare.call(lora_a_proj_kernel, k, r, wd),
        _lora_b_call(n, r, wd, od, has_mask),
    ]


def lora_paired_add_calls(
    k: int,
    n0: int,
    n1: int,
    r0: int,
    r1: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``lora_paired_add``."""
    if not _HAS_TILELANG:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    return [
        prepare.call(lora_a_proj_kernel, k, r0 + r1, wd),
        _lora_b_paired_call(n0, n1, r0, r1, wd, od, has_mask),
    ]


def lora_mxfp8_add_calls(
    k: int,
    n: int,
    r: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``lora_mxfp8_add``."""
    if not _HAS_TILELANG:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    return [
        prepare.call(lora_mxfp8_a_proj_kernel, k, r, wd),
        _lora_b_call(n, r, wd, od, has_mask),
    ]


def lora_mxfp8_paired_add_calls(
    k: int,
    n0: int,
    n1: int,
    r0: int,
    r1: int,
    *,
    w_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype = torch.bfloat16,
    has_mask: bool = False,
) -> list:
    """``prepare.call``s for ``lora_mxfp8_paired_add``."""
    if not _HAS_TILELANG:
        return []
    wd = _w_dtype_str(w_dtype)
    od = _out_dtype_str(out_dtype)
    return [
        prepare.call(lora_mxfp8_a_proj_kernel, k, r0 + r1, wd),
        _lora_b_paired_call(n0, n1, r0, r1, wd, od, has_mask),
    ]


def workspace_entry(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs_eff: torch.Tensor,
    gm: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    rlt_mode: bool = False,
    h_loop: torch.Tensor | None = None,
    norm_s: torch.Tensor | None = None,
    norm_a: torch.Tensor | None = None,
    a_up: torch.Tensor | None = None,
    ortho_inj: bool = False,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """Fused PDL WorkspaceEntry (v1/v2, SwiGLU, OrthoInj) with exact PyTorch fallback."""
    if anchor.shape != s.shape or anchor.ndim != 3:
        raise ValueError(
            f"workspace_entry expects matching 3D [T, hc, D], got {anchor.shape} and {s.shape}"
        )
    tokens, hc, hidden = anchor.shape
    if tokens == 0:
        return anchor
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not anchor.is_cuda
        or anchor.dtype != torch.bfloat16
        or s.dtype != torch.bfloat16
    ):
        return _workspace_entry_torch(
            anchor,
            s,
            gs_eff,
            gm,
            a,
            b,
            rlt_mode=rlt_mode,
            h_loop=h_loop,
            norm_s=norm_s,
            norm_a=norm_a,
            a_up=a_up,
            ortho_inj=ortho_inj,
        )
    rank = a.shape[1]
    device = anchor.device
    has_norm_s = norm_s is not None
    has_norm_a = norm_a is not None
    has_h_loop = h_loop is not None

    anc_c = anchor.contiguous()
    s_c = s.contiguous()
    mid = torch.empty((tokens, hc, rank), dtype=torch.float32, device=device)
    stats = torch.empty((tokens, hc, 2), dtype=torch.float32, device=device)
    out = torch.empty_like(anchor)

    ns_arg = norm_s if has_norm_s else _dummy_tensor(device, (1,), torch.float32)
    na_arg = norm_a if has_norm_a else _dummy_tensor(device, (1,), torch.float32)
    gm_arg = (
        _dummy_tensor(device, (1, 1), torch.float32)
        if rlt_mode
        else gm
    )
    hl_arg = h_loop if has_h_loop else _dummy_tensor(device, (1, 1), torch.float32)

    if a_up is not None:
        _entry_swiglu_proj_a(hc, hidden, rank, has_norm_s, has_norm_a)(
            anc_c, s_c, a, a_up, ns_arg, na_arg, mid, stats
        )
    else:
        _entry_proj_a(hc, hidden, rank, has_norm_s, has_norm_a)(
            anc_c, s_c, a, ns_arg, na_arg, mid, stats
        )

    if ortho_inj:
        ortho_coeff = torch.empty((tokens, hc), dtype=torch.float32, device=device)
        _entry_ortho_proj(hc, hidden, has_h_loop, has_norm_s)(
            anc_c, s_c, stats, hl_arg, ns_arg, ortho_coeff
        )
        _entry_blend_b_ortho(hc, hidden, rank, rlt_mode, has_h_loop, has_norm_s)(
            anc_c,
            s_c,
            mid,
            stats,
            ortho_coeff,
            b,
            gs_eff,
            gm_arg,
            hl_arg,
            ns_arg,
            out,
        )
    else:
        _entry_blend_b(hc, hidden, rank, rlt_mode, has_h_loop, has_norm_s)(
            anc_c,
            s_c,
            mid,
            stats,
            b,
            gs_eff,
            gm_arg,
            hl_arg,
            ns_arg,
            out,
        )
    return out


def loop_cd_fused(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    *,
    omega_vec: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """Fused 1-kernel PDL LoopCD-Hidden (scalar or per-token ``omega_vec``)."""
    if omega_vec is None and omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    if final.numel() == 0:
        return final
    hidden = final.shape[-1]
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not final.is_cuda
        or final.dtype != torch.bfloat16
        or ref.dtype != torch.bfloat16
        or hidden % 8 != 0
    ):
        return _loop_cd_torch(final, ref, omega, omega_vec=omega_vec)
    if omega_vec is not None and final.ndim == 3:
        tokens, hc, _ = final.shape
        out = torch.empty_like(final)
        ov = omega_vec[:tokens].to(device=final.device, dtype=torch.float32).contiguous()
        _loop_cd_vec(hc, hidden)(
            final.contiguous(), ref.contiguous(), ov, out
        )
        return out
    if omega_vec is not None:
        return _loop_cd_torch(final, ref, omega, omega_vec=omega_vec)
    final_2d = final.reshape(-1, hidden).contiguous()
    ref_2d = ref.reshape(-1, hidden).contiguous()
    out_2d = torch.empty_like(final_2d)
    _loop_cd(hidden)(final_2d, ref_2d, out_2d, float(omega))
    return out_2d.view_as(final)


def selective_loop_merge_cd(
    s_curr: torch.Tensor,
    s_first: torch.Tensor,
    s_ref: torch.Tensor,
    pre_curr: torch.Tensor | None,
    pre_first: torch.Tensor | None,
    run_p1: torch.Tensor,
    omega: float,
    *,
    omega_vec: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Selectively merge halted Pass-0 tokens and looped Pass-1+ LoopCD tokens."""
    if s_curr.shape != s_first.shape or s_curr.shape != s_ref.shape:
        raise ValueError(
            f"selective_loop_merge_cd shape mismatch: "
            f"{s_curr.shape}, {s_first.shape}, {s_ref.shape}"
        )
    if s_curr.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {s_curr.shape}")
    tokens, hc, hidden = s_curr.shape
    if tokens == 0:
        return s_curr, pre_curr
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not s_curr.is_cuda
        or s_curr.dtype != torch.bfloat16
        or s_first.dtype != torch.bfloat16
        or s_ref.dtype != torch.bfloat16
        or hidden % 8 != 0
    ):
        return _selective_loop_merge_cd_torch(
            s_curr,
            s_first,
            s_ref,
            pre_curr,
            pre_first,
            run_p1,
            omega,
            omega_vec=omega_vec,
        )
    has_pre = pre_curr is not None and pre_first is not None
    device = s_curr.device
    out = torch.empty_like(s_curr)
    if has_pre:
        pre_out = torch.empty_like(pre_curr)
        pc_arg = pre_curr.contiguous()
        pf_arg = pre_first.contiguous()
    else:
        pre_out = _dummy_tensor(device, (1, 1), torch.float32)
        pc_arg = pre_out
        pf_arg = pre_out
    mask_u8 = run_p1[:tokens].to(device=device, dtype=torch.uint8).contiguous()
    if omega_vec is not None:
        ov = omega_vec[:tokens].to(device=device, dtype=torch.float32).contiguous()
        _selective_merge_cd_vec(hc, hidden, has_pre)(
            s_curr.contiguous(),
            s_first.contiguous(),
            s_ref.contiguous(),
            pc_arg,
            pf_arg,
            mask_u8,
            ov,
            out,
            pre_out,
        )
    else:
        _selective_merge_cd(hc, hidden, has_pre)(
            s_curr.contiguous(),
            s_first.contiguous(),
            s_ref.contiguous(),
            pc_arg,
            pf_arg,
            mask_u8,
            out,
            pre_out,
            float(omega),
        )
    return out, (pre_out if has_pre else (pre_first if pre_curr is None else pre_curr))


def _mask_u8(token_mask: torch.Tensor, m: int, device: torch.device) -> torch.Tensor:
    sub = token_mask[:m]
    if sub.device == device and sub.is_contiguous():
        if sub.dtype == torch.uint8:
            return sub
        if sub.dtype == torch.bool:
            return sub.view(torch.uint8)
    return sub.to(device=device, dtype=torch.uint8).contiguous()


def lora_bf16_add(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place ``y += cast(scale * ((x_f32 @ a) @ b))`` with PDL TileLang kernels."""
    if x.numel() == 0:
        return y
    k = a.shape[0]
    r = a.shape[1]
    n = b.shape[1]
    x_2d = x.reshape(-1, k)
    y_2d = y.reshape(-1, n)
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != b.dtype
        or a.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or x_2d.stride(1) != 1
        or y_2d.stride(1) != 1
    ):
        return _lora_add_torch(x, a, b, y, scale=scale, token_mask=token_mask)
    m = x_2d.shape[0]
    wd = _w_dtype_str(a.dtype)
    od = _out_dtype_str(y.dtype)
    mid = torch.empty((m, r), dtype=torch.float32, device=x.device)
    _lora_a_proj(k, r, wd)(x_2d, a, mid)
    if token_mask is not None:
        _lora_b_add(n, r, wd, od, True)(
            mid, b, y_2d, float(scale), _mask_u8(token_mask, m, x.device)
        )
    else:
        _lora_b_add(n, r, wd, od, False)(mid, b, y_2d, float(scale))
    return y


def lora_paired_add(
    x: torch.Tensor,
    a_cat: torch.Tensor,
    split_r: int,
    b0: torch.Tensor,
    b1: torch.Tensor,
    y: torch.Tensor,
    *,
    n0: int,
    scale0: float = 1.0,
    scale1: float = 1.0,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place paired LoRA add into contiguous ``y = [y0 | y1]``."""
    if x.numel() == 0:
        return y
    k = a_cat.shape[0]
    r_total = a_cat.shape[1]
    r0 = int(split_r)
    r1 = r_total - r0
    n1 = b1.shape[1]
    x_2d = x.reshape(-1, k)
    y_2d = y.reshape(-1, n0 + n1)
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or a_cat.dtype != b0.dtype
        or a_cat.dtype != b1.dtype
        or a_cat.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or x_2d.stride(1) != 1
        or y_2d.stride(1) != 1
    ):
        return _lora_paired_add_torch(
            x,
            a_cat,
            r0,
            b0,
            b1,
            y,
            n0=n0,
            scale0=scale0,
            scale1=scale1,
            token_mask=token_mask,
        )
    m = x_2d.shape[0]
    wd = _w_dtype_str(a_cat.dtype)
    od = _out_dtype_str(y.dtype)
    mid = torch.empty((m, r_total), dtype=torch.float32, device=x.device)
    _lora_a_proj(k, r_total, wd)(x_2d, a_cat, mid)
    if token_mask is not None:
        _lora_b_paired_add(n0, n1, r0, r1, wd, od, True)(
            mid,
            b0,
            b1,
            y_2d,
            float(scale0),
            float(scale1),
            _mask_u8(token_mask, m, x.device),
        )
    else:
        _lora_b_paired_add(n0, n1, r0, r1, wd, od, False)(
            mid, b0, b1, y_2d, float(scale0), float(scale1)
        )
    return y


def lora_mxfp8_add(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place ``y[:rows] += cast(scale * (dequant_mxfp8(xq, xsf) @ a @ b))``."""
    m = y.shape[0] if rows is None else int(rows)
    if m == 0:
        return y
    k = a.shape[0]
    r = a.shape[1]
    n = b.shape[1]
    y_2d = y.reshape(-1, n)[:m]
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not xq.is_cuda
        or xq.dtype != torch.float8_e4m3fn
        or k % 32 != 0
        or a.dtype != b.dtype
        or a.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or y_2d.stride(1) != 1
    ):
        return _lora_mxfp8_add_torch(
            xq, xsf, a, b, y, scale=scale, rows=m, token_mask=token_mask
        )
    wd = _w_dtype_str(a.dtype)
    od = _out_dtype_str(y.dtype)
    sf_u8 = xsf.view(torch.uint8)
    mid = torch.empty((m, r), dtype=torch.float32, device=xq.device)
    _lora_mxfp8_a_proj(k, r, wd)(xq, sf_u8, a, mid)
    if token_mask is not None:
        _lora_b_add(n, r, wd, od, True)(
            mid, b, y_2d, float(scale), _mask_u8(token_mask, m, xq.device)
        )
    else:
        _lora_b_add(n, r, wd, od, False)(mid, b, y_2d, float(scale))
    return y


def lora_mxfp8_paired_add(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a_cat: torch.Tensor,
    split_r: int,
    b0: torch.Tensor,
    b1: torch.Tensor,
    y: torch.Tensor,
    *,
    n0: int,
    scale0: float = 1.0,
    scale1: float = 1.0,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place paired MXFP8-input LoRA add into contiguous ``y[:rows] = [y0 | y1]``."""
    m = y.shape[0] if rows is None else int(rows)
    if m == 0:
        return y
    k = a_cat.shape[0]
    r_total = a_cat.shape[1]
    r0 = int(split_r)
    r1 = r_total - r0
    n1 = b1.shape[1]
    y_2d = y.reshape(-1, n0 + n1)[:m]
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not xq.is_cuda
        or xq.dtype != torch.float8_e4m3fn
        or k % 32 != 0
        or a_cat.dtype != b0.dtype
        or a_cat.dtype != b1.dtype
        or a_cat.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or y_2d.stride(1) != 1
    ):
        return _lora_mxfp8_paired_add_torch(
            xq,
            xsf,
            a_cat,
            r0,
            b0,
            b1,
            y,
            n0=n0,
            scale0=scale0,
            scale1=scale1,
            rows=m,
            token_mask=token_mask,
        )
    wd = _w_dtype_str(a_cat.dtype)
    od = _out_dtype_str(y.dtype)
    sf_u8 = xsf.view(torch.uint8)
    mid = torch.empty((m, r_total), dtype=torch.float32, device=xq.device)
    _lora_mxfp8_a_proj(k, r_total, wd)(xq, sf_u8, a_cat, mid)
    if token_mask is not None:
        _lora_b_paired_add(n0, n1, r0, r1, wd, od, True)(
            mid,
            b0,
            b1,
            y_2d,
            float(scale0),
            float(scale1),
            _mask_u8(token_mask, m, xq.device),
        )
    else:
        _lora_b_paired_add(n0, n1, r0, r1, wd, od, False)(
            mid, b0, b1, y_2d, float(scale0), float(scale1)
        )
    return y


def bora_bf16_add(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place BoRA add (BF16 input) with PDL TileLang kernels or exact fallback."""
    if x.numel() == 0:
        return y
    b_out, b_in, r = sigma.shape
    k = a.shape[0]
    n = b.shape[1]
    if k % b_in != 0 or n % b_out != 0:
        raise ValueError(
            f"BoRA dimensions incompatible: k={k} (b_in={b_in}), n={n} (b_out={b_out})"
        )
    in_blk = k // b_in
    out_blk = n // b_out
    x_2d = x.reshape(-1, k)
    y_2d = y.reshape(-1, n)
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != b.dtype
        or a.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or x_2d.stride(1) != 1
        or y_2d.stride(1) != 1
    ):
        return _bora_add_torch(
            x, a, b, sigma, y, scale=scale, token_mask=token_mask
        )
    m = x_2d.shape[0]
    wd = _w_dtype_str(a.dtype)
    od = _out_dtype_str(y.dtype)
    sig_f32 = (
        sigma
        if sigma.dtype == torch.float32 and sigma.is_contiguous()
        else sigma.to(torch.float32).contiguous()
    )
    mid = torch.empty((m, b_out, r), dtype=torch.float32, device=x.device)
    _bora_a_proj(b_in, in_blk, b_out, r, wd)(x_2d, a, sig_f32, mid)
    if token_mask is not None:
        _bora_b_add(b_out, out_blk, r, wd, od, True)(
            mid, b, y_2d, float(scale), _mask_u8(token_mask, m, x.device)
        )
    else:
        _bora_b_add(b_out, out_blk, r, wd, od, False)(mid, b, y_2d, float(scale))
    return y


def bora_mxfp8_add(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place BoRA add (MXFP8 input) with PDL TileLang kernels or exact fallback."""
    m = y.shape[0] if rows is None else int(rows)
    if m == 0:
        return y
    b_out, b_in, r = sigma.shape
    k = a.shape[0]
    n = b.shape[1]
    if k % b_in != 0 or n % b_out != 0:
        raise ValueError(
            f"BoRA dimensions incompatible: k={k} (b_in={b_in}), n={n} (b_out={b_out})"
        )
    in_blk = k // b_in
    out_blk = n // b_out
    y_2d = y.reshape(-1, n)[:m]
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not xq.is_cuda
        or xq.dtype != torch.float8_e4m3fn
        or in_blk % 32 != 0
        or a.dtype != b.dtype
        or a.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or y_2d.stride(1) != 1
    ):
        return _bora_mxfp8_add_torch(
            xq, xsf, a, b, sigma, y, scale=scale, rows=m, token_mask=token_mask
        )
    wd = _w_dtype_str(a.dtype)
    od = _out_dtype_str(y.dtype)
    sf_u8 = xsf.view(torch.uint8)
    sig_f32 = (
        sigma
        if sigma.dtype == torch.float32 and sigma.is_contiguous()
        else sigma.to(torch.float32).contiguous()
    )
    mid = torch.empty((m, b_out, r), dtype=torch.float32, device=xq.device)
    _bora_mxfp8_a_proj(b_in, in_blk, b_out, r, wd)(xq, sf_u8, a, sig_f32, mid)
    if token_mask is not None:
        _bora_b_add(b_out, out_blk, r, wd, od, True)(
            mid, b, y_2d, float(scale), _mask_u8(token_mask, m, xq.device)
        )
    else:
        _bora_b_add(b_out, out_blk, r, wd, od, False)(mid, b, y_2d, float(scale))
    return y


def loop_swiglu_add(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    y: torch.Tensor,
    *,
    token_mask: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> torch.Tensor:
    """In-place ``y += cast((silu(x @ w_gate) * (x @ w_up)) @ w_down)``."""
    if x.numel() == 0:
        return y
    k, d_mid = w_gate.shape
    n = w_down.shape[1]
    x_2d = x.reshape(-1, k)
    y_2d = y.reshape(-1, n)
    if (
        not use_tilelang
        or not _HAS_TILELANG
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or w_gate.dtype != w_up.dtype
        or w_gate.dtype != w_down.dtype
        or w_gate.dtype not in (torch.float32, torch.bfloat16)
        or y.dtype not in (torch.bfloat16, torch.float32)
        or x_2d.stride(1) != 1
        or y_2d.stride(1) != 1
    ):
        return _loop_swiglu_add_torch(
            x, w_gate, w_up, w_down, y, token_mask=token_mask
        )
    m = x_2d.shape[0]
    wd = _w_dtype_str(w_gate.dtype)
    od = _out_dtype_str(y.dtype)
    mid = torch.empty((m, d_mid), dtype=torch.float32, device=x.device)
    _loop_swiglu_gate_up(k, d_mid, wd)(x_2d, w_gate, w_up, mid)
    if token_mask is not None:
        _loop_swiglu_down_add(d_mid, n, wd, od, True)(
            mid, w_down, y_2d, _mask_u8(token_mask, m, x.device)
        )
    else:
        _loop_swiglu_down_add(d_mid, n, wd, od, False)(mid, w_down, y_2d)
    return y


__all__ = [
    "bora_add_calls",
    "bora_bf16_add",
    "bora_mxfp8_add",
    "bora_mxfp8_add_calls",
    "dequantize_mxfp8",
    "entry_calls",
    "is_tilelang_available",
    "loop_cd_call",
    "loop_cd_fused",
    "loop_cd_vec_call",
    "loop_swiglu_add",
    "loop_swiglu_add_calls",
    "lora_add_calls",
    "lora_bf16_add",
    "lora_mxfp8_add",
    "lora_mxfp8_add_calls",
    "lora_mxfp8_paired_add",
    "lora_mxfp8_paired_add_calls",
    "lora_paired_add",
    "lora_paired_add_calls",
    "selective_loop_merge_cd",
    "selective_loop_merge_cd_call",
    "selective_loop_merge_cd_vec_call",
    "workspace_entry",
]
if _HAS_TILELANG:
    __all__.extend(
        [
            "bora_a_proj_kernel",
            "bora_b_add_kernel",
            "bora_mxfp8_a_proj_kernel",
            "entry_blend_b_kernel",
            "entry_blend_b_ortho_kernel",
            "entry_ortho_proj_kernel",
            "entry_proj_a_kernel",
            "entry_swiglu_proj_a_kernel",
            "loop_cd_kernel",
            "loop_cd_vec_kernel",
            "loop_swiglu_down_add_kernel",
            "loop_swiglu_gate_up_kernel",
            "lora_a_proj_kernel",
            "lora_b_add_kernel",
            "lora_b_paired_add_kernel",
            "lora_mxfp8_a_proj_kernel",
            "selective_loop_merge_cd_kernel",
            "selective_loop_merge_cd_vec_kernel",
        ]
    )
