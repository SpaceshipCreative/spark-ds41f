# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recurrent-depth stem loop, WorkspaceEntry, per-pass SWA, and LoopCD-Hidden.

Based on the DeepSeek-V4.1 recurrent-depth stem loop, WorkspaceEntry, and
LoopCD-Hidden reference design and adapter format by Jason Titus
(https://github.com/jasontitus/dsv41-loop-eval,
https://github.com/jasontitus/mlx-stq-trainer).

Implements recurrent-depth execution of DeepSeek-V4.1's core decoder block
``[core_start, core_end)`` (default ``L24-35``) followed by an adapted coda
``[core_end, num_hidden_layers)`` (default ``L36-39``), matching ``exl3_mlx.loop``
and both ``sushi-dsv41-loop-v1`` and ``sushi-dsv41-loop-v2`` bundle formats:

- Prelude ``[0, core_start)`` runs once unadapted; its hyper-connection streams
  are folded into ``anchor_h`` (``[T, hc_mult, hidden]``) and ``anchor_pre``
  (``[T, hc_mult]``).
- Core ``[core_start, core_end)`` runs ``depth`` passes ``p = 0 .. depth - 1``:
  - Pass ``0`` takes ``anchor_h`` and ``anchor_pre`` with core LoRA off (unless
    ``bundle.control`` is ``True``) and writes/reads the base 128-token SWA
    cache.
  - Pass ``p >= 1`` blends ``anchor_h`` and the previous pass's folded core
    state ``s`` per hyper-connection stream via ``WorkspaceEntry`` (v1 ``tanh``
    or v2 ``rlt`` sigmoid gating with optional Birkhoff ``H_loop``, learned
    ``norm_s``/``norm_a``, ``pre_beta`` pre-mix blending, and ``tau_gs_delta``
    horizon conditioning), activates stem LoRA (with optional per-layer variable
    ranks, ``router_bias``, ``router_lora``, ``IterAdaLN`` norm deltas, and
    ``tau_lora_scale`` horizon scaling), and writes/reads pass ``p``'s dedicated
    128-token SWA cache while reusing immutable encoder global KV and candidate
    blocks.
- Optional ``LoopCD-Hidden`` (``cd_omega != 0`` when ``depth >= 2``) pushes the
  final pass's folded state away from ``s_prev`` (``cd_ref="prev"``) or
  ``s_first`` (``cd_ref="first"``) in FP32 and matches per-(token, stream) RMS
  back to the final pass before entering the coda.
- Coda ``[core_end, end_layer)`` runs once with coda stem LoRA active whenever
  ``depth > 1`` or ``bundle.control`` is ``True``.

Off unless ``DSV41_LOOP_DIR`` (or ``SPARK_DS41F_LOOP_DIR``) names an adapter
directory. When off, or when ``depth == 1`` and ``not bundle.control``, the
model allocates no extra caches and runs its unmodified forward path.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

try:
    from vllm.logger import init_logger
except ImportError:  # pragma: no cover - host-side unit tests without vllm
    init_logger = logging.getLogger


def _tp_info() -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return (
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
        )
    except (ImportError, AssertionError):  # pragma: no cover - host-side or uninitialized TP unit tests
        return 0, 1


logger = init_logger(__name__)

ENTRY_EPS: float = 1e-6
DEFAULT_RLT_GS_BIAS: float = -3.0
DEFAULT_HALT_THRESHOLD_PROBE: float = 0.5
DEFAULT_HALT_THRESHOLD_SHIFT: float = 0.15
SUPPORTED_EXPORT_FORMATS = frozenset(
    {
        "sushi-dsv41-loop-v1",
        "exl3-mlx-dsv41-loop-v1",
        "sushi-dsv41-loop-v2",
        "exl3-mlx-dsv41-loop-v2",
    }
)
SUPPORTED_ENTRY_GATE_MODES = frozenset({"tanh", "rlt"})
SUPPORTED_LORA_DTYPES = frozenset({"fp32", "bf16"})
SUPPORTED_SELECTIVE_MODES = frozenset({"off", "prefill_skip", "adaptive"})


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name)
        if val is not None:
            return val.strip()
    return default


def _parse_bool(raw: str, what: str) -> bool:
    low = raw.lower()
    if low in ("0", "false", "no", "off", ""):
        return False
    if low in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{what} must be a boolean (0/1/true/false), got {raw!r}")


def resolve_lora_dtype(name: str) -> torch.dtype:
    low = name.strip().lower()
    if low == "fp32":
        return torch.float32
    if low == "bf16":
        return torch.bfloat16
    raise ValueError(
        f"DSV41_LOOP_LORA_DTYPE must be 'fp32' or 'bf16', got {name!r}"
    )


def use_tilelang_loop_kernels() -> bool:
    """Whether fused TileLang PDL loop kernels are enabled by environment."""
    return _parse_bool(
        _env_first("SPARK_DS41F_LOOP_TILELANG", "DSV41_LOOP_TILELANG", default="1"),
        "DSV41_LOOP_TILELANG",
    )


@dataclass(frozen=True)
class LoopFFNContext:
    """Scoped stateless loop state carried across opaque FusedMoE calls."""

    lora_active: bool = False
    lora_scale_mult: float = 1.0
    is_final_pass: bool = True
    token_mask: torch.Tensor | None = None
    pass_idx: int = 0


_LOOP_FFN_STACK: list[LoopFFNContext] = []


@contextlib.contextmanager
def loop_ffn_context(
    *,
    lora_active: bool = False,
    lora_scale_mult: float = 1.0,
    is_final_pass: bool = True,
    token_mask: torch.Tensor | None = None,
    pass_idx: int = 0,
):
    """Propagate stateless per-pass FFN flags to router, shared MLP, and prefetch hooks."""
    _LOOP_FFN_STACK.append(
        LoopFFNContext(
            lora_active=lora_active,
            lora_scale_mult=float(lora_scale_mult),
            is_final_pass=is_final_pass,
            token_mask=token_mask,
            pass_idx=int(pass_idx),
        )
    )
    try:
        yield
    finally:
        _LOOP_FFN_STACK.pop()


def current_loop_ffn_context() -> LoopFFNContext | None:
    """Return active scoped FFN loop context, or ``None`` outside looped FFN."""
    return _LOOP_FFN_STACK[-1] if _LOOP_FFN_STACK else None


def _resolve_by_pass(
    mapping: dict[int, Any] | None,
    pass_idx: int,
    fallback: Any = None,
) -> Any:
    """Resolve pass-indexed tensor/tuple with clamp to largest trained pass ``<= pass_idx``."""
    if not mapping:
        return fallback
    hit = mapping.get(pass_idx)
    if hit is not None:
        return hit
    le_keys = [k for k in mapping if k <= pass_idx]
    if le_keys:
        return mapping[max(le_keys)]
    if fallback is not None:
        return fallback
    return mapping[min(mapping)]


def resolve_router_bias(
    module: Any,
    base_bias: torch.Tensor | None,
    *,
    lora_active: bool,
    pass_idx: int = 0,
) -> torch.Tensor | None:
    """Select pre-summed per-pass or shared Pass-1 router bias (0.00 ms swap)."""
    if not lora_active:
        return base_bias
    by_pass = getattr(module, "_dsv41_bias_by_pass", None)
    bias_p1 = getattr(module, "_dsv41_bias_p1", None)
    if by_pass:
        return _resolve_by_pass(by_pass, pass_idx, fallback=bias_p1)
    return bias_p1 if bias_p1 is not None else base_bias


def resolve_layerscale(
    layer: Any,
    *,
    lora_active: bool,
    pass_idx: int = 0,
) -> tuple[float, float]:
    """Select pre-computed ``(1 + attn_ls, 1 + ffn_ls)`` for Pass ``p >= 1`` (0.00 ms)."""
    if not lora_active:
        return 1.0, 1.0
    by_pass = getattr(layer, "_dsv41_layerscale_by_pass", None)
    if not by_pass:
        return 1.0, 1.0
    return _resolve_by_pass(by_pass, pass_idx, fallback=(1.0, 1.0))


def apply_indexer_weights_proj_lora(
    hidden_states: torch.Tensor,
    out: torch.Tensor,
    lora: Any,
    *,
    proj_scale: float = 1.0,
    lora_scale_mult: float = 1.0,
    token_mask: torch.Tensor | None = None,
    pass_idx: int = 0,
) -> torch.Tensor:
    """Add ``indexer.weights_proj`` LoRA/BoRA in-place onto ``out`` (zero de-fusion).

    Accounts for ``TileLangScaledLinearMethod``'s pre-folded ``proj_scale``
    ``(index_n_heads * 128) ** -0.5`` so the delta matches an unscaled reference
    LoRA multiplied by ``proj_scale``.
    """
    if lora is None or getattr(lora, "indexer_weights_proj", None) is None:
        return out
    eff_scale = float(lora.scale) * float(lora_scale_mult) * float(proj_scale)
    apply_site_lora_add(
        hidden_states,
        lora,
        "indexer_weights_proj",
        out,
        pass_idx=pass_idx,
        scale=eff_scale,
        token_mask=token_mask,
    )
    return out


@contextlib.contextmanager
def loop_pass_skip_context(
    pass1_skip: torch.Tensor | None,
    *,
    context: Any = None,
):
    """Temporarily set ``ForwardContext.is_padding`` to ``pass1_skip`` for Pass 1+.

    Invalidates cached ``_ds41_routing_mask`` while active so both
    ``TileLangGateRouter`` and ``DeepseekV4Attention._decode_is_padding`` mask
    halted rows to zero routed MoE reads and zero MLA/indexer KV reads, then
    restores both attributes cleanly on exit (including on exception).
    """
    if pass1_skip is None:
        yield None
        return
    ctx = context
    if ctx is None:
        try:
            from vllm.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            if is_forward_context_available():
                ctx = get_forward_context()
        except ImportError:  # pragma: no cover - host-side unit tests without vllm
            ctx = None
    if ctx is None:
        yield None
        return

    had_is_padding = hasattr(ctx, "is_padding")
    prev_is_padding = getattr(ctx, "is_padding", None)
    had_routing_mask = hasattr(ctx, "_ds41_routing_mask")
    prev_routing_mask = getattr(ctx, "_ds41_routing_mask", None)
    ctx.is_padding = pass1_skip
    if had_routing_mask:
        delattr(ctx, "_ds41_routing_mask")
    try:
        yield ctx
    finally:
        if had_is_padding:
            ctx.is_padding = prev_is_padding
        elif hasattr(ctx, "is_padding"):
            delattr(ctx, "is_padding")
        if had_routing_mask:
            ctx._ds41_routing_mask = prev_routing_mask
        elif hasattr(ctx, "_ds41_routing_mask"):
            delattr(ctx, "_ds41_routing_mask")


def mask_slot_mapping(
    slot_mapping: torch.Tensor,
    slot_skip_mask: torch.Tensor | None,
    rows: int | None = None,
) -> torch.Tensor:
    """Mask ``slot_mapping`` entries to ``-1`` wherever ``slot_skip_mask`` is True."""
    if slot_skip_mask is None:
        return slot_mapping
    n = slot_mapping.shape[0] if rows is None else min(int(rows), slot_mapping.shape[0])
    if n == 0:
        return slot_mapping
    skip = slot_skip_mask[:n].to(device=slot_mapping.device, dtype=torch.bool)
    neg_one = slot_mapping.new_full((), -1)
    if n == slot_mapping.shape[0]:
        return torch.where(skip, neg_one, slot_mapping)
    out = slot_mapping.clone()
    out[:n] = torch.where(skip, neg_one, slot_mapping[:n])
    return out


def should_mhc_pre_skip_bf16(
    *,
    ced_indices: Any,
    sp_rows: Any,
    lora_active: bool,
    attn_lora: Any,
    has_compressor: bool,
    has_indexer: bool,
    fused_wqa_wkv_mxfp8: bool,
    native_linear_method: bool,
    mhc_accepts_write_bf16: bool,
) -> bool:
    """Whether ``mhc.pre(write_bf16=False)`` is safe for an attention sublayer.

    When TileLang MXFP8-input LoRA is enabled (``use_tilelang=True``),
    ``_fused_wqa_wkv_proj`` reads ``x_q`` directly and never touches BF16
    ``hidden_states``, so ``write_bf16=False`` remains safe on adapted
    non-indexer / non-compressor layers.
    """
    if (
        ced_indices is not None
        or sp_rows is not None
        or has_compressor
        or has_indexer
        or not fused_wqa_wkv_mxfp8
        or not native_linear_method
        or not mhc_accepts_write_bf16
    ):
        return False
    if lora_active and attn_lora is not None:
        has_input_lora = (
            getattr(attn_lora, "wq_a", None) is not None
            or getattr(attn_lora, "wkv", None) is not None
        )
        if has_input_lora and not getattr(attn_lora, "use_tilelang", True):
            return False
    return True


@dataclass(frozen=True)
class LoopRuntimeConfig:
    loop_dir: str
    depth: int
    zero: bool
    cd_omega: float
    cd_ref: str
    anchor_only: bool
    use_tilelang: bool = True
    lora_dtype: str = "fp32"
    selective: str = "off"
    halt_threshold: float | None = None
    cd_adaptive: bool = False
    cd_damp_osc: bool = False
    cd_vel_scale: float = 1.0

    @classmethod
    def from_env(cls) -> LoopRuntimeConfig | None:
        loop_dir = _env_first("SPARK_DS41F_LOOP_DIR", "DSV41_LOOP_DIR")
        if not loop_dir:
            return None

        raw_depth = _env_first(
            "SPARK_DS41F_LOOP_DEPTH", "DSV41_LOOP_DEPTH", default="1"
        )
        try:
            depth = int(raw_depth)
        except ValueError:
            raise ValueError(
                f"DSV41_LOOP_DEPTH must be an integer >= 1, got {raw_depth!r}"
            ) from None
        if depth < 1:
            raise ValueError(f"DSV41_LOOP_DEPTH must be >= 1, got {depth}")

        zero = _parse_bool(
            _env_first("SPARK_DS41F_LOOP_ZERO", "DSV41_LOOP_ZERO", default="0"),
            "DSV41_LOOP_ZERO",
        )

        raw_omega = _env_first(
            "SPARK_DS41F_LOOP_CD_OMEGA", "DSV41_LOOP_CD_OMEGA", default="0.0"
        )
        try:
            cd_omega = float(raw_omega)
        except ValueError:
            raise ValueError(
                f"DSV41_LOOP_CD_OMEGA must be a finite float, got {raw_omega!r}"
            ) from None
        if not math.isfinite(cd_omega):
            raise ValueError(
                f"DSV41_LOOP_CD_OMEGA must be finite, got {cd_omega!r}"
            )

        cd_ref = _env_first(
            "SPARK_DS41F_LOOP_CD_REF", "DSV41_LOOP_CD_REF", default="prev"
        ).lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(
                f"DSV41_LOOP_CD_REF must be 'prev' or 'first', got {cd_ref!r}"
            )

        anchor_only = _parse_bool(
            _env_first(
                "SPARK_DS41F_LOOP_ANCHOR_ONLY",
                "DSV41_LOOP_ANCHOR_ONLY",
                default="0",
            ),
            "DSV41_LOOP_ANCHOR_ONLY",
        )
        use_tilelang = _parse_bool(
            _env_first(
                "SPARK_DS41F_LOOP_TILELANG", "DSV41_LOOP_TILELANG", default="1"
            ),
            "DSV41_LOOP_TILELANG",
        )
        lora_dtype = _env_first(
            "SPARK_DS41F_LOOP_LORA_DTYPE",
            "DSV41_LOOP_LORA_DTYPE",
            default="fp32",
        ).lower()
        # Validate eagerly (fail-closed)
        resolve_lora_dtype(lora_dtype)

        selective = _env_first(
            "SPARK_DS41F_LOOP_SELECTIVE",
            "DSV41_LOOP_SELECTIVE",
            default="off",
        ).lower()
        if selective not in SUPPORTED_SELECTIVE_MODES:
            raise ValueError(
                f"DSV41_LOOP_SELECTIVE must be one of "
                f"{sorted(SUPPORTED_SELECTIVE_MODES)}, got {selective!r}"
            )

        raw_thresh = _env_first(
            "SPARK_DS41F_LOOP_HALT_THRESHOLD",
            "DSV41_LOOP_HALT_THRESHOLD",
            default="",
        )
        halt_threshold: float | None = None
        if raw_thresh:
            try:
                halt_threshold = float(raw_thresh)
            except ValueError:
                raise ValueError(
                    f"DSV41_LOOP_HALT_THRESHOLD must be a finite float, got {raw_thresh!r}"
                ) from None
            if not math.isfinite(halt_threshold):
                raise ValueError(
                    f"DSV41_LOOP_HALT_THRESHOLD must be finite, got {halt_threshold!r}"
                )

        cd_adaptive = _parse_bool(
            _env_first(
                "SPARK_DS41F_LOOP_CD_ADAPTIVE",
                "DSV41_LOOP_CD_ADAPTIVE",
                default="0",
            ),
            "DSV41_LOOP_CD_ADAPTIVE",
        )
        cd_damp_osc = _parse_bool(
            _env_first(
                "SPARK_DS41F_LOOP_CD_DAMP_OSC",
                "DSV41_LOOP_CD_DAMP_OSC",
                default="0",
            ),
            "DSV41_LOOP_CD_DAMP_OSC",
        )
        raw_vel_scale = _env_first(
            "SPARK_DS41F_LOOP_CD_VEL_SCALE",
            "DSV41_LOOP_CD_VEL_SCALE",
            default="1.0",
        )
        try:
            cd_vel_scale = float(raw_vel_scale)
        except ValueError:
            raise ValueError(
                f"DSV41_LOOP_CD_VEL_SCALE must be a finite float >= 0, got {raw_vel_scale!r}"
            ) from None
        if not math.isfinite(cd_vel_scale) or cd_vel_scale < 0.0:
            raise ValueError(
                f"DSV41_LOOP_CD_VEL_SCALE must be finite and >= 0, got {cd_vel_scale!r}"
            )

        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
            use_tilelang=use_tilelang,
            lora_dtype=lora_dtype,
            selective=selective,
            halt_threshold=halt_threshold,
            cd_adaptive=cd_adaptive,
            cd_damp_osc=cd_damp_osc,
            cd_vel_scale=cd_vel_scale,
        )


def sinkhorn_birkhoff(
    logits: torch.Tensor,
    iters: int = 10,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project unconstrained ``[hc, hc]`` logits onto the doubly-stochastic Birkhoff polytope."""
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError(
            f"sinkhorn_birkhoff expects square 2D [hc, hc] tensor, got {tuple(logits.shape)}"
        )
    x = logits.to(torch.float32)
    x = torch.exp(x - x.max())
    for _ in range(iters):
        x = x / (x.sum(dim=-1, keepdim=True) + eps)
        x = x / (x.sum(dim=-2, keepdim=True) + eps)
    return x


def _rms(x: torch.Tensor) -> torch.Tensor:
    """RMS along last dimension in FP32 with ``epsilon = 1e-6``."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    entry_gate_mode: str = "tanh",
    gs_bias: float = DEFAULT_RLT_GS_BIAS,
    h_loop: torch.Tensor | None = None,
    norm_s: torch.Tensor | None = None,
    norm_a: torch.Tensor | None = None,
    tau_gs_delta: torch.Tensor | None = None,
    tau: float = 0.0,
    a_up: torch.Tensor | None = None,
    ortho_inj: bool = False,
) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream (``[T, hc_mult, hidden]``).

    Supports v1 (``entry_gate_mode="tanh"``) and v2 (``entry_gate_mode="rlt"``)
    along with optional Birkhoff stream mixing ``h_loop``, learned ``norm_s``/``norm_a``
    weights, horizon conditioning ``tau_gs_delta``, SwiGLU ``a_up``, and ``ortho_inj``.
    """
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if entry_gate_mode not in SUPPORTED_ENTRY_GATE_MODES:
        raise ValueError(f"unsupported entry_gate_mode {entry_gate_mode!r}")
    if zero_short_circuit and entry_gate_mode == "tanh":
        if (
            torch.count_nonzero(gs) == 0
            and (gm is None or torch.count_nonzero(gm) == 0)
        ):
            return anchor

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns = sf / rms_sf
    na = af / rms_af
    if norm_s is not None:
        ns = ns * norm_s.to(torch.float32)
    if norm_a is not None:
        na = na * norm_a.to(torch.float32)
    s_hat = ns * (rms_af / _rms(ns))
    s_mixed = (
        torch.einsum("ij,tjd->tid", h_loop.to(torch.float32), s_hat)
        if h_loop is not None
        else s_hat
    )
    pair = torch.cat((ns, na), dim=-1)
    if a_up is not None:
        gate = torch.matmul(pair, a.to(torch.float32))
        up = torch.matmul(pair, a_up.to(torch.float32))
        delta = torch.matmul(
            torch.nn.functional.silu(gate) * up, b.to(torch.float32)
        )
    else:
        delta = torch.matmul(
            torch.matmul(pair, a.to(torch.float32)), b.to(torch.float32)
        )
    if ortho_inj:
        proj_coeff = torch.sum(s_mixed * af, dim=-1, keepdim=True) / (
            torch.sum(af * af, dim=-1, keepdim=True) + ENTRY_EPS
        )
        s_term = s_mixed - proj_coeff * af
    else:
        s_term = s_mixed - af
    gs_eff = gs.to(torch.float32)
    if tau_gs_delta is not None and tau != 0.0:
        gs_eff = gs_eff + float(tau) * tau_gs_delta.to(torch.float32)
    if entry_gate_mode == "rlt":
        alpha = torch.sigmoid(gs_eff + float(gs_bias))
        out = af + alpha * s_term + delta
    else:
        if gm is None:
            raise ValueError("entry_gate_mode='tanh' requires gm tensor")
        out = af + torch.tanh(gs_eff) * s_term + gm.to(torch.float32) * delta
    return out.to(anchor.dtype)


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    *,
    omega_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """LoopCD-Hidden contrast in FP32 with per-(token, stream) RMS matching."""
    if omega_vec is None and omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    if omega_vec is not None:
        w = omega_vec.to(device=mf.device, dtype=torch.float32)
        while w.ndim < mf.ndim:
            w = w.unsqueeze(-1)
        pushed = mf + w * (mf - rf)
    else:
        pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms(mf) / _rms(pushed))
    return out.to(final.dtype)


def compute_adaptive_cd_omega(
    s_curr: torch.Tensor,
    s_ref: torch.Tensor,
    cd_omega: float,
    *,
    adaptive: bool = False,
    damp_osc: bool = False,
    vel_scale: float = 1.0,
    s_prev: torch.Tensor | None = None,
    s_prev2: torch.Tensor | None = None,
    halt_probs: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Compute per-token effective LoopCD ``omega_eff[t]`` with zero host sync.

    - ``adaptive=True`` scales ``cd_omega`` by ``clamp(vel_scale * ||s_curr - s_ref|| / (||s_ref|| + eps), 0, 1)``
      and (when ``halt_probs`` is provided) by ``clamp(1 - halt_probs, 0, 1)``.
    - ``damp_osc=True`` with ``s_prev`` and ``s_prev2`` (``depth >= 3``) scales
      by ``max(0, 1 + cos_dir)`` whenever ``cos_dir < 0``.
    """
    if cd_omega == 0.0 or (not adaptive and not damp_osc):
        return None
    t = s_curr.shape[0]
    omega_eff = torch.full(
        (t,), float(cd_omega), dtype=torch.float32, device=s_curr.device
    )
    if adaptive:
        sc = s_curr.to(torch.float32).reshape(t, -1)
        sr = s_ref.to(torch.float32).reshape(t, -1)
        vel = torch.linalg.vector_norm(sc - sr, dim=-1) / (
            torch.linalg.vector_norm(sr, dim=-1) + ENTRY_EPS
        )
        omega_eff = omega_eff * torch.clamp(float(vel_scale) * vel, 0.0, 1.0)
        if halt_probs is not None:
            hp = halt_probs[:t].to(device=omega_eff.device, dtype=torch.float32)
            omega_eff = omega_eff * torch.clamp(1.0 - hp, 0.0, 1.0)
    if damp_osc and s_prev is not None and s_prev2 is not None:
        sp = s_prev.to(torch.float32).reshape(t, -1)
        sp2 = s_prev2.to(torch.float32).reshape(t, -1)
        sc = s_curr.to(torch.float32).reshape(t, -1)
        d_curr = sc - sp
        d_prev = sp - sp2
        dot = torch.sum(d_curr * d_prev, dim=-1)
        denom = (
            torch.linalg.vector_norm(d_curr, dim=-1)
            * torch.linalg.vector_norm(d_prev, dim=-1)
            + ENTRY_EPS
        )
        cos_dir = dot / denom
        osc_damp = torch.where(
            cos_dir < 0.0,
            torch.clamp(1.0 + cos_dir, min=0.0),
            torch.ones_like(cos_dir),
        )
        omega_eff = omega_eff * osc_damp
    return omega_eff


def _is_exact_pow2_scale(scale: float) -> bool:
    return math.isfinite(scale) and scale > 0.0 and math.frexp(scale)[0] == 0.5


def _can_fold_pow2_scale(tensors: list[torch.Tensor], scale: float) -> bool:
    if not _is_exact_pow2_scale(scale):
        return False
    if scale == 1.0:
        return True
    for t in tensors:
        scaled = t * scale
        if not (torch.isfinite(scaled).all() and torch.equal(scaled / scale, t)):
            return False
    return True


def lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``(scale * ((x_f32 @ a) @ b)).to(out_dtype)`` in FP32."""
    if a.dtype != torch.float32:
        a = a.to(torch.float32)
    if b.dtype != torch.float32:
        b = b.to(torch.float32)
    z = torch.matmul(torch.matmul(x.to(torch.float32), a), b)
    if scale != 1.0:
        z = z * float(scale)
    return z.to(out_dtype)


def paired_lora_deltas(
    x: torch.Tensor,
    a_cat: torch.Tensor,
    split_r: int,
    b0: torch.Tensor,
    b1: torch.Tensor,
    scale0: float,
    scale1: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute two LoRA deltas sharing input ``x`` with one FP32 cast and one A GEMM."""
    if a_cat.dtype != torch.float32:
        a_cat = a_cat.to(torch.float32)
    if b0.dtype != torch.float32:
        b0 = b0.to(torch.float32)
    if b1.dtype != torch.float32:
        b1 = b1.to(torch.float32)
    mid = torch.matmul(x.to(torch.float32), a_cat)
    z0 = torch.matmul(mid[..., :split_r], b0)
    z1 = torch.matmul(mid[..., split_r:], b1)
    if scale0 != 1.0:
        z0 = z0 * float(scale0)
    if scale1 != 1.0:
        z1 = z1 * float(scale1)
    return z0.to(out_dtype), z1.to(out_dtype)


def apply_lora_add(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``y += cast(scale * (x_f32 @ a @ b))`` via PDL TileLang or PyTorch."""
    if use_tilelang and x.is_cuda:
        from spark_ds41.tilelang.loop import lora_bf16_add

        return lora_bf16_add(
            x, a, b, y, scale=scale, use_tilelang=True, token_mask=token_mask
        )
    delta = lora_delta(x, a, b, scale, y.dtype)
    if token_mask is None:
        y.add_(delta)
    else:
        m = token_mask[: y.shape[0]].to(device=y.device, dtype=torch.bool)
        while m.ndim < y.ndim:
            m = m.unsqueeze(-1)
        y.copy_(torch.where(m, y + delta, y))
    return y


def apply_paired_lora_add(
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
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place paired LoRA add into ``y = [y0 | y1]`` via PDL TileLang or PyTorch."""
    if use_tilelang and x.is_cuda:
        from spark_ds41.tilelang.loop import lora_paired_add

        return lora_paired_add(
            x,
            a_cat,
            split_r,
            b0,
            b1,
            y,
            n0=n0,
            scale0=scale0,
            scale1=scale1,
            use_tilelang=True,
            token_mask=token_mask,
        )
    d0, d1 = paired_lora_deltas(x, a_cat, split_r, b0, b1, scale0, scale1, y.dtype)
    if token_mask is None:
        y[..., :n0].add_(d0)
        y[..., n0:].add_(d1)
    else:
        m = token_mask[: y.shape[0]].to(device=y.device, dtype=torch.bool)
        while m.ndim < y.ndim:
            m = m.unsqueeze(-1)
        y[..., :n0].copy_(torch.where(m, y[..., :n0] + d0, y[..., :n0]))
        y[..., n0:].copy_(torch.where(m, y[..., n0:] + d1, y[..., n0:]))
    return y


def apply_lora_mxfp8_add(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    rows: int | None = None,
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place MXFP8-input LoRA add via PDL TileLang (CUDA) or exact PyTorch fallback."""
    from spark_ds41.tilelang.loop import lora_mxfp8_add

    return lora_mxfp8_add(
        xq,
        xsf,
        a,
        b,
        y,
        scale=scale,
        rows=rows,
        use_tilelang=use_tilelang,
        token_mask=token_mask,
    )


def apply_paired_lora_mxfp8_add(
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
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place MXFP8-input paired LoRA add into ``y = [y0 | y1]``."""
    from spark_ds41.tilelang.loop import lora_mxfp8_paired_add

    return lora_mxfp8_paired_add(
        xq,
        xsf,
        a_cat,
        split_r,
        b0,
        b1,
        y,
        n0=n0,
        scale0=scale0,
        scale1=scale1,
        rows=rows,
        use_tilelang=use_tilelang,
        token_mask=token_mask,
    )


def grouped_wo_a_lora_delta(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
    *,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped ``wo_a`` LoRA delta over local attention head groups.

    Args:
        x_groups: ``[T, G_local, group_in]`` BF16 inverse-rotated attention outputs
        a_groups: ``[G_local, group_in, r]`` FP32 or BF16
        b_groups: ``[G_local, r, group_out]`` FP32 or BF16
        token_mask: optional ``[T]`` bool/uint8 mask; masked-out rows return exact 0
    Returns:
        ``[T, G_local, group_out]`` in ``out_dtype``.
    """
    if a_groups.dtype != torch.float32:
        a_groups = a_groups.to(torch.float32)
    if b_groups.dtype != torch.float32:
        b_groups = b_groups.to(torch.float32)
    xf = x_groups.to(torch.float32)
    xt = xf.transpose(0, 1)
    mid = torch.bmm(xt, a_groups)
    out = torch.bmm(mid, b_groups).transpose(0, 1)
    if scale != 1.0:
        out = out * float(scale)
    res = out.to(out_dtype)
    if token_mask is not None:
        m = token_mask[: res.shape[0]].to(device=res.device, dtype=torch.bool)
        while m.ndim < res.ndim:
            m = m.unsqueeze(-1)
        res = torch.where(m, res, torch.zeros_like(res))
    return res


@dataclass(frozen=True)
class BoRAShardSpec:
    """Block-alignment metadata for TP-sharded BoRA without extra AllReduces.

    When ``in_spans is None`` and ``out_slice is None``, the shard is block-aligned
    (e.g. TP=1, 2, 4 with ``b=4``) and runs the fused TileLang BoRA kernels directly.
    When TP splits a BoRA block (e.g. TP=3 with ``b=4``), ``in_spans`` (RowParallel)
    or ``out_slice`` (ColumnParallel) gives exact mathematical reconstruction with
    zero extra AllReduces.
    """

    b_total: int
    in_blk: int
    out_blk: int
    in_spans: tuple[tuple[int, int, int], ...] | None = None  # (local_lo, local_hi, global_j)
    out_slice: tuple[int, int, int] | None = None  # (slice_start, slice_len, local_width)

    @property
    def is_aligned(self) -> bool:
        return self.in_spans is None and self.out_slice is None


def _bora_unaligned_add_torch(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    spec: BoRAShardSpec,
    *,
    scale: float = 1.0,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    b_out, b_in, r = sigma.shape
    x_2d = x.reshape(-1, a.shape[0]).to(torch.float32)
    m = x_2d.shape[0]
    a_f32 = a.to(torch.float32)
    b_f32 = b.to(torch.float32)
    sig_f32 = sigma.to(torch.float32)

    if spec.in_spans is not None:
        h = torch.zeros((m, b_in, r), dtype=torch.float32, device=x_2d.device)
        for lo, hi, gj in spec.in_spans:
            h[:, gj, :] = h[:, gj, :] + torch.matmul(x_2d[:, lo:hi], a_f32[lo:hi, :])
    else:
        xb = x_2d.reshape(m, b_in, spec.in_blk)
        ab = a_f32.reshape(b_in, spec.in_blk, r)
        h = torch.einsum("tju,juk->tjk", xb, ab)

    z = torch.einsum("ijk,tjk->tik", sig_f32, h)
    bb = b_f32.reshape(r, b_out, spec.out_blk).permute(1, 0, 2)
    out = torch.einsum("tik,ikv->tiv", z, bb).reshape(m, b_out * spec.out_blk)
    if scale != 1.0:
        out = out * float(scale)

    if spec.out_slice is not None:
        s0, slen, local_w = spec.out_slice
        if slen == local_w:
            out = out[:, s0 : s0 + slen]
        else:
            padded = out.new_zeros((m, local_w))
            padded[:, :slen] = out[:, s0 : s0 + slen]
            out = padded

    delta = out.to(y.dtype)
    if token_mask is not None:
        mask = token_mask[:m].to(device=y.device, dtype=torch.bool)
        while mask.ndim < delta.ndim:
            mask = mask.unsqueeze(-1)
        y_2d = y.reshape(m, -1)
        y_2d.copy_(torch.where(mask, y_2d + delta, y_2d))
    else:
        y.reshape(m, -1).add_(delta)
    return y


def apply_bora_add(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    spec: BoRAShardSpec | None = None,
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place BoRA add (BF16/FP32 input) with exact TP sharding."""
    if spec is not None and not spec.is_aligned:
        return _bora_unaligned_add_torch(
            x, a, b, sigma, y, spec, scale=scale, token_mask=token_mask
        )
    from spark_ds41.tilelang.loop import bora_bf16_add

    return bora_bf16_add(
        x,
        a,
        b,
        sigma,
        y,
        scale=scale,
        token_mask=token_mask,
        use_tilelang=use_tilelang,
    )


def apply_bora_mxfp8_add(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 1.0,
    rows: int | None = None,
    spec: BoRAShardSpec | None = None,
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place MXFP8-input BoRA add with exact TP sharding."""
    m = y.shape[0] if rows is None else int(rows)
    if spec is not None and not spec.is_aligned:
        from spark_ds41.tilelang.loop import dequantize_mxfp8

        x_f32 = dequantize_mxfp8(xq, xsf, rows=m)
        return _bora_unaligned_add_torch(
            x_f32, a, b, sigma, y[:m], spec, scale=scale, token_mask=token_mask
        )
    from spark_ds41.tilelang.loop import bora_mxfp8_add

    return bora_mxfp8_add(
        xq,
        xsf,
        a,
        b,
        sigma,
        y,
        scale=scale,
        rows=m,
        token_mask=token_mask,
        use_tilelang=use_tilelang,
    )


def apply_site_lora_add(
    x: torch.Tensor,
    lora: Any,
    site: str,
    y: torch.Tensor,
    *,
    pass_idx: int = 0,
    scale: float | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve pass-split ``B_p`` + optional BoRA ``sigma`` for ``site`` and add into ``y``."""
    resolved = lora.resolve_site(site, pass_idx)
    if resolved is None:
        return y
    a, b, sigma, spec = resolved
    eff_scale = float(lora.scale) if scale is None else float(scale)
    use_tl = getattr(lora, "use_tilelang", True)
    if sigma is not None:
        return apply_bora_add(
            x,
            a,
            b,
            sigma,
            y,
            scale=eff_scale,
            spec=spec,
            use_tilelang=use_tl,
            token_mask=token_mask,
        )
    return apply_lora_add(
        x,
        a,
        b,
        y,
        scale=eff_scale,
        use_tilelang=use_tl,
        token_mask=token_mask,
    )


def apply_site_lora_mxfp8_add(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    lora: Any,
    site: str,
    y: torch.Tensor,
    *,
    pass_idx: int = 0,
    scale: float | None = None,
    rows: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve pass-split ``B_p`` + optional BoRA ``sigma`` for MXFP8-input ``site``."""
    resolved = lora.resolve_site(site, pass_idx)
    if resolved is None:
        return y
    a, b, sigma, spec = resolved
    eff_scale = float(lora.scale) if scale is None else float(scale)
    use_tl = getattr(lora, "use_tilelang", True)
    if sigma is not None:
        return apply_bora_mxfp8_add(
            xq,
            xsf,
            a,
            b,
            sigma,
            y,
            scale=eff_scale,
            rows=rows,
            spec=spec,
            use_tilelang=use_tl,
            token_mask=token_mask,
        )
    return apply_lora_mxfp8_add(
        xq,
        xsf,
        a,
        b,
        y,
        scale=eff_scale,
        rows=rows,
        use_tilelang=use_tl,
        token_mask=token_mask,
    )


def apply_loop_swiglu_add(
    x: torch.Tensor,
    loop_mlp: Any,
    y: torch.Tensor,
    *,
    use_tilelang: bool = True,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``y += cast((silu(x @ w_gate) * (x @ w_up)) @ w_down)``."""
    from spark_ds41.tilelang.loop import loop_swiglu_add

    return loop_swiglu_add(
        x,
        loop_mlp.w_gate,
        loop_mlp.w_up,
        loop_mlp.w_down,
        y,
        token_mask=token_mask,
        use_tilelang=use_tilelang,
    )


@dataclass
class HaltProbeWeights:
    """Optional linear halting probe loaded from ``halt.safetensors``."""

    proj_w: torch.Tensor  # [hc*D, 1] or [D, 1] fp32
    proj_b: torch.Tensor  # [1] fp32

    def to(self, device: torch.device) -> HaltProbeWeights:
        return HaltProbeWeights(
            proj_w=self.proj_w.to(device=device, dtype=torch.float32).contiguous(),
            proj_b=self.proj_b.to(device=device, dtype=torch.float32).contiguous(),
        )


def compute_halt_probs(
    s_0: torch.Tensor,
    halt_weights: HaltProbeWeights,
) -> torch.Tensor:
    """Compute per-token ``[T]`` FP32 continue/halt probe probability (zero host sync)."""
    if s_0.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {s_0.shape}")
    t, hc, d = s_0.shape
    sf = s_0.to(torch.float32)
    w = halt_weights.proj_w.to(device=s_0.device, dtype=torch.float32)
    b = halt_weights.proj_b.to(device=s_0.device, dtype=torch.float32).reshape(-1)[0]
    if w.shape[0] == hc * d:
        feat = sf.reshape(t, hc * d)
    elif w.shape[0] == d:
        feat = sf.mean(dim=1)
    else:
        raise ValueError(
            f"halt probe proj_w input dim {w.shape[0]} incompatible with "
            f"(hc={hc}, D={d})"
        )
    return torch.sigmoid(torch.matmul(feat, w).squeeze(-1) + b)


def compute_halt_mask(
    anchor_h: torch.Tensor,
    s_0: torch.Tensor,
    threshold: float,
    *,
    halt_weights: HaltProbeWeights | None = None,
    existing_is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token Pass-1 execution and skip masks with zero host sync.

    Both ``anchor_h`` and ``s_0`` come from deterministic rank-order reductions,
    so the resulting ``(run_p1, pass1_skip)`` tensors are bit-identical across
    every TP rank.

    Returns:
        ``(run_p1, pass1_skip)`` where:
        - ``run_p1`` is ``[T]`` ``torch.bool`` (True for active tokens running Pass 1+)
        - ``pass1_skip`` is ``torch.bool`` (True for tokens skipped on Pass 1+,
          preserving ``existing_is_padding`` length if longer than ``T``).
    """
    if anchor_h.shape != s_0.shape:
        raise ValueError(f"anchor_h shape {anchor_h.shape} != s_0 shape {s_0.shape}")
    if anchor_h.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor_h.shape}")
    t, hc, d = anchor_h.shape

    if halt_weights is not None:
        prob = compute_halt_probs(s_0, halt_weights)
        run_p1 = prob >= float(threshold)
    else:
        af = anchor_h.to(torch.float32).reshape(t, hc * d)
        sf = s_0.to(torch.float32).reshape(t, hc * d)
        diff_norm = torch.linalg.vector_norm(sf - af, dim=-1)
        anc_norm = torch.linalg.vector_norm(af, dim=-1)
        rel_shift = diff_norm / (anc_norm + ENTRY_EPS)
        run_p1 = rel_shift >= float(threshold)

    if existing_is_padding is not None:
        pad = existing_is_padding.to(device=run_p1.device, dtype=torch.bool)
        pad_t = pad[:t]
        run_p1 = run_p1 & (~pad_t)
        if pad.shape[0] == t:
            pass1_skip = pad | (~run_p1)
        else:
            pass1_skip = pad.clone()
            pass1_skip[:t] = pad_t | (~run_p1)
    else:
        pass1_skip = ~run_p1
    return run_p1, pass1_skip


def selective_loop_merge_cd(
    s_curr: torch.Tensor,
    s_first: torch.Tensor,
    s_ref: torch.Tensor,
    pre_curr: torch.Tensor | None,
    pre_first: torch.Tensor | None,
    run_p1: torch.Tensor,
    omega: float = 0.0,
    *,
    omega_vec: torch.Tensor | None = None,
    use_tilelang: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Selectively merge looped tokens (with optional LoopCD) and halted Pass-0 tokens."""
    from spark_ds41.tilelang.loop import selective_loop_merge_cd as _tl_merge

    return _tl_merge(
        s_curr,
        s_first,
        s_ref,
        pre_curr,
        pre_first,
        run_p1,
        omega=omega,
        omega_vec=omega_vec,
        use_tilelang=use_tilelang,
    )


def pad_and_slice_column(
    b: torch.Tensor,
    start: int,
    width: int,
    total_padded: int | None = None,
) -> torch.Tensor:
    """Slice ``b[:, start : start + width]`` after optional right zero-padding."""
    target = max(b.shape[1], start + width) if total_padded is None else total_padded
    if b.shape[1] > target or start + width > target:
        raise ValueError(
            f"column LoRA B shape {tuple(b.shape)} incompatible with "
            f"slice [{start}:{start + width}] in padded width {target}"
        )
    if b.shape[1] < target:
        pad = b.new_zeros((b.shape[0], target - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    return b[:, start : start + width].contiguous()


def pad_and_slice_row(
    a: torch.Tensor,
    start: int,
    width: int,
    total_padded: int | None = None,
) -> torch.Tensor:
    """Slice ``a[start : start + width, :]`` after optional bottom zero-padding."""
    target = max(a.shape[0], start + width) if total_padded is None else total_padded
    if a.shape[0] > target or start + width > target:
        raise ValueError(
            f"row LoRA A shape {tuple(a.shape)} incompatible with "
            f"slice [{start}:{start + width}] in padded height {target}"
        )
    if a.shape[0] < target:
        pad = a.new_zeros((target - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    return a[start : start + width, :].contiguous()


@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor | None  # [hc, D] fp32 (required for tanh, optional for rlt)
    a: torch.Tensor  # [2*D, r] fp32
    b: torch.Tensor  # [r, D] fp32
    is_zero: bool
    entry_gate_mode: str = "tanh"
    gs_bias: float = DEFAULT_RLT_GS_BIAS
    h_loop_logits: torch.Tensor | None = None  # [hc, hc] fp32 unconstrained
    h_loop: torch.Tensor | None = None  # [hc, hc] fp32 doubly-stochastic (precomputed)
    norm_s: torch.Tensor | None = None  # [D] fp32
    norm_a: torch.Tensor | None = None  # [D] fp32
    pre_beta: torch.Tensor | None = None  # [hc] fp32 logits
    pre_beta_sig: torch.Tensor | None = None  # [hc] fp32 sigmoid(pre_beta)
    tau_gs_delta: torch.Tensor | None = None  # [hc, D] fp32
    a_up: torch.Tensor | None = None  # [2*D, r] fp32 (WorkspaceEntryV2 SwiGLU)
    ortho_inj: bool = False  # WorkspaceEntryV2 orthogonal injection

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            return (
                None
                if t is None
                else t.to(device=device, dtype=torch.float32).contiguous()
            )

        h_loop_ds = self.h_loop
        if h_loop_ds is None and self.h_loop_logits is not None:
            h_loop_ds = sinkhorn_birkhoff(self.h_loop_logits, iters=10)
        pre_beta_sig = self.pre_beta_sig
        if pre_beta_sig is None and self.pre_beta is not None:
            pre_beta_sig = torch.sigmoid(self.pre_beta.to(torch.float32))
        return WorkspaceEntryWeights(
            gs=self.gs.to(device=device, dtype=torch.float32).contiguous(),
            gm=_mv(self.gm),
            a=self.a.to(device=device, dtype=torch.float32).contiguous(),
            b=self.b.to(device=device, dtype=torch.float32).contiguous(),
            is_zero=self.is_zero,
            entry_gate_mode=self.entry_gate_mode,
            gs_bias=self.gs_bias,
            h_loop_logits=_mv(self.h_loop_logits),
            h_loop=_mv(h_loop_ds),
            norm_s=_mv(self.norm_s),
            norm_a=_mv(self.norm_a),
            pre_beta=_mv(self.pre_beta),
            pre_beta_sig=_mv(pre_beta_sig),
            tau_gs_delta=_mv(self.tau_gs_delta),
            a_up=_mv(self.a_up),
            ortho_inj=self.ortho_inj,
        )

    def resolve_gs_eff(self, tau: float = 0.0) -> torch.Tensor:
        """Compute effective gate tensor including ``tau_gs_delta`` and RLT ``gs_bias``."""
        gs_eff = self.gs.to(torch.float32)
        if self.tau_gs_delta is not None and tau != 0.0:
            gs_eff = gs_eff + float(tau) * self.tau_gs_delta.to(torch.float32)
        if self.entry_gate_mode == "rlt":
            gs_eff = gs_eff + float(self.gs_bias)
        return gs_eff.contiguous()

    def anchor_only(self) -> WorkspaceEntryWeights:
        """Zero state-reading gates and ``a[:D]`` (``exl3_mlx.loop.anchor_only_loop``)."""
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        a_up_anc = None
        if self.a_up is not None:
            a_up_anc = self.a_up.clone()
            a_up_anc[:d, :].zero_()
        if self.entry_gate_mode == "rlt":
            # sigmoid(-100 + gs_bias) == 0.0 exactly in IEEE FP32 without -inf/NaN risk.
            gs_off = torch.full_like(self.gs, -100.0)
            is_zero = bool(torch.count_nonzero(self.b) == 0)
            gm_out = None if self.gm is None else self.gm.clone()
        else:
            gs_off = torch.zeros_like(self.gs)
            gm_out = None if self.gm is None else self.gm.clone()
            is_zero = bool(gm_out is None or torch.count_nonzero(gm_out) == 0)
        return WorkspaceEntryWeights(
            gs=gs_off,
            gm=gm_out,
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
            entry_gate_mode=self.entry_gate_mode,
            gs_bias=self.gs_bias,
            h_loop_logits=None,
            h_loop=None,
            norm_s=None if self.norm_s is None else self.norm_s.clone(),
            norm_a=None if self.norm_a is None else self.norm_a.clone(),
            pre_beta=None,
            pre_beta_sig=None,
            tau_gs_delta=None,
            a_up=a_up_anc,
            ortho_inj=self.ortho_inj,
        )


@dataclass
class LoopMLPWeights:
    """Pass-1+ nonlinear ``LoopSwiGLU`` side-branch weights (trainer layout)."""

    w_gate: torch.Tensor  # [D, d_mid]
    w_up: torch.Tensor  # [D, d_mid]
    w_down: torch.Tensor  # [d_mid, D]


@dataclass
class ShardedLoopMLP:
    """TP-sharded ``LoopSwiGLU`` side-branch weights on device."""

    w_gate: torch.Tensor  # [D, d_mid_local]
    w_up: torch.Tensor  # [D, d_mid_local]
    w_down: torch.Tensor  # [d_mid_local, D]


@dataclass
class LayerLoRA:
    """Per-layer LoRA + optional v2 adapter tensors in trainer layout (``A: [in, r]``, ``B: [r, out]``).

    Raw host tensors keep their checkpoint dtype until ``ShardedLayerLoRA``
    slices and casts each rank's shard on the target device.
    ``wo_a`` stores stacked ``[n_groups, 4096, r]`` and ``[n_groups, r, 1024]``.
    """

    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None
    # Optional v2 per-layer hooks
    router_bias: torch.Tensor | None = None  # [num_experts] fp32
    router_bias_by_pass: dict[int, torch.Tensor] | None = None  # pass_idx -> [num_experts] fp32
    router_lora: tuple[torch.Tensor, torch.Tensor] | None = None  # ([D, r_g], [r_g, E])
    attn_norm_delta: torch.Tensor | None = None  # [D] fp32
    ffn_norm_delta: torch.Tensor | None = None  # [D] fp32
    mhc_attn_base_delta: torch.Tensor | None = None  # [mix_hc] fp32
    mhc_attn_scale_delta: torch.Tensor | None = None  # [3] fp32
    mhc_ffn_base_delta: torch.Tensor | None = None  # [mix_hc] fp32
    mhc_ffn_scale_delta: torch.Tensor | None = None  # [3] fp32
    indexer_weights_proj: tuple[torch.Tensor, torch.Tensor] | None = None  # ([D, r], [r, H_idx])
    tau_lora_scale: tuple[float, float] | None = None  # (s0, s1) from [2] fp32
    # Optional R6 v2 upgrades: pass-split B_p, BoRA sigma, LoopSwiGLU, q_temp, LayerScale_p
    site_b_by_pass: dict[str, dict[int, torch.Tensor]] | None = None
    site_sigma: dict[str, torch.Tensor] | None = None
    site_sigma_by_pass: dict[str, dict[int, torch.Tensor]] | None = None
    loop_mlp: LoopMLPWeights | None = None
    q_temp_by_pass: dict[int, torch.Tensor] | None = None  # pass_idx -> [num_heads] fp32
    layerscale_by_pass: dict[int, tuple[float, float]] | None = None  # pass_idx -> (attn_ls, ffn_ls)

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))

    def has_wo_a_lora(self) -> bool:
        return self.wo_a is not None

    def has_wo_lora(self) -> bool:
        return self.wo_a is not None or self.wo_b is not None

    def has_attn_lora(self) -> bool:
        return any(
            x is not None
            for x in (
                self.wq_a,
                self.wq_b,
                self.wkv,
                self.wo_a,
                self.wo_b,
                self.indexer_weights_proj,
                self.q_temp_by_pass,
            )
        )

    def max_rank(self) -> int:
        ranks: list[int] = []
        for pair in (
            self.wq_a,
            self.wq_b,
            self.wkv,
            self.wo_b,
            self.w1,
            self.w3,
            self.w2,
            self.router_lora,
            self.indexer_weights_proj,
        ):
            if pair is not None:
                ranks.append(int(pair[0].shape[-1]))
        if self.wo_a is not None:
            ranks.append(int(self.wo_a[0].shape[-1]))
        return max(ranks, default=0)


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int  # exclusive
    passes: int  # trained pass count (entries 1..passes-1)
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntryWeights]  # keys: 1 .. passes-1
    core_lora: dict[int, LayerLoRA]  # layer_id -> LayerLoRA
    coda_lora: dict[int, LayerLoRA]  # layer_id -> LayerLoRA
    entry_gate_mode: str = "tanh"
    entry_gs_bias: float = DEFAULT_RLT_GS_BIAS
    halt_weights: HaltProbeWeights | None = None
    entry_swiglu: bool = False
    entry_ortho_inj: bool = False

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        """Clamp ``pass_idx >= passes`` to ``passes - 1`` (depth extrapolation)."""
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def layer_lora(self, layer_id: int) -> LayerLoRA | None:
        if layer_id in self.core_lora:
            return self.core_lora[layer_id]
        return self.coda_lora.get(layer_id)

    def zeroed(self) -> LoopAdapterBundle:
        """Return a zero-gate + zero-LoRA-B copy for Gate-0 bitwise verification."""
        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=None if e.gm is None else torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=torch.zeros_like(e.b) if e.entry_gate_mode == "rlt" else e.b.clone(),
                is_zero=True,
                entry_gate_mode=e.entry_gate_mode,
                gs_bias=e.gs_bias,
                a_up=None if e.a_up is None else e.a_up.clone(),
                ortho_inj=e.ortho_inj,
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            z_b_by_pass = (
                {
                    site: {q: torch.zeros_like(b) for q, b in pmap.items()}
                    for site, pmap in ll.site_b_by_pass.items()
                }
                if ll.site_b_by_pass
                else None
            )
            z_sigma = (
                {site: s.clone() for site, s in ll.site_sigma.items()}
                if ll.site_sigma
                else None
            )
            z_sigma_by_pass = (
                {
                    site: {q: s.clone() for q, s in pmap.items()}
                    for site, pmap in ll.site_sigma_by_pass.items()
                }
                if ll.site_sigma_by_pass
                else None
            )
            z_mlp = (
                LoopMLPWeights(
                    w_gate=ll.loop_mlp.w_gate.clone(),
                    w_up=ll.loop_mlp.w_up.clone(),
                    w_down=torch.zeros_like(ll.loop_mlp.w_down),
                )
                if ll.loop_mlp is not None
                else None
            )

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
                router_bias=None,
                router_bias_by_pass=None,
                router_lora=zp(ll.router_lora),
                attn_norm_delta=None,
                ffn_norm_delta=None,
                mhc_attn_base_delta=None,
                mhc_attn_scale_delta=None,
                mhc_ffn_base_delta=None,
                mhc_ffn_scale_delta=None,
                indexer_weights_proj=zp(ll.indexer_weights_proj),
                tau_lora_scale=None,
                site_b_by_pass=z_b_by_pass,
                site_sigma=z_sigma,
                site_sigma_by_pass=z_sigma_by_pass,
                loop_mlp=z_mlp,
                q_temp_by_pass=None,
                layerscale_by_pass=None,
            )

        return LoopAdapterBundle(
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries=z_entries,
            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
            entry_gate_mode=self.entry_gate_mode,
            entry_gs_bias=self.entry_gs_bias,
            halt_weights=None,
            entry_swiglu=self.entry_swiglu,
            entry_ortho_inj=self.entry_ortho_inj,
        )

    def release_host_tensors(self) -> None:
        """Drop host-resident entry and LoRA tensors after device sharding."""
        self.entries.clear()
        self.core_lora.clear()
        self.coda_lora.clear()
        self.halt_weights = None


def _validate_halt_weights(
    source: Path,
    proj_w: torch.Tensor,
    proj_b: torch.Tensor,
    hc_mult: int,
    hidden_size: int,
) -> HaltProbeWeights:
    w = proj_w.to(torch.float32)
    b = proj_b.to(torch.float32)
    if w.ndim != 2 or w.shape[1] != 1 or w.shape[0] not in (hidden_size, hc_mult * hidden_size):
        raise ValueError(
            f"{source}: halt.proj_w shape {tuple(w.shape)} incompatible with "
            f"(hc={hc_mult}, hidden={hidden_size}); expected ({hc_mult * hidden_size}, 1) "
            f"or ({hidden_size}, 1)"
        )
    if b.reshape(-1).numel() != 1:
        raise ValueError(
            f"{source}: halt.proj_b expects 1 element, got shape {tuple(b.shape)}"
        )
    return HaltProbeWeights(proj_w=w.contiguous(), proj_b=b.reshape(1).contiguous())


def _verify_sha256(path: Path, expected_hex: str | None, label: str) -> None:
    if not expected_hex:
        return
    with path.open("rb") as fh:
        actual = hashlib.file_digest(fh, "sha256").hexdigest()
    if actual.lower() != expected_hex.lower():
        raise ValueError(
            f"{path}: {label} SHA-256 mismatch (expected {expected_hex}, got {actual})"
        )


def _validate_entry_shapes(
    *,
    source: Path,
    pass_idx: int,
    gs: torch.Tensor,
    gm: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    hc_mult: int,
    hidden_size: int,
    entry_rank: int | None,
    entry_gate_mode: str = "tanh",
    h_loop_logits: torch.Tensor | None = None,
    norm_s: torch.Tensor | None = None,
    norm_a: torch.Tensor | None = None,
    pre_beta: torch.Tensor | None = None,
    tau_gs_delta: torch.Tensor | None = None,
    a_up: torch.Tensor | None = None,
) -> None:
    r = int(a.shape[1]) if entry_rank is None else entry_rank
    checks: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = [
        ("gs", tuple(gs.shape), (hc_mult, hidden_size)),
        ("a", tuple(a.shape), (2 * hidden_size, r)),
        ("b", tuple(b.shape), (r, hidden_size)),
    ]
    if a_up is not None:
        checks.append(("a_up", tuple(a_up.shape), (2 * hidden_size, r)))
    if gm is not None:
        checks.append(("gm", tuple(gm.shape), (hc_mult, hidden_size)))
    elif entry_gate_mode == "tanh":
        raise ValueError(
            f"{source}: entry p{pass_idx}.gm missing for entry_gate_mode='tanh'"
        )
    if h_loop_logits is not None:
        checks.append(("h_loop", tuple(h_loop_logits.shape), (hc_mult, hc_mult)))
    if norm_s is not None:
        checks.append(("norm_s", tuple(norm_s.shape), (hidden_size,)))
    if norm_a is not None:
        checks.append(("norm_a", tuple(norm_a.shape), (hidden_size,)))
    if pre_beta is not None:
        checks.append(("pre_beta", tuple(pre_beta.shape), (hc_mult,)))
    if tau_gs_delta is not None:
        checks.append(("tau_gs_delta", tuple(tau_gs_delta.shape), (hc_mult, hidden_size)))
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(
                f"{source}: entry p{pass_idx}.{name} shape {got} != expected {expected}"
            )


def _validate_lora_pair(
    source: Path,
    layer_id: int,
    site: str,
    pair: tuple[torch.Tensor, torch.Tensor] | None,
) -> None:
    if pair is None:
        return
    a, b = pair
    if a.ndim == 2 and b.ndim == 2:
        if a.shape[1] != b.shape[0]:
            raise ValueError(
                f"{source}: layer {layer_id} {site} LoRA rank mismatch: "
                f"A={tuple(a.shape)} vs B={tuple(b.shape)}"
            )
    elif a.ndim == 3 and b.ndim == 3:
        if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
            raise ValueError(
                f"{source}: layer {layer_id} {site} grouped LoRA shape mismatch: "
                f"A={tuple(a.shape)} vs B={tuple(b.shape)}"
            )
    else:
        raise ValueError(
            f"{source}: layer {layer_id} {site} unexpected LoRA dims: "
            f"A={tuple(a.shape)} B={tuple(b.shape)}"
        )


def _extract_tau_scale(
    t: torch.Tensor, source: Path, layer_id: int
) -> tuple[float, float]:
    tf = t.detach().to(torch.float32).reshape(-1)
    if tf.numel() != 2:
        raise ValueError(
            f"{source}: layer {layer_id} tau_lora_scale expects 2 elements, got {tuple(t.shape)}"
        )
    return (float(tf[0].item()), float(tf[1].item()))


_PASS_ROUTER_BIAS_RE = re.compile(r"(?:^|\.)(?:ffn|mlp)\.gate\.p(\d+)\.router_bias$")
_PASS_Q_TEMP_RE = re.compile(r"(?:^|\.)(?:attn|self_attn)\.p(\d+)\.q_temp$")
_PASS_LAYERSCALE_RE = re.compile(r"(?:^|\.)p(\d+)\.layerscale$")


def _validate_bora_sigma(
    source: Path,
    layer_id: int,
    site: str,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
) -> None:
    if sigma.ndim != 3 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(
            f"{source}: layer {layer_id} {site} bora_sigma expects [b, b, r], "
            f"got {tuple(sigma.shape)}"
        )
    blk, _, r = sigma.shape
    if blk < 1 or r != a.shape[1] or r != b.shape[0]:
        raise ValueError(
            f"{source}: layer {layer_id} {site} bora_sigma shape {tuple(sigma.shape)} "
            f"incompatible with A={tuple(a.shape)} B={tuple(b.shape)}"
        )
    if a.shape[0] % blk != 0 or b.shape[1] % blk != 0:
        raise ValueError(
            f"{source}: layer {layer_id} {site} BoRA blocks={blk} must divide "
            f"in={a.shape[0]} and out={b.shape[1]}"
        )


def _validate_loop_mlp(
    source: Path,
    layer_id: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> LoopMLPWeights:
    if w_gate.ndim != 2 or w_up.ndim != 2 or w_down.ndim != 2:
        raise ValueError(
            f"{source}: layer {layer_id} loop_mlp expects 2D weights, got "
            f"gate={tuple(w_gate.shape)} up={tuple(w_up.shape)} down={tuple(w_down.shape)}"
        )
    if w_gate.shape != w_up.shape or w_down.shape != (w_gate.shape[1], w_gate.shape[0]):
        raise ValueError(
            f"{source}: layer {layer_id} loop_mlp shape mismatch: "
            f"gate={tuple(w_gate.shape)} up={tuple(w_up.shape)} down={tuple(w_down.shape)}"
        )
    return LoopMLPWeights(w_gate=w_gate, w_up=w_up, w_down=w_down)


def _extract_layerscale_pair(
    t: torch.Tensor, source: Path, layer_id: int, pass_idx: int
) -> tuple[float, float]:
    tf = t.detach().to(torch.float32).reshape(-1)
    if tf.numel() != 2:
        raise ValueError(
            f"{source}: layer {layer_id} p{pass_idx}.layerscale expects 2 elements, "
            f"got {tuple(t.shape)}"
        )
    return (float(tf[0].item()), float(tf[1].item()))


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    n_groups: int = 8,
    source: Path | None = None,
) -> dict[int, LayerLoRA]:
    src = source or Path("<loop_tensors>")
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        site_b_by_pass: dict[str, dict[int, torch.Tensor]] = {}
        site_sigma: dict[str, torch.Tensor] = {}
        site_sigma_by_pass: dict[str, dict[int, torch.Tensor]] = {}

        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
            ("router_lora", "ffn.gate"),
            ("indexer_weights_proj", "attn.indexer.weights_proj"),
        ):
            ka = f"{pfx}{sub}.lora_a"
            kb = f"{pfx}{sub}.lora_b"
            if ka not in tensors:
                continue
            a = tensors[ka]
            b_pass_map: dict[int, torch.Tensor] = {}
            sub_p_pfx = f"{pfx}{sub}.p"
            for k, v in tensors.items():
                if k.startswith(sub_p_pfx) and k.endswith(".lora_b"):
                    q_str = k[len(sub_p_pfx) : -len(".lora_b")]
                    if q_str.isdigit():
                        q = int(q_str)
                        if q < 1:
                            raise ValueError(
                                f"{src}: layer {layer_id} {site} p{q}.lora_b pass must be >= 1"
                            )
                        _validate_lora_pair(src, layer_id, f"{site}.p{q}", (a, v))
                        b_pass_map[q] = v
            if kb in tensors:
                pair = (a, tensors[kb])
                _validate_lora_pair(src, layer_id, site, pair)
                setattr(ll, site, pair)
            elif b_pass_map:
                setattr(ll, site, (a, b_pass_map[min(b_pass_map)]))
            else:
                continue
            if b_pass_map:
                site_b_by_pass[site] = b_pass_map

            ref_b = getattr(ll, site)[1]
            ks = f"{pfx}{sub}.bora_sigma"
            if ks in tensors:
                sig = tensors[ks].to(torch.float32)
                _validate_bora_sigma(src, layer_id, site, a, ref_b, sig)
                site_sigma[site] = sig
            sig_pass_map: dict[int, torch.Tensor] = {}
            for k, v in tensors.items():
                if k.startswith(sub_p_pfx) and k.endswith(".bora_sigma"):
                    q_str = k[len(sub_p_pfx) : -len(".bora_sigma")]
                    if q_str.isdigit():
                        q = int(q_str)
                        if q < 1:
                            raise ValueError(
                                f"{src}: layer {layer_id} {site} p{q}.bora_sigma pass must be >= 1"
                            )
                        sig_q = v.to(torch.float32)
                        _validate_bora_sigma(src, layer_id, f"{site}.p{q}", a, ref_b, sig_q)
                        sig_pass_map[q] = sig_q
            if sig_pass_map:
                site_sigma_by_pass[site] = sig_pass_map

        if site_b_by_pass:
            ll.site_b_by_pass = site_b_by_pass
        if site_sigma:
            ll.site_sigma = site_sigma
        if site_sigma_by_pass:
            ll.site_sigma_by_pass = site_sigma_by_pass

        if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
            a_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"]
                for g in range(n_groups)
            ]
            b_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_b"]
                for g in range(n_groups)
            ]
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
            _validate_lora_pair(src, layer_id, "wo_a", ll.wo_a)

        if f"{pfx}loop_mlp.w_gate" in tensors:
            ll.loop_mlp = _validate_loop_mlp(
                src,
                layer_id,
                tensors[f"{pfx}loop_mlp.w_gate"],
                tensors[f"{pfx}loop_mlp.w_up"],
                tensors[f"{pfx}loop_mlp.w_down"],
            )

        if f"{pfx}ffn.gate.router_bias" in tensors:
            ll.router_bias = tensors[f"{pfx}ffn.gate.router_bias"].to(torch.float32)
        rb_by_pass: dict[int, torch.Tensor] = {}
        qt_by_pass: dict[int, torch.Tensor] = {}
        ls_by_pass: dict[int, tuple[float, float]] = {}
        for k, v in tensors.items():
            if not k.startswith(pfx):
                continue
            rel = k[len(pfx) :]
            m_rb = _PASS_ROUTER_BIAS_RE.search(rel)
            if m_rb is not None:
                q = int(m_rb.group(1))
                if q < 1:
                    raise ValueError(
                        f"{src}: layer {layer_id} per-pass router_bias pass must be >= 1, got {q}"
                    )
                rb_by_pass[q] = v.to(torch.float32)
            m_qt = _PASS_Q_TEMP_RE.search(rel)
            if m_qt is not None:
                q = int(m_qt.group(1))
                if q < 1:
                    raise ValueError(
                        f"{src}: layer {layer_id} per-pass q_temp pass must be >= 1, got {q}"
                    )
                qt_by_pass[q] = v.to(torch.float32)
            m_ls = _PASS_LAYERSCALE_RE.search(rel)
            if m_ls is not None:
                q = int(m_ls.group(1))
                if q < 1:
                    raise ValueError(
                        f"{src}: layer {layer_id} per-pass layerscale pass must be >= 1, got {q}"
                    )
                ls_by_pass[q] = _extract_layerscale_pair(v, src, layer_id, q)
        if rb_by_pass:
            ll.router_bias_by_pass = rb_by_pass
        if qt_by_pass:
            ll.q_temp_by_pass = qt_by_pass
        if ls_by_pass:
            ll.layerscale_by_pass = ls_by_pass
        if f"{pfx}attn_norm.delta_weight" in tensors:
            ll.attn_norm_delta = tensors[f"{pfx}attn_norm.delta_weight"].to(torch.float32)
        if f"{pfx}ffn_norm.delta_weight" in tensors:
            ll.ffn_norm_delta = tensors[f"{pfx}ffn_norm.delta_weight"].to(torch.float32)
        for attr, sub in (
            ("mhc_attn_base_delta", "mhc.attn_base_delta"),
            ("mhc_attn_scale_delta", "mhc.attn_scale_delta"),
            ("mhc_ffn_base_delta", "mhc.ffn_base_delta"),
            ("mhc_ffn_scale_delta", "mhc.ffn_scale_delta"),
        ):
            if f"{pfx}{sub}" in tensors:
                setattr(ll, attr, tensors[f"{pfx}{sub}"].to(torch.float32))
        if f"{pfx}tau_lora_scale" in tensors:
            ll.tau_lora_scale = _extract_tau_scale(
                tensors[f"{pfx}tau_lora_scale"], src, layer_id
            )
        out[layer_id] = ll
    return out


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
    "router_bias": "router_bias",
    "router_lora": "router_lora",
    "gate": "router_lora",
    "attn_norm": "attn_norm_delta",
    "ffn_norm": "ffn_norm_delta",
    "mhc_attn_base": "mhc_attn_base_delta",
    "mhc_attn_scale": "mhc_attn_scale_delta",
    "mhc_ffn_base": "mhc_ffn_base_delta",
    "mhc_ffn_scale": "mhc_ffn_scale_delta",
    "indexer_weights_proj": "indexer_weights_proj",
    "weights_proj": "indexer_weights_proj",
    "loop_mlp": "loop_mlp",
    "q_temp": "q_temp_by_pass",
    "layerscale": "layerscale_by_pass",
    "tau_lora_scale": "tau_lora_scale",
}


def _extract_layer_lora_from_sushi_adapter(
    adapter_dir: Path, *, expected_sha256: str | None = None
) -> dict[int, LayerLoRA]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    safetensors_path = adapter_dir / "adapter.safetensors"
    _verify_sha256(safetensors_path, expected_sha256, "adapter_sha256")
    tensors = load_safetensors(str(safetensors_path))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", 8))
    raw_targets = cfg.get("targets")

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {
            k: v
            for k, v in tensors.items()
            if any(k.startswith(p) for p in prefix_candidates)
        }
        if not layer_keys:
            raise ValueError(
                f"no LoRA tensors found for layer {layer_id} in {adapter_dir} "
                f"(checked prefixes {prefix_candidates})"
            )

        def find_pair(
            patterns: tuple[str, ...],
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight")
                        or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight")
                        or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                if ka is not None and kb is not None:
                    a = layer_keys[ka]
                    b = layer_keys[kb]
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        def find_site_with_pass_and_bora(
            site: str,
            patterns: tuple[str, ...],
        ) -> tuple[
            tuple[torch.Tensor, torch.Tensor] | None,
            dict[int, torch.Tensor],
            torch.Tensor | None,
            dict[int, torch.Tensor],
        ]:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight")
                        or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                if ka is None:
                    continue
                transposed = ka.endswith(".lora_A.weight")
                a = layer_keys[ka]
                if transposed:
                    a = a.t().contiguous()
                kb_shared = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight")
                        or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                b_pass_map: dict[int, torch.Tensor] = {}
                pass_b_re = re.compile(
                    rf"(?:^|\.){re.escape(pat)}\.p(\d+)\.(lora_b|lora_B\.weight)$"
                )
                for k, v in layer_keys.items():
                    m = pass_b_re.search(k)
                    if m is not None:
                        q = int(m.group(1))
                        if q < 1:
                            raise ValueError(
                                f"{adapter_dir}: layer {layer_id} {site} p{q}.lora_b pass must be >= 1"
                            )
                        bq = v.t().contiguous() if m.group(2).endswith(".weight") else v
                        _validate_lora_pair(adapter_dir, layer_id, f"{site}.p{q}", (a, bq))
                        b_pass_map[q] = bq
                if kb_shared is not None:
                    b_shared = layer_keys[kb_shared]
                    if kb_shared.endswith(".lora_B.weight"):
                        b_shared = b_shared.t().contiguous()
                    pair = (a, b_shared)
                elif b_pass_map:
                    pair = (a, b_pass_map[min(b_pass_map)])
                else:
                    continue

                ref_b = pair[1]
                ks = next(
                    (k for k in layer_keys if k.endswith(f"{pat}.bora_sigma")),
                    None,
                )
                sig_shared = None
                if ks is not None:
                    sig_shared = layer_keys[ks].to(torch.float32)
                    _validate_bora_sigma(adapter_dir, layer_id, site, a, ref_b, sig_shared)
                sig_pass_map: dict[int, torch.Tensor] = {}
                pass_sig_re = re.compile(
                    rf"(?:^|\.){re.escape(pat)}\.p(\d+)\.bora_sigma$"
                )
                for k, v in layer_keys.items():
                    m = pass_sig_re.search(k)
                    if m is not None:
                        q = int(m.group(1))
                        if q < 1:
                            raise ValueError(
                                f"{adapter_dir}: layer {layer_id} {site} p{q}.bora_sigma pass must be >= 1"
                            )
                        sig_q = v.to(torch.float32)
                        _validate_bora_sigma(
                            adapter_dir, layer_id, f"{site}.p{q}", a, ref_b, sig_q
                        )
                        sig_pass_map[q] = sig_q
                return pair, b_pass_map, sig_shared, sig_pass_map
            return None, {}, None, {}

        def find_tensor(patterns: tuple[str, ...]) -> torch.Tensor | None:
            for pat in patterns:
                k = next((key for key in layer_keys if key.endswith(pat)), None)
                if k is not None:
                    return layer_keys[k]
            return None

        site_b_by_pass: dict[str, dict[int, torch.Tensor]] = {}
        site_sigma: dict[str, torch.Tensor] = {}
        site_sigma_by_pass: dict[str, dict[int, torch.Tensor]] = {}
        for site, pats in (
            ("wq_a", ("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a")),
            ("wq_b", ("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b")),
            ("wkv", ("attn.linears.wkv", "attn.wkv", "self_attn.wkv")),
            ("wo_b", ("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b")),
            (
                "w1",
                ("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"),
            ),
            (
                "w3",
                ("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"),
            ),
            (
                "w2",
                ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"),
            ),
            ("router_lora", ("ffn.gate", "mlp.gate")),
            (
                "indexer_weights_proj",
                (
                    "attn.indexer.weights_proj",
                    "self_attn.indexer.weights_proj",
                    "indexer.weights_proj",
                ),
            ),
        ):
            pair, b_pmap, sig_s, sig_pmap = find_site_with_pass_and_bora(site, pats)
            if pair is not None:
                setattr(ll, site, pair)
                if b_pmap:
                    site_b_by_pass[site] = b_pmap
                if sig_s is not None:
                    site_sigma[site] = sig_s
                if sig_pmap:
                    site_sigma_by_pass[site] = sig_pmap

        if site_b_by_pass:
            ll.site_b_by_pass = site_b_by_pass
        if site_sigma:
            ll.site_sigma = site_sigma
        if site_sigma_by_pass:
            ll.site_sigma_by_pass = site_sigma_by_pass

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair(
                    (f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}")
                )
                if gp is None:
                    raise ValueError(
                        f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}"
                    )
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        lm_gate = find_tensor(("loop_mlp.w_gate",))
        if lm_gate is not None:
            lm_up = find_tensor(("loop_mlp.w_up",))
            lm_down = find_tensor(("loop_mlp.w_down",))
            if lm_up is None or lm_down is None:
                raise ValueError(
                    f"{adapter_dir}: layer {layer_id} loop_mlp missing w_up or w_down"
                )
            ll.loop_mlp = _validate_loop_mlp(
                adapter_dir, layer_id, lm_gate, lm_up, lm_down
            )

        rb = find_tensor(("ffn.gate.router_bias", "mlp.gate.router_bias"))
        if rb is not None:
            ll.router_bias = rb.to(torch.float32)
        rb_by_pass: dict[int, torch.Tensor] = {}
        qt_by_pass: dict[int, torch.Tensor] = {}
        ls_by_pass: dict[int, tuple[float, float]] = {}
        for k, v in layer_keys.items():
            m_rb = _PASS_ROUTER_BIAS_RE.search(k)
            if m_rb is not None:
                q = int(m_rb.group(1))
                if q < 1:
                    raise ValueError(
                        f"{adapter_dir}: layer {layer_id} per-pass router_bias pass must be >= 1, got {q}"
                    )
                rb_by_pass[q] = v.to(torch.float32)
            m_qt = _PASS_Q_TEMP_RE.search(k)
            if m_qt is not None:
                q = int(m_qt.group(1))
                if q < 1:
                    raise ValueError(
                        f"{adapter_dir}: layer {layer_id} per-pass q_temp pass must be >= 1, got {q}"
                    )
                qt_by_pass[q] = v.to(torch.float32)
            m_ls = _PASS_LAYERSCALE_RE.search(k)
            if m_ls is not None:
                q = int(m_ls.group(1))
                if q < 1:
                    raise ValueError(
                        f"{adapter_dir}: layer {layer_id} per-pass layerscale pass must be >= 1, got {q}"
                    )
                ls_by_pass[q] = _extract_layerscale_pair(v, adapter_dir, layer_id, q)
        if rb_by_pass:
            ll.router_bias_by_pass = rb_by_pass
        if qt_by_pass:
            ll.q_temp_by_pass = qt_by_pass
        if ls_by_pass:
            ll.layerscale_by_pass = ls_by_pass
        ad = find_tensor(("attn_norm.delta_weight", "input_layernorm.delta_weight"))
        if ad is not None:
            ll.attn_norm_delta = ad.to(torch.float32)
        fd = find_tensor(
            ("ffn_norm.delta_weight", "post_attention_layernorm.delta_weight")
        )
        if fd is not None:
            ll.ffn_norm_delta = fd.to(torch.float32)
        for attr, pats in (
            (
                "mhc_attn_base_delta",
                ("mhc.attn_base_delta", "hc_attn_base.delta", "hc_attn_base_delta"),
            ),
            (
                "mhc_attn_scale_delta",
                ("mhc.attn_scale_delta", "hc_attn_scale.delta", "hc_attn_scale_delta"),
            ),
            (
                "mhc_ffn_base_delta",
                ("mhc.ffn_base_delta", "hc_ffn_base.delta", "hc_ffn_base_delta"),
            ),
            (
                "mhc_ffn_scale_delta",
                ("mhc.ffn_scale_delta", "hc_ffn_scale.delta", "hc_ffn_scale_delta"),
            ),
        ):
            t_mhc = find_tensor(pats)
            if t_mhc is not None:
                setattr(ll, attr, t_mhc.to(torch.float32))
        ts = find_tensor(("tau_lora_scale",))
        if ts is not None:
            ll.tau_lora_scale = _extract_tau_scale(ts, adapter_dir, layer_id)

        for site in (
            "wq_a",
            "wq_b",
            "wkv",
            "wo_a",
            "wo_b",
            "w1",
            "w3",
            "w2",
            "router_lora",
            "indexer_weights_proj",
        ):
            _validate_lora_pair(adapter_dir, layer_id, site, getattr(ll, site))

        if isinstance(raw_targets, dict):
            expected_targets = list(raw_targets.get(str(layer_id), []))
        elif raw_targets is None:
            expected_targets = []
        else:
            expected_targets = list(raw_targets)

        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            present = getattr(ll, attr) is not None or (
                attr == "router_bias" and bool(ll.router_bias_by_pass)
            )
            if not present:
                raise ValueError(
                    f"expected LoRA target {tgt!r} (attr={attr}) missing for layer "
                    f"{layer_id} in {adapter_dir}"
                )
        out[layer_id] = ll
    return out


def _load_from_trainer_loop_dir(loop_dir: Path) -> LoopAdapterBundle:
    cfg: dict[str, Any] = json.loads((loop_dir / "loop_config.json").read_text())
    spec = cfg["spec"]
    if spec.get("lora_mode") != "stem":
        raise ValueError(
            f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}"
        )
    tensors = load_safetensors(str(loop_dir / "loop.safetensors"))

    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    passes = int(spec["passes"])
    if core_start < 1 or core_end <= core_start or passes < 2:
        raise ValueError(
            f"{loop_dir}: invalid core=[{core_start}, {core_end}) or passes={passes}"
        )
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))
    entry_gate_mode = str(spec.get("entry_gate_mode", "tanh")).lower()
    if entry_gate_mode not in SUPPORTED_ENTRY_GATE_MODES:
        raise ValueError(
            f"{loop_dir}: unsupported entry_gate_mode {entry_gate_mode!r}"
        )
    entry_gs_bias = float(spec.get("entry_gs_bias", DEFAULT_RLT_GS_BIAS))
    entry_swiglu = bool(spec.get("entry_swiglu", False))
    entry_ortho_inj = bool(spec.get("entry_ortho_inj", False))

    entries: dict[int, WorkspaceEntryWeights] = {}
    hc_mult: int | None = None
    hidden_size: int | None = None
    entry_rank: int | None = None
    for q in range(1, passes):
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm_key = f"loop.entry.p{q}.gm"
        gm = tensors[gm_key].to(torch.float32) if gm_key in tensors else None
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        a_up_key = f"loop.entry.p{q}.a_up"
        a_up = tensors[a_up_key].to(torch.float32) if a_up_key in tensors else None
        if entry_swiglu and a_up is None:
            raise ValueError(
                f"{loop_dir}: entry_swiglu=True but {a_up_key!r} is missing"
            )
        if a_up is not None:
            entry_swiglu = True
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
        h_loop_key = f"loop.entry.p{q}.h_loop"
        h_loop_logits = (
            tensors[h_loop_key].to(torch.float32) if h_loop_key in tensors else None
        )
        norm_s = (
            tensors[f"loop.entry.p{q}.norm_s"].to(torch.float32)
            if f"loop.entry.p{q}.norm_s" in tensors
            else None
        )
        norm_a = (
            tensors[f"loop.entry.p{q}.norm_a"].to(torch.float32)
            if f"loop.entry.p{q}.norm_a" in tensors
            else None
        )
        pre_beta = (
            tensors[f"loop.entry.p{q}.pre_beta"].to(torch.float32)
            if f"loop.entry.p{q}.pre_beta" in tensors
            else None
        )
        tau_gs_delta = (
            tensors[f"loop.entry.p{q}.tau_gs_delta"].to(torch.float32)
            if f"loop.entry.p{q}.tau_gs_delta" in tensors
            else None
        )
        if hc_mult is None:
            if gs.ndim != 2 or a.ndim != 2:
                raise ValueError(
                    f"{loop_dir}: entry p{q} expects 2D gs and a, got "
                    f"gs={tuple(gs.shape)} a={tuple(a.shape)}"
                )
            hc_mult, hidden_size = int(gs.shape[0]), int(gs.shape[1])
            entry_rank = int(a.shape[1])
        assert hidden_size is not None and entry_rank is not None
        _validate_entry_shapes(
            source=loop_dir,
            pass_idx=q,
            gs=gs,
            gm=gm,
            a=a,
            b=b,
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            entry_rank=entry_rank,
            entry_gate_mode=entry_gate_mode,
            h_loop_logits=h_loop_logits,
            norm_s=norm_s,
            norm_a=norm_a,
            pre_beta=pre_beta,
            tau_gs_delta=tau_gs_delta,
            a_up=a_up,
        )
        is_zero = (
            bool(torch.count_nonzero(gs) == 0 and (gm is None or torch.count_nonzero(gm) == 0))
            if entry_gate_mode == "tanh"
            else False
        )
        entries[q] = WorkspaceEntryWeights(
            gs=gs,
            gm=gm,
            a=a,
            b=b,
            is_zero=is_zero,
            entry_gate_mode=entry_gate_mode,
            gs_bias=entry_gs_bias,
            h_loop_logits=h_loop_logits,
            norm_s=norm_s,
            norm_a=norm_a,
            pre_beta=pre_beta,
            tau_gs_delta=tau_gs_delta,
            a_up=a_up,
            ortho_inj=entry_ortho_inj,
        )

    assert hc_mult is not None and hidden_size is not None and entry_rank is not None

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )

    core_lora = _extract_layer_lora_from_loop_tensors(
        tensors, "core", core_layers, source=loop_dir
    )
    coda_lora = _extract_layer_lora_from_loop_tensors(
        tensors, "coda", coda_layers, source=loop_dir
    )
    raw_lora_rank = spec.get("lora_rank")
    if isinstance(raw_lora_rank, int):
        lora_rank = raw_lora_rank
    else:
        lora_rank = max(
            (ll.max_rank() for ll in (*core_lora.values(), *coda_lora.values())),
            default=0,
        )

    halt_weights: HaltProbeWeights | None = None
    if "loop.halt.proj_w" in tensors and "loop.halt.proj_b" in tensors:
        halt_weights = _validate_halt_weights(
            loop_dir,
            tensors["loop.halt.proj_w"],
            tensors["loop.halt.proj_b"],
            int(hc_mult),
            int(hidden_size),
        )

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(hidden_size),
        hc_mult=int(hc_mult),
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        entry_gate_mode=entry_gate_mode,
        entry_gs_bias=entry_gs_bias,
        halt_weights=halt_weights,
        entry_swiglu=entry_swiglu,
        entry_ortho_inj=entry_ortho_inj,
    )


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    fmt = meta.get("format")
    if fmt is not None and fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(
            f"{export_dir / 'loop.json'}: unsupported loop format {fmt!r} "
            f"(expected one of {sorted(SUPPORTED_EXPORT_FORMATS)})"
        )
    entry_gate_mode = str(meta.get("entry_gate_mode", "tanh")).lower()
    if entry_gate_mode not in SUPPORTED_ENTRY_GATE_MODES:
        raise ValueError(
            f"{export_dir / 'loop.json'}: unsupported entry_gate_mode {entry_gate_mode!r}"
        )
    entry_gs_bias = float(meta.get("entry_gs_bias", DEFAULT_RLT_GS_BIAS))
    entry_swiglu = bool(meta.get("entry_swiglu", False))
    entry_ortho_inj = bool(meta.get("entry_ortho_inj", False))

    entry_path = export_dir / "entry.safetensors"
    _verify_sha256(entry_path, meta.get("entry_sha256"), "entry_sha256")
    et = load_safetensors(str(entry_path))
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])
    if core_start < 1 or core_end <= core_start or passes < 2:
        raise ValueError(
            f"{export_dir}: invalid core=[{core_start}, {core_end}) or passes={passes}"
        )

    hidden_size = int(meta["hidden"])
    hc_mult = int(meta["hc_mult"])
    raw_entry_rank = meta.get("entry_rank")
    expected_entry_rank = int(raw_entry_rank) if isinstance(raw_entry_rank, int) else None

    entries: dict[int, WorkspaceEntryWeights] = {}
    inferred_entry_rank = expected_entry_rank or 0
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm_key = f"entry.p{q}.gm"
        gm = et[gm_key].to(torch.float32) if gm_key in et else None
        a = et[f"entry.p{q}.a"].to(torch.float32)
        a_up_key = f"entry.p{q}.a_up"
        a_up = et[a_up_key].to(torch.float32) if a_up_key in et else None
        if entry_swiglu and a_up is None:
            raise ValueError(
                f"{export_dir}: entry_swiglu=True but {a_up_key!r} is missing"
            )
        if a_up is not None:
            entry_swiglu = True
        b = et[f"entry.p{q}.b"].to(torch.float32)
        h_loop_logits = (
            et[f"entry.p{q}.h_loop"].to(torch.float32)
            if f"entry.p{q}.h_loop" in et
            else None
        )
        norm_s = (
            et[f"entry.p{q}.norm_s"].to(torch.float32)
            if f"entry.p{q}.norm_s" in et
            else None
        )
        norm_a = (
            et[f"entry.p{q}.norm_a"].to(torch.float32)
            if f"entry.p{q}.norm_a" in et
            else None
        )
        pre_beta = (
            et[f"entry.p{q}.pre_beta"].to(torch.float32)
            if f"entry.p{q}.pre_beta" in et
            else None
        )
        tau_gs_delta = (
            et[f"entry.p{q}.tau_gs_delta"].to(torch.float32)
            if f"entry.p{q}.tau_gs_delta" in et
            else None
        )
        _validate_entry_shapes(
            source=export_dir,
            pass_idx=q,
            gs=gs,
            gm=gm,
            a=a,
            b=b,
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            entry_rank=expected_entry_rank,
            entry_gate_mode=entry_gate_mode,
            h_loop_logits=h_loop_logits,
            norm_s=norm_s,
            norm_a=norm_a,
            pre_beta=pre_beta,
            tau_gs_delta=tau_gs_delta,
            a_up=a_up,
        )
        inferred_entry_rank = max(inferred_entry_rank, int(a.shape[1]))
        is_zero = (
            bool(torch.count_nonzero(gs) == 0 and (gm is None or torch.count_nonzero(gm) == 0))
            if entry_gate_mode == "tanh"
            else False
        )
        entries[q] = WorkspaceEntryWeights(
            gs=gs,
            gm=gm,
            a=a,
            b=b,
            is_zero=is_zero,
            entry_gate_mode=entry_gate_mode,
            gs_bias=entry_gs_bias,
            h_loop_logits=h_loop_logits,
            norm_s=norm_s,
            norm_a=norm_a,
            pre_beta=pre_beta,
            tau_gs_delta=tau_gs_delta,
            a_up=a_up,
            ortho_inj=entry_ortho_inj,
        )

    adapters_meta = meta.get("adapters") or {}
    core_sha = (adapters_meta.get("core") or {}).get("adapter_sha256")
    coda_sha = (adapters_meta.get("coda") or {}).get("adapter_sha256")

    core_lora = (
        _extract_layer_lora_from_sushi_adapter(
            export_dir / "core", expected_sha256=core_sha
        )
        if (export_dir / "core" / "adapter_config.json").is_file()
        else {}
    )
    coda_lora = (
        _extract_layer_lora_from_sushi_adapter(
            export_dir / "coda", expected_sha256=coda_sha
        )
        if (export_dir / "coda" / "adapter_config.json").is_file()
        else {}
    )

    raw_lora_rank = meta.get("lora_rank")
    if isinstance(raw_lora_rank, int):
        lora_rank = raw_lora_rank
    else:
        lora_rank = max(
            (ll.max_rank() for ll in (*core_lora.values(), *coda_lora.values())),
            default=0,
        )

    halt_weights: HaltProbeWeights | None = None
    halt_path = export_dir / "halt.safetensors"
    halt_sha = meta.get("halt_sha256")
    if halt_path.is_file() or halt_sha:
        if not halt_path.is_file():
            raise FileNotFoundError(
                f"{export_dir}: loop.json specifies halt_sha256 but halt.safetensors is missing"
            )
        _verify_sha256(halt_path, halt_sha, "halt_sha256")
        ht = load_safetensors(str(halt_path))
        if "halt.proj_w" not in ht or "halt.proj_b" not in ht:
            raise ValueError(
                f"{halt_path}: expected 'halt.proj_w' and 'halt.proj_b' tensors"
            )
        halt_weights = _validate_halt_weights(
            halt_path,
            ht["halt.proj_w"],
            ht["halt.proj_b"],
            hc_mult,
            hidden_size,
        )

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        entry_rank=inferred_entry_rank,
        lora_rank=lora_rank,
        lora_scale=float(meta.get("lora_scale", 2.0)),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        entry_gate_mode=entry_gate_mode,
        entry_gs_bias=entry_gs_bias,
        halt_weights=halt_weights,
        entry_swiglu=entry_swiglu,
        entry_ortho_inj=entry_ortho_inj,
    )


def load_loop_bundle(path: str | Path, *, zero: bool = False) -> LoopAdapterBundle:
    """Load a ``sushi-dsv41-loop-v1/v2`` export dir or trainer loop checkpoint dir."""
    p = Path(path)
    if (p / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p / "loop")
    elif (p / "loop.json").is_file():
        bundle = _load_from_sushi_export_dir(p)
    else:
        raise FileNotFoundError(
            f"{p}: expected loop.json, loop_config.json, or loop/loop_config.json"
        )
    return bundle.zeroed() if zero else bundle


def _shard_bora_column(
    b_mat: torch.Tensor,
    sigma: torch.Tensor,
    *,
    in_total: int,
    start: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, BoRAShardSpec]:
    """Shard ColumnParallel BoRA ``B`` and ``sigma`` with zero extra AllReduces."""
    b_total = int(sigma.shape[0])
    out_total = int(b_mat.shape[1])
    in_blk = in_total // b_total
    out_blk = out_total // b_total
    if start % out_blk == 0 and width % out_blk == 0 and start + width <= out_total:
        i0 = start // out_blk
        i1 = (start + width) // out_blk
        b_local = b_mat[:, start : start + width].contiguous()
        sig_local = sigma[i0:i1, :, :].contiguous()
        spec = BoRAShardSpec(b_total=b_total, in_blk=in_blk, out_blk=out_blk)
        return b_local, sig_local, spec

    valid_lo = min(start, out_total)
    valid_hi = min(start + width, out_total)
    slen = max(0, valid_hi - valid_lo)
    if slen == 0:
        b_local = b_mat.new_zeros((b_mat.shape[0], out_blk))
        sig_local = sigma.new_zeros((1, b_total, sigma.shape[2]))
        spec = BoRAShardSpec(
            b_total=b_total,
            in_blk=in_blk,
            out_blk=out_blk,
            out_slice=(0, 0, width),
        )
        return b_local, sig_local, spec

    i0 = valid_lo // out_blk
    i1 = (valid_hi + out_blk - 1) // out_blk
    b_local = b_mat[:, i0 * out_blk : i1 * out_blk].contiguous()
    sig_local = sigma[i0:i1, :, :].contiguous()
    spec = BoRAShardSpec(
        b_total=b_total,
        in_blk=in_blk,
        out_blk=out_blk,
        out_slice=(valid_lo - i0 * out_blk, slen, width),
    )
    return b_local, sig_local, spec


def _shard_bora_row(
    sigma: torch.Tensor,
    *,
    in_total: int,
    out_total: int,
    start: int,
    width: int,
) -> tuple[torch.Tensor, BoRAShardSpec]:
    """Shard RowParallel BoRA ``sigma`` with zero extra AllReduces."""
    b_total = int(sigma.shape[0])
    in_blk = in_total // b_total
    out_blk = out_total // b_total
    if start % in_blk == 0 and width % in_blk == 0 and start + width <= in_total:
        j0 = start // in_blk
        j1 = (start + width) // in_blk
        sig_local = sigma[:, j0:j1, :].contiguous()
        spec = BoRAShardSpec(b_total=b_total, in_blk=in_blk, out_blk=out_blk)
        return sig_local, spec

    spans: list[tuple[int, int, int]] = []
    valid_hi = min(start + width, in_total)
    for gj in range(b_total):
        blk_lo = gj * in_blk
        blk_hi = blk_lo + in_blk
        ov_lo = max(start, blk_lo)
        ov_hi = min(valid_hi, blk_hi)
        if ov_lo < ov_hi:
            spans.append((ov_lo - start, ov_hi - start, gj))
    spec = BoRAShardSpec(
        b_total=b_total,
        in_blk=in_blk,
        out_blk=out_blk,
        in_spans=tuple(spans),
    )
    return sigma.contiguous(), spec


class ShardedLayerLoRA:
    """TP-sharded, device-resident LoRA/BoRA/LoopMLP weights for one DeepSeek-V4.1 layer.

    Handles both even TP group splits (TP=1, 2, 4, 8) and padded/trimmed group
    splits (TP=3 rank 2 trimmed from 3 -> 2 groups, TP=6 ranks 4-5 trimmed to 0
    groups) by computing each rank's group offset from ``padded_local_groups``
    and its active width from ``local_groups``.

    Supports per-site variable ranks, missing sites (e.g. ``wo_a``/``wq_b`` absent),
    optional ``router_lora``, pass-split ``B_p`` (HydraLoRA), TP-sharded ``BoRA``
    with zero extra AllReduces, ``LoopSwiGLU``, per-pass ``q_temp``, and
    ``lora_dtype`` (``torch.float32`` default or ``torch.bfloat16`` for 2x
    bandwidth reduction with FP32 accumulation).
    """

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        local_groups: int,
        padded_local_groups: int,
        heads_per_group: int,
        head_dim: int,
        o_lora_rank: int,
        shexp_local_inter: int | None,
        device: torch.device,
        lora_dtype: torch.dtype = torch.float32,
        use_tilelang: bool = True,
    ) -> None:
        if lora_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"ShardedLayerLoRA lora_dtype must be float32 or bfloat16, got {lora_dtype}"
            )
        self.scale = float(scale)
        self.lora_dtype = lora_dtype
        self.use_tilelang = bool(use_tilelang)
        self.site_b_by_pass: dict[str, dict[int, torch.Tensor]] = {}
        self.site_sigma: dict[str, torch.Tensor] = {}
        self.site_sigma_by_pass: dict[str, dict[int, torch.Tensor]] = {}
        self.site_bora_spec: dict[str, BoRAShardSpec] = {}
        self.loop_mlp: ShardedLoopMLP | None = None
        self.q_temp_scale_by_pass: dict[int, torch.Tensor] = {}

        raw_b_by_pass = raw.site_b_by_pass or {}
        raw_sigma = raw.site_sigma or {}
        raw_sigma_by_pass = raw.site_sigma_by_pass or {}

        def mv_f32(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=torch.float32).contiguous()

        def _ref_sigma(site: str) -> torch.Tensor | None:
            if site in raw_sigma:
                return raw_sigma[site]
            pmap = raw_sigma_by_pass.get(site)
            if pmap:
                return pmap[min(pmap)]
            return None

        def _bind_replicated_site(
            site: str, pair: tuple[torch.Tensor, torch.Tensor] | None
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            if pair is None:
                return None
            a_raw, b_raw = pair
            if site in raw_b_by_pass:
                self.site_b_by_pass[site] = {
                    q: mv_f32(bq) for q, bq in sorted(raw_b_by_pass[site].items())
                }
            ref_sig = _ref_sigma(site)
            if ref_sig is not None:
                b_total = int(ref_sig.shape[0])
                self.site_bora_spec[site] = BoRAShardSpec(
                    b_total=b_total,
                    in_blk=int(a_raw.shape[0]) // b_total,
                    out_blk=int(b_raw.shape[1]) // b_total,
                )
                if site in raw_sigma:
                    self.site_sigma[site] = mv_f32(raw_sigma[site])
                if site in raw_sigma_by_pass:
                    self.site_sigma_by_pass[site] = {
                        q: mv_f32(sq)
                        for q, sq in sorted(raw_sigma_by_pass[site].items())
                    }
            return (mv_f32(a_raw), mv_f32(b_raw))

        def _bind_column_site(
            site: str,
            pair: tuple[torch.Tensor, torch.Tensor] | None,
            *,
            start: int,
            width: int,
            total_padded: int,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            if pair is None:
                return None
            a_raw, b_raw = pair
            ref_sig = _ref_sigma(site)
            if ref_sig is not None:
                b_shard, _, spec = _shard_bora_column(
                    b_raw,
                    ref_sig,
                    in_total=int(a_raw.shape[0]),
                    start=start,
                    width=width,
                )
                self.site_bora_spec[site] = spec
                if site in raw_b_by_pass:
                    self.site_b_by_pass[site] = {
                        q: mv_f32(
                            _shard_bora_column(
                                bq,
                                ref_sig,
                                in_total=int(a_raw.shape[0]),
                                start=start,
                                width=width,
                            )[0]
                        )
                        for q, bq in sorted(raw_b_by_pass[site].items())
                    }
                if site in raw_sigma:
                    _, sig_shard, _ = _shard_bora_column(
                        b_raw,
                        raw_sigma[site],
                        in_total=int(a_raw.shape[0]),
                        start=start,
                        width=width,
                    )
                    self.site_sigma[site] = mv_f32(sig_shard)
                if site in raw_sigma_by_pass:
                    self.site_sigma_by_pass[site] = {
                        q: mv_f32(
                            _shard_bora_column(
                                b_raw,
                                sq,
                                in_total=int(a_raw.shape[0]),
                                start=start,
                                width=width,
                            )[1]
                        )
                        for q, sq in sorted(raw_sigma_by_pass[site].items())
                    }
                return (mv_f32(a_raw), mv_f32(b_shard))

            b_shard = pad_and_slice_column(b_raw, start, width, total_padded)
            if site in raw_b_by_pass:
                self.site_b_by_pass[site] = {
                    q: mv_f32(pad_and_slice_column(bq, start, width, total_padded))
                    for q, bq in sorted(raw_b_by_pass[site].items())
                }
            return (mv_f32(a_raw), mv_f32(b_shard))

        def _bind_row_site(
            site: str,
            pair: tuple[torch.Tensor, torch.Tensor] | None,
            *,
            start: int,
            width: int,
            total_padded: int,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            if pair is None:
                return None
            a_raw, b_raw = pair
            a_shard = pad_and_slice_row(a_raw, start, width, total_padded)
            if site in raw_b_by_pass:
                self.site_b_by_pass[site] = {
                    q: mv_f32(bq) for q, bq in sorted(raw_b_by_pass[site].items())
                }
            ref_sig = _ref_sigma(site)
            if ref_sig is not None:
                _, spec = _shard_bora_row(
                    ref_sig,
                    in_total=int(a_raw.shape[0]),
                    out_total=int(b_raw.shape[1]),
                    start=start,
                    width=width,
                )
                self.site_bora_spec[site] = spec
                if site in raw_sigma:
                    sig_shard, _ = _shard_bora_row(
                        raw_sigma[site],
                        in_total=int(a_raw.shape[0]),
                        out_total=int(b_raw.shape[1]),
                        start=start,
                        width=width,
                    )
                    self.site_sigma[site] = mv_f32(sig_shard)
                if site in raw_sigma_by_pass:
                    self.site_sigma_by_pass[site] = {
                        q: mv_f32(
                            _shard_bora_row(
                                sq,
                                in_total=int(a_raw.shape[0]),
                                out_total=int(b_raw.shape[1]),
                                start=start,
                                width=width,
                            )[0]
                        )
                        for q, sq in sorted(raw_sigma_by_pass[site].items())
                    }
            return (mv_f32(a_shard), mv_f32(b_raw))

        self.wq_a = _bind_replicated_site("wq_a", raw.wq_a)
        self.wkv = _bind_replicated_site("wkv", raw.wkv)
        self.router_lora = _bind_replicated_site("router_lora", raw.router_lora)
        self.indexer_weights_proj = _bind_replicated_site(
            "indexer_weights_proj", raw.indexer_weights_proj
        )

        g0 = tp_rank * padded_local_groups
        g1 = g0 + local_groups
        total_padded_groups = tp_size * padded_local_groups

        if raw.wq_b is not None and local_groups > 0:
            group_q_dim = heads_per_group * head_dim
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = _bind_column_site(
                "wq_b",
                raw.wq_b,
                start=g0 * group_q_dim,
                width=local_groups * group_q_dim,
                total_padded=total_padded_groups * group_q_dim,
            )
        else:
            self.wq_b = None

        if raw.wo_a is not None and local_groups > 0:
            a_g, b_g = raw.wo_a
            if g1 > a_g.shape[0]:
                if g1 > total_padded_groups:
                    raise ValueError(
                        f"wo_a group slice [{g0}:{g1}] exceeds {total_padded_groups}"
                    )
                pad_n = g1 - a_g.shape[0]
                a_g = torch.cat(
                    (a_g, a_g.new_zeros((pad_n, a_g.shape[1], a_g.shape[2]))), dim=0
                )
                b_g = torch.cat(
                    (b_g, b_g.new_zeros((pad_n, b_g.shape[1], b_g.shape[2]))), dim=0
                )
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_f32(a_g[g0:g1]),
                mv_f32(b_g[g0:g1]),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None and local_groups > 0:
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = _bind_row_site(
                "wo_b",
                raw.wo_b,
                start=g0 * o_lora_rank,
                width=local_groups * o_lora_rank,
                total_padded=total_padded_groups * o_lora_rank,
            )
        else:
            self.wo_b = None

        if raw.q_temp_by_pass and local_groups > 0:
            h0 = g0 * heads_per_group
            local_heads = local_groups * heads_per_group
            total_padded_heads = total_padded_groups * heads_per_group
            for q, qt_raw in sorted(raw.q_temp_by_pass.items()):
                qt = qt_raw.to(torch.float32).reshape(-1)
                target = max(int(qt.shape[0]), h0 + local_heads, total_padded_heads)
                if qt.shape[0] < target:
                    qt = torch.cat((qt, qt.new_zeros((target - qt.shape[0],))), dim=0)
                qt_local = (1.0 + qt[h0 : h0 + local_heads]).to(
                    device=device, dtype=torch.float32
                )
                self.q_temp_scale_by_pass[q] = qt_local.reshape(
                    1, local_heads, 1
                ).contiguous()

        self.w1: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w3: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w2: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA contains shared_experts weights (w1/w3/w2), but "
                "shared_experts module is absent on this layer."
            )
        if shexp_local_inter is not None:
            total_padded_inter = tp_size * shexp_local_inter
            inter_start = tp_rank * shexp_local_inter
            if raw.w1 is not None:
                self.w1 = _bind_column_site(
                    "w1",
                    raw.w1,
                    start=inter_start,
                    width=shexp_local_inter,
                    total_padded=total_padded_inter,
                )
            if raw.w3 is not None:
                self.w3 = _bind_column_site(
                    "w3",
                    raw.w3,
                    start=inter_start,
                    width=shexp_local_inter,
                    total_padded=total_padded_inter,
                )
            if raw.w2 is not None:
                self.w2 = _bind_row_site(
                    "w2",
                    raw.w2,
                    start=inter_start,
                    width=shexp_local_inter,
                    total_padded=total_padded_inter,
                )

        if raw.loop_mlp is not None:
            d_mid = int(raw.loop_mlp.w_gate.shape[1])
            d_local = math.ceil(d_mid / tp_size)
            total_padded_mid = tp_size * d_local
            mid_start = tp_rank * d_local
            w_gate = mv_f32(
                pad_and_slice_column(
                    raw.loop_mlp.w_gate, mid_start, d_local, total_padded_mid
                )
            )
            w_up = mv_f32(
                pad_and_slice_column(
                    raw.loop_mlp.w_up, mid_start, d_local, total_padded_mid
                )
            )
            w_down = mv_f32(
                pad_and_slice_row(
                    raw.loop_mlp.w_down, mid_start, d_local, total_padded_mid
                )
            )
            if lora_dtype != torch.float32:
                w_gate = w_gate.to(lora_dtype).contiguous()
                w_up = w_up.to(lora_dtype).contiguous()
                w_down = w_down.to(lora_dtype).contiguous()
            self.loop_mlp = ShardedLoopMLP(
                w_gate=w_gate, w_up=w_up, w_down=w_down
            )

        # Exact power-of-two scale pre-folding into B removes a full FP32
        # scaling op on every LoRA site while preserving IEEE-754 bits.
        self.raw_scale = float(scale)
        site_names = (
            "wq_a",
            "wkv",
            "wq_b",
            "wo_a",
            "wo_b",
            "w1",
            "w3",
            "w2",
            "router_lora",
            "indexer_weights_proj",
        )
        b_tensors = [
            pair[1]
            for name in site_names
            if (pair := getattr(self, name)) is not None
        ]
        for pmap in self.site_b_by_pass.values():
            b_tensors.extend(pmap.values())
        if _can_fold_pow2_scale(b_tensors, self.raw_scale):
            if self.raw_scale != 1.0:
                for name in site_names:
                    pair = getattr(self, name)
                    if pair is not None:
                        setattr(
                            self,
                            name,
                            (pair[0], (pair[1] * self.raw_scale).contiguous()),
                        )
                for name, pmap in self.site_b_by_pass.items():
                    self.site_b_by_pass[name] = {
                        q: (bq * self.raw_scale).contiguous()
                        for q, bq in pmap.items()
                    }
            self.scale = 1.0
        else:
            self.scale = self.raw_scale

        # Cast to target storage dtype (fp32 default, bf16 when requested).
        # Keep BoRA sigma in FP32 (tiny [b, b, r] tensor).
        if lora_dtype != torch.float32:
            for name in site_names:
                pair = getattr(self, name)
                if pair is not None:
                    setattr(
                        self,
                        name,
                        (
                            pair[0].to(lora_dtype).contiguous(),
                            pair[1].to(lora_dtype).contiguous(),
                        ),
                    )
            for name, pmap in self.site_b_by_pass.items():
                self.site_b_by_pass[name] = {
                    q: bq.to(lora_dtype).contiguous() for q, bq in pmap.items()
                }

        # Fuse paired LoRA A matrices that share an input tensor so hot-path
        # callers read X once without extra VRAM (skipped when BoRA is active
        # on either site so A stays contiguous for block-structured BoRA).
        self.wqa_wkv_a: torch.Tensor | None = None
        if (
            self.wq_a is not None
            and self.wkv is not None
            and not self.has_bora("wq_a")
            and not self.has_bora("wkv")
        ):
            r0 = self.wq_a[0].shape[1]
            self.wqa_wkv_a = torch.cat((self.wq_a[0], self.wkv[0]), dim=1).contiguous()
            self.wq_a = (self.wqa_wkv_a[:, :r0], self.wq_a[1])
            self.wkv = (self.wqa_wkv_a[:, r0:], self.wkv[1])

        self.w13_a: torch.Tensor | None = None
        if (
            self.w1 is not None
            and self.w3 is not None
            and not self.has_bora("w1")
            and not self.has_bora("w3")
        ):
            r1 = self.w1[0].shape[1]
            self.w13_a = torch.cat((self.w1[0], self.w3[0]), dim=1).contiguous()
            self.w1 = (self.w13_a[:, :r1], self.w1[1])
            self.w3 = (self.w13_a[:, r1:], self.w3[1])

    def has_bora(self, site: str) -> bool:
        return site in self.site_bora_spec

    def resolve_site(
        self, site: str, pass_idx: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, BoRAShardSpec | None] | None:
        """Return ``(A, B_eff, sigma_eff, bora_spec)`` for ``site`` on ``pass_idx``."""
        pair = getattr(self, site, None)
        if pair is None:
            return None
        a = pair[0]
        b_pmap = self.site_b_by_pass.get(site)
        b = _resolve_by_pass(b_pmap, pass_idx) if b_pmap else None
        if b is None:
            b = pair[1]
        sig_pmap = self.site_sigma_by_pass.get(site)
        sigma = _resolve_by_pass(sig_pmap, pass_idx) if sig_pmap else None
        if sigma is None:
            sigma = self.site_sigma.get(site)
        spec = self.site_bora_spec.get(site) if sigma is not None else None
        return a, b, sigma, spec

    def resolve_q_temp_scale(self, pass_idx: int = 0) -> torch.Tensor | None:
        """Return ``[1, local_heads, 1]`` FP32 ``(1 + q_temp)`` multiplier for ``pass_idx``."""
        if not self.q_temp_scale_by_pass:
            return None
        return _resolve_by_pass(self.q_temp_scale_by_pass, pass_idx)


class LoopState:
    """Runtime loop state owned by ``DeepseekV4Model`` when looping is enabled."""

    def __init__(self, cfg: LoopRuntimeConfig, bundle: LoopAdapterBundle) -> None:
        self.cfg = cfg
        self.bundle = bundle
        self.entries: dict[int, WorkspaceEntryWeights] = {}
        self.pass_entries: dict[int, tuple[WorkspaceEntryWeights, torch.Tensor]] = {}
        self.halt_weights: HaltProbeWeights | None = None
        self._has_halt_weights: bool = bundle.halt_weights is not None
        self.weights_bound: bool = False
        all_lora = (*bundle.core_lora.items(), *bundle.coda_lora.items())
        self._wo_lora_layers: frozenset[int] = frozenset(
            lid for lid, ll in all_lora if ll.has_wo_lora()
        )
        self._wo_a_lora_layers: frozenset[int] = frozenset(
            lid for lid, ll in all_lora if ll.has_wo_a_lora()
        )
        self._shared_expert_lora_layers: frozenset[int] = frozenset(
            lid for lid, ll in all_lora if ll.has_shared_expert_lora()
        )
        self._tau_lora_scales: dict[int, tuple[float, float]] = {
            lid: ll.tau_lora_scale
            for lid, ll in all_lora
            if ll.tau_lora_scale is not None
        }
        self._num_core_lora: int = len(bundle.core_lora)
        self._num_coda_lora: int = len(bundle.coda_lora)
        self._lora_torch_dtype: torch.dtype = resolve_lora_dtype(cfg.lora_dtype)

    @property
    def depth(self) -> int:
        return self.cfg.depth

    @property
    def core_start(self) -> int:
        return self.bundle.core_start

    @property
    def core_end(self) -> int:
        return self.bundle.core_end

    @property
    def use_tilelang(self) -> bool:
        return self.cfg.use_tilelang

    @property
    def selective(self) -> str:
        return self.cfg.selective

    @property
    def effective_halt_threshold(self) -> float:
        if self.cfg.selective != "adaptive":
            return 0.0
        if self.cfg.halt_threshold is not None:
            return float(self.cfg.halt_threshold)
        return (
            DEFAULT_HALT_THRESHOLD_PROBE
            if self._has_halt_weights
            else DEFAULT_HALT_THRESHOLD_SHIFT
        )

    def num_passes_for_layer(self, layer_id: int) -> int:
        if self.core_start <= layer_id < self.core_end:
            return self.cfg.depth
        return 1

    def has_wo_lora(self, layer_id: int) -> bool:
        return layer_id in self._wo_lora_layers

    def has_wo_a_lora(self, layer_id: int) -> bool:
        return layer_id in self._wo_a_lora_layers

    def has_shared_expert_lora(self, layer_id: int) -> bool:
        return layer_id in self._shared_expert_lora_layers

    def tau_for_pass(self, pass_idx: int) -> float:
        return float(pass_idx) / float(max(1, self.depth - 1))

    def tau_lora_mult(self, layer_id: int, pass_idx: int) -> float:
        """Horizon multiplier ``1 + (1 - tau) * s[0] + tau * s[1]`` (CPU float, zero sync)."""
        scales = self._tau_lora_scales.get(layer_id)
        if scales is None:
            return 1.0
        tau = self.tau_for_pass(pass_idx)
        return 1.0 + (1.0 - tau) * scales[0] + tau * scales[1]

    def validate_model_geometry(
        self,
        *,
        num_layers: int,
        hidden_size: int,
        hc_mult: int,
        start_layer: int,
        end_layer: int,
        layers: Any,
    ) -> None:
        if self.bundle.hidden_size != hidden_size or self.bundle.hc_mult != hc_mult:
            raise ValueError(
                f"dsv41_loop bundle expects (hidden={self.bundle.hidden_size}, "
                f"hc_mult={self.bundle.hc_mult}), model has "
                f"(hidden={hidden_size}, hc_mult={hc_mult})"
            )
        if self.core_end > num_layers:
            raise ValueError(
                f"dsv41_loop core_end={self.core_end} exceeds num_hidden_layers={num_layers}"
            )
        if not (
            end_layer <= self.core_start
            or (start_layer <= self.core_start and end_layer >= self.core_end)
        ):
            raise NotImplementedError(
                f"dsv41_loop does not support pipeline parallelism splitting loop core "
                f"[{self.core_start}, {self.core_end}) across rank layers "
                f"[{start_layer}, {end_layer})"
            )
        if end_layer <= self.core_start:
            return
        for lid in range(self.core_start, self.core_end):
            attn = layers[lid].attn
            if getattr(attn, "is_kv_source", False):
                raise NotImplementedError(
                    f"dsv41_loop core layer {lid} is a global KV source; "
                    f"all KV source layers must precede core_start={self.core_start}"
                )
            cand_src = getattr(attn, "candidate_source_layer", -1)
            if cand_src >= self.core_start:
                raise NotImplementedError(
                    f"dsv41_loop requires candidate_source_layer ({cand_src}) "
                    f"< core_start ({self.core_start})"
                )

    def bind_weights(self, model: Any) -> None:
        if self.weights_bound:
            return
        if model.end_layer <= self.core_start:
            self.bundle.release_host_tensors()
            self.weights_bound = True
            return

        tp_rank, tp_size = _tp_info()
        sample_layer = model.layers[self.core_start]
        device = sample_layer.attn_norm.weight.device

        self.entries = {
            q: (ew.anchor_only() if self.cfg.anchor_only else ew).to(device)
            for q, ew in self.bundle.entries.items()
        }
        self.halt_weights = (
            None
            if self.bundle.halt_weights is None
            else self.bundle.halt_weights.to(device)
        )
        self.pass_entries = {}
        for p in range(1, self.depth):
            slot = min(p, self.bundle.passes - 1)
            ew = self.entries[slot]
            gs_eff = ew.resolve_gs_eff(self.tau_for_pass(p))
            self.pass_entries[p] = (ew, gs_eff)

        def bind_layer(lid: int, raw: LayerLoRA) -> None:
            layer = model.layers[lid]
            attn = layer.attn
            local_groups = attn.n_local_groups
            padded_groups = getattr(attn, "_padded_local_groups", local_groups)
            heads_per_group = getattr(
                attn,
                "_heads_per_group",
                attn.n_local_heads // local_groups if local_groups else 8,
            )
            ffn = getattr(layer, "ffn", None)
            shexp = getattr(ffn, "shared_experts", None) if ffn is not None else None
            shexp_local_inter = (
                shexp.gate_up_proj.output_size_per_partition // 2
                if shexp is not None
                else None
            )
            sharded = ShardedLayerLoRA(
                raw,
                scale=self.bundle.lora_scale,
                tp_rank=tp_rank,
                tp_size=tp_size,
                local_groups=local_groups,
                padded_local_groups=padded_groups,
                heads_per_group=heads_per_group,
                head_dim=attn.head_dim,
                o_lora_rank=attn.o_lora_rank,
                shexp_local_inter=shexp_local_inter,
                device=device,
                lora_dtype=self._lora_torch_dtype,
                use_tilelang=self.cfg.use_tilelang,
            )
            attn._dsv41_lora = sharded
            wo_proj = getattr(attn, "_wo_projection_weights", None)
            if wo_proj is not None:
                wo_proj._dsv41_lora = sharded
            if shexp is not None:
                shexp._dsv41_lora = sharded

            # v2 zero-cost IterAdaLN norm weight pre-computation
            if raw.attn_norm_delta is not None:
                base_w = layer.attn_norm.weight
                delta = raw.attn_norm_delta.to(
                    device=base_w.device, dtype=torch.float32
                )
                if delta.shape != base_w.shape:
                    raise ValueError(
                        f"layer {lid}: attn_norm.delta_weight shape {tuple(delta.shape)} "
                        f"!= attn_norm.weight shape {tuple(base_w.shape)}"
                    )
                layer._dsv41_attn_norm_p1 = (
                    (base_w.to(torch.float32) * (1.0 + delta))
                    .to(base_w.dtype)
                    .contiguous()
                )
            if raw.ffn_norm_delta is not None:
                base_w = layer.ffn_norm.weight
                delta = raw.ffn_norm_delta.to(
                    device=base_w.device, dtype=torch.float32
                )
                if delta.shape != base_w.shape:
                    raise ValueError(
                        f"layer {lid}: ffn_norm.delta_weight shape {tuple(delta.shape)} "
                        f"!= ffn_norm.weight shape {tuple(base_w.shape)}"
                    )
                layer._dsv41_ffn_norm_p1 = (
                    (base_w.to(torch.float32) * (1.0 + delta))
                    .to(base_w.dtype)
                    .contiguous()
                )

            # v2 zero-cost mHC stream-mix base/scale pre-summation
            for raw_attr, base_attr, p1_attr in (
                ("mhc_attn_base_delta", "hc_attn_base", "_dsv41_hc_attn_base_p1"),
                ("mhc_attn_scale_delta", "hc_attn_scale", "_dsv41_hc_attn_scale_p1"),
                ("mhc_ffn_base_delta", "hc_ffn_base", "_dsv41_hc_ffn_base_p1"),
                ("mhc_ffn_scale_delta", "hc_ffn_scale", "_dsv41_hc_ffn_scale_p1"),
            ):
                delta_raw = getattr(raw, raw_attr, None)
                if delta_raw is not None:
                    base_param = getattr(layer, base_attr, None)
                    if base_param is None:
                        raise ValueError(
                            f"layer {lid}: {raw_attr} present but layer has no {base_attr}"
                        )
                    delta = delta_raw.to(
                        device=base_param.device, dtype=torch.float32
                    )
                    if delta.shape != base_param.shape:
                        raise ValueError(
                            f"layer {lid}: {raw_attr} shape {tuple(delta.shape)} "
                            f"!= {base_attr} shape {tuple(base_param.shape)}"
                        )
                    setattr(
                        layer,
                        p1_attr,
                        (base_param.data.to(torch.float32) + delta)
                        .to(base_param.dtype)
                        .contiguous(),
                    )

            # v2 zero-cost router_bias pre-summation (shared + per-pass) & optional router_lora
            gate = getattr(ffn, "gate", None) if ffn is not None else None
            experts = getattr(ffn, "experts", None) if ffn is not None else None
            router = getattr(experts, "router", None) if experts is not None else None
            if raw.router_bias is not None or raw.router_bias_by_pass:
                base_bias = None
                if (
                    router is not None
                    and getattr(router, "e_score_correction_bias", None) is not None
                ):
                    base_bias = router.e_score_correction_bias.data
                elif (
                    gate is not None
                    and getattr(gate, "e_score_correction_bias", None) is not None
                ):
                    base_bias = gate.e_score_correction_bias.data
                if base_bias is not None:
                    base_f32 = base_bias.to(torch.float32)
                    if raw.router_bias is not None:
                        rb = raw.router_bias.to(
                            device=base_bias.device, dtype=torch.float32
                        )
                        if rb.shape != base_bias.shape:
                            raise ValueError(
                                f"layer {lid}: router_bias shape {tuple(rb.shape)} != "
                                f"base e_score_correction_bias shape {tuple(base_bias.shape)}"
                            )
                        bias_p1 = (base_f32 + rb).contiguous()
                        if router is not None:
                            router._dsv41_bias_p1 = bias_p1
                        if gate is not None:
                            gate._dsv41_bias_p1 = bias_p1
                    if raw.router_bias_by_pass:
                        bias_by_pass: dict[int, torch.Tensor] = {}
                        for q, rb_raw in sorted(raw.router_bias_by_pass.items()):
                            rb_q = rb_raw.to(
                                device=base_bias.device, dtype=torch.float32
                            )
                            if rb_q.shape != base_bias.shape:
                                raise ValueError(
                                    f"layer {lid}: p{q}.router_bias shape {tuple(rb_q.shape)} != "
                                    f"base e_score_correction_bias shape {tuple(base_bias.shape)}"
                                )
                            bias_by_pass[q] = (base_f32 + rb_q).contiguous()
                        if router is not None:
                            router._dsv41_bias_by_pass = bias_by_pass
                        if gate is not None:
                            gate._dsv41_bias_by_pass = bias_by_pass
            if sharded.router_lora is not None:
                if router is not None:
                    router._dsv41_router_lora = sharded
                if gate is not None:
                    gate._dsv41_router_lora = sharded

            # v2 zero-cost per-pass LayerScale_p (1 + attn_ls, 1 + ffn_ls)
            if raw.layerscale_by_pass:
                layer._dsv41_layerscale_by_pass = {
                    q: (1.0 + float(a_ls), 1.0 + float(f_ls))
                    for q, (a_ls, f_ls) in sorted(raw.layerscale_by_pass.items())
                }

        for lid, raw in self.bundle.core_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)
        for lid, raw in self.bundle.coda_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)

        self.bundle.release_host_tensors()
        self.weights_bound = True
        msg = (
            f"dsv41_loop: bound weights on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={self.cfg.depth} zero={self.cfg.zero} "
            f"gate_mode={self.bundle.entry_gate_mode} "
            f"entry_swiglu={self.bundle.entry_swiglu} "
            f"entry_ortho_inj={self.bundle.entry_ortho_inj} "
            f"lora_dtype={self.cfg.lora_dtype} "
            f"tilelang={self.cfg.use_tilelang} selective={self.cfg.selective} "
            f"halt_thresh={self.effective_halt_threshold:.3f} "
            f"halt_probe={self.halt_weights is not None} "
            f"cd_omega={self.cfg.cd_omega:.3f} "
            f"cd_adaptive={self.cfg.cd_adaptive} "
            f"cd_damp_osc={self.cfg.cd_damp_osc} "
            f"entries={len(self.entries)} core={self._num_core_lora} "
            f"coda={self._num_coda_lora} anchor_only={self.cfg.anchor_only})"
        )
        logger.info("%s", msg)

    def entry_is_zero(self, pass_idx: int) -> bool:
        if pass_idx in self.pass_entries:
            return self.pass_entries[pass_idx][0].is_zero
        slot = min(pass_idx, self.bundle.passes - 1)
        return self.entries[slot].is_zero

    def apply_entry(
        self,
        pass_idx: int,
        anchor_h: torch.Tensor,
        s_curr: torch.Tensor,
    ) -> torch.Tensor:
        """Apply WorkspaceEntry for ``pass_idx >= 1`` (PDL TileLang on CUDA or PyTorch)."""
        if pass_idx in self.pass_entries:
            ew, gs_eff = self.pass_entries[pass_idx]
        else:
            slot = min(pass_idx, self.bundle.passes - 1)
            ew = self.entries[slot]
            gs_eff = ew.resolve_gs_eff(self.tau_for_pass(pass_idx))
        if ew.is_zero:
            return anchor_h
        from spark_ds41.tilelang.loop import workspace_entry

        return workspace_entry(
            anchor_h,
            s_curr,
            gs_eff,
            ew.gm,
            ew.a,
            ew.b,
            rlt_mode=(ew.entry_gate_mode == "rlt"),
            h_loop=ew.h_loop,
            norm_s=ew.norm_s,
            norm_a=ew.norm_a,
            a_up=ew.a_up,
            ortho_inj=ew.ortho_inj,
            use_tilelang=self.cfg.use_tilelang,
        )

    def blend_pre_mix(
        self,
        pass_idx: int,
        anchor_pre: torch.Tensor | None,
        s_pre_curr: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Blend ``anchor_pre`` and ``s_pre_curr`` with ``sigmoid(pre_beta)`` if present."""
        if anchor_pre is None or s_pre_curr is None:
            return anchor_pre
        if pass_idx in self.pass_entries:
            ew = self.pass_entries[pass_idx][0]
        else:
            ew = self.entries[min(pass_idx, self.bundle.passes - 1)]
        if ew.is_zero or ew.pre_beta_sig is None:
            return anchor_pre
        beta = ew.pre_beta_sig
        return (1.0 - beta) * anchor_pre + beta * s_pre_curr

    def compute_cd_omega_vec(
        self,
        s_curr: torch.Tensor,
        s_ref: torch.Tensor,
        *,
        s_prev: torch.Tensor | None = None,
        s_prev2: torch.Tensor | None = None,
        halt_probs: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Compute per-token adaptive / oscillation-damped ``omega`` vector when enabled."""
        if self.cfg.cd_omega == 0.0 or not (
            self.cfg.cd_adaptive or self.cfg.cd_damp_osc
        ):
            return None
        return compute_adaptive_cd_omega(
            s_curr,
            s_ref,
            self.cfg.cd_omega,
            adaptive=self.cfg.cd_adaptive,
            vel_scale=self.cfg.cd_vel_scale,
            halt_probs=halt_probs,
            damp_osc=self.cfg.cd_damp_osc,
            s_prev=s_prev,
            s_prev2=s_prev2,
        )

    def apply_cd(
        self,
        s_curr: torch.Tensor,
        ref: torch.Tensor,
        *,
        omega_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply LoopCD-Hidden (PDL TileLang on CUDA or PyTorch)."""
        from spark_ds41.tilelang.loop import loop_cd_fused

        return loop_cd_fused(
            s_curr,
            ref,
            self.cfg.cd_omega,
            omega_vec=omega_vec,
            use_tilelang=self.cfg.use_tilelang,
        )

    def compute_halt_mask(
        self,
        anchor_h: torch.Tensor,
        s_0: torch.Tensor,
        existing_is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token ``(run_p1, pass1_skip)`` using configured probe or shift gate."""
        return compute_halt_mask(
            anchor_h,
            s_0,
            self.effective_halt_threshold,
            halt_weights=self.halt_weights,
            existing_is_padding=existing_is_padding,
        )

    def selective_merge_cd(
        self,
        s_curr: torch.Tensor,
        s_first: torch.Tensor,
        s_ref: torch.Tensor,
        pre_curr: torch.Tensor | None,
        pre_first: torch.Tensor | None,
        run_p1: torch.Tensor,
        *,
        omega_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Selectively merge looped tokens (with optional LoopCD) and halted Pass-0 tokens."""
        return selective_loop_merge_cd(
            s_curr,
            s_first,
            s_ref,
            pre_curr,
            pre_first,
            run_p1,
            omega=self.cfg.cd_omega,
            omega_vec=omega_vec,
            use_tilelang=self.cfg.use_tilelang,
        )

    def tilelang_calls(self, model: Any) -> list:
        """Return ``prepare.call`` declarations for all TileLang loop kernels on this rank."""
        if not self.cfg.use_tilelang or model.end_layer <= self.core_start:
            return []
        from spark_ds41.tilelang import loop as tl_loop

        if not tl_loop.is_tilelang_available():
            return []

        calls: list = []
        seen: set[tuple] = set()

        def add(key: tuple, fn_calls: list) -> None:
            if key not in seen:
                seen.add(key)
                calls.extend(fn_calls)

        # WorkspaceEntry kernels
        if self.depth > 1 and not self.cfg.zero:
            entry_source = (
                (ew for ew, _ in self.pass_entries.values())
                if self.pass_entries
                else (
                    self.entries.values()
                    if self.entries
                    else self.bundle.entries.values()
                )
            )
            for ew in entry_source:
                if ew.is_zero:
                    continue
                hc, hidden = int(ew.gs.shape[0]), int(ew.gs.shape[1])
                rank = int(ew.a.shape[1])
                rlt_mode = ew.entry_gate_mode == "rlt"
                has_h_loop = ew.h_loop is not None or ew.h_loop_logits is not None
                has_norm_s = ew.norm_s is not None
                has_norm_a = ew.norm_a is not None
                has_swiglu = ew.a_up is not None
                ortho_inj = bool(ew.ortho_inj)
                add(
                    (
                        "entry",
                        hc,
                        hidden,
                        rank,
                        rlt_mode,
                        has_h_loop,
                        has_norm_s,
                        has_norm_a,
                        has_swiglu,
                        ortho_inj,
                    ),
                    tl_loop.entry_calls(
                        hc,
                        hidden,
                        rank,
                        rlt_mode=rlt_mode,
                        has_h_loop=has_h_loop,
                        has_norm_s=has_norm_s,
                        has_norm_a=has_norm_a,
                        has_swiglu=has_swiglu,
                        ortho_inj=ortho_inj,
                    ),
                )

        # LoopCD kernel
        use_vec_cd = self.cfg.cd_adaptive or self.cfg.cd_damp_osc
        if self.depth >= 2 and self.cfg.cd_omega != 0.0:
            if use_vec_cd:
                add(
                    ("loop_cd_vec", self.bundle.hc_mult, self.bundle.hidden_size),
                    tl_loop.loop_cd_vec_call(
                        self.bundle.hc_mult, self.bundle.hidden_size
                    ),
                )
            else:
                add(
                    ("loop_cd", self.bundle.hidden_size),
                    tl_loop.loop_cd_call(self.bundle.hidden_size),
                )

        # Selective merge + LoopCD kernel (adaptive mode)
        if self.depth >= 2 and self.cfg.selective == "adaptive":
            for has_pre in (True, False):
                if use_vec_cd and self.cfg.cd_omega != 0.0:
                    add(
                        (
                            "selective_merge_vec",
                            self.bundle.hc_mult,
                            self.bundle.hidden_size,
                            has_pre,
                        ),
                        tl_loop.selective_loop_merge_cd_vec_call(
                            self.bundle.hc_mult,
                            self.bundle.hidden_size,
                            has_pre=has_pre,
                        ),
                    )
                else:
                    add(
                        (
                            "selective_merge",
                            self.bundle.hc_mult,
                            self.bundle.hidden_size,
                            has_pre,
                        ),
                        tl_loop.selective_loop_merge_cd_call(
                            self.bundle.hc_mult,
                            self.bundle.hidden_size,
                            has_pre=has_pre,
                        ),
                    )

        # LoRA / BoRA / LoopSwiGLU kernels across all bound adapted layers on this rank
        wd = self._lora_torch_dtype

        def _add_site_calls(
            sh: ShardedLayerLoRA,
            site: str,
            *,
            out_dtype: torch.dtype,
            has_mask: bool,
            allow_mxfp8: bool = False,
            allow_bf16: bool = True,
        ) -> None:
            resolved = sh.resolve_site(site, 1)
            if resolved is None:
                return
            a, b, sigma, spec = resolved
            k, r, n = int(a.shape[0]), int(a.shape[1]), int(b.shape[1])
            if sigma is not None:
                if spec is not None and not spec.is_aligned:
                    return
                b_out, b_in = int(sigma.shape[0]), int(sigma.shape[1])
                if k % b_in != 0 or n % b_out != 0:
                    return
                in_blk = k // b_in
                out_blk = n // b_out
                if allow_bf16:
                    add(
                        ("bora", b_in, in_blk, b_out, out_blk, r, wd, out_dtype, has_mask),
                        tl_loop.bora_add_calls(
                            b_in,
                            in_blk,
                            b_out,
                            out_blk,
                            r,
                            w_dtype=wd,
                            out_dtype=out_dtype,
                            has_mask=has_mask,
                        ),
                    )
                if allow_mxfp8 and in_blk % 32 == 0:
                    add(
                        ("bora_mxfp8", b_in, in_blk, b_out, out_blk, r, wd, out_dtype, has_mask),
                        tl_loop.bora_mxfp8_add_calls(
                            b_in,
                            in_blk,
                            b_out,
                            out_blk,
                            r,
                            w_dtype=wd,
                            out_dtype=out_dtype,
                            has_mask=has_mask,
                        ),
                    )
                return

            if allow_bf16:
                add(
                    ("single", k, n, r, wd, out_dtype, has_mask),
                    tl_loop.lora_add_calls(
                        k,
                        n,
                        r,
                        w_dtype=wd,
                        out_dtype=out_dtype,
                        has_mask=has_mask,
                    ),
                )
            if allow_mxfp8 and k % 32 == 0:
                add(
                    ("mxfp8", k, n, r, wd, out_dtype, has_mask),
                    tl_loop.lora_mxfp8_add_calls(
                        k,
                        n,
                        r,
                        w_dtype=wd,
                        out_dtype=out_dtype,
                        has_mask=has_mask,
                    ),
                )

        for lid in range(max(model.start_layer, self.core_start), model.end_layer):
            layer = model.layers[lid]
            attn = getattr(layer, "attn", None)
            sh = getattr(attn, "_dsv41_lora", None) if attn is not None else None
            if sh is None:
                continue
            mask_modes = (
                (False, True)
                if (self.cfg.selective == "adaptive" and lid >= self.core_end)
                else (False,)
            )
            for has_mask in mask_modes:
                if sh.wqa_wkv_a is not None and sh.wq_a is not None and sh.wkv is not None:
                    k = int(sh.wqa_wkv_a.shape[0])
                    r0 = int(sh.wq_a[0].shape[1])
                    r1 = int(sh.wkv[0].shape[1])
                    n0 = int(sh.wq_a[1].shape[1])
                    n1 = int(sh.wkv[1].shape[1])
                    add(
                        ("paired", k, n0, n1, r0, r1, wd, torch.bfloat16, has_mask),
                        tl_loop.lora_paired_add_calls(
                            k,
                            n0,
                            n1,
                            r0,
                            r1,
                            w_dtype=wd,
                            out_dtype=torch.bfloat16,
                            has_mask=has_mask,
                        ),
                    )
                    if k % 32 == 0:
                        add(
                            ("mxfp8_paired", k, n0, n1, r0, r1, wd, torch.bfloat16, has_mask),
                            tl_loop.lora_mxfp8_paired_add_calls(
                                k,
                                n0,
                                n1,
                                r0,
                                r1,
                                w_dtype=wd,
                                out_dtype=torch.bfloat16,
                                has_mask=has_mask,
                            ),
                        )
                else:
                    _add_site_calls(
                        sh, "wq_a", out_dtype=torch.bfloat16, has_mask=has_mask, allow_mxfp8=True
                    )
                    _add_site_calls(
                        sh, "wkv", out_dtype=torch.bfloat16, has_mask=has_mask, allow_mxfp8=True
                    )
                _add_site_calls(sh, "wq_b", out_dtype=torch.bfloat16, has_mask=has_mask)
                if sh.wo_b is not None:
                    wo_mxfp8 = sh.wo_a is None and int(sh.wo_b[0].shape[0]) % 32 == 0
                    _add_site_calls(
                        sh,
                        "wo_b",
                        out_dtype=torch.bfloat16,
                        has_mask=has_mask,
                        allow_mxfp8=wo_mxfp8,
                        allow_bf16=not wo_mxfp8,
                    )
                if sh.w13_a is not None and sh.w1 is not None and sh.w3 is not None:
                    k = int(sh.w13_a.shape[0])
                    r0 = int(sh.w1[0].shape[1])
                    r1 = int(sh.w3[0].shape[1])
                    n0 = int(sh.w1[1].shape[1])
                    n1 = int(sh.w3[1].shape[1])
                    add(
                        ("paired", k, n0, n1, r0, r1, wd, torch.bfloat16, has_mask),
                        tl_loop.lora_paired_add_calls(
                            k,
                            n0,
                            n1,
                            r0,
                            r1,
                            w_dtype=wd,
                            out_dtype=torch.bfloat16,
                            has_mask=has_mask,
                        ),
                    )
                else:
                    _add_site_calls(sh, "w1", out_dtype=torch.bfloat16, has_mask=has_mask)
                    _add_site_calls(sh, "w3", out_dtype=torch.bfloat16, has_mask=has_mask)
                if sh.w2 is not None:
                    _add_site_calls(
                        sh,
                        "w2",
                        out_dtype=torch.bfloat16,
                        has_mask=has_mask,
                        allow_mxfp8=True,
                        allow_bf16=True,
                    )
                _add_site_calls(
                    sh, "router_lora", out_dtype=torch.float32, has_mask=has_mask
                )
                _add_site_calls(
                    sh,
                    "indexer_weights_proj",
                    out_dtype=torch.bfloat16,
                    has_mask=has_mask,
                )
                if sh.loop_mlp is not None:
                    d = int(sh.loop_mlp.w_gate.shape[0])
                    d_mid = int(sh.loop_mlp.w_gate.shape[1])
                    add(
                        ("loop_swiglu", d, d_mid, wd, torch.bfloat16, has_mask),
                        tl_loop.loop_swiglu_add_calls(
                            d,
                            d_mid,
                            w_dtype=wd,
                            out_dtype=torch.bfloat16,
                            has_mask=has_mask,
                        ),
                    )

        return calls


def loop_state() -> LoopState | None:
    """Resolve loop runtime config and adapter bundle from environment variables.

    Returns ``None`` when ``DSV41_LOOP_DIR`` / ``SPARK_DS41F_LOOP_DIR`` is unset,
    or when ``depth == 1`` and ``not bundle.control`` (stock 1-pass mode).
    """
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None:
        return None
    bundle = load_loop_bundle(cfg.loop_dir, zero=cfg.zero)
    logger.info(
        "dsv41_loop configured: dir=%s depth=%d zero=%s cd_omega=%.3f cd_ref=%s "
        "cd_adaptive=%s cd_damp_osc=%s cd_vel_scale=%.3f "
        "anchor_only=%s tilelang=%s lora_dtype=%s selective=%s halt_threshold=%s "
        "core=[%d,%d) trained_passes=%d gate_mode=%s entry_swiglu=%s entry_ortho_inj=%s "
        "scale=%.3f control=%s halt_probe=%s",
        cfg.loop_dir,
        cfg.depth,
        cfg.zero,
        cfg.cd_omega,
        cfg.cd_ref,
        cfg.cd_adaptive,
        cfg.cd_damp_osc,
        cfg.cd_vel_scale,
        cfg.anchor_only,
        cfg.use_tilelang,
        cfg.lora_dtype,
        cfg.selective,
        cfg.halt_threshold,
        bundle.core_start,
        bundle.core_end,
        bundle.passes,
        bundle.entry_gate_mode,
        bundle.entry_swiglu,
        bundle.entry_ortho_inj,
        bundle.lora_scale,
        bundle.control,
        bundle.halt_weights is not None,
    )
    if cfg.depth == 1 and not bundle.control:
        logger.info(
            "dsv41_loop depth=1 (stock mode): leaving model forward unchanged."
        )
        return None
    return LoopState(cfg, bundle)


def set_layer_loop_state(
    layer: Any,
    *,
    pass_idx: int = 0,
    lora_active: bool = False,
    skip_late_admission: bool = False,
) -> None:
    """Legacy compatibility helper; production forward uses stateless pass args."""
    layer._dsv41_skip_late_admission = skip_late_admission
    attn = getattr(layer, "attn", None)
    if attn is not None:
        base_swa = getattr(attn, "_base_swa_cache_layer", None)
        if base_swa is not None:
            if pass_idx == 0:
                attn.swa_cache_layer = base_swa
            else:
                attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]
        attn._dsv41_lora_active = lora_active
        wo_proj = getattr(attn, "_wo_projection_weights", None)
        if wo_proj is not None:
            wo_proj._dsv41_lora_active = lora_active
    ffn = getattr(layer, "ffn", None)
    shexp = getattr(ffn, "shared_experts", None) if ffn is not None else None
    if shexp is not None:
        shexp._dsv41_lora_active = lora_active


__all__ = [
    "DEFAULT_HALT_THRESHOLD_PROBE",
    "DEFAULT_HALT_THRESHOLD_SHIFT",
    "DEFAULT_RLT_GS_BIAS",
    "ENTRY_EPS",
    "SUPPORTED_ENTRY_GATE_MODES",
    "SUPPORTED_EXPORT_FORMATS",
    "SUPPORTED_LORA_DTYPES",
    "SUPPORTED_SELECTIVE_MODES",
    "BoRAShardSpec",
    "HaltProbeWeights",
    "LayerLoRA",
    "LoopAdapterBundle",
    "LoopFFNContext",
    "LoopMLPWeights",
    "LoopRuntimeConfig",
    "LoopState",
    "ShardedLayerLoRA",
    "ShardedLoopMLP",
    "WorkspaceEntryWeights",
    "apply_bora_add",
    "apply_bora_mxfp8_add",
    "apply_indexer_weights_proj_lora",
    "apply_loop_swiglu_add",
    "apply_lora_add",
    "apply_lora_mxfp8_add",
    "apply_paired_lora_add",
    "apply_paired_lora_mxfp8_add",
    "apply_site_lora_add",
    "apply_site_lora_mxfp8_add",
    "compute_adaptive_cd_omega",
    "compute_halt_mask",
    "compute_halt_probs",
    "current_loop_ffn_context",
    "entry_apply",
    "grouped_wo_a_lora_delta",
    "load_loop_bundle",
    "loop_cd",
    "loop_ffn_context",
    "loop_pass_skip_context",
    "loop_state",
    "lora_delta",
    "mask_slot_mapping",
    "pad_and_slice_column",
    "pad_and_slice_row",
    "paired_lora_deltas",
    "resolve_layerscale",
    "resolve_lora_dtype",
    "resolve_router_bias",
    "selective_loop_merge_cd",
    "set_layer_loop_state",
    "should_mhc_pre_skip_bf16",
    "sinkhorn_birkhoff",
    "use_tilelang_loop_kernels",
]
