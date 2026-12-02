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
and the ``sushi-dsv41-loop-v1`` / trainer loop bundle formats:

- Prelude ``[0, core_start)`` runs once unadapted; its hyper-connection streams
  are folded into ``anchor_h`` (``[T, hc_mult, hidden]``) and ``anchor_pre``
  (``[T, hc_mult]``).
- Core ``[core_start, core_end)`` runs ``depth`` passes ``p = 0 .. depth - 1``:
  - Pass ``0`` takes ``anchor_h`` and ``anchor_pre`` with core LoRA off (unless
    ``bundle.control`` is ``True``) and writes/reads the base 128-token SWA
    cache.
  - Pass ``p >= 1`` blends ``anchor_h`` and the previous pass's folded core
    state ``s`` per hyper-connection stream via ``entry_apply`` (keeping
    ``anchor_pre`` as the entry ``pre_mix``), activates the 8-site stem LoRA
    (``wq_a``, ``wkv``, ``wq_b``, grouped ``wo_a``, ``wo_b``, and shared-expert
    ``w1``, ``w3``, ``w2``), and writes/reads pass ``p``'s dedicated 128-token
    SWA cache while reusing immutable encoder global KV and candidate blocks.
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

import hashlib
import json
import logging
import math
import os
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
    except ImportError:  # pragma: no cover - host-side unit tests without vllm
        return 0, 1


logger = init_logger(__name__)

ENTRY_EPS: float = 1e-6
SUPPORTED_EXPORT_FORMATS = frozenset(
    {"sushi-dsv41-loop-v1", "exl3-mlx-dsv41-loop-v1"}
)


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


@dataclass(frozen=True)
class LoopRuntimeConfig:
    loop_dir: str
    depth: int
    zero: bool
    cd_omega: float
    cd_ref: str
    anchor_only: bool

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
        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
        )


def _rms(x: torch.Tensor) -> torch.Tensor:
    """RMS along last dimension in FP32 with ``epsilon = 1e-6``."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream (``[T, hc_mult, hidden]``)."""
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if (
        zero_short_circuit
        and torch.count_nonzero(gs) == 0
        and torch.count_nonzero(gm) == 0
    ):
        return anchor

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _rms(ns))
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)
    out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
    return out.to(anchor.dtype)


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
) -> torch.Tensor:
    """LoopCD-Hidden contrast in FP32 with per-(token, stream) RMS matching."""
    if omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms(mf) / _rms(pushed))
    return out.to(final.dtype)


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


def grouped_wo_a_lora_delta(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Grouped ``wo_a`` LoRA delta over local attention head groups.

    Args:
        x_groups: ``[T, G_local, group_in]`` BF16 inverse-rotated attention outputs
        a_groups: ``[G_local, group_in, r]`` FP32
        b_groups: ``[G_local, r, group_out]`` FP32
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
    return out.to(out_dtype)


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
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor  # [2*D, r] fp32
    b: torch.Tensor  # [r, D] fp32
    is_zero: bool

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        return WorkspaceEntryWeights(
            gs=self.gs.to(device=device, dtype=torch.float32).contiguous(),
            gm=self.gm.to(device=device, dtype=torch.float32).contiguous(),
            a=self.a.to(device=device, dtype=torch.float32).contiguous(),
            b=self.b.to(device=device, dtype=torch.float32).contiguous(),
            is_zero=self.is_zero,
        )

    def anchor_only(self) -> WorkspaceEntryWeights:
        """Zero ``gs`` and state-reading ``a[:D]`` (``exl3_mlx.loop.anchor_only_loop``)."""
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        is_zero = bool(torch.count_nonzero(self.gm) == 0)
        return WorkspaceEntryWeights(
            gs=gs_zero,
            gm=self.gm.clone(),
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
        )


@dataclass
class LayerLoRA:
    """Per-layer LoRA tensors in trainer layout (``A: [in, r]``, ``B: [r, out]``).

    Raw host tensors keep their checkpoint dtype until ``ShardedLayerLoRA``
    slices and promotes each rank's shard to FP32 on the target device.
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

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))

    def has_wo_lora(self) -> bool:
        return self.wo_a is not None or self.wo_b is not None

    def has_attn_lora(self) -> bool:
        return any(
            x is not None
            for x in (self.wq_a, self.wq_b, self.wkv, self.wo_a, self.wo_b)
        )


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
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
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
        )


    def release_host_tensors(self) -> None:
        """Drop host-resident entry and LoRA tensors after device sharding."""
        self.entries.clear()
        self.core_lora.clear()
        self.coda_lora.clear()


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
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    hc_mult: int,
    hidden_size: int,
    entry_rank: int,
) -> None:
    checks = (
        ("gs", tuple(gs.shape), (hc_mult, hidden_size)),
        ("gm", tuple(gm.shape), (hc_mult, hidden_size)),
        ("a", tuple(a.shape), (2 * hidden_size, entry_rank)),
        ("b", tuple(b.shape), (entry_rank, hidden_size)),
    )
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(
                f"{source}: entry p{pass_idx}.{name} shape {got} != expected {expected}"
            )


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    n_groups: int = 8,
) -> dict[int, LayerLoRA]:
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if ka in tensors and kb in tensors:
                setattr(ll, site, (tensors[ka], tensors[kb]))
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
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))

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

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(
            ("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1")
        )
        ll.w3 = find_pair(
            ("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3")
        )
        ll.w2 = find_pair(
            ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2")
        )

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

        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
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

    entries: dict[int, WorkspaceEntryWeights] = {}
    hc_mult: int | None = None
    hidden_size: int | None = None
    entry_rank: int | None = None
    for q in range(1, passes):
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm = tensors[f"loop.entry.p{q}.gm"].to(torch.float32)
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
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
        )
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    assert hc_mult is not None and hidden_size is not None and entry_rank is not None

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )

    core_lora = _extract_layer_lora_from_loop_tensors(tensors, "core", core_layers)
    coda_lora = _extract_layer_lora_from_loop_tensors(tensors, "coda", coda_layers)

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(hidden_size),
        hc_mult=int(hc_mult),
        entry_rank=entry_rank,
        lora_rank=int(spec["lora_rank"]),
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    fmt = meta.get("format")
    if fmt is not None and fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(
            f"{export_dir / 'loop.json'}: unsupported loop format {fmt!r} "
            f"(expected one of {sorted(SUPPORTED_EXPORT_FORMATS)})"
        )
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
    entry_rank = int(meta["entry_rank"])
    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        _validate_entry_shapes(
            source=export_dir,
            pass_idx=q,
            gs=gs,
            gm=gm,
            a=a,
            b=b,
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            entry_rank=entry_rank,
        )
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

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

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        entry_rank=entry_rank,
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


def load_loop_bundle(path: str | Path, *, zero: bool = False) -> LoopAdapterBundle:
    """Load a ``sushi-dsv41-loop-v1`` export dir or trainer loop checkpoint dir."""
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


class ShardedLayerLoRA:
    """TP-sharded, device-resident FP32 LoRA weights for one DeepSeek-V4.1 layer.

    Handles both even TP group splits (TP=1, 2, 4, 8) and padded/trimmed group
    splits (TP=3 rank 2 trimmed from 3 -> 2 groups, TP=6 ranks 4-5 trimmed to 0
    groups) by computing each rank's group offset from ``padded_local_groups``
    and its active width from ``local_groups``.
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
    ) -> None:
        self.scale = float(scale)

        def mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=torch.float32).contiguous()

        self.wq_a = None if raw.wq_a is None else (mv(raw.wq_a[0]), mv(raw.wq_a[1]))
        self.wkv = None if raw.wkv is None else (mv(raw.wkv[0]), mv(raw.wkv[1]))

        g0 = tp_rank * padded_local_groups
        g1 = g0 + local_groups
        total_padded_groups = tp_size * padded_local_groups

        if raw.wq_b is not None and local_groups > 0:
            group_q_dim = heads_per_group * head_dim
            b_shard = pad_and_slice_column(
                raw.wq_b[1],
                start=g0 * group_q_dim,
                width=local_groups * group_q_dim,
                total_padded=total_padded_groups * group_q_dim,
            )
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv(raw.wq_b[0]),
                mv(b_shard),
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
                mv(a_g[g0:g1]),
                mv(b_g[g0:g1]),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None and local_groups > 0:
            a_shard = pad_and_slice_row(
                raw.wo_b[0],
                start=g0 * o_lora_rank,
                width=local_groups * o_lora_rank,
                total_padded=total_padded_groups * o_lora_rank,
            )
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv(a_shard),
                mv(raw.wo_b[1]),
            )
        else:
            self.wo_b = None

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
                self.w1 = (
                    mv(raw.w1[0]),
                    mv(
                        pad_and_slice_column(
                            raw.w1[1], inter_start, shexp_local_inter, total_padded_inter
                        )
                    ),
                )
            if raw.w3 is not None:
                self.w3 = (
                    mv(raw.w3[0]),
                    mv(
                        pad_and_slice_column(
                            raw.w3[1], inter_start, shexp_local_inter, total_padded_inter
                        )
                    ),
                )
            if raw.w2 is not None:
                self.w2 = (
                    mv(
                        pad_and_slice_row(
                            raw.w2[0], inter_start, shexp_local_inter, total_padded_inter
                        )
                    ),
                    mv(raw.w2[1]),
                )

        # Fuse paired LoRA A matrices that share an input tensor so hot-path
        # callers cast x to FP32 and launch the A GEMM once without extra VRAM.
        self.wqa_wkv_a: torch.Tensor | None = None
        if self.wq_a is not None and self.wkv is not None:
            r0 = self.wq_a[0].shape[1]
            self.wqa_wkv_a = torch.cat((self.wq_a[0], self.wkv[0]), dim=1).contiguous()
            self.wq_a = (self.wqa_wkv_a[:, :r0], self.wq_a[1])
            self.wkv = (self.wqa_wkv_a[:, r0:], self.wkv[1])

        self.w13_a: torch.Tensor | None = None
        if self.w1 is not None and self.w3 is not None:
            r1 = self.w1[0].shape[1]
            self.w13_a = torch.cat((self.w1[0], self.w3[0]), dim=1).contiguous()
            self.w1 = (self.w13_a[:, :r1], self.w1[1])
            self.w3 = (self.w13_a[:, r1:], self.w3[1])

        # Exact power-of-two scale pre-folding into B removes a full FP32
        # scaling kernel on every LoRA site while preserving IEEE-754 bits.
        # Scale out-of-place so caller-owned host tensors are never mutated when
        # ``device`` is CPU and ``raw`` is already FP32 contiguous.
        self.raw_scale = float(scale)
        site_names = ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2")
        b_tensors = [
            pair[1]
            for name in site_names
            if (pair := getattr(self, name)) is not None
        ]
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
            self.scale = 1.0
        else:
            self.scale = self.raw_scale


class LoopState:
    """Runtime loop state owned by ``DeepseekV4Model`` when looping is enabled."""

    def __init__(self, cfg: LoopRuntimeConfig, bundle: LoopAdapterBundle) -> None:
        self.cfg = cfg
        self.bundle = bundle
        self.entries: dict[int, WorkspaceEntryWeights] = {}
        self.weights_bound: bool = False
        all_lora = (*bundle.core_lora.items(), *bundle.coda_lora.items())
        self._wo_lora_layers: frozenset[int] = frozenset(
            lid for lid, ll in all_lora if ll.has_wo_lora()
        )
        self._shared_expert_lora_layers: frozenset[int] = frozenset(
            lid for lid, ll in all_lora if ll.has_shared_expert_lora()
        )
        self._num_core_lora: int = len(bundle.core_lora)
        self._num_coda_lora: int = len(bundle.coda_lora)

    @property
    def depth(self) -> int:
        return self.cfg.depth

    @property
    def core_start(self) -> int:
        return self.bundle.core_start

    @property
    def core_end(self) -> int:
        return self.bundle.core_end

    def num_passes_for_layer(self, layer_id: int) -> int:
        if self.core_start <= layer_id < self.core_end:
            return self.cfg.depth
        return 1

    def has_wo_lora(self, layer_id: int) -> bool:
        return layer_id in self._wo_lora_layers

    def has_shared_expert_lora(self, layer_id: int) -> bool:
        return layer_id in self._shared_expert_lora_layers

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
        # Allow a prelude-only PP stage (end_layer <= core_start, e.g. PP=2 stage 0 [0, 20))
        # or a stage that holds the entire loop core [core_start, core_end).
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
            shexp = getattr(layer.ffn, "shared_experts", None)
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
            )
            attn._dsv41_lora = sharded
            wo_proj = getattr(attn, "_wo_projection_weights", None)
            if wo_proj is not None:
                wo_proj._dsv41_lora = sharded
            if shexp is not None:
                shexp._dsv41_lora = sharded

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
            f"cd_omega={self.cfg.cd_omega:.3f} entries={len(self.entries)} "
            f"core={self._num_core_lora} coda={self._num_coda_lora} "
            f"anchor_only={self.cfg.anchor_only})"
        )
        logger.info("%s", msg)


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
        "anchor_only=%s core=[%d,%d) trained_passes=%d scale=%.3f control=%s",
        cfg.loop_dir,
        cfg.depth,
        cfg.zero,
        cfg.cd_omega,
        cfg.cd_ref,
        cfg.anchor_only,
        bundle.core_start,
        bundle.core_end,
        bundle.passes,
        bundle.lora_scale,
        bundle.control,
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
    """Select the active SWA pass cache, stem LoRA, and late-admission state."""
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
    "ENTRY_EPS",
    "LayerLoRA",
    "LoopAdapterBundle",
    "LoopRuntimeConfig",
    "LoopState",
    "ShardedLayerLoRA",
    "WorkspaceEntryWeights",
    "entry_apply",
    "grouped_wo_a_lora_delta",
    "load_loop_bundle",
    "loop_cd",
    "loop_state",
    "lora_delta",
    "pad_and_slice_column",
    "pad_and_slice_row",
    "paired_lora_deltas",
    "set_layer_loop_state",
]
