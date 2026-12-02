# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side unit & parity tests for dsv41-loop v2, TileLang fallbacks, and stateless plumbing."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file as save_safetensors
from torch import nn

from spark_ds41.model.loop import (
    DEFAULT_HALT_THRESHOLD_PROBE,
    DEFAULT_HALT_THRESHOLD_SHIFT,
    DEFAULT_RLT_GS_BIAS,
    ENTRY_EPS,
    SUPPORTED_EXPORT_FORMATS,
    SUPPORTED_SELECTIVE_MODES,
    HaltProbeWeights,
    LayerLoRA,
    LoopRuntimeConfig,
    LoopState,
    ShardedLayerLoRA,
    WorkspaceEntryWeights,
    apply_lora_add,
    apply_lora_mxfp8_add,
    apply_paired_lora_add,
    apply_paired_lora_mxfp8_add,
    compute_halt_mask,
    current_loop_ffn_context,
    entry_apply,
    grouped_wo_a_lora_delta,
    load_loop_bundle,
    loop_cd,
    loop_ffn_context,
    loop_pass_skip_context,
    lora_delta,
    mask_slot_mapping,
    paired_lora_deltas,
    resolve_lora_dtype,
    selective_loop_merge_cd,
    should_mhc_pre_skip_bf16,
    sinkhorn_birkhoff,
    use_tilelang_loop_kernels,
)
from spark_ds41.tilelang.loop import (
    dequantize_mxfp8,
    loop_cd_fused,
    lora_bf16_add,
    lora_mxfp8_add,
    lora_mxfp8_paired_add,
    lora_paired_add,
    workspace_entry,
)


def _quantize_mxfp8_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference block-32 E4M3 + packed UE8M0 quantization matching act_quant."""
    m, k = x.shape
    assert k % 32 == 0
    n_blocks = k // 32
    sf_width = ((n_blocks + 3) // 4) * 4
    xf = x.to(torch.float32).reshape(m, n_blocks, 32)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-4)
    ratio = (amax / 448.0).to(torch.float32)
    bits = ratio.view(torch.int32)
    bumped = torch.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
    exp_i32 = (bumped >> 23) & 0xFF
    inv = ((254 - exp_i32) << 23).to(torch.int32).view(torch.float32)
    xq = (xf * inv.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, k)
    xsf = torch.zeros((m, sf_width), dtype=torch.uint8, device=x.device)
    xsf[:, :n_blocks] = exp_i32.to(torch.uint8)
    return xq, xsf


def _write_synthetic_v2_bundle(
    root: Path,
    *,
    fmt: str = "sushi-dsv41-loop-v2",
    core: tuple[int, int] = (2, 4),
    coda: tuple[int, ...] = (4, 5),
    passes: int = 3,
    hidden: int = 64,
    hc_mult: int = 4,
    entry_rank: int = 8,
    entry_gate_mode: str = "rlt",
    entry_gs_bias: float = -3.0,
    include_gm: bool = False,
    include_h_loop: bool = True,
    include_norms: bool = True,
    include_pre_beta: bool = True,
    include_tau_gs: bool = True,
    layer_ranks: dict[int, int] | None = None,
    include_wo_a: bool = False,
    include_wq_b: bool = False,
    include_router_bias: bool = True,
    include_router_lora: bool = True,
    include_norm_deltas: bool = True,
    include_tau_lora_scale: bool = True,
    num_experts: int = 32,
    q_lora_rank: int = 32,
    kv_lora_rank: int = 16,
    n_groups: int = 4,
    heads_per_group: int = 2,
    head_dim: int = 8,
    o_lora_rank: int = 16,
    shexp_inter: int = 64,
    lora_scale: float = 2.0,
) -> Path:
    g = torch.Generator().manual_seed(2026)
    root.mkdir(parents=True, exist_ok=True)
    ranks = layer_ranks or {2: 4, 3: 8, 4: 6, 5: 2}

    entry_tensors: dict[str, torch.Tensor] = {}
    for p in range(1, passes):
        entry_tensors[f"entry.p{p}.gs"] = (
            torch.randn((hc_mult, hidden), generator=g) * 0.25
        )
        if include_gm or entry_gate_mode == "tanh":
            entry_tensors[f"entry.p{p}.gm"] = (
                torch.randn((hc_mult, hidden), generator=g) * 0.15
            )
        entry_tensors[f"entry.p{p}.a"] = (
            torch.randn((2 * hidden, entry_rank), generator=g) * 0.05
        )
        entry_tensors[f"entry.p{p}.b"] = (
            torch.randn((entry_rank, hidden), generator=g) * 0.05
        )
        if include_h_loop:
            entry_tensors[f"entry.p{p}.h_loop"] = (
                torch.eye(hc_mult) * 2.0
                + torch.randn((hc_mult, hc_mult), generator=g) * 0.5
            )
        if include_norms:
            entry_tensors[f"entry.p{p}.norm_s"] = (
                1.0 + torch.randn((hidden,), generator=g) * 0.1
            )
            entry_tensors[f"entry.p{p}.norm_a"] = (
                1.0 + torch.randn((hidden,), generator=g) * 0.1
            )
        if include_pre_beta:
            entry_tensors[f"entry.p{p}.pre_beta"] = (
                torch.randn((hc_mult,), generator=g) * 0.5
            )
        if include_tau_gs:
            entry_tensors[f"entry.p{p}.tau_gs_delta"] = (
                torch.randn((hc_mult, hidden), generator=g) * 0.1
            )

    entry_path = root / "entry.safetensors"
    save_safetensors(entry_tensors, str(entry_path))
    entry_sha = hashlib.sha256(entry_path.read_bytes()).hexdigest()

    q_out = n_groups * heads_per_group * head_dim
    group_in = heads_per_group * head_dim
    wo_b_in = n_groups * o_lora_rank

    def write_part(part_name: str, layer_ids: list[int]) -> str:
        part_dir = root / part_name
        part_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for lid in layer_ids:
            r = ranks[lid]
            pfx = f"blocks.{lid}."

            def add_pair(sub: str, in_dim: int, out_dim: int, rank_val: int) -> None:
                tensors[f"{pfx}{sub}.lora_a"] = (
                    torch.randn((in_dim, rank_val), generator=g) * 0.05
                )
                tensors[f"{pfx}{sub}.lora_b"] = (
                    torch.randn((rank_val, out_dim), generator=g) * 0.05
                )

            add_pair("attn.linears.wq_a", hidden, q_lora_rank, r)
            add_pair("attn.linears.wkv", hidden, kv_lora_rank, max(2, r // 2))
            if include_wq_b:
                add_pair("attn.linears.wq_b", q_lora_rank, q_out, r)
            if include_wo_a:
                for grp in range(n_groups):
                    add_pair(f"attn.linears.wo_a.g{grp}", group_in, o_lora_rank, r)
            add_pair("attn.linears.wo_b", wo_b_in, hidden, r)
            add_pair("ffn.shared_experts.w1", hidden, shexp_inter, r)
            add_pair("ffn.shared_experts.w3", hidden, shexp_inter, max(2, r // 2))
            add_pair("ffn.shared_experts.w2", shexp_inter, hidden, r)
            if include_router_bias:
                tensors[f"{pfx}ffn.gate.router_bias"] = (
                    torch.randn((num_experts,), generator=g) * 0.2
                )
            if include_router_lora:
                add_pair("ffn.gate", hidden, num_experts, max(2, r // 2))
            if include_norm_deltas:
                tensors[f"{pfx}attn_norm.delta_weight"] = (
                    torch.randn((hidden,), generator=g) * 0.05
                )
                tensors[f"{pfx}ffn_norm.delta_weight"] = (
                    torch.randn((hidden,), generator=g) * 0.05
                )
            if include_tau_lora_scale:
                tensors[f"{pfx}tau_lora_scale"] = torch.tensor(
                    [0.1 * lid, -0.05 * lid], dtype=torch.float32
                )

        st_path = part_dir / "adapter.safetensors"
        save_safetensors(tensors, str(st_path))
        targets = ["wq_a", "wkv", "wo_b", "shexp_w1", "shexp_w3", "shexp_w2"]
        if include_wq_b:
            targets.append("wq_b")
        if include_wo_a:
            targets.append("wo_a")
        (part_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "adapter_layers": layer_ids,
                    "wo_a_groups": n_groups,
                    "targets": targets,
                }
            )
        )
        return hashlib.sha256(st_path.read_bytes()).hexdigest()

    core_layers = list(range(core[0], core[1]))
    coda_layers = list(coda)
    core_sha = write_part("core", core_layers)
    coda_sha = write_part("coda", coda_layers)

    meta = {
        "format": fmt,
        "core": [core[0], core[1]],
        "coda": coda_layers,
        "passes": passes,
        "entry_rank": entry_rank,
        "entry_gate_mode": entry_gate_mode,
        "entry_gs_bias": entry_gs_bias,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "lora_rank": {str(k): v for k, v in ranks.items()},
        "lora_scale": lora_scale,
        "control": False,
        "entry_sha256": entry_sha,
        "adapters": {
            "core": {"layers": core_layers, "adapter_sha256": core_sha},
            "coda": {"layers": coda_layers, "adapter_sha256": coda_sha},
        },
    }
    (root / "loop.json").write_text(json.dumps(meta))
    return root


def test_r5a_v1_bundle_load_and_parity():
    r5a_dir = (
        Path(__file__).resolve().parents[4]
        / "experiments"
        / "2026-12-01-dsv41-loop"
        / "adapters"
        / "r5a-000300"
    )
    if not (r5a_dir / "loop.json").is_file():
        pytest.skip("bundled r5a-000300 adapter not found")

    bundle = load_loop_bundle(r5a_dir)
    assert bundle.entry_gate_mode == "tanh"
    assert bundle.entry_gs_bias == pytest.approx(DEFAULT_RLT_GS_BIAS)
    assert (bundle.core_start, bundle.core_end) == (24, 36)
    assert bundle.passes == 3
    assert bundle.hidden_size == 5120
    assert bundle.hc_mult == 4
    assert bundle.entry_rank == 128
    assert bundle.lora_rank == 16
    assert bundle.lora_scale == pytest.approx(2.0)

    ew = bundle.entries[1]
    assert ew.h_loop_logits is None
    assert ew.norm_s is None
    assert ew.norm_a is None
    assert ew.pre_beta is None
    assert ew.tau_gs_delta is None

    # Exact parity between entry_apply and workspace_entry fallback on real R5-A weights
    g = torch.Generator().manual_seed(11)
    anchor = torch.randn((2, 4, 5120), generator=g, dtype=torch.bfloat16)
    s = torch.randn((2, 4, 5120), generator=g, dtype=torch.bfloat16)
    ref = entry_apply(anchor, s, ew.gs, ew.gm, ew.a, ew.b)
    actual = workspace_entry(
        anchor,
        s,
        ew.resolve_gs_eff(0.0),
        ew.gm,
        ew.a,
        ew.b,
        rlt_mode=False,
        use_tilelang=False,
    )
    assert torch.equal(actual, ref)

    # Gate-0 zeroed copy short-circuits to anchor bitwise
    z_bundle = load_loop_bundle(r5a_dir, zero=True)
    assert z_bundle.entries[1].is_zero is True
    assert torch.count_nonzero(z_bundle.core_lora[24].wo_b[1]) == 0
    assert torch.count_nonzero(z_bundle.core_lora[24].w2[1]) == 0


def test_supported_formats_and_new_env_toggles(monkeypatch):
    assert SUPPORTED_EXPORT_FORMATS == {
        "sushi-dsv41-loop-v1",
        "exl3-mlx-dsv41-loop-v1",
        "sushi-dsv41-loop-v2",
        "exl3-mlx-dsv41-loop-v2",
    }

    for k in (
        "DSV41_LOOP_DIR",
        "DSV41_LOOP_DEPTH",
        "DSV41_LOOP_TILELANG",
        "SPARK_DS41F_LOOP_TILELANG",
        "DSV41_LOOP_LORA_DTYPE",
        "SPARK_DS41F_LOOP_LORA_DTYPE",
    ):
        monkeypatch.delenv(k, raising=False)

    assert use_tilelang_loop_kernels() is True
    assert resolve_lora_dtype("fp32") is torch.float32
    assert resolve_lora_dtype("bf16") is torch.bfloat16
    with pytest.raises(ValueError, match="fp32"):
        resolve_lora_dtype("fp16")

    monkeypatch.setenv("DSV41_LOOP_DIR", "/tmp/v2")
    monkeypatch.setenv("DSV41_LOOP_DEPTH", "2")
    cfg_default = LoopRuntimeConfig.from_env()
    assert cfg_default is not None
    assert cfg_default.use_tilelang is True
    assert cfg_default.lora_dtype == "fp32"

    monkeypatch.setenv("DSV41_LOOP_TILELANG", "0")
    monkeypatch.setenv("DSV41_LOOP_LORA_DTYPE", "bf16")
    cfg_custom = LoopRuntimeConfig.from_env()
    assert cfg_custom is not None
    assert cfg_custom.use_tilelang is False
    assert cfg_custom.lora_dtype == "bf16"
    assert use_tilelang_loop_kernels() is False

    monkeypatch.setenv("SPARK_DS41F_LOOP_TILELANG", "1")
    monkeypatch.setenv("SPARK_DS41F_LOOP_LORA_DTYPE", "fp32")
    cfg_override = LoopRuntimeConfig.from_env()
    assert cfg_override is not None
    assert cfg_override.use_tilelang is True
    assert cfg_override.lora_dtype == "fp32"

    monkeypatch.setenv("SPARK_DS41F_LOOP_LORA_DTYPE", "int8")
    with pytest.raises(ValueError, match="fp32"):
        LoopRuntimeConfig.from_env()


def test_sinkhorn_birkhoff_doubly_stochastic():
    g = torch.Generator().manual_seed(42)
    logits = torch.randn((4, 4), generator=g, dtype=torch.float32) * 0.5
    mat = sinkhorn_birkhoff(logits, iters=10)
    assert mat.shape == (4, 4)
    assert mat.dtype == torch.float32
    assert (mat > 0).all()
    torch.testing.assert_close(
        mat.sum(dim=-1), torch.ones(4), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        mat.sum(dim=-2), torch.ones(4), atol=1e-5, rtol=1e-5
    )

    # Strong diagonal logits should approximate the identity matrix closely
    eye_mat = sinkhorn_birkhoff(torch.eye(4) * 12.0, iters=10)
    torch.testing.assert_close(eye_mat, torch.eye(4), atol=1e-4, rtol=1e-4)

    with pytest.raises(ValueError, match="square 2D"):
        sinkhorn_birkhoff(torch.zeros((4, 3)))


def test_v2_rlt_entry_h_loop_norms_pre_beta_tau_and_zero_short_circuit(tmp_path: Path):
    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "v2_rlt",
        fmt="sushi-dsv41-loop-v2",
        entry_gate_mode="rlt",
        entry_gs_bias=-3.0,
        include_gm=False,
        include_h_loop=True,
        include_norms=True,
        include_pre_beta=True,
        include_tau_gs=True,
        passes=3,
    )
    bundle = load_loop_bundle(bundle_dir)
    assert bundle.entry_gate_mode == "rlt"
    assert bundle.entry_gs_bias == pytest.approx(-3.0)
    ew1 = bundle.entries[1]
    assert ew1.gm is None
    assert ew1.h_loop_logits is not None
    assert ew1.norm_s is not None
    assert ew1.norm_a is not None
    assert ew1.pre_beta is not None
    assert ew1.tau_gs_delta is not None

    # Precomputation on .to(cpu) computes 10-step Sinkhorn h_loop and sigmoid(pre_beta)
    ew1_bound = ew1.to(torch.device("cpu"))
    assert ew1_bound.h_loop is not None
    torch.testing.assert_close(
        ew1_bound.h_loop, sinkhorn_birkhoff(ew1.h_loop_logits, iters=10)
    )
    assert ew1_bound.pre_beta_sig is not None
    torch.testing.assert_close(ew1_bound.pre_beta_sig, torch.sigmoid(ew1.pre_beta))

    g = torch.Generator().manual_seed(99)
    anchor = torch.randn((3, 4, 64), generator=g, dtype=torch.bfloat16)
    s = torch.randn((3, 4, 64), generator=g, dtype=torch.bfloat16)
    tau = 0.5  # pass 1 of depth 3

    actual_apply = entry_apply(
        anchor,
        s,
        ew1_bound.gs,
        None,
        ew1_bound.a,
        ew1_bound.b,
        entry_gate_mode="rlt",
        gs_bias=-3.0,
        h_loop=ew1_bound.h_loop,
        norm_s=ew1_bound.norm_s,
        norm_a=ew1_bound.norm_a,
        tau_gs_delta=ew1_bound.tau_gs_delta,
        tau=tau,
    )
    actual_ws = workspace_entry(
        anchor,
        s,
        ew1_bound.resolve_gs_eff(tau),
        None,
        ew1_bound.a,
        ew1_bound.b,
        rlt_mode=True,
        h_loop=ew1_bound.h_loop,
        norm_s=ew1_bound.norm_s,
        norm_a=ew1_bound.norm_a,
        use_tilelang=False,
    )

    # Independent explicit RLT + Birkhoff + norm_s/norm_a + tau formula
    af = anchor.float()
    sf = s.float()
    rms_af = (af.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS).sqrt()
    rms_sf = (sf.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS).sqrt()
    ns = (sf / rms_sf) * ew1_bound.norm_s
    na = (af / rms_af) * ew1_bound.norm_a
    rms_ns = (ns.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS).sqrt()
    s_hat = ns * (rms_af / rms_ns)
    s_mixed = torch.einsum("ij,tjd->tid", ew1_bound.h_loop, s_hat)
    delta = (torch.cat([ns, na], dim=-1) @ ew1_bound.a) @ ew1_bound.b
    alpha = torch.sigmoid(ew1_bound.gs + (-3.0) + tau * ew1_bound.tau_gs_delta)
    expected = (af + alpha * (s_mixed - af) + delta).to(torch.bfloat16)

    assert torch.equal(actual_apply, expected)
    assert torch.equal(actual_ws, expected)

    # anchor_only under RLT ignores state `s` completely
    ew_anc = ew1_bound.anchor_only()
    s_alt = torch.randn((3, 4, 64), generator=g, dtype=torch.bfloat16) * 20.0
    o1 = workspace_entry(
        anchor,
        s,
        ew_anc.resolve_gs_eff(0.0),
        None,
        ew_anc.a,
        ew_anc.b,
        rlt_mode=True,
        norm_s=ew_anc.norm_s,
        norm_a=ew_anc.norm_a,
        use_tilelang=False,
    )
    o2 = workspace_entry(
        anchor,
        s_alt,
        ew_anc.resolve_gs_eff(0.0),
        None,
        ew_anc.a,
        ew_anc.b,
        rlt_mode=True,
        norm_s=ew_anc.norm_s,
        norm_a=ew_anc.norm_a,
        use_tilelang=False,
    )
    assert torch.equal(o1, o2)

    # Zeroed v2 bundle short-circuits bitwise to anchor and anchor_pre
    cfg_z = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=3,
        zero=True,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
    )
    z_state = LoopState(cfg_z, load_loop_bundle(bundle_dir, zero=True))
    z_state.entries = {q: e.to(torch.device("cpu")) for q, e in z_state.bundle.entries.items()}
    assert z_state.entry_is_zero(1) is True
    assert z_state.apply_entry(1, anchor, s) is anchor
    anchor_pre = torch.randn((3, 4), generator=g, dtype=torch.float32)
    s_pre = torch.randn((3, 4), generator=g, dtype=torch.float32)
    assert z_state.blend_pre_mix(1, anchor_pre, s_pre) is anchor_pre

    # Active pre_beta blends (1 - beta) * anchor_pre + beta * s_pre_curr
    cfg_live = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=3,
        zero=False,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
    )
    live_state = LoopState(cfg_live, bundle)
    live_state.entries = {q: e.to(torch.device("cpu")) for q, e in bundle.entries.items()}
    pre_out = live_state.blend_pre_mix(1, anchor_pre, s_pre)
    beta = torch.sigmoid(ew1.pre_beta)
    torch.testing.assert_close(pre_out, (1.0 - beta) * anchor_pre + beta * s_pre)


def test_variable_per_layer_ranks_missing_wo_a_wq_b_and_v2_zero_cost_binding(
    tmp_path: Path,
):
    layer_ranks = {2: 4, 3: 12, 4: 6, 5: 2}
    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "v2_r6",
        fmt="exl3-mlx-dsv41-loop-v2",
        layer_ranks=layer_ranks,
        include_wo_a=False,
        include_wq_b=False,
        include_router_bias=True,
        include_router_lora=True,
        include_norm_deltas=True,
        include_tau_lora_scale=True,
        num_experts=32,
    )
    bundle = load_loop_bundle(bundle_dir)

    # Verify per-layer and per-site variable ranks inferred cleanly
    assert bundle.core_lora[2].wq_a[0].shape[1] == 4
    assert bundle.core_lora[2].wkv[0].shape[1] == 2
    assert bundle.core_lora[3].wq_a[0].shape[1] == 12
    assert bundle.core_lora[3].wkv[0].shape[1] == 6
    assert bundle.coda_lora[4].wo_b[0].shape[1] == 6
    assert bundle.coda_lora[5].wo_b[0].shape[1] == 2

    # Missing wo_a and wq_b (R6 layout)
    for lid in (2, 3, 4, 5):
        ll = bundle.layer_lora(lid)
        assert ll is not None
        assert ll.wo_a is None
        assert ll.wq_b is None
        assert ll.wo_b is not None
        assert ll.has_wo_lora() is True
        assert ll.has_wo_a_lora() is False

    # Keep copies of raw v2 deltas before bind_weights releases host tensors
    raw_l2 = bundle.core_lora[2]
    exp_rb = raw_l2.router_bias.clone()
    exp_ad = raw_l2.attn_norm_delta.clone()
    exp_fd = raw_l2.ffn_norm_delta.clone()
    exp_ts = raw_l2.tau_lora_scale

    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=3,
        zero=False,
        cd_omega=0.2,
        cd_ref="prev",
        anchor_only=False,
        use_tilelang=True,
        lora_dtype="bf16",
    )
    state = LoopState(cfg, bundle)
    assert state.has_wo_lora(2) is True
    assert state.has_wo_a_lora(2) is False
    assert state.has_shared_expert_lora(2) is True

    # Build lightweight fake model with norms, gate, router, wo_proj, shexp
    layers = []
    for _ in range(6):
        base_bias = nn.Parameter(torch.linspace(-1.0, 1.0, 32, dtype=torch.float32))
        router = SimpleNamespace(
            e_score_correction_bias=base_bias,
            _dsv41_bias_p1=None,
            _dsv41_router_lora=None,
        )
        gate = SimpleNamespace(
            e_score_correction_bias=base_bias,
            _dsv41_bias_p1=None,
            _dsv41_router_lora=None,
        )
        layers.append(
            SimpleNamespace(
                attn_norm=SimpleNamespace(weight=torch.full((64,), 1.5, dtype=torch.bfloat16)),
                ffn_norm=SimpleNamespace(weight=torch.full((64,), 0.75, dtype=torch.bfloat16)),
                _dsv41_attn_norm_p1=None,
                _dsv41_ffn_norm_p1=None,
                attn=SimpleNamespace(
                    n_local_groups=4,
                    _padded_local_groups=4,
                    _heads_per_group=2,
                    n_local_heads=8,
                    head_dim=8,
                    o_lora_rank=16,
                    _dsv41_lora=None,
                    _wo_projection_weights=SimpleNamespace(_dsv41_lora=None),
                ),
                ffn=SimpleNamespace(
                    gate=gate,
                    experts=SimpleNamespace(router=router),
                    shared_experts=SimpleNamespace(
                        gate_up_proj=SimpleNamespace(output_size_per_partition=128),
                        _dsv41_lora=None,
                    ),
                ),
            )
        )
    fake_model = SimpleNamespace(start_layer=0, end_layer=6, layers=layers)
    state.bind_weights(fake_model)

    # Check BF16 storage dtype on ShardedLayerLoRA with power-of-2 scale pre-folded
    sh2 = layers[2].attn._dsv41_lora
    assert sh2 is not None
    assert sh2.lora_dtype == torch.bfloat16
    assert sh2.scale == 1.0
    assert sh2.wq_a[0].dtype == torch.bfloat16
    assert sh2.wqa_wkv_a.shape == (64, 4 + 2)
    assert sh2.wo_a is None
    assert sh2.wq_b is None
    assert sh2.wo_b[0].shape == (64, 4)
    assert sh2.router_lora is not None
    assert sh2.router_lora[0].shape == (64, 2)
    assert sh2.router_lora[1].shape == (2, 32)

    # Check zero-cost pre-computed IterAdaLN norm buffers
    torch.testing.assert_close(
        layers[2]._dsv41_attn_norm_p1,
        (layers[2].attn_norm.weight.float() * (1.0 + exp_ad)).to(torch.bfloat16),
    )
    torch.testing.assert_close(
        layers[2]._dsv41_ffn_norm_p1,
        (layers[2].ffn_norm.weight.float() * (1.0 + exp_fd)).to(torch.bfloat16),
    )

    # Check zero-cost pre-summed Pass-1 router bias on both router and gate
    expected_bias_p1 = layers[2].ffn.gate.e_score_correction_bias.data + exp_rb
    torch.testing.assert_close(layers[2].ffn.experts.router._dsv41_bias_p1, expected_bias_p1)
    torch.testing.assert_close(layers[2].ffn.gate._dsv41_bias_p1, expected_bias_p1)
    assert layers[2].ffn.experts.router._dsv41_router_lora is sh2

    # Check tau_lora_scale horizon multiplier (CPU float, zero GPU sync)
    assert exp_ts == pytest.approx((0.2, -0.1))
    # depth=3 -> tau(p=1)=0.5 -> 1 + 0.5*0.2 + 0.5*(-0.1) = 1.05
    assert state.tau_lora_mult(2, 1) == pytest.approx(1.0 + 0.5 * 0.2 + 0.5 * (-0.1))
    # depth=3 -> tau(p=2)=1.0 -> 1 + 0.0*0.2 + 1.0*(-0.1) = 0.90
    assert state.tau_lora_mult(2, 2) == pytest.approx(1.0 - 0.1)
    # Prelude layer 0 has no tau_lora_scale -> 1.0
    assert state.tau_lora_mult(0, 1) == 1.0

    # Unadapted prelude layer 0 keeps None buffers
    assert layers[0]._dsv41_attn_norm_p1 is None
    assert layers[0].ffn.experts.router._dsv41_bias_p1 is None


def test_stateless_ffn_context_and_late_admission_kwargs():
    assert current_loop_ffn_context() is None
    with loop_ffn_context(lora_active=False, lora_scale_mult=1.0, is_final_pass=False):
        ctx0 = current_loop_ffn_context()
        assert ctx0 is not None
        assert ctx0.lora_active is False
        assert ctx0.is_final_pass is False
        with loop_ffn_context(lora_active=True, lora_scale_mult=1.25, is_final_pass=True):
            ctx1 = current_loop_ffn_context()
            assert ctx1 is not None
            assert ctx1.lora_active is True
            assert ctx1.lora_scale_mult == pytest.approx(1.25)
            assert ctx1.is_final_pass is True
        assert current_loop_ffn_context() is ctx0
    assert current_loop_ffn_context() is None

    # Verify stateless forward pre-hook behavior (matching LayerProgress._record)
    recorded: list[tuple[int, bool]] = []

    class _DummyLayer(nn.Module):
        def forward(self, x, *, pass_idx: int = 0, is_final_pass: bool = True):
            return x + pass_idx

    layer = _DummyLayer()

    def pre_hook(module, args, kwargs):
        if not kwargs.get("is_final_pass", True):
            return
        recorded.append((kwargs.get("pass_idx", 0), kwargs.get("is_final_pass", True)))

    handle = layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        layer(torch.zeros(2), pass_idx=0, is_final_pass=False)
        layer(torch.zeros(2), pass_idx=1, is_final_pass=True)
    finally:
        handle.remove()

    assert recorded == [(1, True)]


@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_lora_mxfp8_add_and_bf16_add_reference_math_parity(
    w_dtype: torch.dtype, out_dtype: torch.dtype
):
    g = torch.Generator().manual_seed(777)
    rows, padded_rows, k, r, n = 5, 16, 128, 16, 64
    scale = 1.5

    x_bf16 = torch.randn((rows, k), generator=g, dtype=torch.bfloat16) * 2.0
    xq_live, xsf_live = _quantize_mxfp8_ref(x_bf16)

    # Embed live rows into a decode-padded buffer (Mq = 16 > M = 5)
    xq = torch.zeros((padded_rows, k), dtype=torch.float8_e4m3fn)
    xsf = torch.zeros((padded_rows, xsf_live.shape[1]), dtype=torch.uint8)
    xq[:rows] = xq_live
    xsf[:rows] = xsf_live

    a = (torch.randn((k, r), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    b = (torch.randn((r, n), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    y0 = torch.randn((rows, n), generator=g, dtype=out_dtype)

    # Exact MXFP8 dequantization parity check
    x_deq = dequantize_mxfp8(xq, xsf, rows=rows)
    assert x_deq.shape == (rows, k)
    assert x_deq.dtype == torch.float32
    # Quantized values should stay close to original BF16 inputs
    torch.testing.assert_close(x_deq, x_bf16.float(), rtol=0.15, atol=0.15)

    # lora_mxfp8_add must match explicit dequant -> FP32 matmul -> scale -> cast -> add
    y_actual = y0.clone()
    apply_lora_mxfp8_add(xq, xsf, a, b, y_actual, scale=scale, rows=rows, use_tilelang=False)
    y_ref = y0.clone()
    y_ref.add_(lora_delta(x_deq, a, b, scale, out_dtype))
    assert torch.equal(y_actual, y_ref)

    # Direct tilelang.loop.lora_mxfp8_add matches identically
    y_direct = y0.clone()
    lora_mxfp8_add(xq, xsf, a, b, y_direct, scale=scale, rows=rows, use_tilelang=True)
    assert torch.equal(y_direct, y_ref)

    # Zero-B Gate-0 bitwise identity for lora_mxfp8_add
    y_zero = y0.clone()
    lora_mxfp8_add(
        xq, xsf, a, torch.zeros_like(b), y_zero, scale=scale, rows=rows, use_tilelang=True
    )
    assert torch.equal(y_zero, y0)

    # lora_bf16_add & lora_paired_add parity
    y_bf16 = y0.clone()
    apply_lora_add(x_bf16, a, b, y_bf16, scale=scale, use_tilelang=True)
    y_bf16_ref = y0.clone()
    y_bf16_ref.add_(lora_delta(x_bf16, a, b, scale, out_dtype))
    assert torch.equal(y_bf16, y_bf16_ref)

    a1 = (torch.randn((k, 8), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    b1 = (torch.randn((8, 32), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    a_cat = torch.cat((a, a1), dim=1).contiguous()
    y_pair_0 = torch.randn((rows, n + 32), generator=g, dtype=out_dtype)
    y_pair = y_pair_0.clone()
    apply_paired_lora_add(
        x_bf16,
        a_cat,
        r,
        b,
        b1,
        y_pair,
        n0=n,
        scale0=scale,
        scale1=scale,
        use_tilelang=True,
    )
    d0, d1 = paired_lora_deltas(x_bf16, a_cat, r, b, b1, scale, scale, out_dtype)
    y_pair_ref = y_pair_0.clone()
    y_pair_ref[:, :n].add_(d0)
    y_pair_ref[:, n:].add_(d1)
    assert torch.equal(y_pair, y_pair_ref)

    # Direct tilelang.loop.lora_bf16_add and lora_paired_add match
    y_bf16_direct = y0.clone()
    lora_bf16_add(x_bf16, a, b, y_bf16_direct, scale=scale, use_tilelang=True)
    assert torch.equal(y_bf16_direct, y_bf16_ref)

    y_pair_direct = y_pair_0.clone()
    lora_paired_add(
        x_bf16, a_cat, r, b, b1, y_pair_direct, n0=n, scale0=scale, scale1=scale
    )
    assert torch.equal(y_pair_direct, y_pair_ref)


def test_loop_cd_fused_fallback_matches_loop_cd():
    g = torch.Generator().manual_seed(314)
    final = torch.randn((4, 4, 64), generator=g, dtype=torch.bfloat16)
    ref = torch.randn((4, 4, 64), generator=g, dtype=torch.bfloat16)
    assert loop_cd_fused(final, ref, 0.0) is final
    assert torch.equal(loop_cd_fused(final, ref, 0.35), loop_cd(final, ref, 0.35))


@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_lora_mxfp8_paired_add_math_parity(
    w_dtype: torch.dtype, out_dtype: torch.dtype
):
    g = torch.Generator().manual_seed(888)
    rows, padded_rows, k, r0, r1, n0, n1 = 5, 16, 128, 12, 8, 48, 32
    scale0, scale1 = 1.25, 0.75

    x_bf16 = torch.randn((rows, k), generator=g, dtype=torch.bfloat16) * 1.5
    xq_live, xsf_live = _quantize_mxfp8_ref(x_bf16)
    xq = torch.zeros((padded_rows, k), dtype=torch.float8_e4m3fn)
    xsf = torch.zeros((padded_rows, xsf_live.shape[1]), dtype=torch.uint8)
    xq[:rows] = xq_live
    xsf[:rows] = xsf_live

    a0 = (torch.randn((k, r0), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    a1 = (torch.randn((k, r1), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    a_cat = torch.cat((a0, a1), dim=1).contiguous()
    b0 = (torch.randn((r0, n0), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    b1 = (torch.randn((r1, n1), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    y0 = torch.randn((rows, n0 + n1), generator=g, dtype=out_dtype)

    x_deq = dequantize_mxfp8(xq, xsf, rows=rows)
    d0, d1 = paired_lora_deltas(x_deq, a_cat, r0, b0, b1, scale0, scale1, out_dtype)
    y_ref = y0.clone()
    y_ref[:, :n0].add_(d0)
    y_ref[:, n0:].add_(d1)

    y_actual = y0.clone()
    apply_paired_lora_mxfp8_add(
        xq,
        xsf,
        a_cat,
        r0,
        b0,
        b1,
        y_actual,
        n0=n0,
        scale0=scale0,
        scale1=scale1,
        rows=rows,
        use_tilelang=True,
    )
    assert torch.equal(y_actual, y_ref)

    y_direct = y0.clone()
    lora_mxfp8_paired_add(
        xq,
        xsf,
        a_cat,
        r0,
        b0,
        b1,
        y_direct,
        n0=n0,
        scale0=scale0,
        scale1=scale1,
        rows=rows,
        use_tilelang=True,
    )
    assert torch.equal(y_direct, y_ref)

    # Zero-B Gate-0 bitwise identity
    y_zero = y0.clone()
    lora_mxfp8_paired_add(
        xq,
        xsf,
        a_cat,
        r0,
        torch.zeros_like(b0),
        torch.zeros_like(b1),
        y_zero,
        n0=n0,
        scale0=scale0,
        scale1=scale1,
        rows=rows,
    )
    assert torch.equal(y_zero, y0)


def test_mhc_pre_skip_bf16_decision_restored_with_tilelang():
    base_kw = dict(
        ced_indices=None,
        sp_rows=None,
        has_compressor=False,
        has_indexer=False,
        fused_wqa_wkv_mxfp8=True,
        native_linear_method=True,
        mhc_accepts_write_bf16=True,
    )
    lora_tl = SimpleNamespace(wq_a=(object(), object()), wkv=(object(), object()), use_tilelang=True)
    lora_no_tl = SimpleNamespace(wq_a=(object(), object()), wkv=(object(), object()), use_tilelang=False)
    lora_wo_only = SimpleNamespace(wq_a=None, wkv=None, use_tilelang=False)

    # Adapted non-indexer layer keeps write_bf16=False when use_tilelang=True!
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_tl, **base_kw) is True
    # Inactive LoRA (Pass 0) keeps write_bf16=False even when use_tilelang=False
    assert should_mhc_pre_skip_bf16(lora_active=False, attn_lora=lora_no_tl, **base_kw) is True
    # Active LoRA with use_tilelang=False needs BF16 hidden_states
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_no_tl, **base_kw) is False
    # Active LoRA with no wq_a/wkv does not read BF16 input
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_wo_only, **base_kw) is True
    # Indexer, compressor, SP, or CED always require BF16
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_tl, **{**base_kw, "has_indexer": True}) is False
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_tl, **{**base_kw, "has_compressor": True}) is False
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_tl, **{**base_kw, "sp_rows": object()}) is False
    assert should_mhc_pre_skip_bf16(lora_active=True, attn_lora=lora_tl, **{**base_kw, "ced_indices": torch.tensor([0])}) is False


def test_compute_halt_mask_and_selective_loop_merge_cd(tmp_path: Path):
    g = torch.Generator().manual_seed(515)
    t, hc, d = 6, 4, 32
    anchor_h = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    s_0 = anchor_h.clone()
    # Give tokens 1, 3, 5 large relative shift; tokens 0, 2, 4 stay near anchor_h
    s_0[1] = anchor_h[1] + 2.0
    s_0[3] = anchor_h[3] - 2.0
    s_0[5] = anchor_h[5] + 3.0

    # 1. Training-free shift gate
    run_p1, pass1_skip = compute_halt_mask(anchor_h, s_0, threshold=0.15)
    assert run_p1.dtype == torch.bool and pass1_skip.dtype == torch.bool
    assert run_p1.tolist() == [False, True, False, True, False, True]
    assert pass1_skip.tolist() == [True, False, True, False, True, False]

    # Combine with existing_is_padding (including oversized CUDA-graph buffer)
    existing_pad = torch.tensor([False, True, False, False, False, False, True, True])
    run_pad, skip_pad = compute_halt_mask(
        anchor_h, s_0, threshold=0.15, existing_is_padding=existing_pad
    )
    assert run_pad.tolist() == [False, False, False, True, False, True]
    assert skip_pad.shape == (8,)
    assert skip_pad.tolist() == [True, True, True, False, True, False, True, True]

    # 2. Learned halt probe loaded from halt.safetensors (both [hc*D, 1] and [D, 1])
    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "halt_bundle", fmt="sushi-dsv41-loop-v2", hidden=d, hc_mult=hc
    )
    proj_w = torch.zeros((hc * d, 1), dtype=torch.float32)
    proj_w[0, 0] = 4.0
    proj_b = torch.tensor([0.0], dtype=torch.float32)
    halt_path = bundle_dir / "halt.safetensors"
    save_safetensors({"halt.proj_w": proj_w, "halt.proj_b": proj_b}, str(halt_path))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["halt_sha256"] = hashlib.sha256(halt_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    assert bundle.halt_weights is not None
    assert tuple(bundle.halt_weights.proj_w.shape) == (hc * d, 1)

    s_probe = torch.zeros((t, hc, d), dtype=torch.bfloat16)
    s_probe[:, 0, 0] = torch.tensor([-2.0, 2.0, -1.0, 1.0, 0.0, 3.0], dtype=torch.bfloat16)
    run_probe, skip_probe = compute_halt_mask(
        anchor_h, s_probe, threshold=0.5, halt_weights=bundle.halt_weights
    )
    # sigmoid(0.0) == 0.5 >= 0.5 -> True
    assert run_probe.tolist() == [False, True, False, True, True, True]
    assert torch.equal(skip_probe, ~run_probe)

    # Collapsed [D, 1] probe also works
    w_collapsed = torch.zeros((d, 1), dtype=torch.float32)
    w_collapsed[0, 0] = 4.0
    hw_collapsed = HaltProbeWeights(proj_w=w_collapsed, proj_b=torch.tensor([0.0]))
    run_c, _ = compute_halt_mask(anchor_h, s_probe, threshold=0.5, halt_weights=hw_collapsed)
    assert run_c.tolist() == [False, True, False, True, True, True]

    # Tampered halt.safetensors rejected by SHA-256 check
    meta["halt_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="halt_sha256"):
        load_loop_bundle(bundle_dir)

    # 3. selective_loop_merge_cd parity (omega=0.0 and omega=0.35, with & without pre_mix)
    s_curr = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    s_ref = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    pre_curr = torch.randn((t, hc), generator=g, dtype=torch.float32)
    pre_first = torch.randn((t, hc), generator=g, dtype=torch.float32)

    for omega in (0.0, 0.35):
        out_h, out_pre = selective_loop_merge_cd(
            s_curr, s_0, s_ref, pre_curr, pre_first, run_p1, omega=omega, use_tilelang=True
        )
        cd_full = loop_cd(s_curr, s_ref, omega)
        expected_h = torch.where(run_p1[:, None, None], cd_full, s_0)
        expected_pre = torch.where(run_p1[:, None], pre_curr, pre_first)
        assert torch.equal(out_h, expected_h)
        assert out_pre is not None and torch.equal(out_pre, expected_pre)

        out_h_nopre, out_pre_none = selective_loop_merge_cd(
            s_curr, s_0, s_ref, None, None, run_p1, omega=omega, use_tilelang=True
        )
        assert torch.equal(out_h_nopre, expected_h)
        assert out_pre_none is None


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_token_masked_coda_lora_zeroes_halted_rows(out_dtype: torch.dtype):
    g = torch.Generator().manual_seed(909)
    rows, k, r0, r1, n0, n1 = 6, 128, 8, 4, 48, 32
    scale = 1.5
    token_mask = torch.tensor([True, False, True, False, False, True], dtype=torch.bool)

    x = torch.randn((rows, k), generator=g, dtype=torch.bfloat16)
    xq, xsf = _quantize_mxfp8_ref(x)
    a0 = torch.randn((k, r0), generator=g, dtype=torch.float32) * 0.1
    a1 = torch.randn((k, r1), generator=g, dtype=torch.float32) * 0.1
    a_cat = torch.cat((a0, a1), dim=1).contiguous()
    b0 = torch.randn((r0, n0), generator=g, dtype=torch.float32) * 0.1
    b1 = torch.randn((r1, n1), generator=g, dtype=torch.float32) * 0.1

    # Single BF16 LoRA
    y_base = torch.randn((rows, n0), generator=g, dtype=out_dtype)
    y_unmasked = y_base.clone()
    apply_lora_add(x, a0, b0, y_unmasked, scale=scale)
    y_masked = y_base.clone()
    apply_lora_add(x, a0, b0, y_masked, scale=scale, token_mask=token_mask)
    assert torch.equal(y_masked[token_mask], y_unmasked[token_mask])
    assert torch.equal(y_masked[~token_mask], y_base[~token_mask])

    y_tl_masked = y_base.clone()
    lora_bf16_add(x, a0, b0, y_tl_masked, scale=scale, token_mask=token_mask)
    assert torch.equal(y_tl_masked, y_masked)

    # Paired BF16 LoRA
    yp_base = torch.randn((rows, n0 + n1), generator=g, dtype=out_dtype)
    yp_unmasked = yp_base.clone()
    apply_paired_lora_add(x, a_cat, r0, b0, b1, yp_unmasked, n0=n0, scale0=scale, scale1=scale)
    yp_masked = yp_base.clone()
    apply_paired_lora_add(
        x, a_cat, r0, b0, b1, yp_masked, n0=n0, scale0=scale, scale1=scale, token_mask=token_mask
    )
    assert torch.equal(yp_masked[token_mask], yp_unmasked[token_mask])
    assert torch.equal(yp_masked[~token_mask], yp_base[~token_mask])

    # Single MXFP8 LoRA
    ym_unmasked = y_base.clone()
    apply_lora_mxfp8_add(xq, xsf, a0, b0, ym_unmasked, scale=scale, rows=rows)
    ym_masked = y_base.clone()
    apply_lora_mxfp8_add(
        xq, xsf, a0, b0, ym_masked, scale=scale, rows=rows, token_mask=token_mask
    )
    assert torch.equal(ym_masked[token_mask], ym_unmasked[token_mask])
    assert torch.equal(ym_masked[~token_mask], y_base[~token_mask])

    # Paired MXFP8 LoRA
    ypm_unmasked = yp_base.clone()
    apply_paired_lora_mxfp8_add(
        xq, xsf, a_cat, r0, b0, b1, ypm_unmasked, n0=n0, scale0=scale, scale1=scale, rows=rows
    )
    ypm_masked = yp_base.clone()
    apply_paired_lora_mxfp8_add(
        xq,
        xsf,
        a_cat,
        r0,
        b0,
        b1,
        ypm_masked,
        n0=n0,
        scale0=scale,
        scale1=scale,
        rows=rows,
        token_mask=token_mask,
    )
    assert torch.equal(ypm_masked[token_mask], ypm_unmasked[token_mask])
    assert torch.equal(ypm_masked[~token_mask], yp_base[~token_mask])

    # Grouped wo_a LoRA delta
    x_g = torch.randn((rows, 4, 32), generator=g, dtype=torch.bfloat16)
    a_g = torch.randn((4, 32, 6), generator=g, dtype=torch.float32) * 0.1
    b_g = torch.randn((4, 6, 16), generator=g, dtype=torch.float32) * 0.1
    d_unmasked = grouped_wo_a_lora_delta(x_g, a_g, b_g, scale, out_dtype)
    d_masked = grouped_wo_a_lora_delta(x_g, a_g, b_g, scale, out_dtype, token_mask=token_mask)
    assert torch.equal(d_masked[token_mask], d_unmasked[token_mask])
    assert torch.equal(d_masked[~token_mask], torch.zeros_like(d_masked[~token_mask]))


def test_loop_pass_skip_context_and_mask_slot_mapping():
    orig_pad = torch.tensor([False, False, True, False])
    orig_cache = (orig_pad, torch.tensor([True, True, False, True]))
    skip = torch.tensor([True, False, True, True])

    # 1. Existing attributes restored after normal exit
    ctx = SimpleNamespace(is_padding=orig_pad, _ds41_routing_mask=orig_cache)
    with loop_pass_skip_context(skip, context=ctx):
        assert ctx.is_padding is skip
        assert not hasattr(ctx, "_ds41_routing_mask")
        ctx._ds41_routing_mask = (skip, ~skip)
    assert ctx.is_padding is orig_pad
    assert ctx._ds41_routing_mask is orig_cache

    # 2. Restored even on exception, and absent attributes deleted cleanly
    ctx_empty = SimpleNamespace()
    with pytest.raises(RuntimeError, match="boom"):
        with loop_pass_skip_context(skip, context=ctx_empty):
            assert ctx_empty.is_padding is skip
            ctx_empty._ds41_routing_mask = (skip, ~skip)
            raise RuntimeError("boom")
    assert not hasattr(ctx_empty, "is_padding")
    assert not hasattr(ctx_empty, "_ds41_routing_mask")

    # 3. mask_slot_mapping masks halted rows to -1 and preserves active rows
    slots = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64)
    assert mask_slot_mapping(slots, None) is slots
    masked_all = mask_slot_mapping(slots[:4], skip)
    assert masked_all.tolist() == [-1, 20, -1, -1]
    masked_prefix = mask_slot_mapping(slots, skip, rows=4)
    assert masked_prefix.tolist() == [-1, 20, -1, -1, 50]
    # Original slot mapping buffer is never mutated in place
    assert slots.tolist() == [10, 20, 30, 40, 50]


def test_selective_env_config_and_threshold_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for var in (
        "SPARK_DS41F_LOOP_DIR",
        "DSV41_LOOP_DIR",
        "SPARK_DS41F_LOOP_DEPTH",
        "DSV41_LOOP_DEPTH",
        "SPARK_DS41F_LOOP_SELECTIVE",
        "DSV41_LOOP_SELECTIVE",
        "SPARK_DS41F_LOOP_HALT_THRESHOLD",
        "DSV41_LOOP_HALT_THRESHOLD",
    ):
        monkeypatch.delenv(var, raising=False)

    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "sel_bundle", fmt="sushi-dsv41-loop-v2"
    )
    monkeypatch.setenv("DSV41_LOOP_DIR", str(bundle_dir))
    monkeypatch.setenv("DSV41_LOOP_DEPTH", "2")

    # Defaults: selective="off", halt_threshold=None -> effective_halt_threshold=0.0
    cfg_off = LoopRuntimeConfig.from_env()
    assert cfg_off is not None
    assert cfg_off.selective == "off"
    assert cfg_off.halt_threshold is None
    bundle = load_loop_bundle(bundle_dir)
    assert LoopState(cfg_off, bundle).effective_halt_threshold == 0.0

    # prefill_skip mode
    monkeypatch.setenv("DSV41_LOOP_SELECTIVE", "prefill_skip")
    cfg_pf = LoopRuntimeConfig.from_env()
    assert cfg_pf is not None and cfg_pf.selective == "prefill_skip"
    assert LoopState(cfg_pf, bundle).effective_halt_threshold == 0.0

    # adaptive mode: default 0.15 without halt probe, 0.5 with halt probe, or explicit override
    monkeypatch.setenv("DSV41_LOOP_SELECTIVE", "adaptive")
    cfg_ad = LoopRuntimeConfig.from_env()
    assert cfg_ad is not None and cfg_ad.selective == "adaptive"
    assert LoopState(cfg_ad, bundle).effective_halt_threshold == pytest.approx(
        DEFAULT_HALT_THRESHOLD_SHIFT
    )

    bundle.halt_weights = HaltProbeWeights(
        proj_w=torch.zeros((bundle.hidden_size, 1)), proj_b=torch.zeros((1,))
    )
    assert LoopState(cfg_ad, bundle).effective_halt_threshold == pytest.approx(
        DEFAULT_HALT_THRESHOLD_PROBE
    )

    monkeypatch.setenv("DSV41_LOOP_HALT_THRESHOLD", "0.27")
    cfg_ov = LoopRuntimeConfig.from_env()
    assert cfg_ov is not None and cfg_ov.halt_threshold == pytest.approx(0.27)
    assert LoopState(cfg_ov, bundle).effective_halt_threshold == pytest.approx(0.27)

    # SPARK_DS41F_LOOP_* overrides DSV41_LOOP_*
    monkeypatch.setenv("SPARK_DS41F_LOOP_SELECTIVE", "off")
    monkeypatch.setenv("SPARK_DS41F_LOOP_HALT_THRESHOLD", "0.42")
    cfg_pref = LoopRuntimeConfig.from_env()
    assert cfg_pref is not None
    assert cfg_pref.selective == "off"
    assert cfg_pref.halt_threshold == pytest.approx(0.42)
    monkeypatch.delenv("SPARK_DS41F_LOOP_SELECTIVE")
    monkeypatch.delenv("SPARK_DS41F_LOOP_HALT_THRESHOLD")

    # Fail-closed validation
    for bad in ("nan", "inf", "abc"):
        monkeypatch.setenv("DSV41_LOOP_HALT_THRESHOLD", bad)
        with pytest.raises(ValueError, match="DSV41_LOOP_HALT_THRESHOLD"):
            LoopRuntimeConfig.from_env()
    monkeypatch.delenv("DSV41_LOOP_HALT_THRESHOLD")

    monkeypatch.setenv("DSV41_LOOP_SELECTIVE", "unknown_mode")
    with pytest.raises(ValueError, match="DSV41_LOOP_SELECTIVE"):
        LoopRuntimeConfig.from_env()
    assert SUPPORTED_SELECTIVE_MODES == frozenset({"off", "prefill_skip", "adaptive"})
