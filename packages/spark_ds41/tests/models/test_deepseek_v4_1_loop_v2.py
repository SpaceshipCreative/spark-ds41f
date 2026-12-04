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
    BoRAShardSpec,
    HaltProbeWeights,
    LayerLoRA,
    LoopMLPWeights,
    LoopRuntimeConfig,
    LoopState,
    ShardedLayerLoRA,
    WorkspaceEntryWeights,
    apply_bora_add,
    apply_bora_mxfp8_add,
    apply_indexer_weights_proj_lora,
    apply_loop_swiglu_add,
    apply_lora_add,
    apply_lora_mxfp8_add,
    apply_paired_lora_add,
    apply_paired_lora_mxfp8_add,
    apply_site_lora_add,
    apply_site_lora_mxfp8_add,
    compute_adaptive_cd_omega,
    compute_halt_mask,
    compute_halt_probs,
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
    resolve_layerscale,
    resolve_lora_dtype,
    resolve_router_bias,
    selective_loop_merge_cd,
    should_mhc_pre_skip_bf16,
    sinkhorn_birkhoff,
    use_tilelang_loop_kernels,
)
from spark_ds41.tilelang.loop import (
    bora_bf16_add,
    bora_mxfp8_add,
    dequantize_mxfp8,
    loop_cd_fused,
    loop_swiglu_add,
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

    # Confirm v1 R5-A@300 leaves all new v2 hooks None
    ll24 = bundle.core_lora[24]
    assert ll24.router_bias is None
    assert ll24.router_bias_by_pass is None
    assert ll24.mhc_attn_base_delta is None
    assert ll24.mhc_attn_scale_delta is None
    assert ll24.mhc_ffn_base_delta is None
    assert ll24.mhc_ffn_scale_delta is None
    assert ll24.indexer_weights_proj is None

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


def test_per_pass_router_bias_loading_binding_clamping_and_context(tmp_path: Path):
    g = torch.Generator().manual_seed(2026)
    hidden, hc, num_experts = 64, 4, 32
    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "per_pass_rb",
        fmt="sushi-dsv41-loop-v2",
        hidden=hidden,
        hc_mult=hc,
        core=(2, 4),
        coda=(4, 5),
        passes=3,
        num_experts=num_experts,
        include_router_bias=False,
    )

    # Inject per-pass p1/p2 router biases on L2, and shared router_bias on L3
    core_st = bundle_dir / "core" / "adapter.safetensors"
    from safetensors.torch import load_file as load_st

    tensors = dict(load_st(str(core_st)))
    rb_l2_p1 = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.2
    rb_l2_p2 = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.2
    rb_l3_shared = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.2
    tensors["blocks.2.ffn.gate.p1.router_bias"] = rb_l2_p1
    tensors["blocks.2.ffn.gate.p2.router_bias"] = rb_l2_p2
    tensors["blocks.3.ffn.gate.router_bias"] = rb_l3_shared
    save_safetensors(tensors, str(core_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["adapters"]["core"]["adapter_sha256"] = hashlib.sha256(
        core_st.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    assert bundle.core_lora[2].router_bias is None
    assert bundle.core_lora[2].router_bias_by_pass is not None
    assert set(bundle.core_lora[2].router_bias_by_pass.keys()) == {1, 2}
    torch.testing.assert_close(bundle.core_lora[2].router_bias_by_pass[1], rb_l2_p1)
    torch.testing.assert_close(bundle.core_lora[2].router_bias_by_pass[2], rb_l2_p2)
    assert bundle.core_lora[3].router_bias is not None
    assert bundle.core_lora[3].router_bias_by_pass is None

    # zeroed() clears per-pass router_bias cleanly (Gate-0 identity)
    z_bundle = bundle.zeroed()
    assert z_bundle.core_lora[2].router_bias_by_pass is None
    assert z_bundle.core_lora[3].router_bias is None

    # Bind into fake model and verify pre-summed buffers and slot clamping
    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=4,
        zero=False,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
    )
    state = LoopState(cfg, bundle)
    layers = []
    for _ in range(6):
        base_bias = nn.Parameter(torch.linspace(-1.0, 1.0, num_experts, dtype=torch.float32))
        router = SimpleNamespace(e_score_correction_bias=base_bias)
        gate = SimpleNamespace(e_score_correction_bias=base_bias)
        layers.append(
            SimpleNamespace(
                attn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
                ffn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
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
    state.bind_weights(SimpleNamespace(start_layer=0, end_layer=6, layers=layers))

    r2 = layers[2].ffn.experts.router
    g2 = layers[2].ffn.gate
    base2 = r2.e_score_correction_bias.data
    assert set(r2._dsv41_bias_by_pass.keys()) == {1, 2}
    assert set(g2._dsv41_bias_by_pass.keys()) == {1, 2}
    torch.testing.assert_close(r2._dsv41_bias_by_pass[1], base2 + rb_l2_p1)
    torch.testing.assert_close(r2._dsv41_bias_by_pass[2], base2 + rb_l2_p2)

    # Pass 0 (lora_active=False) -> base bias
    assert resolve_router_bias(r2, base2, lora_active=False, pass_idx=0) is base2
    # Pass 1 -> p1, Pass 2 -> p2, Pass 3 (extrapolation) -> clamped to p2
    assert resolve_router_bias(r2, base2, lora_active=True, pass_idx=1) is r2._dsv41_bias_by_pass[1]
    assert resolve_router_bias(r2, base2, lora_active=True, pass_idx=2) is r2._dsv41_bias_by_pass[2]
    assert resolve_router_bias(r2, base2, lora_active=True, pass_idx=3) is r2._dsv41_bias_by_pass[2]
    # Control mode (lora_active=True at pass 0) falls back to min trained pass when shared absent
    assert resolve_router_bias(r2, base2, lora_active=True, pass_idx=0) is r2._dsv41_bias_by_pass[1]

    # L3 has only shared router_bias -> falls back to _dsv41_bias_p1 for any pass
    r3 = layers[3].ffn.experts.router
    base3 = r3.e_score_correction_bias.data
    assert not hasattr(r3, "_dsv41_bias_by_pass")
    torch.testing.assert_close(r3._dsv41_bias_p1, base3 + rb_l3_shared)
    assert resolve_router_bias(r3, base3, lora_active=True, pass_idx=1) is r3._dsv41_bias_p1
    assert resolve_router_bias(r3, base3, lora_active=True, pass_idx=2) is r3._dsv41_bias_p1
    assert resolve_router_bias(r3, base3, lora_active=False, pass_idx=0) is base3

    # LoopFFNContext propagates pass_idx cleanly
    with loop_ffn_context(lora_active=True, pass_idx=2, is_final_pass=True):
        ctx = current_loop_ffn_context()
        assert ctx is not None and ctx.pass_idx == 2

    # Trainer checkpoint format also loads per-pass router_bias
    trainer_dir = tmp_path / "trainer_rb"
    trainer_dir.mkdir()
    trainer_tensors = {
        "loop.entry.p1.gs": torch.zeros((hc, hidden), dtype=torch.float32),
        "loop.entry.p1.gm": torch.zeros((hc, hidden), dtype=torch.float32),
        "loop.entry.p1.a": torch.zeros((2 * hidden, 8), dtype=torch.float32),
        "loop.entry.p1.b": torch.zeros((8, hidden), dtype=torch.float32),
        "loop.core.blocks.2.ffn.gate.p1.router_bias": rb_l2_p1,
        "loop.core.blocks.2.ffn.gate.p2.router_bias": rb_l2_p2,
    }
    save_safetensors(trainer_tensors, str(trainer_dir / "loop.safetensors"))
    (trainer_dir / "loop_config.json").write_text(
        json.dumps(
            {
                "spec": {"lora_mode": "stem", "core_start": 2, "core_end": 4, "passes": 2},
                "training": {"cfg": {"scale": 2.0, "control": False}},
            }
        )
    )
    tb = load_loop_bundle(trainer_dir)
    assert tb.core_lora[2].router_bias_by_pass is not None
    torch.testing.assert_close(tb.core_lora[2].router_bias_by_pass[2], rb_l2_p2)


def test_mhc_stream_mix_deltas_zero_cost_binding_and_swap(tmp_path: Path):
    g = torch.Generator().manual_seed(4242)
    hidden, hc, mix_hc = 64, 4, 24
    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "mhc_deltas",
        fmt="sushi-dsv41-loop-v2",
        hidden=hidden,
        hc_mult=hc,
        core=(2, 4),
        coda=(4, 5),
        passes=2,
    )

    from safetensors.torch import load_file as load_st

    core_st = bundle_dir / "core" / "adapter.safetensors"
    tensors = dict(load_st(str(core_st)))
    d_attn_base = torch.randn((mix_hc,), generator=g, dtype=torch.float32) * 0.05
    d_attn_scale = torch.randn((3,), generator=g, dtype=torch.float32) * 0.05
    d_ffn_base = torch.randn((mix_hc,), generator=g, dtype=torch.float32) * 0.05
    d_ffn_scale = torch.randn((3,), generator=g, dtype=torch.float32) * 0.05
    tensors["blocks.2.mhc.attn_base_delta"] = d_attn_base
    tensors["blocks.2.mhc.attn_scale_delta"] = d_attn_scale
    tensors["blocks.2.mhc.ffn_base_delta"] = d_ffn_base
    tensors["blocks.2.mhc.ffn_scale_delta"] = d_ffn_scale
    save_safetensors(tensors, str(core_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["adapters"]["core"]["adapter_sha256"] = hashlib.sha256(
        core_st.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    ll2 = bundle.core_lora[2]
    assert ll2.mhc_attn_base_delta is not None
    assert ll2.mhc_attn_scale_delta is not None
    assert ll2.mhc_ffn_base_delta is not None
    assert ll2.mhc_ffn_scale_delta is not None
    assert bundle.core_lora[3].mhc_attn_base_delta is None

    # zeroed() clears all 4 mHC deltas (Gate-0 identity)
    zb = bundle.zeroed()
    assert zb.core_lora[2].mhc_attn_base_delta is None
    assert zb.core_lora[2].mhc_attn_scale_delta is None
    assert zb.core_lora[2].mhc_ffn_base_delta is None
    assert zb.core_lora[2].mhc_ffn_scale_delta is None

    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=2,
        zero=False,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
    )
    state = LoopState(cfg, bundle)

    def _make_layers(base_dim: int = mix_hc):
        out = []
        for _ in range(6):
            out.append(
                SimpleNamespace(
                    attn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
                    ffn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
                    hc_attn_base=nn.Parameter(torch.linspace(0.0, 1.0, base_dim, dtype=torch.float32)),
                    hc_attn_scale=nn.Parameter(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)),
                    hc_ffn_base=nn.Parameter(torch.linspace(-1.0, 0.0, base_dim, dtype=torch.float32)),
                    hc_ffn_scale=nn.Parameter(torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32)),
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
                        gate=None,
                        experts=None,
                        shared_experts=SimpleNamespace(
                            gate_up_proj=SimpleNamespace(output_size_per_partition=128),
                            _dsv41_lora=None,
                        ),
                    ),
                )
            )
        return out

    layers = _make_layers()
    state.bind_weights(SimpleNamespace(start_layer=0, end_layer=6, layers=layers))

    l2 = layers[2]
    assert l2._dsv41_hc_attn_base_p1.dtype == l2.hc_attn_base.dtype
    assert l2._dsv41_hc_attn_scale_p1.dtype == l2.hc_attn_scale.dtype
    torch.testing.assert_close(l2._dsv41_hc_attn_base_p1, l2.hc_attn_base.data + d_attn_base)
    torch.testing.assert_close(l2._dsv41_hc_attn_scale_p1, l2.hc_attn_scale.data + d_attn_scale)
    torch.testing.assert_close(l2._dsv41_hc_ffn_base_p1, l2.hc_ffn_base.data + d_ffn_base)
    torch.testing.assert_close(l2._dsv41_hc_ffn_scale_p1, l2.hc_ffn_scale.data + d_ffn_scale)
    # Layer 3 without mHC deltas keeps no _dsv41_hc_*_p1 attributes
    assert not hasattr(layers[3], "_dsv41_hc_attn_base_p1")

    # Fail-closed shape mismatch detection
    bad_state = LoopState(cfg, load_loop_bundle(bundle_dir))
    bad_layers = _make_layers(base_dim=16)
    with pytest.raises(ValueError, match="mhc_attn_base_delta shape"):
        bad_state.bind_weights(SimpleNamespace(start_layer=0, end_layer=6, layers=bad_layers))


@pytest.mark.parametrize("tp_size", [1, 3, 4])
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_indexer_weights_proj_lora_loading_replicated_sharding_and_masking(
    tmp_path: Path, tp_size: int, lora_dtype: torch.dtype
):
    g = torch.Generator().manual_seed(6464)
    hidden, index_heads, rank = 64, 32, 8
    proj_scale = (index_heads * 128) ** -0.5  # exact power-of-two 1/64
    lora_scale = 2.0

    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / f"idx_wp_{tp_size}_{lora_dtype}",
        fmt="sushi-dsv41-loop-v2",
        hidden=hidden,
        hc_mult=4,
        core=(2, 4),
        coda=(4, 5),
        passes=2,
        lora_scale=lora_scale,
    )

    from safetensors.torch import load_file as load_st

    core_st = bundle_dir / "core" / "adapter.safetensors"
    tensors = dict(load_st(str(core_st)))
    wp_a = torch.randn((hidden, rank), generator=g, dtype=torch.float32) * 0.1
    wp_b = torch.randn((rank, index_heads), generator=g, dtype=torch.float32) * 0.1
    tensors["blocks.2.attn.indexer.weights_proj.lora_a"] = wp_a
    tensors["blocks.2.attn.indexer.weights_proj.lora_b"] = wp_b
    save_safetensors(tensors, str(core_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["adapters"]["core"]["adapter_sha256"] = hashlib.sha256(
        core_st.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    ll2 = bundle.core_lora[2]
    assert ll2.indexer_weights_proj is not None
    assert ll2.has_attn_lora() is True
    assert ll2.max_rank() >= rank

    # Every TP rank gets the exact replicated indexer_weights_proj pair
    padded_groups = math.ceil(4 / tp_size)
    shexp_local_inter = math.ceil(64 / tp_size)
    sh_ranks = [
        ShardedLayerLoRA(
            ll2,
            scale=lora_scale,
            tp_rank=r,
            tp_size=tp_size,
            local_groups=max(0, min(4 - r * padded_groups, padded_groups)),
            padded_local_groups=padded_groups,
            heads_per_group=2,
            head_dim=8,
            o_lora_rank=16,
            shexp_local_inter=shexp_local_inter,
            device=torch.device("cpu"),
            lora_dtype=lora_dtype,
            use_tilelang=True,
        )
        for r in range(tp_size)
    ]
    for sh in sh_ranks:
        assert sh.indexer_weights_proj is not None
        assert sh.indexer_weights_proj[0].shape == (hidden, rank)
        assert sh.indexer_weights_proj[1].shape == (rank, index_heads)
        assert sh.indexer_weights_proj[0].dtype == lora_dtype
        assert torch.equal(sh.indexer_weights_proj[0], sh_ranks[0].indexer_weights_proj[0])
        assert torch.equal(sh.indexer_weights_proj[1], sh_ranks[0].indexer_weights_proj[1])

    # Verify exact math with proj_scale and optional token_mask
    sh0 = sh_ranks[0]
    rows = 6
    x = torch.randn((rows, hidden), generator=g, dtype=torch.bfloat16)
    base_out = torch.randn((rows, index_heads), generator=g, dtype=torch.bfloat16)
    scale_mult = 1.25

    out_unmasked = base_out.clone()
    apply_indexer_weights_proj_lora(
        x,
        out_unmasked,
        sh0,
        proj_scale=proj_scale,
        lora_scale_mult=scale_mult,
    )
    expected_delta = lora_delta(
        x,
        sh0.indexer_weights_proj[0],
        sh0.indexer_weights_proj[1],
        sh0.scale * scale_mult * proj_scale,
        base_out.dtype,
    )
    assert torch.equal(out_unmasked, base_out + expected_delta)

    # Masked Coda gating: halted rows remain bitwise identical to base_out
    token_mask = torch.tensor([True, False, True, False, True, False], dtype=torch.bool)
    out_masked = base_out.clone()
    apply_indexer_weights_proj_lora(
        x,
        out_masked,
        sh0,
        proj_scale=proj_scale,
        lora_scale_mult=scale_mult,
        token_mask=token_mask,
    )
    assert torch.equal(out_masked[token_mask], out_unmasked[token_mask])
    assert torch.equal(out_masked[~token_mask], base_out[~token_mask])

    # Zeroed bundle preserves bitwise identity (Gate-0)
    z_ll2 = bundle.zeroed().core_lora[2]
    z_sh = ShardedLayerLoRA(
        z_ll2,
        scale=lora_scale,
        tp_rank=0,
        tp_size=1,
        local_groups=4,
        padded_local_groups=4,
        heads_per_group=2,
        head_dim=8,
        o_lora_rank=16,
        shexp_local_inter=64,
        device=torch.device("cpu"),
        lora_dtype=lora_dtype,
    )
    out_zero = base_out.clone()
    apply_indexer_weights_proj_lora(x, out_zero, z_sh, proj_scale=proj_scale)
    assert torch.equal(out_zero, base_out)


@pytest.mark.parametrize("gate_mode", ["rlt", "tanh"])
def test_workspace_entry_v2_swiglu_and_ortho_inj(tmp_path: Path, gate_mode: str):
    g = torch.Generator().manual_seed(7001 if gate_mode == "rlt" else 7002)
    t, hc, d, r = 5, 4, 64, 16

    anchor = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    s_curr = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    gs = torch.randn((hc, d), generator=g, dtype=torch.float32) * 0.25
    gm = (
        torch.randn((hc, d), generator=g, dtype=torch.float32) * 0.25
        if gate_mode == "tanh"
        else None
    )
    a = torch.randn((2 * d, r), generator=g, dtype=torch.float32) * 0.1
    a_up = torch.randn((2 * d, r), generator=g, dtype=torch.float32) * 0.1
    b = torch.randn((r, d), generator=g, dtype=torch.float32) * 0.1
    h_logits = torch.randn((hc, hc), generator=g, dtype=torch.float32) * 0.4
    h_loop = sinkhorn_birkhoff(h_logits, iters=10)
    norm_s = 1.0 + torch.randn((d,), generator=g, dtype=torch.float32) * 0.1
    norm_a = 1.0 + torch.randn((d,), generator=g, dtype=torch.float32) * 0.1

    # Explicit oracle
    af = anchor.to(torch.float32)
    sf = s_curr.to(torch.float32)
    rms_af = torch.sqrt(af.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS)
    rms_sf = torch.sqrt(sf.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS)
    na = (af / rms_af) * norm_a
    ns = (sf / rms_sf) * norm_s
    rms_ns = torch.sqrt(ns.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS)
    s_hat = ns * (rms_af / rms_ns)
    s_mixed = torch.einsum("ij,tjd->tid", h_loop, s_hat)
    proj = (s_mixed * af).sum(dim=-1, keepdim=True) / (
        (af * af).sum(dim=-1, keepdim=True) + ENTRY_EPS
    )
    s_orth = s_mixed - proj * af
    # Verify orthogonality to anchor
    dot_orth = (s_orth * af).sum(dim=-1)
    assert float(dot_orth.abs().max()) < 1e-4

    cat = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(
        torch.nn.functional.silu(torch.matmul(cat, a)) * torch.matmul(cat, a_up),
        b,
    )
    if gate_mode == "rlt":
        gs_eff = gs + DEFAULT_RLT_GS_BIAS
        alpha = torch.sigmoid(gs_eff)
        expected = (af + alpha * s_orth + delta).to(anchor.dtype)
    else:
        assert gm is not None
        gs_eff = gs
        expected = (af + torch.tanh(gs_eff) * s_orth + gm * delta).to(anchor.dtype)

    out_ref = entry_apply(
        anchor,
        s_curr,
        gs,
        gm,
        a,
        b,
        entry_gate_mode=gate_mode,
        gs_bias=DEFAULT_RLT_GS_BIAS,
        h_loop=h_loop,
        norm_s=norm_s,
        norm_a=norm_a,
        a_up=a_up,
        ortho_inj=True,
    )
    out_tl = workspace_entry(
        anchor,
        s_curr,
        gs_eff,
        gm,
        a,
        b,
        rlt_mode=(gate_mode == "rlt"),
        h_loop=h_loop,
        norm_s=norm_s,
        norm_a=norm_a,
        a_up=a_up,
        ortho_inj=True,
        use_tilelang=False,
    )
    torch.testing.assert_close(out_ref, expected, atol=1e-2, rtol=1e-2)
    assert torch.equal(out_ref, out_tl)

    # Unit anchor preservation when delta == 0 and alpha is scalar
    ew_no_delta = WorkspaceEntryWeights(
        gs=torch.zeros_like(gs),
        gm=torch.zeros_like(gs) if gate_mode == "tanh" else None,
        a=a,
        b=torch.zeros_like(b),
        is_zero=False,
        entry_gate_mode=gate_mode,
        gs_bias=0.0,
        h_loop=h_loop,
        a_up=a_up,
        ortho_inj=True,
    )
    out_unit = entry_apply(
        anchor,
        s_curr,
        ew_no_delta.gs,
        ew_no_delta.gm,
        ew_no_delta.a,
        ew_no_delta.b,
        entry_gate_mode=gate_mode,
        gs_bias=0.0,
        h_loop=h_loop,
        a_up=a_up,
        ortho_inj=True,
    )
    if gate_mode == "rlt":
        # dot(out_unit, af) == dot(af, af) since alpha is constant 0.5 and s_orth _|_ af
        dot_out = (out_unit.to(torch.float32) * af).sum(dim=-1)
        dot_af = (af * af).sum(dim=-1)
        torch.testing.assert_close(dot_out, dot_af, atol=0.35, rtol=1e-2)

    # anchor_only() zeros both a[:D] and a_up[:D]
    ew = WorkspaceEntryWeights(
        gs=gs,
        gm=gm,
        a=a,
        b=b,
        is_zero=False,
        entry_gate_mode=gate_mode,
        gs_bias=DEFAULT_RLT_GS_BIAS,
        h_loop_logits=h_logits,
        a_up=a_up,
        ortho_inj=True,
    )
    ew_anc = ew.anchor_only()
    assert ew_anc.a_up is not None
    assert torch.count_nonzero(ew_anc.a[:d, :]) == 0
    assert torch.count_nonzero(ew_anc.a_up[:d, :]) == 0
    assert ew_anc.ortho_inj is True

    # Sushi v2 export + trainer checkpoint loading + fail-closed missing a_up
    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / f"entry_v2_{gate_mode}",
        fmt="sushi-dsv41-loop-v2",
        entry_gate_mode=gate_mode,
        hidden=d,
        hc_mult=hc,
        entry_rank=r,
        core=(2, 4),
        coda=(4, 5),
        passes=2,
    )
    from safetensors.torch import load_file as load_st

    entry_st = bundle_dir / "entry.safetensors"
    et = dict(load_st(str(entry_st)))
    et["entry.p1.a_up"] = a_up
    save_safetensors(et, str(entry_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["entry_swiglu"] = True
    meta["entry_ortho_inj"] = True
    meta["entry_sha256"] = hashlib.sha256(entry_st.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    assert bundle.entry_swiglu is True
    assert bundle.entry_ortho_inj is True
    assert bundle.entries[1].a_up is not None
    assert bundle.entries[1].ortho_inj is True
    torch.testing.assert_close(bundle.entries[1].a_up, a_up)

    # zeroed() short-circuits to exact anchor_h bitwise
    zb = bundle.zeroed()
    assert zb.entries[1].is_zero is True
    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=2,
        zero=True,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
    )
    st_zero = LoopState(cfg, zb)
    st_zero.entries = {1: zb.entries[1]}
    assert st_zero.apply_entry(1, anchor, s_curr) is anchor

    # Fail-closed when entry_swiglu=True but a_up missing
    et.pop("entry.p1.a_up")
    save_safetensors(et, str(entry_st))
    meta["entry_sha256"] = hashlib.sha256(entry_st.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="entry_swiglu=True"):
        load_loop_bundle(bundle_dir)

    # Trainer format loading
    tr_dir = tmp_path / f"trainer_entry_v2_{gate_mode}"
    tr_dir.mkdir()
    tr_tensors = {
        "loop.entry.p1.gs": gs,
        "loop.entry.p1.a": a,
        "loop.entry.p1.a_up": a_up,
        "loop.entry.p1.b": b,
    }
    if gm is not None:
        tr_tensors["loop.entry.p1.gm"] = gm
    save_safetensors(tr_tensors, str(tr_dir / "loop.safetensors"))
    (tr_dir / "loop_config.json").write_text(
        json.dumps(
            {
                "spec": {
                    "lora_mode": "stem",
                    "core_start": 2,
                    "core_end": 4,
                    "passes": 2,
                    "entry_gate_mode": gate_mode,
                    "entry_swiglu": True,
                    "entry_ortho_inj": True,
                },
                "training": {"cfg": {"scale": 2.0, "control": False}},
            }
        )
    )
    tb = load_loop_bundle(tr_dir)
    assert tb.entry_swiglu is True
    assert tb.entry_ortho_inj is True
    assert tb.entries[1].a_up is not None
    assert tb.entries[1].ortho_inj is True


def _bora_einsum_ref(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sigma: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    b_out, b_in, r = sigma.shape
    m, k = x.shape
    n = b.shape[1]
    xb = x.to(torch.float32).reshape(m, b_in, k // b_in)
    ab = a.to(torch.float32).reshape(b_in, k // b_in, r)
    bb = b.to(torch.float32).reshape(r, b_out, n // b_out).permute(1, 0, 2)
    h = torch.einsum("tju,juk->tjk", xb, ab)
    z = torch.einsum("ijk,tjk->tik", sigma.to(torch.float32), h)
    y = torch.einsum("tik,ikv->tiv", z, bb).reshape(m, n)
    return y * float(scale)


@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_bora_bf16_and_mxfp8_math_parity_and_masking(
    w_dtype: torch.dtype, out_dtype: torch.dtype
):
    g = torch.Generator().manual_seed(7101)
    m, k, n, r, b_out, b_in = 6, 128, 96, 8, 4, 4
    scale = 1.5
    x = torch.randn((m, k), generator=g, dtype=torch.bfloat16)
    a = (torch.randn((k, r), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    b = (torch.randn((r, n), generator=g, dtype=torch.float32) * 0.1).to(w_dtype)
    sigma = torch.randn((b_out, b_in, r), generator=g, dtype=torch.float32) * 0.25
    base_y = torch.randn((m, n), generator=g, dtype=out_dtype)
    mask = torch.tensor([True, False, True, False, True, False], dtype=torch.bool)

    # BF16 input
    y_bf16 = base_y.clone()
    bora_bf16_add(x, a, b, sigma, y_bf16, scale=scale, use_tilelang=False)
    ref_bf16 = base_y + _bora_einsum_ref(x, a, b, sigma, scale).to(out_dtype)
    torch.testing.assert_close(y_bf16, ref_bf16, atol=1e-3, rtol=1e-3)

    y_bf16_m = base_y.clone()
    bora_bf16_add(
        x, a, b, sigma, y_bf16_m, scale=scale, token_mask=mask, use_tilelang=False
    )
    assert torch.equal(y_bf16_m[mask], y_bf16[mask])
    assert torch.equal(y_bf16_m[~mask], base_y[~mask])

    # MXFP8 input
    xq, xsf = _quantize_mxfp8_ref(x)
    x_deq = dequantize_mxfp8(xq, xsf)
    y_fp8 = base_y.clone()
    bora_mxfp8_add(xq, xsf, a, b, sigma, y_fp8, scale=scale, use_tilelang=False)
    ref_fp8 = base_y + _bora_einsum_ref(x_deq, a, b, sigma, scale).to(out_dtype)
    torch.testing.assert_close(y_fp8, ref_fp8, atol=1e-3, rtol=1e-3)

    y_fp8_m = base_y.clone()
    bora_mxfp8_add(
        xq,
        xsf,
        a,
        b,
        sigma,
        y_fp8_m,
        scale=scale,
        token_mask=mask,
        use_tilelang=False,
    )
    assert torch.equal(y_fp8_m[mask], y_fp8[mask])
    assert torch.equal(y_fp8_m[~mask], base_y[~mask])


@pytest.mark.parametrize("tp_size", [1, 2, 3, 4])
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_bora_and_pass_split_b_tp_sharding_exact_reconstruction(
    tmp_path: Path, tp_size: int, lora_dtype: torch.dtype
):
    """Exact TP=1,2,3,4 reconstruction for BoRA (b=4) + pass-split B_p with ZERO extra AllReduces."""
    g = torch.Generator().manual_seed(7200 + tp_size)
    hidden = 128
    q_lora = 64
    kv_dim = 64
    n_groups = 8
    heads_per_group = 2
    head_dim = 16
    q_total = n_groups * heads_per_group * head_dim  # 256
    o_lora_rank = 32
    wo_in = n_groups * o_lora_rank  # 256
    shexp_inter = 128
    num_experts = 32
    index_heads = 16
    r = 8
    blk = 4
    lora_scale = 2.0

    def _mk_site(k_dim: int, n_dim: int):
        a = torch.randn((k_dim, r), generator=g, dtype=torch.float32) * 0.1
        b1 = torch.randn((r, n_dim), generator=g, dtype=torch.float32) * 0.1
        b2 = torch.randn((r, n_dim), generator=g, dtype=torch.float32) * 0.1
        s1 = torch.randn((blk, blk, r), generator=g, dtype=torch.float32) * 0.2
        s2 = torch.randn((blk, blk, r), generator=g, dtype=torch.float32) * 0.2
        return a, b1, b2, s1, s2

    wq_a_a, wq_a_b1, wq_a_b2, wq_a_s1, wq_a_s2 = _mk_site(hidden, q_lora)
    wkv_a, wkv_b1, wkv_b2, wkv_s1, wkv_s2 = _mk_site(hidden, kv_dim)
    wq_b_a, wq_b_b1, wq_b_b2, wq_b_s1, wq_b_s2 = _mk_site(q_lora, q_total)
    wo_b_a, wo_b_b1, wo_b_b2, wo_b_s1, wo_b_s2 = _mk_site(wo_in, hidden)
    w1_a, w1_b1, w1_b2, w1_s1, w1_s2 = _mk_site(hidden, shexp_inter)
    w3_a, w3_b1, w3_b2, w3_s1, w3_s2 = _mk_site(hidden, shexp_inter)
    w2_a, w2_b1, w2_b2, w2_s1, w2_s2 = _mk_site(shexp_inter, hidden)
    rt_a, rt_b1, rt_b2, _, _ = _mk_site(hidden, num_experts)
    idx_a, idx_b1, idx_b2, _, _ = _mk_site(hidden, index_heads)

    # Write a sushi-dsv41-loop-v2 bundle with pass-split B_p + BoRA sigma
    export_dir = tmp_path / f"bora_tp{tp_size}_{lora_dtype}"
    (export_dir / "core").mkdir(parents=True)
    entry_tensors = {}
    for q in (1, 2):
        entry_tensors[f"entry.p{q}.gs"] = torch.zeros((4, hidden), dtype=torch.float32)
        entry_tensors[f"entry.p{q}.a"] = torch.zeros((2 * hidden, 8), dtype=torch.float32)
        entry_tensors[f"entry.p{q}.b"] = torch.zeros((8, hidden), dtype=torch.float32)
    save_safetensors(entry_tensors, str(export_dir / "entry.safetensors"))

    core_tensors = {
        "blocks.2.attn.linears.wq_a.lora_a": wq_a_a,
        "blocks.2.attn.linears.wq_a.p1.lora_b": wq_a_b1,
        "blocks.2.attn.linears.wq_a.p2.lora_b": wq_a_b2,
        "blocks.2.attn.linears.wq_a.p1.bora_sigma": wq_a_s1,
        "blocks.2.attn.linears.wq_a.p2.bora_sigma": wq_a_s2,
        "blocks.2.attn.linears.wkv.lora_a": wkv_a,
        "blocks.2.attn.linears.wkv.p1.lora_b": wkv_b1,
        "blocks.2.attn.linears.wkv.p2.lora_b": wkv_b2,
        "blocks.2.attn.linears.wkv.p1.bora_sigma": wkv_s1,
        "blocks.2.attn.linears.wkv.p2.bora_sigma": wkv_s2,
        "blocks.2.attn.linears.wq_b.lora_a": wq_b_a,
        "blocks.2.attn.linears.wq_b.p1.lora_b": wq_b_b1,
        "blocks.2.attn.linears.wq_b.p2.lora_b": wq_b_b2,
        "blocks.2.attn.linears.wq_b.p1.bora_sigma": wq_b_s1,
        "blocks.2.attn.linears.wq_b.p2.bora_sigma": wq_b_s2,
        "blocks.2.attn.linears.wo_b.lora_a": wo_b_a,
        "blocks.2.attn.linears.wo_b.p1.lora_b": wo_b_b1,
        "blocks.2.attn.linears.wo_b.p2.lora_b": wo_b_b2,
        "blocks.2.attn.linears.wo_b.p1.bora_sigma": wo_b_s1,
        "blocks.2.attn.linears.wo_b.p2.bora_sigma": wo_b_s2,
        "blocks.2.ffn.shared_experts.w1.lora_a": w1_a,
        "blocks.2.ffn.shared_experts.w1.p1.lora_b": w1_b1,
        "blocks.2.ffn.shared_experts.w1.p2.lora_b": w1_b2,
        "blocks.2.ffn.shared_experts.w1.p1.bora_sigma": w1_s1,
        "blocks.2.ffn.shared_experts.w1.p2.bora_sigma": w1_s2,
        "blocks.2.ffn.shared_experts.w3.lora_a": w3_a,
        "blocks.2.ffn.shared_experts.w3.p1.lora_b": w3_b1,
        "blocks.2.ffn.shared_experts.w3.p2.lora_b": w3_b2,
        "blocks.2.ffn.shared_experts.w3.p1.bora_sigma": w3_s1,
        "blocks.2.ffn.shared_experts.w3.p2.bora_sigma": w3_s2,
        "blocks.2.ffn.shared_experts.w2.lora_a": w2_a,
        "blocks.2.ffn.shared_experts.w2.p1.lora_b": w2_b1,
        "blocks.2.ffn.shared_experts.w2.p2.lora_b": w2_b2,
        "blocks.2.ffn.shared_experts.w2.p1.bora_sigma": w2_s1,
        "blocks.2.ffn.shared_experts.w2.p2.bora_sigma": w2_s2,
        "blocks.2.ffn.gate.lora_a": rt_a,
        "blocks.2.ffn.gate.p1.lora_b": rt_b1,
        "blocks.2.ffn.gate.p2.lora_b": rt_b2,
        "blocks.2.attn.indexer.weights_proj.lora_a": idx_a,
        "blocks.2.attn.indexer.weights_proj.p1.lora_b": idx_b1,
        "blocks.2.attn.indexer.weights_proj.p2.lora_b": idx_b2,
    }
    save_safetensors(core_tensors, str(export_dir / "core" / "adapter.safetensors"))
    (export_dir / "core" / "adapter_config.json").write_text(
        json.dumps({"adapter_layers": [2]})
    )
    (export_dir / "loop.json").write_text(
        json.dumps(
            {
                "format": "sushi-dsv41-loop-v2",
                "core": [2, 3],
                "passes": 3,
                "hidden": hidden,
                "hc_mult": 4,
                "entry_gate_mode": "rlt",
                "lora_scale": lora_scale,
            }
        )
    )

    bundle = load_loop_bundle(export_dir)
    ll2 = bundle.core_lora[2]

    padded_groups = math.ceil(n_groups / tp_size)
    shexp_local_inter = math.ceil(shexp_inter / tp_size)
    sh_ranks = [
        ShardedLayerLoRA(
            ll2,
            scale=lora_scale,
            tp_rank=rk,
            tp_size=tp_size,
            local_groups=max(0, min(n_groups - rk * padded_groups, padded_groups)),
            padded_local_groups=padded_groups,
            heads_per_group=heads_per_group,
            head_dim=head_dim,
            o_lora_rank=o_lora_rank,
            shexp_local_inter=shexp_local_inter,
            device=torch.device("cpu"),
            lora_dtype=lora_dtype,
            use_tilelang=False,
        )
        for rk in range(tp_size)
    ]

    # Check alignment invariant: TP=1,2,4 aligned for b=4; TP=3 exercises unaligned spans
    expect_aligned = tp_size in (1, 2, 4)
    for sh in sh_ranks:
        assert sh.wqa_wkv_a is None  # not fused when BoRA active
        assert sh.w13_a is None
        assert sh.site_bora_spec["wq_a"].is_aligned is True
        assert sh.site_bora_spec["w1"].is_aligned is expect_aligned
        assert sh.site_bora_spec["w2"].is_aligned is expect_aligned
    if expect_aligned:
        assert all(sh.site_bora_spec["wo_b"].is_aligned for sh in sh_ranks if sh.wo_b is not None)
    else:
        assert any(not sh.site_bora_spec["wo_b"].is_aligned for sh in sh_ranks if sh.wo_b is not None)

    tol = 2e-2 if lora_dtype == torch.bfloat16 else 2e-3
    m = 5
    x_h = torch.randn((m, hidden), generator=g, dtype=torch.bfloat16)
    x_h_q, x_h_sf = _quantize_mxfp8_ref(x_h)
    x_h_deq = dequantize_mxfp8(x_h_q, x_h_sf)
    x_q = torch.randn((m, q_lora), generator=g, dtype=torch.bfloat16)
    x_wo = torch.randn((m, wo_in), generator=g, dtype=torch.bfloat16)
    x_w2 = torch.randn((m, shexp_inter), generator=g, dtype=torch.bfloat16)

    # Test Pass 1, Pass 2, and Pass 3 (extrapolated -> clamped to Pass 2)
    for pass_idx, slot in ((1, 1), (2, 2), (3, 2)):
        # 1. Replicated MXFP8 BoRA (wq_a)
        b_ref = wq_a_b1 if slot == 1 else wq_a_b2
        s_ref = wq_a_s1 if slot == 1 else wq_a_s2
        ref_wqa = _bora_einsum_ref(x_h_deq, wq_a_a, b_ref, s_ref, lora_scale)
        y_wqa = torch.zeros((m, q_lora), dtype=torch.float32)
        apply_site_lora_mxfp8_add(
            x_h_q, x_h_sf, sh_ranks[0], "wq_a", y_wqa, pass_idx=pass_idx
        )
        torch.testing.assert_close(y_wqa, ref_wqa, atol=tol, rtol=tol)

        # 2. ColumnParallel BoRA (w1): concat across ranks == global BoRA
        w1_b_ref = w1_b1 if slot == 1 else w1_b2
        w1_s_ref = w1_s1 if slot == 1 else w1_s2
        ref_w1 = _bora_einsum_ref(x_h, w1_a, w1_b_ref, w1_s_ref, lora_scale)
        w1_parts = []
        for sh in sh_ranks:
            y_part = torch.zeros((m, shexp_local_inter), dtype=torch.float32)
            apply_site_lora_add(x_h, sh, "w1", y_part, pass_idx=pass_idx)
            w1_parts.append(y_part)
        recon_w1 = torch.cat(w1_parts, dim=-1)[:, :shexp_inter]
        torch.testing.assert_close(recon_w1, ref_w1, atol=tol, rtol=tol)

        # 3. ColumnParallel BoRA (wq_b) with trimmed groups on TP=3
        wqb_b_ref = wq_b_b1 if slot == 1 else wq_b_b2
        wqb_s_ref = wq_b_s1 if slot == 1 else wq_b_s2
        ref_wqb = _bora_einsum_ref(x_q, wq_b_a, wqb_b_ref, wqb_s_ref, lora_scale)
        wqb_parts = []
        for rk, sh in enumerate(sh_ranks):
            lg = max(0, min(n_groups - rk * padded_groups, padded_groups))
            if lg == 0:
                continue
            y_part = torch.zeros((m, lg * heads_per_group * head_dim), dtype=torch.float32)
            apply_site_lora_add(x_q, sh, "wq_b", y_part, pass_idx=pass_idx)
            wqb_parts.append(y_part)
        recon_wqb = torch.cat(wqb_parts, dim=-1)[:, :q_total]
        torch.testing.assert_close(recon_wqb, ref_wqb, atol=tol, rtol=tol)

        # 4. RowParallel BoRA (wo_b, MXFP8 + BF16): sum of partials == global BoRA
        wob_b_ref = wo_b_b1 if slot == 1 else wo_b_b2
        wob_s_ref = wo_b_s1 if slot == 1 else wo_b_s2
        ref_wob = _bora_einsum_ref(x_wo, wo_b_a, wob_b_ref, wob_s_ref, lora_scale)
        sum_wob_bf16 = torch.zeros((m, hidden), dtype=torch.float32)
        sum_wob_fp8 = torch.zeros((m, hidden), dtype=torch.float32)
        for rk, sh in enumerate(sh_ranks):
            lg = max(0, min(n_groups - rk * padded_groups, padded_groups))
            if lg == 0:
                continue
            lo = rk * padded_groups * o_lora_rank
            hi = lo + lg * o_lora_rank
            x_loc = x_wo[:, lo:hi].contiguous()
            apply_site_lora_add(x_loc, sh, "wo_b", sum_wob_bf16, pass_idx=pass_idx)
            xq_loc, xsf_loc = _quantize_mxfp8_ref(x_loc)
            apply_site_lora_mxfp8_add(
                xq_loc, xsf_loc, sh, "wo_b", sum_wob_fp8, pass_idx=pass_idx
            )
        torch.testing.assert_close(sum_wob_bf16, ref_wob, atol=tol, rtol=tol)
        # MXFP8 quantization introduces ~1% FP8 rounding noise on top of BF16
        torch.testing.assert_close(sum_wob_fp8, ref_wob, atol=5e-2, rtol=5e-2)

        # 5. RowParallel BoRA (w2): sum of partials across ranks == global BoRA
        w2_b_ref = w2_b1 if slot == 1 else w2_b2
        w2_s_ref = w2_s1 if slot == 1 else w2_s2
        ref_w2 = _bora_einsum_ref(x_w2, w2_a, w2_b_ref, w2_s_ref, lora_scale)
        sum_w2 = torch.zeros((m, hidden), dtype=torch.float32)
        x_w2_pad = torch.cat(
            (x_w2, x_w2.new_zeros((m, tp_size * shexp_local_inter - shexp_inter))),
            dim=-1,
        )
        for rk, sh in enumerate(sh_ranks):
            lo = rk * shexp_local_inter
            hi = lo + shexp_local_inter
            apply_site_lora_add(
                x_w2_pad[:, lo:hi].contiguous(), sh, "w2", sum_w2, pass_idx=pass_idx
            )
        torch.testing.assert_close(sum_w2, ref_w2, atol=tol, rtol=tol)

        # 6. Pass-split router_lora & indexer_weights_proj
        rt_b_ref = rt_b1 if slot == 1 else rt_b2
        ref_rt = lora_delta(x_h, rt_a, rt_b_ref, lora_scale, torch.float32)
        y_rt = torch.zeros((m, num_experts), dtype=torch.float32)
        apply_site_lora_add(x_h, sh_ranks[0], "router_lora", y_rt, pass_idx=pass_idx)
        torch.testing.assert_close(y_rt, ref_rt, atol=tol, rtol=tol)

        idx_b_ref = idx_b1 if slot == 1 else idx_b2
        ref_idx = lora_delta(x_h, idx_a, idx_b_ref, lora_scale * 0.5, torch.float32)
        y_idx = torch.zeros((m, index_heads), dtype=torch.float32)
        apply_indexer_weights_proj_lora(
            x_h, y_idx, sh_ranks[0], proj_scale=0.5, pass_idx=pass_idx
        )
        torch.testing.assert_close(y_idx, ref_idx, atol=tol, rtol=tol)

    # Confirm Pass 1 != Pass 2
    y_p1 = torch.zeros((m, num_experts), dtype=torch.float32)
    y_p2 = torch.zeros((m, num_experts), dtype=torch.float32)
    apply_site_lora_add(x_h, sh_ranks[0], "router_lora", y_p1, pass_idx=1)
    apply_site_lora_add(x_h, sh_ranks[0], "router_lora", y_p2, pass_idx=2)
    assert not torch.allclose(y_p1, y_p2)

    # zeroed() yields exact Gate-0 identity on every pass
    z_ll2 = bundle.zeroed().core_lora[2]
    z_sh = ShardedLayerLoRA(
        z_ll2,
        scale=lora_scale,
        tp_rank=0,
        tp_size=1,
        local_groups=n_groups,
        padded_local_groups=n_groups,
        heads_per_group=heads_per_group,
        head_dim=head_dim,
        o_lora_rank=o_lora_rank,
        shexp_local_inter=shexp_inter,
        device=torch.device("cpu"),
        lora_dtype=lora_dtype,
        use_tilelang=False,
    )
    for pass_idx in (1, 2):
        y_z = torch.ones((m, shexp_inter), dtype=torch.bfloat16)
        apply_site_lora_add(x_h, z_sh, "w1", y_z, pass_idx=pass_idx)
        assert torch.equal(y_z, torch.ones((m, shexp_inter), dtype=torch.bfloat16))


@pytest.mark.parametrize("tp_size", [1, 3, 4])
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_loop_swiglu_loading_math_masking_and_tp_sharding(
    tmp_path: Path, tp_size: int, lora_dtype: torch.dtype
):
    g = torch.Generator().manual_seed(7300 + tp_size)
    hidden, d_mid, m = 64, 100, 6  # d_mid=100 tests non-divisible TP=3 padding too
    w_gate = torch.randn((hidden, d_mid), generator=g, dtype=torch.float32) * 0.1
    w_up = torch.randn((hidden, d_mid), generator=g, dtype=torch.float32) * 0.1
    w_down = torch.randn((d_mid, hidden), generator=g, dtype=torch.float32) * 0.1

    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / f"loop_mlp_tp{tp_size}_{lora_dtype}",
        fmt="sushi-dsv41-loop-v2",
        hidden=hidden,
        hc_mult=4,
        core=(2, 4),
        coda=(4, 5),
        passes=2,
    )
    from safetensors.torch import load_file as load_st

    core_st = bundle_dir / "core" / "adapter.safetensors"
    tensors = dict(load_st(str(core_st)))
    tensors["blocks.2.loop_mlp.w_gate"] = w_gate
    tensors["blocks.2.loop_mlp.w_up"] = w_up
    tensors["blocks.2.loop_mlp.w_down"] = w_down
    save_safetensors(tensors, str(core_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["adapters"]["core"]["adapter_sha256"] = hashlib.sha256(
        core_st.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    ll2 = bundle.core_lora[2]
    assert ll2.loop_mlp is not None
    assert bundle.core_lora[3].loop_mlp is None

    padded_groups = math.ceil(4 / tp_size)
    shexp_local_inter = math.ceil(64 / tp_size)
    sh_ranks = [
        ShardedLayerLoRA(
            ll2,
            scale=2.0,
            tp_rank=rk,
            tp_size=tp_size,
            local_groups=max(0, min(4 - rk * padded_groups, padded_groups)),
            padded_local_groups=padded_groups,
            heads_per_group=2,
            head_dim=8,
            o_lora_rank=16,
            shexp_local_inter=shexp_local_inter,
            device=torch.device("cpu"),
            lora_dtype=lora_dtype,
            use_tilelang=False,
        )
        for rk in range(tp_size)
    ]

    x = torch.randn((m, hidden), generator=g, dtype=torch.bfloat16)
    xf = x.to(torch.float32)
    ref_delta = torch.matmul(
        torch.nn.functional.silu(torch.matmul(xf, w_gate)) * torch.matmul(xf, w_up),
        w_down,
    )

    sum_partials = torch.zeros((m, hidden), dtype=torch.float32)
    for sh in sh_ranks:
        assert sh.loop_mlp is not None
        assert sh.loop_mlp.w_gate.dtype == lora_dtype
        apply_loop_swiglu_add(x, sh.loop_mlp, sum_partials, use_tilelang=False)
    tol = 2e-2 if lora_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(sum_partials, ref_delta, atol=tol, rtol=tol)

    # Token masking leaves halted rows bitwise unchanged
    mask = torch.tensor([True, False, True, False, True, False], dtype=torch.bool)
    base = torch.randn((m, hidden), generator=g, dtype=torch.bfloat16)
    out_m = base.clone()
    out_u = base.clone()
    apply_loop_swiglu_add(x, sh_ranks[0].loop_mlp, out_u, use_tilelang=False)
    apply_loop_swiglu_add(
        x, sh_ranks[0].loop_mlp, out_m, use_tilelang=False, token_mask=mask
    )
    assert torch.equal(out_m[mask], out_u[mask])
    assert torch.equal(out_m[~mask], base[~mask])

    # zeroed() zeroes w_down -> exact Gate-0 identity
    z_ll2 = bundle.zeroed().core_lora[2]
    assert z_ll2.loop_mlp is not None
    assert torch.count_nonzero(z_ll2.loop_mlp.w_down) == 0
    y_z = base.clone()
    loop_swiglu_add(
        x,
        z_ll2.loop_mlp.w_gate,
        z_ll2.loop_mlp.w_up,
        z_ll2.loop_mlp.w_down,
        y_z,
        use_tilelang=False,
    )
    assert torch.equal(y_z, base)

    # Trainer format also loads loop_mlp
    tr_dir = tmp_path / f"tr_loop_mlp_{tp_size}_{lora_dtype}"
    tr_dir.mkdir()
    save_safetensors(
        {
            "loop.entry.p1.gs": torch.zeros((4, hidden), dtype=torch.float32),
            "loop.entry.p1.a": torch.zeros((2 * hidden, 8), dtype=torch.float32),
            "loop.entry.p1.b": torch.zeros((8, hidden), dtype=torch.float32),
            "loop.core.blocks.2.loop_mlp.w_gate": w_gate,
            "loop.core.blocks.2.loop_mlp.w_up": w_up,
            "loop.core.blocks.2.loop_mlp.w_down": w_down,
        },
        str(tr_dir / "loop.safetensors"),
    )
    (tr_dir / "loop_config.json").write_text(
        json.dumps(
            {
                "spec": {
                    "lora_mode": "stem",
                    "core_start": 2,
                    "core_end": 4,
                    "passes": 2,
                    "entry_gate_mode": "rlt",
                },
                "training": {"cfg": {"scale": 2.0, "control": False}},
            }
        )
    )
    tb = load_loop_bundle(tr_dir)
    assert tb.core_lora[2].loop_mlp is not None
    torch.testing.assert_close(tb.core_lora[2].loop_mlp.w_down, w_down)


@pytest.mark.parametrize("tp_size", [1, 3, 4])
def test_q_temp_and_layerscale_loading_sharding_and_clamping(
    tmp_path: Path, tp_size: int
):
    g = torch.Generator().manual_seed(7400 + tp_size)
    hidden, n_groups, heads_per_group = 64, 4, 2
    num_heads = n_groups * heads_per_group
    qt_p1 = torch.randn((num_heads,), generator=g, dtype=torch.float32) * 0.2
    qt_p2 = torch.randn((num_heads,), generator=g, dtype=torch.float32) * 0.2
    ls_p1 = torch.tensor([0.15, -0.10], dtype=torch.float32)
    ls_p2 = torch.tensor([-0.05, 0.25], dtype=torch.float32)

    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / f"qt_ls_tp{tp_size}",
        fmt="sushi-dsv41-loop-v2",
        hidden=hidden,
        hc_mult=4,
        core=(2, 4),
        coda=(4, 5),
        passes=3,
    )
    from safetensors.torch import load_file as load_st

    core_st = bundle_dir / "core" / "adapter.safetensors"
    tensors = dict(load_st(str(core_st)))
    tensors["blocks.2.attn.p1.q_temp"] = qt_p1
    tensors["blocks.2.attn.p2.q_temp"] = qt_p2
    tensors["blocks.2.p1.layerscale"] = ls_p1
    tensors["blocks.2.p2.layerscale"] = ls_p2
    save_safetensors(tensors, str(core_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["adapters"]["core"]["adapter_sha256"] = hashlib.sha256(
        core_st.read_bytes()
    ).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    ll2 = bundle.core_lora[2]
    assert ll2.q_temp_by_pass is not None
    assert set(ll2.q_temp_by_pass.keys()) == {1, 2}
    assert ll2.layerscale_by_pass is not None
    assert set(ll2.layerscale_by_pass.keys()) == {1, 2}
    assert ll2.layerscale_by_pass[1] == pytest.approx((0.15, -0.10))
    assert ll2.layerscale_by_pass[2] == pytest.approx((-0.05, 0.25))

    # zeroed() clears both q_temp and layerscale
    zb = bundle.zeroed()
    assert zb.core_lora[2].q_temp_by_pass is None
    assert zb.core_lora[2].layerscale_by_pass is None

    # Verify TP sharding of q_temp across ranks (including trimmed TP=3)
    padded_groups = math.ceil(n_groups / tp_size)
    shexp_local_inter = math.ceil(64 / tp_size)
    sh_ranks = [
        ShardedLayerLoRA(
            ll2,
            scale=2.0,
            tp_rank=rk,
            tp_size=tp_size,
            local_groups=max(0, min(n_groups - rk * padded_groups, padded_groups)),
            padded_local_groups=padded_groups,
            heads_per_group=heads_per_group,
            head_dim=8,
            o_lora_rank=16,
            shexp_local_inter=shexp_local_inter,
            device=torch.device("cpu"),
        )
        for rk in range(tp_size)
    ]
    for pass_idx, expected_qt in ((1, qt_p1), (2, qt_p2), (3, qt_p2)):
        parts = []
        for rk, sh in enumerate(sh_ranks):
            lg = max(0, min(n_groups - rk * padded_groups, padded_groups))
            if lg == 0:
                continue
            sc = sh.resolve_q_temp_scale(pass_idx)
            assert sc is not None
            assert sc.shape == (1, lg * heads_per_group, 1)
            parts.append(sc.reshape(-1))
        recon = torch.cat(parts, dim=0)
        torch.testing.assert_close(recon, 1.0 + expected_qt)

    # Verify LoopState.bind_weights binds _dsv41_layerscale_by_pass and resolve_layerscale
    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=4,
        zero=False,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
    )
    state = LoopState(cfg, bundle)
    layers = [
        SimpleNamespace(
            attn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
            ffn_norm=SimpleNamespace(weight=torch.ones(hidden, dtype=torch.bfloat16)),
            attn=SimpleNamespace(
                n_local_groups=n_groups,
                _padded_local_groups=n_groups,
                _heads_per_group=heads_per_group,
                n_local_heads=num_heads,
                head_dim=8,
                o_lora_rank=16,
                _dsv41_lora=None,
                _wo_projection_weights=SimpleNamespace(_dsv41_lora=None),
            ),
            ffn=SimpleNamespace(
                gate=None,
                experts=None,
                shared_experts=SimpleNamespace(
                    gate_up_proj=SimpleNamespace(output_size_per_partition=128),
                    _dsv41_lora=None,
                ),
            ),
        )
        for _ in range(6)
    ]
    state.bind_weights(SimpleNamespace(start_layer=0, end_layer=6, layers=layers))

    l2, l3 = layers[2], layers[3]
    assert resolve_layerscale(l2, lora_active=False, pass_idx=0) == (1.0, 1.0)
    assert resolve_layerscale(l2, lora_active=True, pass_idx=1) == pytest.approx(
        (1.15, 0.90)
    )
    assert resolve_layerscale(l2, lora_active=True, pass_idx=2) == pytest.approx(
        (0.95, 1.25)
    )
    assert resolve_layerscale(l2, lora_active=True, pass_idx=3) == pytest.approx(
        (0.95, 1.25)
    )
    assert resolve_layerscale(l3, lora_active=True, pass_idx=1) == (1.0, 1.0)


def test_adaptive_cd_omega_and_oscillation_damping(monkeypatch, tmp_path: Path):
    for key in (
        "DSV41_LOOP_DIR",
        "SPARK_DS41F_LOOP_DIR",
        "DSV41_LOOP_CD_OMEGA",
        "DSV41_LOOP_CD_ADAPTIVE",
        "SPARK_DS41F_LOOP_CD_ADAPTIVE",
        "DSV41_LOOP_CD_DAMP_OSC",
        "SPARK_DS41F_LOOP_CD_DAMP_OSC",
        "DSV41_LOOP_CD_VEL_SCALE",
        "SPARK_DS41F_LOOP_CD_VEL_SCALE",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("DSV41_LOOP_DIR", str(tmp_path))
    cfg_default = LoopRuntimeConfig.from_env()
    assert cfg_default is not None
    assert cfg_default.cd_adaptive is False
    assert cfg_default.cd_damp_osc is False
    assert cfg_default.cd_vel_scale == 1.0

    monkeypatch.setenv("DSV41_LOOP_CD_OMEGA", "0.5")
    monkeypatch.setenv("DSV41_LOOP_CD_ADAPTIVE", "1")
    monkeypatch.setenv("DSV41_LOOP_CD_DAMP_OSC", "1")
    monkeypatch.setenv("DSV41_LOOP_CD_VEL_SCALE", "2.0")
    cfg = LoopRuntimeConfig.from_env()
    assert cfg is not None
    assert cfg.cd_omega == 0.5
    assert cfg.cd_adaptive is True
    assert cfg.cd_damp_osc is True
    assert cfg.cd_vel_scale == 2.0

    # Fail-closed validation on negative / non-finite vel_scale
    for bad in ("-0.1", "nan", "inf"):
        monkeypatch.setenv("DSV41_LOOP_CD_VEL_SCALE", bad)
        with pytest.raises(ValueError, match="DSV41_LOOP_CD_VEL_SCALE"):
            LoopRuntimeConfig.from_env()
    monkeypatch.setenv("DSV41_LOOP_CD_VEL_SCALE", "1.0")

    # Velocity scaling + halt_probs damping
    t, hc, d = 4, 4, 32
    s_ref = torch.ones((t, hc, d), dtype=torch.bfloat16)
    s_curr = s_ref.clone()
    # Token 0: zero velocity -> omega = 0
    # Token 1: 0.25 relative velocity -> omega = 0.5 * 0.5 = 0.25 (vel_scale=2.0)
    s_curr[1] = s_ref[1] * 1.25
    # Token 2: 2.0 relative velocity -> clamped to 1.0 -> omega = 0.5
    s_curr[2] = s_ref[2] * 3.0
    # Token 3: 0.5 relative velocity -> clamped to 1.0, damped by p_halt=0.6 -> 0.5 * 0.4 = 0.2
    s_curr[3] = s_ref[3] * 1.5
    p_halt = torch.tensor([0.0, 0.0, 0.0, 0.6], dtype=torch.float32)

    omega_vec = compute_adaptive_cd_omega(
        s_curr,
        s_ref,
        0.5,
        adaptive=True,
        vel_scale=2.0,
        halt_probs=p_halt,
        damp_osc=False,
    )
    assert omega_vec is not None
    torch.testing.assert_close(
        omega_vec,
        torch.tensor([0.0, 0.25, 0.5, 0.2], dtype=torch.float32),
        atol=1e-3,
        rtol=1e-3,
    )

    # Oscillation damping (depth >= 3: s_prev2 -> s_prev -> s_curr)
    s_prev2 = torch.zeros((3, hc, d), dtype=torch.bfloat16)
    s_prev = torch.zeros((3, hc, d), dtype=torch.bfloat16)
    s_cur3 = torch.zeros((3, hc, d), dtype=torch.bfloat16)
    # Token 0: exact reversal (cos_dir = -1 -> damp = 0)
    s_prev[0, :, 0] = 1.0
    s_cur3[0, :, 0] = 0.0
    # Token 1: same direction (cos_dir = +1 -> damp = 1.0)
    s_prev[1, :, 0] = 1.0
    s_cur3[1, :, 0] = 2.0
    # Token 2: 120 deg angle (cos_dir = -0.5 -> damp = 0.5)
    s_prev[2, :, 0] = 1.0
    s_cur3[2, :, 0] = 0.5  # d_curr_0 = -0.5
    s_cur3[2, :, 1] = math.sqrt(3.0) / 2.0  # d_curr_1 = +sqrt(3)/2

    omega_osc = compute_adaptive_cd_omega(
        s_cur3,
        s_prev,
        0.4,
        adaptive=False,
        damp_osc=True,
        s_prev=s_prev,
        s_prev2=s_prev2,
    )
    assert omega_osc is not None
    torch.testing.assert_close(
        omega_osc,
        torch.tensor([0.0, 0.4, 0.2], dtype=torch.float32),
        atol=2e-2,
        rtol=2e-2,
    )

    # Verify loop_cd_fused and selective_loop_merge_cd with omega_vec match per-token loop_cd
    g = torch.Generator().manual_seed(7501)
    sc = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    sr = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    sf = torch.randn((t, hc, d), generator=g, dtype=torch.bfloat16)
    pre_c = torch.randn((t, hc), generator=g, dtype=torch.float32)
    pre_f = torch.randn((t, hc), generator=g, dtype=torch.float32)
    run_p1 = torch.tensor([True, False, True, True], dtype=torch.bool)

    cd_vec_out = loop_cd_fused(sc, sr, 0.5, omega_vec=omega_vec, use_tilelang=False)
    cd_ref_out = loop_cd(sc, sr, 0.5, omega_vec=omega_vec)
    assert torch.equal(cd_vec_out, cd_ref_out)
    for ti in range(t):
        expected_ti = loop_cd(sc[ti : ti + 1], sr[ti : ti + 1], float(omega_vec[ti]))
        torch.testing.assert_close(cd_vec_out[ti : ti + 1], expected_ti, atol=1e-3, rtol=1e-3)

    merged_h, merged_pre = selective_loop_merge_cd(
        sc,
        sf,
        sr,
        pre_c,
        pre_f,
        run_p1,
        omega=0.5,
        omega_vec=omega_vec,
        use_tilelang=False,
    )
    assert merged_pre is not None
    assert torch.equal(merged_h[run_p1], cd_vec_out[run_p1])
    assert torch.equal(merged_h[~run_p1], sf[~run_p1])
    assert torch.equal(merged_pre[run_p1], pre_c[run_p1])
    assert torch.equal(merged_pre[~run_p1], pre_f[~run_p1])

    # compute_halt_probs matches HaltProbeWeights sigmoid output
    hw = HaltProbeWeights(
        proj_w=torch.randn((d, 1), generator=g, dtype=torch.float32) * 0.1,
        proj_b=torch.tensor([0.2], dtype=torch.float32),
    )
    hp = compute_halt_probs(sf, hw)
    assert hp.shape == (t,) and hp.dtype == torch.float32
    assert bool(((hp >= 0.0) & (hp <= 1.0)).all())


def test_r5a_v1_leaves_r6_v2_fields_absent_and_zero_overhead(tmp_path: Path):
    r5a_dir = Path("experiments/2026-12-01-dsv41-loop/adapters/r5a-000300")
    if r5a_dir.is_dir():
        bundle = load_loop_bundle(r5a_dir)
    else:
        bundle_dir = _write_synthetic_v2_bundle(
            tmp_path / "v1_compat",
            fmt="sushi-dsv41-loop-v1",
            entry_gate_mode="tanh",
            hidden=64,
            hc_mult=4,
            core=(2, 4),
            coda=(4, 5),
            passes=2,
        )
        bundle = load_loop_bundle(bundle_dir)

    assert bundle.entry_swiglu is False
    assert bundle.entry_ortho_inj is False
    for ew in bundle.entries.values():
        assert ew.a_up is None
        assert ew.ortho_inj is False
    for ll in (*bundle.core_lora.values(), *bundle.coda_lora.values()):
        assert ll.site_b_by_pass is None
        assert ll.site_sigma is None
        assert ll.site_sigma_by_pass is None
        assert ll.loop_mlp is None
        assert ll.q_temp_by_pass is None
        assert ll.layerscale_by_pass is None


def test_tilelang_calls_bora_argument_order(monkeypatch, tmp_path: Path):
    """Regression: LoopState.tilelang_calls passes (b_in, in_blk, b_out, out_blk, r) to BoRA helpers."""
    from spark_ds41.tilelang import loop as tl_loop

    hidden, q_dim, kv_dim, wo_dim, shexp_inter, r, b_blocks = 512, 128, 64, 512, 256, 28, 4
    n_groups, heads_per_group, head_dim = 4, 2, 16  # 4 * 2 * 16 = 128
    g = torch.Generator().manual_seed(7601)

    bundle_dir = _write_synthetic_v2_bundle(
        tmp_path / "bora_prepare_order",
        fmt="sushi-dsv41-loop-v2",
        hidden=hidden,
        hc_mult=4,
        core=(2, 3),
        coda=(3, 4),
        passes=2,
    )
    from safetensors.torch import load_file as load_st

    core_st = bundle_dir / "core" / "adapter.safetensors"
    tensors = dict(load_st(str(core_st)))
    for prefix, k_dim, n_dim in (
        ("blocks.2.attn.linears.wq_a", hidden, q_dim),
        ("blocks.2.attn.linears.wkv", hidden, kv_dim),
        ("blocks.2.attn.linears.wq_b", q_dim, n_groups * heads_per_group * head_dim),
        ("blocks.2.attn.linears.wo_b", wo_dim, hidden),
        ("blocks.2.ffn.shared_experts.w2", shexp_inter, hidden),
    ):
        tensors.pop(f"{prefix}.lora_a", None)
        tensors.pop(f"{prefix}.lora_b", None)
        tensors[f"{prefix}.lora_a"] = torch.randn((k_dim, r), generator=g, dtype=torch.float32) * 0.05
        tensors[f"{prefix}.p1.lora_b"] = torch.randn((r, n_dim), generator=g, dtype=torch.float32) * 0.05
        tensors[f"{prefix}.p1.bora_sigma"] = torch.randn((b_blocks, b_blocks, r), generator=g, dtype=torch.float32) * 0.1
    save_safetensors(tensors, str(core_st))
    meta_path = bundle_dir / "loop.json"
    meta = json.loads(meta_path.read_text())
    meta["adapters"]["core"]["adapter_sha256"] = hashlib.sha256(core_st.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta))

    bundle = load_loop_bundle(bundle_dir)
    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=2,
        zero=False,
        cd_omega=0.0,
        cd_ref="prev",
        anchor_only=False,
        use_tilelang=True,
    )
    state = LoopState(cfg, bundle)
    tp_size = 4
    sh = ShardedLayerLoRA(
        bundle.core_lora[2],
        scale=2.0,
        tp_rank=0,
        tp_size=tp_size,
        local_groups=1,
        padded_local_groups=1,
        heads_per_group=heads_per_group,
        head_dim=head_dim,
        o_lora_rank=wo_dim // n_groups,
        shexp_local_inter=shexp_inter // tp_size,
        device=torch.device("cpu"),
    )
    fake_model = SimpleNamespace(
        start_layer=0,
        end_layer=4,
        layers=[
            SimpleNamespace(attn=SimpleNamespace(_dsv41_lora=sh if lid == 2 else None))
            for lid in range(4)
        ],
    )

    recorded_bf16: list[tuple] = []
    recorded_mxfp8: list[tuple] = []

    def _rec_bf16(b_in, in_blk, b_out, out_blk, rank, **kwargs):
        recorded_bf16.append((b_in, in_blk, b_out, out_blk, rank, kwargs["out_dtype"], kwargs["has_mask"]))
        return [("bora_bf16", b_in, in_blk, b_out, out_blk, rank)]

    def _rec_mxfp8(b_in, in_blk, b_out, out_blk, rank, **kwargs):
        recorded_mxfp8.append((b_in, in_blk, b_out, out_blk, rank, kwargs["out_dtype"], kwargs["has_mask"]))
        return [("bora_mxfp8", b_in, in_blk, b_out, out_blk, rank)]

    monkeypatch.setattr(tl_loop, "is_tilelang_available", lambda: True)
    monkeypatch.setattr(tl_loop, "entry_calls", lambda *a, **kw: [])
    monkeypatch.setattr(tl_loop, "lora_add_calls", lambda *a, **kw: [])
    monkeypatch.setattr(tl_loop, "lora_mxfp8_add_calls", lambda *a, **kw: [])
    monkeypatch.setattr(tl_loop, "bora_add_calls", _rec_bf16)
    monkeypatch.setattr(tl_loop, "bora_mxfp8_add_calls", _rec_mxfp8)

    state.tilelang_calls(fake_model)

    # wq_a (replicated): k=512, n=128, b_in=4, b_out=4 -> (4, 128, 4, 32, 28)
    assert (4, 128, 4, 32, 28, torch.bfloat16, False) in recorded_bf16
    assert (4, 128, 4, 32, 28, torch.bfloat16, False) in recorded_mxfp8
    # wkv (replicated): k=512, n=64, b_in=4, b_out=4 -> (4, 128, 4, 16, 28)
    assert (4, 128, 4, 16, 28, torch.bfloat16, False) in recorded_bf16
    assert (4, 128, 4, 16, 28, torch.bfloat16, False) in recorded_mxfp8
    # wq_b (column-parallel TP=4): k=128, local_n=32, b_in=4, b_out=1 -> (4, 32, 1, 32, 28)
    assert (4, 32, 1, 32, 28, torch.bfloat16, False) in recorded_bf16
    # wo_b (row-parallel TP=4, MXFP8): local_k=128, n=512, b_in=1, b_out=4 -> (1, 128, 4, 128, 28)
    assert (1, 128, 4, 128, 28, torch.bfloat16, False) in recorded_mxfp8
    # w2 (row-parallel TP=4, BF16 + MXFP8): local_k=64, n=512, b_in=1, b_out=4 -> (1, 64, 4, 128, 28)
    assert (1, 64, 4, 128, 28, torch.bfloat16, False) in recorded_bf16
    assert (1, 64, 4, 128, 28, torch.bfloat16, False) in recorded_mxfp8


def test_router_lora_gate_declares_splitk_reduce():
    """Regression: TileLangGateRouter with router_lora needs gate.tilelang_reduce for decode rows."""
    from spark_ds41.tilelang import linear as tl_linear

    fake_router_no_lora = SimpleNamespace(
        max_rows=512, _dsv41_router_lora=None, _gates_every_row=lambda: True
    )
    gate_no_lora = SimpleNamespace(
        weight=torch.empty((384, 5120), dtype=torch.bfloat16),
        out_dtype=torch.float32,
        tilelang_router=fake_router_no_lora,
    )
    k_no_lora = tl_linear._bf16_kernels(gate_no_lora)
    assert "partials" in k_no_lora
    assert "reduce" not in k_no_lora

    fake_router_with_lora = SimpleNamespace(
        max_rows=512, _dsv41_router_lora=object(), _gates_every_row=lambda: True
    )
    gate_with_lora = SimpleNamespace(
        weight=torch.empty((384, 5120), dtype=torch.bfloat16),
        out_dtype=torch.float32,
        tilelang_router=fake_router_with_lora,
    )
    k_with_lora = tl_linear._bf16_kernels(gate_with_lora)
    assert "partials" in k_with_lora
    assert "reduce" in k_with_lora
