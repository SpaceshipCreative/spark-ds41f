# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and parity tests for DeepSeek-V4.1 recurrent-depth stem looping."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file as save_safetensors
from torch import nn

from spark_ds41.model.loop import (
    ENTRY_EPS,
    LayerLoRA,
    LoopAdapterBundle,
    LoopRuntimeConfig,
    LoopState,
    ShardedLayerLoRA,
    WorkspaceEntryWeights,
    entry_apply,
    grouped_wo_a_lora_delta,
    load_loop_bundle,
    loop_cd,
    loop_state,
    lora_delta,
    set_layer_loop_state,
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _write_synthetic_sushi_bundle(
    root: Path,
    *,
    core: tuple[int, int] = (2, 4),
    coda: tuple[int, ...] = (4, 5),
    passes: int = 3,
    hidden: int = 64,
    hc_mult: int = 4,
    entry_rank: int = 8,
    lora_rank: int = 4,
    lora_scale: float = 2.0,
    q_lora_rank: int = 32,
    kv_lora_rank: int = 16,
    n_groups: int = 8,
    heads_per_group: int = 2,
    head_dim: int = 8,
    o_lora_rank: int = 8,
    shexp_inter: int = 64,
    control: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(12345)
    root.mkdir(parents=True, exist_ok=True)

    entry_tensors: dict[str, torch.Tensor] = {}
    for p in range(1, passes):
        entry_tensors[f"entry.p{p}.gs"] = (
            torch.randn((hc_mult, hidden), generator=g) * 0.2
        )
        entry_tensors[f"entry.p{p}.gm"] = (
            torch.randn((hc_mult, hidden), generator=g) * 0.1
        )
        entry_tensors[f"entry.p{p}.a"] = (
            torch.randn((2 * hidden, entry_rank), generator=g) * 0.05
        )
        entry_tensors[f"entry.p{p}.b"] = (
            torch.randn((entry_rank, hidden), generator=g) * 0.05
        )
    entry_path = root / "entry.safetensors"
    save_safetensors(entry_tensors, str(entry_path))
    entry_sha = hashlib.sha256(entry_path.read_bytes()).hexdigest()

    q_out = n_groups * heads_per_group * head_dim
    group_in = heads_per_group * head_dim
    wo_b_in = n_groups * o_lora_rank
    targets = [
        "shexp_w1",
        "shexp_w2",
        "shexp_w3",
        "wkv",
        "wo_a",
        "wo_b",
        "wq_a",
        "wq_b",
    ]

    def write_part(part_name: str, layer_ids: list[int]) -> str:
        part_dir = root / part_name
        part_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for lid in layer_ids:
            pfx = f"blocks.{lid}."

            def add_peft(sub: str, in_dim: int, out_dim: int) -> None:
                # PEFT layout: lora_A.weight is [r, in], lora_B.weight is [out, r]
                tensors[f"{pfx}{sub}.lora_A.weight"] = (
                    torch.randn((lora_rank, in_dim), generator=g) * 0.05
                )
                tensors[f"{pfx}{sub}.lora_B.weight"] = (
                    torch.randn((out_dim, lora_rank), generator=g) * 0.05
                )

            add_peft("attn.linears.wq_a", hidden, q_lora_rank)
            add_peft("attn.linears.wkv", hidden, kv_lora_rank)
            add_peft("attn.linears.wq_b", q_lora_rank, q_out)
            add_peft("attn.linears.wo_b", wo_b_in, hidden)
            add_peft("ffn.shared_experts.w1", hidden, shexp_inter)
            add_peft("ffn.shared_experts.w3", hidden, shexp_inter)
            add_peft("ffn.shared_experts.w2", shexp_inter, hidden)
            for grp in range(n_groups):
                add_peft(f"attn.linears.wo_a.g{grp}", group_in, o_lora_rank)

        st_path = part_dir / "adapter.safetensors"
        save_safetensors(tensors, str(st_path))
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
        "format": "sushi-dsv41-loop-v1",
        "core": [core[0], core[1]],
        "coda": coda_layers,
        "passes": passes,
        "entry_rank": entry_rank,
        "hidden": hidden,
        "hc_mult": hc_mult,
        "lora_rank": lora_rank,
        "lora_scale": lora_scale,
        "control": control,
        "entry_sha256": entry_sha,
        "adapters": {
            "core": {
                "layers": core_layers,
                "adapter_sha256": core_sha,
                "targets": targets,
            },
            "coda": {
                "layers": coda_layers,
                "adapter_sha256": coda_sha,
                "targets": targets,
            },
        },
    }
    (root / "loop.json").write_text(json.dumps(meta))
    return root


def test_runtime_config_env_parsing_and_fail_closed(monkeypatch):
    for key in (
        "DSV41_LOOP_DIR",
        "DSV41_LOOP_DEPTH",
        "DSV41_LOOP_ZERO",
        "DSV41_LOOP_CD_OMEGA",
        "DSV41_LOOP_CD_REF",
        "DSV41_LOOP_ANCHOR_ONLY",
        "SPARK_DS41F_LOOP_DIR",
        "SPARK_DS41F_LOOP_DEPTH",
        "SPARK_DS41F_LOOP_ZERO",
        "SPARK_DS41F_LOOP_CD_OMEGA",
        "SPARK_DS41F_LOOP_CD_REF",
        "SPARK_DS41F_LOOP_ANCHOR_ONLY",
    ):
        monkeypatch.delenv(key, raising=False)

    assert LoopRuntimeConfig.from_env() is None
    monkeypatch.setenv("DSV41_LOOP_DIR", "   ")
    monkeypatch.setenv("DSV41_LOOP_DEPTH", "1")
    assert LoopRuntimeConfig.from_env() is None

    monkeypatch.setenv("DSV41_LOOP_DIR", "/tmp/loop-a")
    monkeypatch.setenv("DSV41_LOOP_DEPTH", "2")
    monkeypatch.setenv("DSV41_LOOP_CD_OMEGA", "0.3")
    monkeypatch.setenv("DSV41_LOOP_CD_REF", "first")
    monkeypatch.setenv("DSV41_LOOP_ZERO", "true")
    monkeypatch.setenv("DSV41_LOOP_ANCHOR_ONLY", "1")
    cfg = LoopRuntimeConfig.from_env()
    assert cfg is not None
    assert cfg.loop_dir == "/tmp/loop-a"
    assert cfg.depth == 2
    assert cfg.zero is True
    assert cfg.cd_omega == pytest.approx(0.3)
    assert cfg.cd_ref == "first"
    assert cfg.anchor_only is True

    # SPARK_DS41F_LOOP_* takes precedence when both are present.
    monkeypatch.setenv("SPARK_DS41F_LOOP_DEPTH", "3")
    assert LoopRuntimeConfig.from_env().depth == 3

    monkeypatch.setenv("SPARK_DS41F_LOOP_DEPTH", "0")
    with pytest.raises(ValueError, match=">= 1"):
        LoopRuntimeConfig.from_env()

    monkeypatch.setenv("SPARK_DS41F_LOOP_DEPTH", "nan")
    with pytest.raises(ValueError, match="integer"):
        LoopRuntimeConfig.from_env()
    monkeypatch.delenv("SPARK_DS41F_LOOP_DEPTH")

    monkeypatch.setenv("DSV41_LOOP_CD_OMEGA", "inf")
    with pytest.raises(ValueError, match="finite"):
        LoopRuntimeConfig.from_env()
    monkeypatch.setenv("DSV41_LOOP_CD_OMEGA", "0.0")

    monkeypatch.setenv("DSV41_LOOP_CD_REF", "middle")
    with pytest.raises(ValueError, match="prev"):
        LoopRuntimeConfig.from_env()
    monkeypatch.setenv("DSV41_LOOP_CD_REF", "prev")

    monkeypatch.setenv("DSV41_LOOP_ZERO", "maybe")
    with pytest.raises(ValueError, match="boolean"):
        LoopRuntimeConfig.from_env()


def test_entry_apply_zero_identity_anchor_only_and_oracle():
    g = torch.Generator().manual_seed(7)
    t_tokens, hc, d, r = 5, 4, 32, 8
    anchor = torch.randn((t_tokens, hc, d), generator=g).to(torch.bfloat16)
    s = torch.randn((t_tokens, hc, d), generator=g).to(torch.bfloat16)
    a = torch.randn((2 * d, r), generator=g, dtype=torch.float32) * 0.1
    b = torch.randn((r, d), generator=g, dtype=torch.float32) * 0.1
    z_gs = torch.zeros((hc, d), dtype=torch.float32)
    z_gm = torch.zeros((hc, d), dtype=torch.float32)

    out_short = entry_apply(
        anchor, s, z_gs, z_gm, a, b, zero_short_circuit=True
    )
    out_full = entry_apply(
        anchor, s, z_gs, z_gm, a, b, zero_short_circuit=False
    )
    assert torch.equal(out_short, anchor)
    assert torch.equal(out_full, anchor)

    gs = torch.randn((hc, d), generator=g, dtype=torch.float32) * 0.3
    gm = torch.randn((hc, d), generator=g, dtype=torch.float32) * 0.2
    actual = entry_apply(anchor, s, gs, gm, a, b)

    # Independent explicit formula check
    af = anchor.float()
    sf = s.float()
    rms_af = (af.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS).sqrt()
    rms_sf = (sf.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS).sqrt()
    ns = sf / rms_sf
    na = af / rms_af
    rms_ns = (ns.pow(2).mean(dim=-1, keepdim=True) + ENTRY_EPS).sqrt()
    s_hat = ns * (rms_af / rms_ns)
    expected = (
        af + torch.tanh(gs) * (s_hat - af) + gm * ((torch.cat([ns, na], -1) @ a) @ b)
    ).to(torch.bfloat16)
    assert torch.equal(actual, expected)

    # anchor_only ignores state tensor `s` completely
    ew = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=False).anchor_only()
    s_alt = torch.randn((t_tokens, hc, d), generator=g).to(torch.bfloat16) * 10.0
    out_anc_1 = entry_apply(anchor, s, ew.gs, ew.gm, ew.a, ew.b)
    out_anc_2 = entry_apply(anchor, s_alt, ew.gs, ew.gm, ew.a, ew.b)
    assert torch.equal(out_anc_1, out_anc_2)


def test_loop_cd_rms_preservation():
    g = torch.Generator().manual_seed(19)
    final = torch.randn((6, 4, 64), generator=g).to(torch.bfloat16)
    ref = torch.randn((6, 4, 64), generator=g).to(torch.bfloat16)

    assert loop_cd(final, ref, 0.0) is final

    contrasted = loop_cd(final, ref, 0.3)
    assert contrasted.dtype == torch.bfloat16
    assert not torch.equal(contrasted, final)

    rms_final = (final.float().pow(2).mean(dim=-1) + ENTRY_EPS).sqrt()
    rms_out = (contrasted.float().pow(2).mean(dim=-1) + ENTRY_EPS).sqrt()
    torch.testing.assert_close(rms_out, rms_final, rtol=1e-2, atol=1e-2)


def test_sushi_bundle_loading_zeroing_and_sha256_tamper_rejection(tmp_path):
    bundle_dir = _write_synthetic_sushi_bundle(tmp_path / "sushi")
    bundle = load_loop_bundle(bundle_dir)
    assert bundle.core_start == 2
    assert bundle.core_end == 4
    assert bundle.passes == 3
    assert set(bundle.entries) == {1, 2}
    assert bundle.entry_for_pass(5) is bundle.entries[2]
    assert set(bundle.core_lora) == {2, 3}
    assert set(bundle.coda_lora) == {4, 5}
    for lid in (2, 3, 4, 5):
        ll = bundle.layer_lora(lid)
        assert ll is not None
        assert ll.has_attn_lora()
        assert ll.has_wo_lora()
        assert ll.has_shared_expert_lora()

    zero_bundle = load_loop_bundle(bundle_dir, zero=True)
    for ew in zero_bundle.entries.values():
        assert ew.is_zero is True
        assert torch.count_nonzero(ew.gs) == 0
        assert torch.count_nonzero(ew.gm) == 0
    for lid in (2, 3, 4, 5):
        zll = zero_bundle.layer_lora(lid)
        assert torch.count_nonzero(zll.wq_a[1]) == 0
        assert torch.count_nonzero(zll.wo_a[1]) == 0
        assert torch.count_nonzero(zll.w2[1]) == 0

    # Tamper 1 byte of core/adapter.safetensors -> must fail closed on SHA-256
    core_st = bundle_dir / "core" / "adapter.safetensors"
    raw = bytearray(core_st.read_bytes())
    raw[-1] ^= 0xFF
    core_st.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_loop_bundle(bundle_dir)


def test_real_unpacked_r5a_and_r4bp_bundles_if_present():
    repo_candidate = (
        Path(__file__).resolve().parents[5]
        / "dsv41-loop-eval"
        / "dsv41-loop-adapter-r5a-000300"
        / "adapters"
    )
    env_dir = os.environ.get("DSV41_LOOP_TEST_ADAPTERS_DIR")
    adapters_root = Path(env_dir) if env_dir else repo_candidate
    if not adapters_root.is_dir():
        pytest.skip("Unpacked loop adapters directory not present on this host")

    checked = 0
    for name in ("r5a-000300", "r4bp-000200"):
        sub = adapters_root / name
        if not (sub / "loop.json").is_file():
            continue
        b = load_loop_bundle(sub)
        assert (b.core_start, b.core_end) == (24, 36)
        assert b.passes == 3
        assert b.hidden_size == 5120
        assert b.hc_mult == 4
        assert b.entry_rank == 128
        assert b.lora_rank == 16
        assert b.lora_scale == pytest.approx(2.0)
        assert set(b.core_lora) == set(range(24, 36))
        assert set(b.coda_lora) == {36, 37, 38, 39}
        sample = b.core_lora[24]
        assert sample.wo_a[0].shape == (8, 4096, 16)
        assert sample.wo_a[1].shape == (8, 16, 1024)
        assert sample.wo_b[0].shape == (8192, 16)
        assert sample.wo_b[1].shape == (16, 5120)
        checked += 1
    assert checked >= 1


@pytest.mark.parametrize(
    ("tp_size", "trimmed"),
    [
        (1, False),
        (2, False),
        (3, False),
        (3, True),
        (4, False),
        (6, False),
        (6, True),
        (8, False),
    ],
)
def test_tp_sharding_exact_reconstruction_across_even_and_trimmed_ranks(
    tmp_path, tp_size, trimmed
):
    hidden = 64
    q_lora_rank = 32
    kv_lora_rank = 16
    n_groups = 8
    heads_per_group = 2
    head_dim = 8
    o_lora_rank = 8
    shexp_inter = 80  # intentionally not divisible by 3 or 6 -> exercises block-32 TP padding

    bundle_dir = _write_synthetic_sushi_bundle(
        tmp_path / f"tp{tp_size}_{trimmed}",
        hidden=hidden,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        head_dim=head_dim,
        o_lora_rank=o_lora_rank,
        shexp_inter=shexp_inter,
    )
    bundle = load_loop_bundle(bundle_dir)
    raw = bundle.core_lora[2]
    scale = bundle.lora_scale

    g = torch.Generator().manual_seed(101 + tp_size)
    t_rows = 4
    qr = torch.randn((t_rows, q_lora_rank), generator=g, dtype=torch.bfloat16)
    x_attn_o = torch.randn(
        (t_rows, n_groups, heads_per_group * head_dim),
        generator=g,
        dtype=torch.bfloat16,
    )
    x_ffn = torch.randn((t_rows, hidden), generator=g, dtype=torch.bfloat16)
    w_wo_a = (
        torch.randn(
            (n_groups, o_lora_rank, heads_per_group * head_dim),
            generator=g,
            dtype=torch.float32,
        )
        * 0.1
    )
    w_wo_b = (
        torch.randn(
            (hidden, n_groups * o_lora_rank), generator=g, dtype=torch.float32
        )
        * 0.1
    )
    w1_base = (
        torch.randn((shexp_inter, hidden), generator=g, dtype=torch.float32) * 0.1
    )
    w3_base = (
        torch.randn((shexp_inter, hidden), generator=g, dtype=torch.float32) * 0.1
    )
    w2_base = (
        torch.randn((hidden, shexp_inter), generator=g, dtype=torch.float32) * 0.1
    )

    # Full unsharded TP=1 references
    ref_wq_b = lora_delta(qr, raw.wq_b[0], raw.wq_b[1], scale, torch.float32)
    z_base = torch.einsum("tgi,goi->tgo", x_attn_o.float(), w_wo_a).to(torch.bfloat16)
    z_full = z_base + grouped_wo_a_lora_delta(
        x_attn_o, raw.wo_a[0], raw.wo_a[1], scale, torch.bfloat16
    )
    z_full_flat = z_full.flatten(1)
    ref_wo_out = (z_full_flat.float() @ w_wo_b.t()) + lora_delta(
        z_full_flat, raw.wo_b[0], raw.wo_b[1], scale, torch.float32
    )

    gu_base = torch.cat(
        [x_ffn.float() @ w1_base.t(), x_ffn.float() @ w3_base.t()], dim=-1
    ).to(torch.bfloat16)
    gu_full = gu_base.clone()
    gu_full[:, :shexp_inter] += lora_delta(
        x_ffn, raw.w1[0], raw.w1[1], scale, torch.bfloat16
    )
    gu_full[:, shexp_inter:] += lora_delta(
        x_ffn, raw.w3[0], raw.w3[1], scale, torch.bfloat16
    )
    act_full = (
        torch.nn.functional.silu(gu_full[:, :shexp_inter].float())
        * gu_full[:, shexp_inter:].float()
    ).to(torch.bfloat16)
    ref_shexp = (act_full.float() @ w2_base.t()) + lora_delta(
        act_full, raw.w2[0], raw.w2[1], scale, torch.float32
    )

    padded_local_groups = _cdiv(n_groups, tp_size)
    padded_groups_total = padded_local_groups * tp_size
    shexp_local_inter = _cdiv(shexp_inter // 16, tp_size) * 16
    shexp_padded_total = shexp_local_inter * tp_size

    w_wo_a_pad = torch.cat(
        [
            w_wo_a,
            w_wo_a.new_zeros(
                (padded_groups_total - n_groups, o_lora_rank, heads_per_group * head_dim)
            ),
        ],
        dim=0,
    )
    w_wo_b_pad = torch.cat(
        [
            w_wo_b,
            w_wo_b.new_zeros((hidden, (padded_groups_total - n_groups) * o_lora_rank)),
        ],
        dim=1,
    )
    x_attn_pad = torch.cat(
        [
            x_attn_o,
            x_attn_o.new_zeros(
                (t_rows, padded_groups_total - n_groups, heads_per_group * head_dim)
            ),
        ],
        dim=1,
    )
    w1_pad = torch.cat(
        [w1_base, w1_base.new_zeros((shexp_padded_total - shexp_inter, hidden))], dim=0
    )
    w3_pad = torch.cat(
        [w3_base, w3_base.new_zeros((shexp_padded_total - shexp_inter, hidden))], dim=0
    )
    w2_pad = torch.cat(
        [w2_base, w2_base.new_zeros((hidden, shexp_padded_total - shexp_inter))], dim=1
    )

    wq_b_pieces: list[torch.Tensor] = []
    wo_sum = torch.zeros_like(ref_wo_out)
    shexp_sum = torch.zeros_like(ref_shexp)

    for rank in range(tp_size):
        local_groups = (
            max(0, min(n_groups - rank * padded_local_groups, padded_local_groups))
            if trimmed
            else padded_local_groups
        )
        sh = ShardedLayerLoRA(
            raw,
            scale=scale,
            tp_rank=rank,
            tp_size=tp_size,
            local_groups=local_groups,
            padded_local_groups=padded_local_groups,
            heads_per_group=heads_per_group,
            head_dim=head_dim,
            o_lora_rank=o_lora_rank,
            shexp_local_inter=shexp_local_inter,
            device=torch.device("cpu"),
        )
        g0 = rank * padded_local_groups
        g1 = g0 + local_groups
        if local_groups > 0:
            assert sh.wq_b is not None
            wq_b_pieces.append(
                lora_delta(qr, sh.wq_b[0], sh.wq_b[1], sh.scale, torch.float32)
            )
            z_loc = torch.einsum(
                "tgi,goi->tgo", x_attn_pad[:, g0:g1].float(), w_wo_a_pad[g0:g1]
            ).to(torch.bfloat16)
            assert sh.wo_a is not None
            z_loc = z_loc + grouped_wo_a_lora_delta(
                x_attn_pad[:, g0:g1],
                sh.wo_a[0],
                sh.wo_a[1],
                sh.scale,
                torch.bfloat16,
            )
            z_loc_flat = z_loc.flatten(1)
            w_b_slice = w_wo_b_pad[:, g0 * o_lora_rank : g1 * o_lora_rank]
            assert sh.wo_b is not None
            wo_sum = (
                wo_sum
                + (z_loc_flat.float() @ w_b_slice.t())
                + lora_delta(
                    z_loc_flat, sh.wo_b[0], sh.wo_b[1], sh.scale, torch.float32
                )
            )
        else:
            assert sh.wq_b is None
            assert sh.wo_a is None
            assert sh.wo_b is None

        i0 = rank * shexp_local_inter
        i1 = i0 + shexp_local_inter
        gu_loc = torch.cat(
            [x_ffn.float() @ w1_pad[i0:i1].t(), x_ffn.float() @ w3_pad[i0:i1].t()],
            dim=-1,
        ).to(torch.bfloat16)
        gu_loc[:, :shexp_local_inter] += lora_delta(
            x_ffn, sh.w1[0], sh.w1[1], sh.scale, torch.bfloat16
        )
        gu_loc[:, shexp_local_inter:] += lora_delta(
            x_ffn, sh.w3[0], sh.w3[1], sh.scale, torch.bfloat16
        )
        act_loc = (
            torch.nn.functional.silu(gu_loc[:, :shexp_local_inter].float())
            * gu_loc[:, shexp_local_inter:].float()
        ).to(torch.bfloat16)
        shexp_sum = (
            shexp_sum
            + (act_loc.float() @ w2_pad[:, i0:i1].t())
            + lora_delta(act_loc, sh.w2[0], sh.w2[1], sh.scale, torch.float32)
        )

    wq_b_cat = torch.cat(wq_b_pieces, dim=-1)[:, : ref_wq_b.shape[1]]
    torch.testing.assert_close(wq_b_cat, ref_wq_b, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(wo_sum, ref_wo_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(shexp_sum, ref_shexp, rtol=1e-5, atol=1e-5)


def test_loop_state_geometry_validation_and_pp_stages(tmp_path):
    bundle_dir = _write_synthetic_sushi_bundle(
        tmp_path / "geom", core=(24, 36), coda=(36, 37, 38, 39), hidden=64, hc_mult=4
    )
    bundle = load_loop_bundle(bundle_dir)
    cfg = LoopRuntimeConfig(
        loop_dir=str(bundle_dir),
        depth=2,
        zero=False,
        cd_omega=0.3,
        cd_ref="prev",
        anchor_only=False,
    )
    state = LoopState(cfg, bundle)

    layers = [
        SimpleNamespace(
            attn=SimpleNamespace(is_kv_source=(i in (2, 8, 14, 20)), candidate_source_layer=20)
        )
        for i in range(40)
    ]

    # Full single-stage [0, 40)
    state.validate_model_geometry(
        num_layers=40,
        hidden_size=64,
        hc_mult=4,
        start_layer=0,
        end_layer=40,
        layers=layers,
    )
    # PP=2 stage 0 [0, 20) (prelude-only stage)
    state.validate_model_geometry(
        num_layers=40,
        hidden_size=64,
        hc_mult=4,
        start_layer=0,
        end_layer=20,
        layers=layers,
    )
    # PP=2 stage 1 [20, 40) (holds full core [24, 36) + coda)
    state.validate_model_geometry(
        num_layers=40,
        hidden_size=64,
        hc_mult=4,
        start_layer=20,
        end_layer=40,
        layers=layers,
    )

    # Splitting core [24, 36) across PP stages must raise NotImplementedError
    with pytest.raises(NotImplementedError, match="splitting loop core"):
        state.validate_model_geometry(
            num_layers=40,
            hidden_size=64,
            hc_mult=4,
            start_layer=0,
            end_layer=30,
            layers=layers,
        )
    with pytest.raises(NotImplementedError, match="splitting loop core"):
        state.validate_model_geometry(
            num_layers=40,
            hidden_size=64,
            hc_mult=4,
            start_layer=28,
            end_layer=40,
            layers=layers,
        )

    # Core layer marked as KV source must fail closed
    bad_layers = list(layers)
    bad_layers[24] = SimpleNamespace(
        attn=SimpleNamespace(is_kv_source=True, candidate_source_layer=20)
    )
    with pytest.raises(NotImplementedError, match="global KV source"):
        state.validate_model_geometry(
            num_layers=40,
            hidden_size=64,
            hc_mult=4,
            start_layer=0,
            end_layer=40,
            layers=bad_layers,
        )


def test_deepseek_v4_model_looped_forward_gate0_and_swa_isolation(
    tmp_path, monkeypatch
):
    pytest.importorskip("vllm.envs")
    from spark_ds41.model import model as native

    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)

    hidden = 16
    hc_mult = 4
    bundle_dir = _write_synthetic_sushi_bundle(
        tmp_path / "fwd_loop",
        core=(2, 4),
        coda=(4, 5),
        passes=3,
        hidden=hidden,
        hc_mult=hc_mult,
        entry_rank=4,
        lora_rank=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        n_groups=2,
        heads_per_group=1,
        head_dim=8,
        o_lora_rank=4,
        shexp_inter=16,
    )

    class _MockMix:
        def collapse(self, h, mix=None, out=None):
            res = h.mean(dim=1) if mix is None else (h * mix[:, :, None]).sum(dim=1)
            if out is not None:
                out.copy_(res)
                return out
            return res

        def post(self, x, residual, post, comb):
            return (residual.float() + x.float()[:, None, :] * 0.25).to(residual.dtype)

        def post_collapse(self, x, residual, post, comb, pre=None, out=None):
            recon = self.post(x, residual, post, comb)
            return self.collapse(recon, pre, out=out)

        def pre(self, residual, fn, scale, base, norm, pre, **previous):
            if previous.get("previous_output") is not None:
                residual = self.post(
                    previous["previous_output"],
                    residual,
                    previous.get("previous_post"),
                    previous.get("previous_comb"),
                )
            if residual.ndim == 2:
                residual = residual[:, None, :].expand(-1, hc_mult, -1).clone()
            rows = residual.shape[0]
            mix = residual.new_full((rows, hc_mult), 0.25, dtype=torch.float32)
            y = residual.mean(dim=1)
            return (
                residual,
                mix,
                torch.eye(hc_mult, dtype=torch.float32).expand(rows, hc_mult, hc_mult),
                y,
                mix,
                None,
            )

        def post_pre(self, x, residual, post, comb, fn, scale, base, norm, pre):
            return self.pre(
                self.post(x, residual, post, comb), fn, scale, base, norm, pre
            )

    class _MockLayer(nn.Module):
        forward = native.DeepseekV4DecoderLayer.forward

        def __init__(self, idx: int, num_passes: int):
            super().__init__()
            self.idx = idx
            self.engram = None
            self.hc_mult = hc_mult
            self.mhc = _MockMix()
            base_cache = SimpleNamespace(name=f"L{idx}.pass0", writes=[])
            pass_caches = [
                SimpleNamespace(name=f"L{idx}.pass{p}", writes=[])
                for p in range(1, num_passes)
            ]

            class _Attn(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.swa_cache_layer = base_cache
                    self._base_swa_cache_layer = base_cache
                    self.pass_swa_caches = pass_caches
                    self._dsv41_lora = None
                    self._dsv41_lora_active = False
                    self.is_index_source = True
                    self.is_kv_source = idx == 0
                    self.candidate_source_layer = 1
                    self.n_local_groups = 2
                    self._padded_local_groups = 2
                    self._heads_per_group = 1
                    self.n_local_heads = 2
                    self.head_dim = 8
                    self.o_lora_rank = 4

                def forward(self, positions, x, scaling):
                    self.swa_cache_layer.writes.append(x.detach().clone())
                    out = x * (1.0 + 0.05 * (idx + 1))
                    if self._dsv41_lora_active and self._dsv41_lora is not None:
                        a, b = self._dsv41_lora.wo_b
                        if torch.count_nonzero(b) > 0:
                            out = out + lora_delta(
                                x[:, : a.shape[0]], a, b, 2.0, x.dtype
                            )
                    return out

            class _FFN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.shared_experts = SimpleNamespace(
                        gate_up_proj=SimpleNamespace(output_size_per_partition=32),
                        _dsv41_lora=None,
                        _dsv41_lora_active=False,
                    )

                def forward(self, x, ids):
                    out = x * 0.5
                    shexp = self.shared_experts
                    if shexp._dsv41_lora_active and shexp._dsv41_lora is not None:
                        a, b = shexp._dsv41_lora.w2
                        if torch.count_nonzero(b) > 0:
                            out = out + lora_delta(
                                x[:, : a.shape[0]], a, b, 2.0, x.dtype
                            )
                    return out

            self.attn = _Attn()
            self.ffn = _FFN()
            for attr in (
                "hc_attn_fn_broadcast",
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_attn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
                "hc_ffn_base",
            ):
                setattr(self, attr, torch.ones(1))
            self.attn_norm = self.ffn_norm = SimpleNamespace(
                weight=torch.ones(hidden, dtype=torch.bfloat16)
            )

    def make_target(loop_obj: LoopState | None):
        inputs = (
            torch.arange(4 * hidden, dtype=torch.float32)
            .reshape(4, hidden)
            .div(hidden)
            .to(torch.bfloat16)
        )
        layers = nn.ModuleList(
            _MockLayer(
                i, loop_obj.num_passes_for_layer(i) if loop_obj is not None else 1
            )
            for i in range(6)
        )
        return SimpleNamespace(
            config=SimpleNamespace(hidden_size=hidden),
            hc_mult=hc_mult,
            rms_norm_eps=1e-6,
            embed_input_ids=lambda _: inputs.clone(),
            prefill_sp_min_rows=0,
            disk_engram=False,
            engram_hash=None,
            start_layer=0,
            end_layer=6,
            ced_decoder_start=None,
            layers=layers,
            aux_hidden_state_layers={3, 6},
            _sink_columns=None,
            _sink_column=-1,
            _graph_out=lambda index, rows: None,
            glp=None,
            loop=loop_obj,
            topk_indices_buffer=torch.zeros((4, 8), dtype=torch.int32),
            norm=lambda h: h,
        )

    ids = torch.arange(4)
    positions = torch.arange(4)

    # Stock T=1 (loop=None)
    t1_target = make_target(None)
    out_t1, aux_t1 = native.DeepseekV4Model.forward(t1_target, ids, positions, None)

    # Gate 0: T=2 with zero=True MUST equal stock T=1 bit-for-bit!
    zero_state = LoopState(
        LoopRuntimeConfig(
            loop_dir=str(bundle_dir),
            depth=2,
            zero=True,
            cd_omega=0.0,
            cd_ref="prev",
            anchor_only=False,
        ),
        load_loop_bundle(bundle_dir, zero=True),
    )
    t2z_target = make_target(zero_state)
    out_t2z, aux_t2z = native.DeepseekV4Model.forward(t2z_target, ids, positions, None)
    assert torch.equal(out_t2z, out_t1)
    assert len(aux_t2z) == len(aux_t1) == 2
    for a, b in zip(aux_t2z, aux_t1, strict=True):
        assert torch.equal(a, b)

    # Per-pass SWA cache isolation on core layers [2, 4): pass 0 wrote base, pass 1 wrote pass1
    for lid in (2, 3):
        assert len(t2z_target.layers[lid].attn._base_swa_cache_layer.writes) == 1
        assert len(t2z_target.layers[lid].attn.pass_swa_caches[0].writes) == 1
        assert (
            t2z_target.layers[lid].attn.swa_cache_layer
            is t2z_target.layers[lid].attn._base_swa_cache_layer
        )
        assert t2z_target.layers[lid].attn._dsv41_lora_active is False

    # Active T=2 + LoopCD (omega=0.3) changes output cleanly and keeps aux count == 2
    live_state = LoopState(
        LoopRuntimeConfig(
            loop_dir=str(bundle_dir),
            depth=2,
            zero=False,
            cd_omega=0.3,
            cd_ref="prev",
            anchor_only=False,
        ),
        load_loop_bundle(bundle_dir, zero=False),
    )
    t2_target = make_target(live_state)
    out_t2, aux_t2 = native.DeepseekV4Model.forward(t2_target, ids, positions, None)
    assert not torch.equal(out_t2, out_t1)
    assert len(aux_t2) == 2
