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
    paired_lora_deltas,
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
                    self._swa_caches = (base_cache, *pass_caches)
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

                def forward(
                    self,
                    positions,
                    x,
                    scaling,
                    *,
                    pass_idx: int = 0,
                    lora_active: bool = False,
                    lora_scale_mult: float = 1.0,
                    mirror_pass_idx: int | None = None,
                ):
                    self._swa_caches[pass_idx].writes.append(x.detach().clone())
                    out = x * (1.0 + 0.05 * (idx + 1))
                    if lora_active and self._dsv41_lora is not None:
                        a, b = self._dsv41_lora.wo_b
                        if torch.count_nonzero(b) > 0:
                            out = out + lora_delta(
                                x[:, : a.shape[0]],
                                a,
                                b,
                                self._dsv41_lora.scale * lora_scale_mult,
                                x.dtype,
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

                def forward(
                    self,
                    x,
                    ids,
                    *,
                    lora_active: bool = False,
                    lora_scale_mult: float = 1.0,
                    is_final_pass: bool = True,
                ):
                    out = x * 0.5
                    shexp = self.shared_experts
                    if lora_active and shexp._dsv41_lora is not None:
                        a, b = shexp._dsv41_lora.w2
                        if torch.count_nonzero(b) > 0:
                            out = out + lora_delta(
                                x[:, : a.shape[0]],
                                a,
                                b,
                                shexp._dsv41_lora.scale * lora_scale_mult,
                                x.dtype,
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

    # Late admission on a core layer must fire exactly once (final pass), never per pass.
    from spark_ds41.worker.late_admission import LayerProgress

    recorded: list[tuple[int, int]] = []

    class _FakeEvent:
        def record(self) -> None:
            recorded.append(
                (
                    len(t2_la.layers[2].attn._base_swa_cache_layer.writes),
                    len(t2_la.layers[2].attn.pass_swa_caches[0].writes),
                )
            )

        def synchronize(self) -> None:
            pass

    la_state = LoopState(
        LoopRuntimeConfig(
            loop_dir=str(bundle_dir),
            depth=2,
            zero=False,
            cd_omega=0.0,
            cd_ref="prev",
            anchor_only=False,
        ),
        load_loop_bundle(bundle_dir, zero=False),
    )
    t2_la = make_target(la_state)
    # Mark core_start's mHC as read-only for 3D pre to exercise zero-clone Pass 0.
    t2_la.layers[2].mhc.readonly_3d_pre = True
    progress = LayerProgress(t2_la, layer=2, event_factory=_FakeEvent)
    out_t2_la, _ = native.DeepseekV4Model.forward(t2_la, ids, positions, None)
    assert len(recorded) == 1
    # Layer 2 pre-hook fired at start of Pass 1 (Pass 0 done -> 1 write, Pass 1 -> 0 writes).
    assert recorded[0] == (1, 0)
    assert t2_la.layers[2].attn._dsv41_lora_active is False
    assert getattr(t2_la.layers[2], "_dsv41_skip_late_admission", False) is False
    assert getattr(t2_la.layers[3], "_dsv41_loop_next_prefetch", False) is False
    progress._handle.remove()
    assert out_t2_la.shape == out_t1.shape


def test_paired_lora_deltas_and_pow2_scale_folding(tmp_path: Path) -> None:
    bundle_dir = _write_synthetic_sushi_bundle(
        tmp_path / "pair_scale",
        hidden=16,
        q_lora_rank=8,
        n_groups=4,
        heads_per_group=1,
        head_dim=4,
        o_lora_rank=4,
        shexp_inter=16,
        lora_rank=4,
        lora_scale=2.0,
    )
    bundle = load_loop_bundle(bundle_dir)
    raw = bundle.core_lora[2]

    # Verify BF16 host tensors stay valid in lora_delta/paired_lora_deltas/ShardedLayerLoRA.
    raw_bf16 = LayerLoRA(
        wq_a=(raw.wq_a[0].to(torch.bfloat16), raw.wq_a[1].to(torch.bfloat16)),
        wkv=(raw.wkv[0].to(torch.bfloat16), raw.wkv[1].to(torch.bfloat16)),
        wq_b=(raw.wq_b[0].to(torch.bfloat16), raw.wq_b[1].to(torch.bfloat16)),
        wo_a=(raw.wo_a[0].to(torch.bfloat16), raw.wo_a[1].to(torch.bfloat16)),
        wo_b=(raw.wo_b[0].to(torch.bfloat16), raw.wo_b[1].to(torch.bfloat16)),
        w1=(raw.w1[0].to(torch.bfloat16), raw.w1[1].to(torch.bfloat16)),
        w3=(raw.w3[0].to(torch.bfloat16), raw.w3[1].to(torch.bfloat16)),
        w2=(raw.w2[0].to(torch.bfloat16), raw.w2[1].to(torch.bfloat16)),
    )

    sh_pow2 = ShardedLayerLoRA(
        raw_bf16,
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        local_groups=4,
        padded_local_groups=4,
        heads_per_group=1,
        head_dim=4,
        o_lora_rank=4,
        shexp_local_inter=16,
        device=torch.device("cpu"),
    )
    # Power-of-two scale 2.0 folds exactly into B; sh.scale becomes 1.0.
    assert sh_pow2.raw_scale == 2.0
    assert sh_pow2.scale == 1.0
    assert sh_pow2.wqa_wkv_a is not None
    assert sh_pow2.w13_a is not None
    # Paired A tensors share storage with individual views (zero extra memory).
    assert sh_pow2.wq_a[0].untyped_storage().data_ptr() == (
        sh_pow2.wqa_wkv_a.untyped_storage().data_ptr()
    )
    assert sh_pow2.wkv[0].untyped_storage().data_ptr() == (
        sh_pow2.wqa_wkv_a.untyped_storage().data_ptr()
    )
    assert sh_pow2.w1[0].untyped_storage().data_ptr() == (
        sh_pow2.w13_a.untyped_storage().data_ptr()
    )
    assert sh_pow2.w3[0].untyped_storage().data_ptr() == (
        sh_pow2.w13_a.untyped_storage().data_ptr()
    )

    g = torch.Generator().manual_seed(42)
    x = torch.randn((5, 16), generator=g, dtype=torch.bfloat16)
    dq_ref = lora_delta(x, raw_bf16.wq_a[0], raw_bf16.wq_a[1], 2.0, torch.float32)
    dkv_ref = lora_delta(x, raw_bf16.wkv[0], raw_bf16.wkv[1], 2.0, torch.float32)
    dq_pair, dkv_pair = paired_lora_deltas(
        x,
        sh_pow2.wqa_wkv_a,
        sh_pow2.wq_a[0].shape[1],
        sh_pow2.wq_a[1],
        sh_pow2.wkv[1],
        sh_pow2.scale,
        sh_pow2.scale,
        torch.float32,
    )
    assert torch.allclose(dq_pair, dq_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dkv_pair, dkv_ref, atol=1e-5, rtol=1e-5)

    # Non-power-of-two scale (1.5) must NOT fold into B.
    sh_nonpow2 = ShardedLayerLoRA(
        raw_bf16,
        scale=1.5,
        tp_rank=0,
        tp_size=1,
        local_groups=4,
        padded_local_groups=4,
        heads_per_group=1,
        head_dim=4,
        o_lora_rank=4,
        shexp_local_inter=16,
        device=torch.device("cpu"),
    )
    assert sh_nonpow2.raw_scale == 1.5
    assert sh_nonpow2.scale == 1.5
    d1_ref = lora_delta(x, raw_bf16.w1[0], raw_bf16.w1[1], 1.5, torch.float32)
    d3_ref = lora_delta(x, raw_bf16.w3[0], raw_bf16.w3[1], 1.5, torch.float32)
    d1_pair, d3_pair = paired_lora_deltas(
        x,
        sh_nonpow2.w13_a,
        sh_nonpow2.w1[0].shape[1],
        sh_nonpow2.w1[1],
        sh_nonpow2.w3[1],
        sh_nonpow2.scale,
        sh_nonpow2.scale,
        torch.float32,
    )
    assert torch.allclose(d1_pair, d1_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(d3_pair, d3_ref, atol=1e-5, rtol=1e-5)


def test_bind_weights_releases_host_tensors(tmp_path: Path) -> None:
    bundle_dir = _write_synthetic_sushi_bundle(
        tmp_path / "release_host",
        hidden=16,
        q_lora_rank=8,
        n_groups=2,
        heads_per_group=1,
        head_dim=8,
        o_lora_rank=4,
        shexp_inter=16,
        lora_rank=4,
    )
    bundle = load_loop_bundle(bundle_dir)
    state = LoopState(
        LoopRuntimeConfig(
            loop_dir=str(bundle_dir),
            depth=2,
            zero=False,
            cd_omega=0.0,
            cd_ref="prev",
            anchor_only=False,
        ),
        bundle,
    )
    assert state.has_wo_lora(2) is True
    assert state.has_shared_expert_lora(2) is True
    assert state.has_wo_lora(0) is False

    layers = []
    for _ in range(6):
        layers.append(
            SimpleNamespace(
                attn_norm=SimpleNamespace(weight=torch.ones(16, dtype=torch.bfloat16)),
                attn=SimpleNamespace(
                    n_local_groups=2,
                    _padded_local_groups=2,
                    _heads_per_group=1,
                    n_local_heads=2,
                    head_dim=8,
                    o_lora_rank=4,
                    _dsv41_lora=None,
                    _wo_projection_weights=SimpleNamespace(_dsv41_lora=None),
                ),
                ffn=SimpleNamespace(
                    shared_experts=SimpleNamespace(
                        gate_up_proj=SimpleNamespace(output_size_per_partition=32),
                        _dsv41_lora=None,
                    )
                ),
            )
        )
    fake_model = SimpleNamespace(start_layer=0, end_layer=6, layers=layers)
    state.bind_weights(fake_model)

    assert state.weights_bound is True
    assert len(state.entries) == 2
    assert layers[2].attn._dsv41_lora is not None
    assert layers[4].ffn.shared_experts._dsv41_lora is not None
    # Host copies are released after device sharding, while metadata queries stay valid.
    assert bundle.entries == {}
    assert bundle.core_lora == {}
    assert bundle.coda_lora == {}
    assert state.has_wo_lora(2) is True
    assert state.has_shared_expert_lora(4) is True


def test_load_loop_bundle_rejects_bad_entry_shapes(tmp_path: Path) -> None:
    bad_sushi = _write_synthetic_sushi_bundle(
        tmp_path / "bad_sushi", hidden=16, hc_mult=4, entry_rank=4, passes=2
    )
    # Rewrite entry.safetensors with wrong `b` shape and updated sha256.
    bad_et = {
        "entry.p1.gs": torch.zeros((4, 16), dtype=torch.float32),
        "entry.p1.gm": torch.zeros((4, 16), dtype=torch.float32),
        "entry.p1.a": torch.zeros((32, 4), dtype=torch.float32),
        "entry.p1.b": torch.zeros((4, 8), dtype=torch.float32),  # wrong D=8 != 16
    }
    entry_path = bad_sushi / "entry.safetensors"
    save_safetensors(bad_et, str(entry_path))
    meta = json.loads((bad_sushi / "loop.json").read_text())
    meta["entry_sha256"] = hashlib.sha256(entry_path.read_bytes()).hexdigest()
    (bad_sushi / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="entry p1.b shape"):
        load_loop_bundle(bad_sushi)

    # Trainer format with mismatched gm shape.
    bad_trainer = tmp_path / "bad_trainer"
    bad_trainer.mkdir()
    (bad_trainer / "loop_config.json").write_text(
        json.dumps(
            {
                "spec": {
                    "core_start": 2,
                    "core_end": 4,
                    "passes": 2,
                    "lora_mode": "stem",
                    "lora_rank": 4,
                },
                "training": {"cfg": {"scale": 2.0, "control": False}},
            }
        )
    )
    save_safetensors(
        {
            "loop.entry.p1.gs": torch.zeros((4, 16), dtype=torch.float32),
            "loop.entry.p1.gm": torch.zeros((2, 16), dtype=torch.float32),
            "loop.entry.p1.a": torch.zeros((32, 4), dtype=torch.float32),
            "loop.entry.p1.b": torch.zeros((4, 16), dtype=torch.float32),
        },
        str(bad_trainer / "loop.safetensors"),
    )
    with pytest.raises(ValueError, match="entry p1.gm shape"):
        load_loop_bundle(bad_trainer)


def test_shared_mlp_keeps_mxfp8_input_when_lora_active(monkeypatch) -> None:
    pytest.importorskip("vllm.envs")
    import contextlib

    import spark_ds41.model.moe as moe_mod

    g = torch.Generator().manual_seed(55)
    t_rows, hidden, inter, rank = 4, 16, 8, 4
    x = torch.randn((t_rows, hidden), generator=g, dtype=torch.bfloat16)
    w_gu = torch.randn((2 * inter, hidden), generator=g, dtype=torch.bfloat16) * 0.1
    w_dn = torch.randn((hidden, inter), generator=g, dtype=torch.bfloat16) * 0.1

    raw = LayerLoRA(
        w1=(
            torch.randn((hidden, rank), generator=g, dtype=torch.float32) * 0.1,
            torch.randn((rank, inter), generator=g, dtype=torch.float32) * 0.1,
        ),
        w3=(
            torch.randn((hidden, rank), generator=g, dtype=torch.float32) * 0.1,
            torch.randn((rank, inter), generator=g, dtype=torch.float32) * 0.1,
        ),
        w2=(
            torch.randn((inter, rank), generator=g, dtype=torch.float32) * 0.1,
            torch.randn((rank, hidden), generator=g, dtype=torch.float32) * 0.1,
        ),
    )
    sh = ShardedLayerLoRA(
        raw,
        scale=2.0,
        tp_rank=0,
        tp_size=1,
        local_groups=0,
        padded_local_groups=0,
        heads_per_group=1,
        head_dim=8,
        o_lora_rank=4,
        shexp_local_inter=inter,
        device=torch.device("cpu"),
    )

    events: list[str] = []
    provided_stack: list[object] = []

    def fake_cast_mxfp8(rows: torch.Tensor):
        events.append("cast_mxfp8")
        return SimpleNamespace(rows=rows)

    @contextlib.contextmanager
    def fake_provide_mxfp8(rows_obj):
        events.append("provide_mxfp8_enter")
        provided_stack.append(rows_obj)
        try:
            yield
        finally:
            provided_stack.pop()

    monkeypatch.setattr(
        moe_mod,
        "_tilelang_mxfp8_helpers",
        lambda: (fake_cast_mxfp8, fake_provide_mxfp8),
    )

    def act_bf16(gu: torch.Tensor) -> torch.Tensor:
        events.append("act_bf16")
        gate, up = gu[..., :inter].float(), gu[..., inter:].float()
        return (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)

    def act_mxfp8(gu: torch.Tensor):
        events.append("act_forward_mxfp8")
        return SimpleNamespace(rows=act_bf16(gu))

    class _DownProj:
        tilelang_mxfp8_input = True
        reduce_results = False

        def __call__(self, inp: torch.Tensor):
            # Enforce the no-workspace-race contract: down_proj must receive a provided cast!
            assert provided_stack and provided_stack[-1].rows is inp
            return torch.matmul(inp.float(), w_dn.float().t()).to(torch.bfloat16), None

    mlp = SimpleNamespace(
        gate_up_proj=lambda inp: (
            torch.matmul(inp.float(), w_gu.float().t()).to(torch.bfloat16),
            None,
        ),
        act_fn=SimpleNamespace(__call__=act_bf16, forward_mxfp8=act_mxfp8),
        down_proj=_DownProj(),
        _dsv41_lora=sh,
        _dsv41_lora_active=False,
    )
    # Make SimpleNamespace callable via a small wrapper class.
    class _Act:
        def __call__(self, gu):
            return act_bf16(gu)

        def forward_mxfp8(self, gu):
            return act_mxfp8(gu)

    mlp.act_fn = _Act()

    # Pass 0 (LoRA off): fused forward_mxfp8 -> provide_mxfp8 -> down_proj, no cast_mxfp8.
    out_p0 = moe_mod.DeepseekV4MLP.forward(mlp, x)
    assert events == ["act_forward_mxfp8", "act_bf16", "provide_mxfp8_enter"]

    # Pass 1 (LoRA on): BF16 act -> cast_mxfp8 -> provide_mxfp8 -> down_proj + w2 delta.
    events.clear()
    mlp._dsv41_lora_active = True
    out_p1 = moe_mod.DeepseekV4MLP.forward(mlp, x)
    assert events == ["act_bf16", "cast_mxfp8", "provide_mxfp8_enter"]

    # Numerical check against reference.
    gu_ref = torch.matmul(x.float(), w_gu.float().t()).to(torch.bfloat16)
    gu_ref[:, :inter] += lora_delta(x, raw.w1[0], raw.w1[1], 2.0, torch.bfloat16)
    gu_ref[:, inter:] += lora_delta(x, raw.w3[0], raw.w3[1], 2.0, torch.bfloat16)
    act_ref = (
        torch.nn.functional.silu(gu_ref[:, :inter].float()) * gu_ref[:, inter:].float()
    ).to(torch.bfloat16)
    out_ref = torch.matmul(act_ref.float(), w_dn.float().t()).to(torch.bfloat16)
    out_ref = out_ref + lora_delta(act_ref, raw.w2[0], raw.w2[1], 2.0, torch.bfloat16)
    assert torch.allclose(out_p1.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
    assert not torch.equal(out_p1, out_p0)


def test_build_l2_prefetch_dispatches_loop_next_on_non_final_pass(monkeypatch) -> None:
    pytest.importorskip("vllm.envs")
    import spark_ds41.model.model as native

    issued: list[tuple[str, int]] = []

    class _Plan:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def describe(self) -> str:
            return self.tag

    monkeypatch.setattr(native.l2_prefetch, "make_wo_plan", lambda segs, dev: _Plan("wo"))
    monkeypatch.setattr(
        native.l2_prefetch,
        "param_segments",
        lambda name, mod, attrs: [f"{name}:{getattr(mod, 'tag', 'x')}"],
    )
    monkeypatch.setattr(
        native.l2_prefetch,
        "linear_segments",
        lambda name, mod: [f"{name}:{getattr(mod, 'tag', 'x')}"],
    )
    monkeypatch.setattr(
        native.l2_prefetch,
        "make_plan",
        lambda segs, budget, dev: _Plan(segs[0]),
    )
    monkeypatch.setattr(
        native.l2_prefetch,
        "issue",
        lambda plan, n: issued.append((plan.tag, n)),
    )

    def make_layer(tag: str):
        return SimpleNamespace(
            tag=tag,
            hc_attn_fn=torch.ones(1),
            attn_norm=SimpleNamespace(tag=tag, weight=torch.ones(1)),
            ffn_norm=SimpleNamespace(tag=tag, weight=torch.ones(1)),
            engram=None,
            attn=SimpleNamespace(
                _wo_projection_weights=SimpleNamespace(l2_segments=lambda: ["wo"]),
                fused_wqa_wkv=SimpleNamespace(tag=tag),
                wq_b=SimpleNamespace(tag=tag),
                indexer=None,
                compressor=None,
                _l2pf_wo=None,
                _l2pf_comp=None,
                _l2pf_ffn=None,
            ),
            ffn=SimpleNamespace(
                gate=SimpleNamespace(tag=tag),
                shared_experts=None,
                experts=SimpleNamespace(),
            ),
        )

    l35 = make_layer("L35")
    l36 = make_layer("L36")
    l24 = make_layer("L24")
    summary = native.DeepseekV4DecoderLayer.build_l2_prefetch(l35, l36, loop_nxt=l24)
    assert "LOOP_NEXT mhc:L24" in summary

    hook = l35.ffn.experts._l2_prefetch_pre_reduce_hook
    l35._dsv41_loop_next_prefetch = True
    hook(16)
    l35._dsv41_loop_next_prefetch = False
    hook(16)
    assert issued == [("mhc:L24", 16), ("mhc:L36", 16)]


def test_wo_can_project_sp_false_when_lora_active() -> None:
    try:
        from spark_ds41.tilelang.wo import TileLangWOProjection
    except ImportError:
        pytest.skip("tilelang not installed on host")
    sp_rows = SimpleNamespace(world_size=4, rank=0)
    fake = SimpleNamespace(
        sp_shards=(object(), object(), object(), object()),
        _dsv41_lora_active=False,
    )
    assert TileLangWOProjection.can_project_sp(fake, sp_rows) is True
    fake._dsv41_lora_active = True
    assert TileLangWOProjection.can_project_sp(fake, sp_rows) is False


def test_silu_clamp_also_bf16_declares_both_kernels_and_warms_casts(
    monkeypatch,
) -> None:
    try:
        import spark_ds41.tilelang.activation as act_mod
        import spark_ds41.tilelang.linear as linear_mod
        import spark_ds41.tilelang.prepare as prepare_mod
    except ImportError:
        pytest.skip("tilelang not installed on host")

    declared: list[tuple[list, object, object]] = []
    warmed: list[int] = []

    monkeypatch.setattr(
        prepare_mod,
        "declare",
        lambda calls, bind=None, warm=None: declared.append((calls(), bind, warm)),
    )
    monkeypatch.setattr(linear_mod, "_warm_casts", lambda w: warmed.append(w))

    act = act_mod.SiluAndMulClampFP32(7.0, width=576, mxfp8_output=True, also_bf16=True)
    act.declare_kernels()
    assert len(declared) == 1
    calls, _bind, warm = declared[0]
    fns = [c[0] for c in calls]
    assert act_mod.swiglu_clamp_cast_kernel in fns
    assert act_mod.swiglu_clamp_kernel in fns
    assert callable(warm)
    warm()
    assert warmed == [576]
