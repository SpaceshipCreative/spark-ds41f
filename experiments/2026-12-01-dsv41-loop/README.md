# Recurrent-Depth Stem Loop (`R5-A@300` + `LoopCD-Hidden`) on `candidate-78`

## Goal and Variable

Evaluate native recurrent-depth stem looping and `LoopCD-Hidden` contrast inside
`packages/spark_ds41` on top of the canonical `vllm-project/vllm` (`de7cf7f8cb5d`)
`candidate-78` runtime stack (`fbe3a283`).

- **Base commit**: `fbe3a283` (`origin/candidate-78`)
- **Branch**: `dsv41-loop`
- **Single variable**: native recurrent-depth execution over core decoder layers
  `[24, 36)` with `WorkspaceEntry` stream blending, dedicated per-pass 128-token
  SWA KV caches, 8-site stem LoRA (`wq_a`, `wkv`, `wq_b`, grouped `wo_a`, `wo_b`,
  and `shared_experts` `w1`, `w3`, `w2`) on `L24–39`, and `LoopCD-Hidden`
  (`omega = 0.3`, `ref = prev`) before coda `L36–39`.
- **Default-off invariant**: when `DSV41_LOOP_DIR` (`SPARK_DS41F_LOOP_DIR`) is
  unset or `DSV41_LOOP_DEPTH=1` (with `control=false`), no extra SWA caches or
  LoRA buffers are allocated and `DeepseekV4Model.forward` runs its unmodified
  code path.

## Implementation Summary

- `packages/spark_ds41/spark_ds41/model/loop.py`:
  - `LoopRuntimeConfig.from_env()` (`DSV41_LOOP_*` and `SPARK_DS41F_LOOP_*`),
  - fail-closed `sushi-dsv41-loop-v1` / trainer bundle loader verifying
    streaming `entry_sha256` and `core` / `coda` `adapter_sha256` plus entry
    tensor shapes,
  - FP32 `entry_apply`, `loop_cd`, `lora_delta`, `paired_lora_deltas`, and
    `grouped_wo_a_lora_delta`,
  - `ShardedLayerLoRA` supporting both even TP group splits (`TP=1, 2, 4, 8`) and
    asymmetric trimmed group splits (`TP=3` rank 2 `[6:8]`, `TP=6` zero-group
    trailing ranks), pairing `wq_a`/`wkv` and `w1`/`w3` `A` projections, exact
    power-of-two scale pre-folding into `B`, and releasing host tensors after
    device binding.
- `packages/spark_ds41/spark_ds41/tilelang/wo.py`:
  - declares `fp8w_bf16_gemm` + `splitk_reduce` (`forward_bf16`) and warms
    `per_token_cast` on `wo_b` when `has_lora=True`, keeping the 4-shard FP32
    accumulation order identical to `fp8w_bf16_gemm_cast` / `splitk_reduce_cast`,
  - disables `can_project_sp` whenever WO LoRA is active.
- `packages/spark_ds41/spark_ds41/model/attention.py` and `tilelang/attention.py`:
  - registers `swa_cache.pass{1..T-1}` `_Cache` modules on core layers `[24, 36)`
    and passes the active `swa_cache_layer` explicitly into `_front` and across
    `@eager_break_during_capture` boundaries (`_cache_context_kv`, `forward_mqa`),
  - applies fused `wq_a`/`wkv` deltas in-place before `_front` and `wq_b` delta
    in-place before RoPE.
- `packages/spark_ds41/spark_ds41/tilelang/activation.py`, `model/moe.py`,
  `model/model.py`, and `worker/late_admission.py`:
  - keeps `shared_mxfp8=True` (`down_proj.tilelang_mxfp8_input=True`) on adapted
    layers so `shared_experts` on `aux_stream` never borrows vLLM's shared
    workspace concurrently with routed MoE on `main_stream`; declares both fused
    and BF16 SwiGLU kernels plus `per_token_cast` warmup so Pass 0 runs fused
    `forward_mxfp8` while adapted passes materialize BF16 `act` for `w2` LoRA
    and hand `cast_mxfp8(act)` via `provide_mxfp8`,
  - suppresses `mhc.pre(..., write_bf16=False)` when attention LoRA is active,
  - runs prelude `[0, 24)` -> `T` core passes `[24, 36)` -> `LoopCD-Hidden` ->
    coda `[36, 40)` while skipping redundant `anchor_h.clone()` under read-only
    `TileKernelsMHC.pre`, firing `LayerProgress` late admission and
    `aux_hidden_states` capture only on the final pass, and prefetching `L24`
    from `L35`'s pre-reduce L2 prefetch hook on non-final loop-back passes.

## Bundled Adapter (`R5-A@300`)

The `r5a-000300` adapter from
`jasontitus/dsv41-loop-eval` release `v0.2.0-r5a300`
(`dsv41-loop-adapter-r5a-000300.tar.gz`,
`sha256:fee1fed0988a1420580e1843502cda97c3aafb900ecdf8b112c63f6b73c0c40c`) is
bundled directly in
`experiments/2026-12-01-dsv41-loop/adapters/r5a-000300/`:

- `entry.safetensors` (`sha256:70ff56c95a45de6434b079bccc87eb3eee0c307b599d73e5568a344af8b8a4fe`)
- `core/adapter.safetensors` (`sha256:5118b7375c766ea66c1459e105b52d486d4a52c4a925fbeded68e8373ebd2c45`)
- `coda/adapter.safetensors` (`sha256:7515059ce1c5923f16a37031cbb6488cbe87f327d5e52e0aa511cdb697db539c`)

Every profile under `experiments/2026-12-01-dsv41-loop/` mounts
`{checkout}/experiments/2026-12-01-dsv41-loop/adapters` read-only at
`/opt/spark-ds41f/loop-adapters` and sets
`DSV41_LOOP_DIR=/opt/spark-ds41f/loop-adapters/r5a-000300`. Running
`bin/spark cluster sync --apply` distributes the exact verified adapter files
with the Git checkout—no manual `rsync` to Spark nodes is required.

## Path A: Build Dedicated Image (`spark-ds41f:candidate-78-loop`) on a DGX Spark

Always verify `~/spark-hold.json` on `dgx1` and coordinate cluster windows per
`AGENTS.md` before starting or stopping any rank.

```bash
# On the build Spark (after publishing branch dsv41-loop):
bin/spark --cluster-config experiments/2026-12-01-dsv41-loop/tp4.json doctor
bin/spark --cluster-config experiments/2026-12-01-dsv41-loop/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-01-dsv41-loop/tp4.json build check
bin/spark --cluster-config experiments/2026-12-01-dsv41-loop/tp4.json build image --apply

# Sync commit + image to all configured nodes (plan first, then --apply):
bin/spark --cluster-config experiments/2026-12-01-dsv41-loop/tp4.json cluster sync
bin/spark --cluster-config experiments/2026-12-01-dsv41-loop/tp4.json cluster sync --apply
```

For `tp3-triangle`, substitute `tp3.json`, `tp3-t2-zero.json`, and
`tp3-r5a-t2-cd.json`.

## Path B: Zero-Rebuild Screening Overlay on `spark-ds41f:candidate-78`

If `spark-ds41f:candidate-78` is already present on the nodes, the
`*-c78-overlay-*.json` profiles mount `{checkout}/packages/spark_ds41` read-only
at `/opt/spark-ds41f/candidate/spark_ds41` ahead of `site-packages` while keeping
`/opt/spark-ds41f/candidate/vllm` and `/opt/spark-ds41f/native` intact:

- `experiments/2026-12-01-dsv41-loop/tp4-c78-overlay-t2-zero.json`
- `experiments/2026-12-01-dsv41-loop/tp4-c78-overlay-r5a-t2-cd.json`
- `experiments/2026-12-01-dsv41-loop/tp3-c78-overlay-r5a-t2-cd.json`

## Gate 0 and Evaluation Protocol

1. **Gate 0 (`T=2` zeroed == `T=1` stock)**:
   - Compare greedy (`temperature=0`, fixed prompt) output tokens on
     `tp4.json` (`T=1`) vs `tp4-t2-zero.json` (`T=2`, `DSV41_LOOP_ZERO=1`), or
     `tp3.json` vs `tp3-t2-zero.json`. Output token IDs must match identically.
2. **Throughput & latency check (`bin/spark bench`)**:
   - Measure `tp4-r5a-t2-cd.json` (or `tp3-r5a-t2-cd.json`) across two boots for
     prefill/decode throughput and DSpark acceptance rate vs `candidate-78`.
3. **LiveCodeBench v6 quality evaluation**:
   - Unpack `dsv41-loop-friend-eval-kit.tar.gz` so `bench_data/problems_lcb60_plus.jsonl`
     is available, then run `smoke4` followed by `all33`:

```bash
./experiments/2026-12-01-dsv41-loop/run_lcb_eval.sh \
  --server http://<head-ip>:8000 \
  --arm r5a-t2-cd \
  --split smoke4

./experiments/2026-12-01-dsv41-loop/run_lcb_eval.sh \
  --server http://<head-ip>:8000 \
  --arm r5a-t2-cd \
  --split all33
```

## Credits & Provenance

- **Recurrent-depth loop adapter (`R5-A@300`), `WorkspaceEntry`, `LoopCD-Hidden`
  reference implementation, and LiveCodeBench evaluation kit:** **Jason Titus**
  — [jasontitus/dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval)
  (release [`v0.2.0-r5a300`](https://github.com/jasontitus/dsv41-loop-eval/releases/tag/v0.2.0-r5a300))
  and [jasontitus/mlx-stq-trainer](https://github.com/jasontitus/mlx-stq-trainer).
- **Upstream deployment & DGX Spark runtime:** Christopher Owen —
  [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)
  (`candidate-78`).
- **Additional upstream lineage noted in `dsv41-loop-eval`:**
  `UnstableLlama/exl3-qlora`, `turboderp-org/exllamav3`, `beamivalice/sushi`
  (PR `#280`), and LoopCD (`arXiv:2610.02185`).
