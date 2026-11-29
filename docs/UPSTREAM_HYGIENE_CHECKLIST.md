# Code Hygiene, Dead-Code Pruning & Upstream Readiness Checklist (`sgl-project/sglang`)

> Long-form working notes from the measurement campaign. [README.md](../README.md) is the corrected summary; where wording differs, the README is right.

**Audited Codebase:** `<SGLANG_REPO>` (`release/v0.5.23` base `297e54fd10`)
- primary Competition Cut: **`v5.1_champion` (`cb11b59f5c`)** (`patches/champion_readable.diff`, `132` files, `+28,771 / -1,011` LOC, `1,472,853 B`, `sha16=54a30a0356cb086b`, `0` static hygiene errors).
- Distilled `<= 3,000 LOC` Upgrade PR: **`delivery/cut_b1_dual_under3k` (`cc6f289d9c`)** on `g1_n4_clean` (`patches/headline_pr_under3k_loc.diff`, `57` files, `+2,992 / -721` LOC, `292,143 B` uncompacted / `176,604 B` compacted `<= 400,000 B`, `sha16=ed272f3aa167d8f0`, `0` errors, `test_mmap_allocator.py`-compatible — **LIVE 8×H200 VERIFIED (`cut_b1_hic216`)**: Warm OKC **`4.094×`** with HiCache 216 [`0` TTFT viol], `u=48` `289.5 s` screen **`14,012.0 tok/s/GPU`** [`ITL 10.75 ms`, `TTFT 1.197 s`, `425 ok / 0 err`, peak `127,404 MiB <= 127,466` AX; `mfs=0.76` for OKC cap margin], **7/7 KL PASS** [`max_dec_kl = 0.01128`, `prefix_agreement_mean = 0.3884 < 0.85`, Suite B 3/3, C 196K `7.66 s`, D 4/4, `39.06M` host KV, `0` retracts], and live eviction ablation `136.84 s` rank 0 [`1,090.43 s` 8-rank sum / `565` ops/rank] vs `v5.2` `54.06 s` 8-rank sum [`6.76 s/rank`]).
- Proven `c48` / `FUSED_AG_PRE_NORM=1` / Rust-WB Follow-Up: **`v5.2_champion` (`f27bc0ea91`)** (`patches/optional_v52_c48_boost.patch`, `30,882 B`, 6 `.py` files, `0` CUDA recompiles — **`u=48` `28,368.2 tok/s/GPU`, `TTFT_p90 = 3.995 s`, Rust `PROACTIVE_WB=1` `eviction_dur_s = 54.06 s` (`6.76 s/rank`) vs `63.74 s` (`7.97 s/rank`) (`-15.2%`; `receipts/live_v52_champion_hic216_analysis_after_c48.json`), `FUSED_AG_PRE_NORM=1` 7/7 KL PASS (`pre_kl = 0.0`, `dec_kl_mean = 0.0076`, `max = 0.0133 << 0.035`, `top1 = 97.7%`; free-rollout `prefix_agreement = 0.310 < 0.85`; `196K exact_vs_base = True`, cached TTFT `78.88 ms` `nohic` / `240.51 ms` `hic216`), peak `126,624 MiB`**; Boot A `hi=4096` OKC `4.351×` confirms `v5.1` `hi=6144` stays primary).

---

## 1. Exact `~4,200 LOC` Upstream `main` Dead-Code Pruning Checklist

`v5.1_champion` carries A/B fallback paths for zero-rebuild `v0.5.23` bisection. Before opening upstream PRs on `sgl-project/sglang` `main`, prune **`~4,200 LOC`** cleanly:

- [ ] **PRUNE `shard_topp` v1 legacy two-pass + Stage-4A radix (`-1,713 LOC` in `shard_topp.py`):** Ship single-path 1-pass certified `SHARD_TOPP` v2 (`25/25` PASS, `1.53×–2.80×` vs v1, `0.0` AR residual across 100 steps on K1 Phase 10).
- [ ] **PRUNE / DEFER opt-in speculative modules (`-970 LOC` across `dflash_slot_prompt_lookup.py`, `slot_prompt_lookup.py`, `stochastic_dflash_boost`, `SGLANG_MUSE_NONGREEDY_LOOKUP`):** Default `False` in `environ.py` (opt-in enabled in `v5.1` launch via `SGLANG_MUSE_SLOT_PROMPT_LOOKUP=1` and `SGLANG_MUSE_STOCHASTIC_PROPOSAL_CALIB=1`), deferred/pruned as opt-in follow-up PRs on upstream `main`; revisit `stochastic_dflash_boost_v2` (`5.1 us`, `TVD==0`, K1 Phase 11B) as an independent follow-up PR 5B after 8×H200 A/B.
- [ ] **PRUNE `staged_load_back.cuh` + H2D staging wrappers (`-830 LOC` core / `-1,022 LOC` total across `staged_load_back.cuh`, `l2_transfer.py`, `hicache.py`):** Replace with K1 Phase 11A-proven **`layer_first` + SGLang's native `hicache_tma(bq=4)`** (`51.18–51.29 GB/s` H2D on 4 SMs, `0 MiB` staging VRAM, `8/8` byte-exact on 2 MiB THP), while keeping `staged_write_back.cuh` (`53.1 GB/s`) for fragmented D2H. *(Honest disclosure: `v5.1_champion` still ships `staged_load_back.cuh` on `page_first`.)*
- [ ] **PRUNE Python-tree-only proactive WB (`-290 LOC` in `unified_radix_cache.py` / `unified_tree_core.py`):** Guarded off (inactive) on `RustUnifiedTreeCore` in `v5.1`; replace with Rust `batch_wb` restart (`v5.2_champion`) on `main`.
- [ ] **PRUNE temporary `#else` A/B scaffolding & dead `SGLANG_MUSE_DECODE_GEMM_SINGLE=0` hook (`~-400 LOC`).**
- [ ] **Already excluded / never shipped in `v5.1`:** `R6_SCALE6` (`-5.6%..-8.1%` K1), `02_r6_verify_epilogue_combine` (`-1.0%..-7.8%` K1), `02_r6_verify_sm90_microopt` v1 (`-0.5%..-9.1%` K1), `04_comm_norm_sm90_microopt` (`R2` non-lossless + deadlock), `_qk_norm_store_tiles_kernel` (`-138L`, pruned in `48ebbd0ae1`), `_is_cold_prefill_burst()` (deleted in `5a9b8d6996`).

---

## 2. Environment-Variable Consolidation (`58+` Dev Knobs -> `<= 12` Clean Model-Agnostic Upstream Knobs)

Direct scanning of `297e54fd10..v5.1` shows **58+ `SGLANG_*` dev/A-B toggles** (with **`0` raw `os.environ.get("SGLANG_...")` bypasses**). Before upstreaming to `main`:
1. **Delete ~46 temporary A/B & superseded toggles:** `SGLANG_HICACHE_STAGED_H2D`, `SGLANG_HICACHE_H2D_STAGING_MB`, `SGLANG_MUSE_NONGREEDY_LOOKUP`, `SGLANG_MUSE_DECODE_GEMM_SINGLE`, `SGLANG_MUSE_DECODE_GEMM_EXTEND`, `SGLANG_MUSE_ATTN_MICROOPT`, `SGLANG_MUSE_R6_VERIFY_MICROOPT`, `SGLANG_MUSE_FUSED_AG_PRE_NORM`, `SGLANG_MUSE_PAIRED_DECODE_GEMM`, `SGLANG_MUSE_JIT_RMSNORM`, `SGLANG_MUSE_DFLASH_PREWARM_KV_MAT`, `SGLANG_MUSE_REUSE_FULL_CAPTURE_BUF`, `SGLANG_MUSE_FA3_SHARED_SWA_PLAN`, `SGLANG_HICACHE_DUAL_WB`, `SGLANG_MUSE_SHARD_TOPP_FAST`, `SGLANG_MUSE_SHARD_TOPP_SYMM_MEM`, `SGLANG_SWA_RETAIN_FIRST_CHUNK`, `SGLANG_MUSE_SLOT_PROMPT_LOOKUP*`, `SGLANG_MUSE_STOCHASTIC_PROPOSAL_CALIB`, `SGLANG_MUSE_RIDER_MAX_EXTEND_TOKENS` (once Blueprint A rider-split lands), `SGLANG_AUTO_NUMA_BIND` / `SGLANG_NUMA_BIND_V2` / `SGLANG_HICACHE_HOST_NUMA_STRICT` (collapse into 1 `SGLANG_HICACHE_HOST_NUMA_BIND`), `SGLANG_MUSE_TOKEN_LOCAL_SWA_SP_MIN_TOKENS` (align with `#48947` `--layernorm-sp-min-tokens`).
2. **Keep `<= 12` clean, model-agnostic `envs.*` knobs on `main`:** `SGLANG_HICACHE_HOST_THP`, `SGLANG_HICACHE_HOST_NUMA_BIND`, `SGLANG_DFLASH_U2A_REACH_WITH_HICACHE` (`False`), `SGLANG_FA3_SPLIT_PLAN` (+ `SGLANG_FA3_DENSE_KV_MAX_MB`), `SGLANG_SPEC_SHARDED_TOPP` (+ `_MIN_ROWS=48`), `SGLANG_DFLASH_CALIBRATED_TREE`, `SGLANG_SP_TOKEN_LOCAL_SWA`, `SGLANG_ENABLE_SERVING_EXPANDABLE_SEGMENTS`, `SGLANG_ENABLE_CHAT_INCREMENTAL_ENCODE` (+ `SGLANG_PROMPT_SEGMENT_CACHE_TOKENS`), `SGLANG_SCHEDULER_SHM_RING_SYNC`, plus stock-existing `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=True` and `SGLANG_TOKENIZER_POLL_WHILE_SERVING` (strictly `tokenizer_worker_num == 1`).

---

## 3. Upstream Engineering Hygiene Checklist (Principal-Maintainer Review Items)

Every item below came directly out of our adversarial upstream-readiness and red-team audits and MUST be addressed cleanly in the upstream `main` PR series:

- [ ] **Worker-Subprocess Scoping of `OMP_NUM_THREADS=1` (`entrypoints/engine.py`):** In `v5.1`, `os.environ.setdefault("OMP_NUM_THREADS", "1")` (along with `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `CUDA_DEVICE_MAX_CONNECTIONS=16`) runs in `_set_envs_and_config`. For upstream `main`, scope `OMP/MKL/OPENBLAS=1` strictly to spawned SGLang worker subprocesses (scheduler/tokenizer/detokenizer) so embedding SGLang via Python `Engine` never silently alters an application driver's OpenMP thread count.
- [ ] **`shm_cpu_all_reduce.py` ARM64 / Non-TSO Memory Ordering:** On x86_64 TSO, `shm_cpu_all_reduce` passes cleanly; for full upstream portability on Grace-Hopper / Grace-Blackwell (ARM64/aarch64), replace Python mutex/plain-load synchronization on shared sequence words with explicit C11 `_Atomic` acquire/release memory fences (`__atomic_load_n(..., __ATOMIC_ACQUIRE)` / `__atomic_store_n(..., __ATOMIC_RELEASE)`).
- [ ] **Capability-Gated `CustomAllReduceV2` `row_bytes` Allocation (`custom_all_reduce_v2.py:278`):** Allocate the `row_bytes` pull-row symmetric plane lazily / only when a model opts into `all_reduce_rows()`, guaranteeing **`0 B` extra symmetric VRAM** on all non-row-AR models in SGLang.
- [ ] **`mmap_allocator` Compatibility With `test_mmap_allocator.py`:** Preserve full compatibility with SGLang's existing `test_mmap_allocator.py` contract (already verified on `delivery/cut_b1_dual_under3k` `cc6f289d9c`.) while enabling `MAP_PRIVATE | MAP_ANONYMOUS` + `madvise(MADV_HUGEPAGE)` + `mbind(2)` only on non-shared L2 host pools with graceful `EPERM` fallback.
- [ ] **`--shortest-prefill-age-sec` Deterministic Step-Counter Semantics:** `v5.1` converts `age_sec` to deterministic scheduler steps (`age_steps = max(1.0, age_sec * 10.0)`) so TP ranks never diverge on `time.perf_counter()`. On upstream `main`, either expose `--shortest-prefill-age-steps` directly or document the exact step conversion in CLI help so users are never surprised by the unit.
- [ ] **`load_inline` -> `sglang/kernels/jit/` (`load_jit` + `tvm_ffi`) Migration (PR 8A & PR 8B):** Extract `_CUDA_SRC` out of `attention_kernels.py` into standalone `.cuh` files under `python/sglang/kernels/jit/csrc/attention/`, move `r6_verify.cu`/`r6_moe.cu`/`stream_gemm.cu` under `python/sglang/kernels/jit/csrc/{moe,gemm}/`, replace `load_inline`/`cpp_extension_loader` & hardcoded `-gencode=sm_90a` with `load_jit` + `tvm_ffi` + `get_device_capability()`, dispatch through `FusedMoE` / `AttentionBackend` / declarative SM90 JSON pins, and eliminate module-level globals (`_registered_host_ranges`, `_workspaces`, `_covered`, `_graph_out`, `_rstream`, `TREE`).
- [ ] **Decouple Cross-Cutting State Between PRs:** Introduce frozen `SpecRiderPlan` on `ForwardBatch` (eliminating `sampling_info.riders`, `SimpleNamespace`, and in-place `batch.forward_mode = EXTEND`), add `pp_size == 1` guard on riders, pass `target_is_hybrid_swa` into `ModelConfig` (eliminating disk `get_config()` reload), expose `ModelConfig.sp_workspace_reserve_gb` (removing `_muse_spark_arch_of` from `kv_cache_configurator.py`), and remove silent `os.environ["NCCL_CUMEM_ENABLE"] = "1"` & experimental scheduler defaults from `muse_spark_hook.py`.
- [ ] **Separate `v0.5.23` Backports From `main` PRs:** Exclude all 15 already-merged `#46700..#53769` PRs when rebasing PRs 1–8B onto `main`.

---

## 4. Formatting, Static Analysis & CI Test Gate

- **Verified Clean Today on `v5.1_champion` (`cb11b59f5c`) & `delivery/cut_b1_dual_under3k` (`cc6f289d9c`):**
  - `tests/verify_package_local.py` & static patch hygiene checks: **PASS (`0` errors)**, `0` tabs, `0` Python `;`-joins, `0` `print()`, `0` `TODO`/`FIXME`, `0` secrets, `0` workload flags, **`0 B` `python/sglang/srt/model_loader/` edits**, `0` raw `SGLANG_*` `os.environ` bypasses.
- **Pre-PR Formatting Pass:** Run `ruff format` (88-col, wrapping the ~29 added lines `> 120 chars` in `schedule.py` help strings etc.), `ruff check --select=F401,F821,F823,UP037`, `isort --profile=black`, and `clang-format --style=Google` on all new/modified `.cu`/`.cuh` files (including extracted `_CUDA_SRC` in PR 8B).
- **Exact Gate Commands:**
  ```bash
  python3 tests/verify_package_local.py
  git -C <SGLANG_REPO> diff 297e54fd10..<FINAL_BRANCH> -- python/sglang/srt/model_loader/
  git -C <SGLANG_REPO> diff 297e54fd10..<FINAL_BRANCH> | \
    grep -nE '^\+.*(/data/okc|/Volumes/|/Users/|breakpoint\(|pdb\.|TODO|FIXME|kc_result|serviceaccount|os\.(environ|getenv).*SGLANG_)'
  ```
- **Upstream `test/srt/` CI Mapping:** Map `test_api_contract_bounds`, `test_mmap_allocator.py` (2 MiB THP + NUMA `mbind`), `phase11a_hicache_tma_ab` (`hicache_tma` `page_size=1/64`), `test_host_sched_overlap` (deterministic Little's-Law scheduler), `fa3_split_plan_bench` (100 shapes + FP64 ref), `test_shard_topp_gpu` (`25/25` + 100-step AR stress), `test_calibrated_tree_gpu`, `bench_moe_cg_deep`, `cross_tenant_probe`, and `test_lossless_parity_serving` directly under `test/srt/{hicache,managers,layers,speculative,e2e}/` + follow-up official OKC `compare.py`/`rescore.py` gate.
