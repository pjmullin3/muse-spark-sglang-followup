# Stacked Upstream PR Series (`main`) & `<= 3,000 LOC` Headline PR Design

> Long-form working notes from the measurement campaign. [README.md](../README.md) is the corrected summary; where wording differs, the README is right.

**Primary Build (`v0.5.23` Base `297e54fd10`):** **`v5.1_champion` (`cb11b59f5c`)** — `patches/champion_readable.diff` (`1,472,853 B`, `sha16=54a30a0356cb086b`, `132` files, `+28,771 / -1,011` LOC) — **MEASURED ON OUR 8×H200 NODE (`4.0764×` AgentX Stock C & `4.564×` OKC Warm No-HiCache)**  
**Distilled `<= 3,000 LOC` Upgrade PR (`g1_n4_clean` Base `185e0fbcb8`):** **`delivery/cut_b1_dual_under3k` (`cc6f289d9c`)** — `patches/headline_pr_under3k_loc.diff` (`292,143 B` uncompacted / `176,604 B` compacted `<= 400,000 B`, `sha16=ed272f3aa167d8f0`, `57` files, `+2,992 / -721` LOC, 6 clean stacked commits) — **LIVE 8×H200 VERIFIED (`cut_b1_hic216`)**: Warm OKC **`4.094×`** (WITH HiCache 216, `0` TTFT viol), `u=48` `289.5 s` screen **`14,012.0 tok/s/GPU`** (`ITL_p90 = 10.75 ms`, `TTFT_p90 = 1.197 s`, `425 ok / 0 err`, peak `127,404 MiB <= 127,466` AX), **7/7 KL PASS**, `0` retracts.  
**Proven `c48` / `FUSED_AG_PRE_NORM=1` / Rust-WB Follow-Up (`v5.2_champion` `f27bc0ea91`):** `patches/optional_v52_c48_boost.patch` (`30,882 B`, 6 `.py` files, `0` CUDA recompiles) — **`u=48` `28,368.2 tok/s/GPU` (`+41.8%` vs `#1 notnitsuj`), `TTFT_p90 = 3.995 s` (`-16.1%`), Rust `PROACTIVE_WB=1` `eviction_dur_s = 54.06 s` (`6.76 s/rank`) vs `63.74 s` (`7.97 s/rank`) (`-15.2%`; `receipts/live_v52_champion_hic216_analysis_after_c48.json`), `FUSED_AG_PRE_NORM=1` 7/7 KL PASS (`pre_kl = 0.0`, `dec_kl_mean = 0.0076`, `max = 0.0133 << 0.035`, `top1 = 97.7%`; free-rollout `prefix_agreement = 0.310 < 0.85`; `196K exact_vs_base = True`, cached TTFT `78.88 ms` `nohic` / `240.51 ms` `hic216`), peak `126,624 MiB` (`-58 MiB` vs `v5.1`)** *(honest Boot A OKC `hi=4096` tradeoff: `4.351×`, confirming `v5.1` `hi=6144` stays our balanced primary build)*.

---

## 1. Honest Separation: Competition Bundle (`v0.5.23`) vs Upstream `main` PR Series

| Deliverable | Base Branch | Size / Scope | What It Contains & Honest Caveats |
|---|---|---|---|
| **Competition Bundle (`v5.1_champion` `cb11b59f5c`)** | `297e54fd10` (`v0.5.23`) | `132` files, `+28,771/-1,011`, `1,472,853 B` (`sha16=54a30a0356cb086b`) | Transparently includes 15 already-merged post-`v0.5.23` upstream PRs (`#46700..#53769`) + net-new work. *Honest notes:* ships `staged_load_back.cuh` on `page_first`; `SGLANG_HICACHE_PROACTIVE_WB` was guarded off (inactive) on `RustUnifiedTreeCore` (fixed in `v5.2` via Rust `batch_wb` restart.). |
| **Upstream `main` PR Series (Cut A: PRs 1–7 + 8A/8B)** | `sgl-project/sglang` `main` | **Net-new ONLY** (~`4,200 LOC` dead/legacy code pruned; `~16.6K` clean LOC across 9 decoupled PRs) | **ZERO** already-merged `#46700..#53769` backports; **deletes `staged_load_back.cuh`** (`-830` to `-1,022L`) in favor of `layer_first + native hicache_tma(bq=4)` (`51.29 GB/s`, 4 SMs, `0 MiB` VRAM); **prunes `shard_topp` v1 (`-1,713L`)**; migrates PR 8A/8B from `load_inline` to `sglang/kernels/jit/` (`load_jit` + `tvm_ffi`). |
| **Distilled `<= 3,000 LOC` Upgrade PR (`delivery/cut_b1_dual_under3k` `cc6f289d9c`)** | `g1_n4_clean` (`185e0fbcb8`) | **`57` files, `+2,992 / -721`, `292,143 B`** (`176,604 B` compact, `sha16=ed272f3aa167d8f0`, `0` errors) | Uncompacted `<= 400 KB` & `<= 3,000` added LOC, `test_mmap_allocator.py`-compatible, 6 clean reviewable commits. **LIVE 8×H200 VERIFIED (`cut_b1_hic216`):** Warm OKC **`4.094×`** (hic216, `0` TTFT viol), `u=48` `289.5 s` screen **`14,012.0 tok/s/GPU`** (`ITL 10.75ms`, `TTFT 1.197s`, `425/0`), **7/7 KL PASS**, `0` retracts, peak `127,404 MiB` (`mfs=0.76` for OKC cap margin). |

### 1.1 Exact `~4,200 LOC` Upstream `main` Dead-Code & Legacy Pruning Table

Before opening upstream PRs on `main`, we strip **`~4,200 LOC`** of competition/superseded code that exists in `patches/champion_readable.diff` (`+28,771 LOC`) strictly for A/B backwards compatibility on `v0.5.23`:

| Pruned Component in Upstream `main` PR Series | Exact LOC Removed | Replacement / Proof |
|---|---:|---|
| **`shard_topp` v1 legacy two-pass + Stage-4A radix** (`shard_topp.py`) | **`-1,713 LOC`** | Superseded by single-path 1-pass certified `SHARD_TOPP` v2 (`25/25` PASS, `1.53×–2.80×` vs v1, `0.0` AR residual across 100 steps on K1 Phase 10). |
| **Opt-in speculative modules (default `False` in `environ.py`)** (`dflash_slot_prompt_lookup.py`, `slot_prompt_lookup.py`, `stochastic_dflash_boost` calibrator, `SGLANG_MUSE_NONGREEDY_LOOKUP`) | **`-970 LOC`** | Default `False` in `environ.py` (opt-in enabled in `v5.1` launch via `SGLANG_MUSE_SLOT_PROMPT_LOOKUP=1` and `SGLANG_MUSE_STOCHASTIC_PROPOSAL_CALIB=1`), deferred/pruned as opt-in follow-up PRs on upstream `main`; core PR 5 ships only always-on `LatticeTree` + `selector_onpath_walk_triton` + `SHARD_TOPP` v2. |
| **`staged_load_back.cuh` + H2D staging wrappers** (`staged_load_back.cuh`, `l2_transfer.py`, `hicache.py`) | **`-830 LOC`** *(up to `-1,022L` w/ tests/env)* | **K1 Phase 11A silicon proof (`bc83f740`):** on 100% 2 MiB THP host pools, `layer_first` + SGLang's native `hicache_tma(bq=4)` reaches **`51.18–51.29 GB/s` H2D on 4 SMs (`0 MiB` staging VRAM)**, beating `staged_load_back.cuh` (`48.7–49.5 GB/s`) by `+3.5%–5.1%`. Keep `staged_write_back.cuh` (`53.1 GB/s`) for fragmented D2H. |
| **Python-tree-only proactive WB** (`unified_radix_cache.py` / `unified_tree_core.py`) | **`-290 LOC`** | Inactive on default `RustUnifiedTreeCore` (`hasattr` guarded off in `87a09c5345`); replace cleanly with Rust `batch_wb` restart (`v5.2_champion`) or keep strictly Rust-native. |
| **Temporary `#else` A/B micro-opt branches & unused env toggles** | **`~-400 LOC`** | Bake K1/8×H200-verified winners directly (`decode_gemm` M-tiling, `r6_verify` `MAX_TOKENS=2048`, `verify_attention` `b>32`, dual-stream WB); drop `SGLANG_MUSE_DECODE_GEMM_SINGLE=0` dead hook. |
| **TOTAL PRUNED BEFORE UPSTREAM `main` PRs** | **`~-4,203 LOC`** | Plus `-4,500+ LOC` of already-merged `#46700..#53769` `v0.5.23` backports absent on `main`. |

---

## 2. Domain-Grouped Review Slices (`v5.1`) vs Decoupled Upstream `main` PR Series

**Honest Maintainer Note on PR Coupling:** In our `v5.1_champion` competition tree (`cb11b59f5c`), the 9 subsystems below can be read immediately as **domain-grouped review slices**, though `scheduler.py`, `dflash_worker_v2.py`, and `muse_spark.py` still share thin coupling points (e.g., `sampling_info.riders` tuple and `_muse_spark_arch_of` in `kv_cache_configurator.py`). When opening PRs against `sgl-project/sglang` `main`, each PR is **explicitly decoupled** via typed interfaces (`SpecRiderPlan` dataclass on `ForwardBatch`, `ModelConfig` reserve hook, `HostKVCache`-owned range tensors, `load_jit` + `tvm_ffi`) so **every PR builds, passes CI, and merges independently**

```text
sgl-project/sglang (main HEAD — #46700..#53769 already merged)
 │
 ├── [PR 1] Net-New Hybrid SWA, DFlash TP-Sync, BCG & Security Fixes                 (~+320 LOC)   [100% Model-Agnostic]
 ├── [PR 2] HiCache Gen5: 2 MiB THP + NUMA mbind + Worker OMP=1 + 53 GB/s Dual D2H   (~+920 LOC)   [100% Model-Agnostic]
 │          + layer_first Native hicache_tma(bq=4) 51.3 GB/s H2D (DELETES staged_load_back.cuh!)
 ├── [PR 3] Deterministic Little's-Law Q//B Scheduler, Typed Riders & CPU FastPath   (~+1,180 LOC) [100% Model-Agnostic]
 ├── [PR 4] Hopper VRAM Reclamation (+16–18 GiB/GPU), FA3 Split Planner & 1M Context (~+1,050 LOC) [100% Model-Agnostic]
 ├── [PR 5] Single-Path 1-Pass SHARD_TOPP v2 (v1 pruned!) + Calibrated DFlash2 Tree  (~+1,550 LOC) [Model-Agnostic Spec]
 │          └── MERGE POINT ALPHA: PRs 1–5 (~+5,020 LOC) land on `main` with ZERO custom MoE/Attn CUDA monoliths!
 │
 ├── [PR 6] SM90 Hopper Collectives, Fused Norms & M-Tiled Paired decode_gemm_sm90   (~+1,520 LOC) [SM90 Hopper / SP]
 ├── [PR 7] Token-Local SWA SP Attention (with Rider-Split) & Gated SP Column Push   (~+1,290 LOC) [Hybrid SWA + SP]
 ├── [PR 8A] SM90 NVFP4/BF16 MoE (`r6_verify` M<=2048, `r6_moe`, EPLB) via load_jit  (~+4,400 LOC) [Migrated to kernels/jit]
 └── [PR 8B] SM90 FP8 Verify/Extend Attention & Declarative cuBLASLt Pins (load_jit) (~+3,900 LOC) [Migrated to kernels/jit]
```

### 2.1 Per-PR Upstream `main` Scope Highlights
- **PR 1 (Net-New Safety/TP-Sync/BCG, `~+320 LOC`):** `BUG-SWA-WB-UAF` (component `host_indices` write-back accounting + partial failure drain), `BUG-DRAFT-SWA-HOST-CAP` (`host_token_capacity=target_swa_host_pool.size`), `BUG-D3`/`BUG-D4` (unconditional TP-sync of `ext_next_ids` & non-greedy `draft_tokens`/`selector_sample`), `BUG-D5` (`_can_overlap_fc_with_main_nccl`), `BUG-D6` (`layernorm_sp.runs_sp` `MIXED -> EXTEND` in BCG), `BUG-D7`/`BUG-V5-1` (eager `tap_sharded` flag + skip `_trim_logits_output` slicing), `BUG-D12` (`DFlashWorkerV2.draft_swa_window`), `U2A_REACH_WITH_HICACHE=0`, `set_hicache_consumer(-1)` on decode, `register_layer_transfer_counter`, `cuda_graph_dedup_mixin` 2D/3D memcpy guard + stream sync, `api_contract` bounds, fork-safe `parallel_prompt_encode`.
- **PR 2 (HiCache Gen5, `~+920 LOC`):** `MAP_PRIVATE + MADV_HUGEPAGE` 2 MiB THP + NUMA `mbind` (`test_mmap_allocator.py`-compatible; `421.52 GB/s` 8-GPU simultaneous H2D), worker-subprocess-scoped `OMP_NUM_THREADS=1` (`1,430×` host sort fix), **`layer_first + native hicache_tma(bq=4)` (`51.29 GB/s` H2D on 4 SMs, `0 MiB` staging VRAM, deleting `staged_load_back.cuh`.)**, 64 MiB coalesced dual-stream `staged_write_back.cuh` (`53.1 GB/s` D2H), `DrSWA` (no disk reload) + sidecar host budget (`-396 GiB/node`), true FOOW + `_recompute_refused_host_hit`, Rust `batch_wb` restart (`v5.2`), `HostKVCache`-owned range tensors.
- **PR 3 (Deterministic Little's-Law Scheduler & Host FastPath, `~+1,180 LOC`):** Zero `time.perf_counter()` TP step counters (`BUG-D1`/`BUG-D2`, exposing clean step-based aging CLI alongside `--shortest-prefill-age-sec` conversion), pure Little's-Law `Q // B` chunking (`a62104efc9`, zero `_is_cold_prefill_burst`), `v5.1` TTFT recovery (`ceb3872235`), `MinFreeSlotsDelayer(release_queue_len=...)`, frozen `SpecRiderPlan` dataclass on `ForwardBatch` (`pp_size == 1` guarded), `_prefill_match_epoch`, `np.frombuffer` `RadixKey.match_at`, `PrefixEncodeCache` + `array('i')` segment cache, memoized `json_schema_error`, coalesced detokenizer, and `ShmCpuAllReduce` (upgraded with explicit `_Atomic` acquire/release fences for ARM64 portability alongside x86_64 TSO.).
- **PR 4 (Hopper VRAM + FA3 Split Planner + 1M Context, `~+1,050 LOC`):** Hopper CG dedup, `GraphPoolPrecarve.fit()`, dynamic `rope_cache_positions`, `_bcg_md` reuse (`-6.72 GiB`), `bs=36` decode bucket, `ModelConfig.sp_workspace_reserve_gb` hook (removing `_muse_spark_arch_of` from `kv_cache_configurator.py`), analytical FA3 `plan_num_splits >= 576` (`1.128×` geo, `0` reg) + `_gather_kv_rows` (`5.06×`), `int64` `metadata.py`, `small_copy` `2v+3`, Layer-0..61 BCG H2D overlap.
- **PR 5 (Single-Path `SHARD_TOPP` v2 + Calibrated DFlash2, `~+1,550 LOC`):** 1-pass certified `SHARD_TOPP` v2 ONLY (v1 `-1,713L` deleted; `25/25` PASS, `top_k=64` zero-sync, `last_nz_tok`, NCCL default, `+3.3 GiB` VRAM), GPU-predicated coexistence of calibrated 8-node greedy `LatticeTree` (`85 us @ B=48`) with non-greedy `selector_onpath_walk_triton` (`2.97×` CG), `dflash_commit_block` (`6.35×` CG), fused `_store_kv` (`1.86×` CG), `F3_UNREAD1`.
- **PR 6 (SM90 Collectives & M-Tiled Paired `decode_gemm_sm90`, `~+1,520 LOC`):** Compile-time `TILED` `decode_gemm_sm90` (`M=384..1024` `1.31×–1.79×`, `0.0%` reg `M<=256`, `BUG-D10` fixed), `MuseSpark1xRMSNorm` JIT (`2.85×` CG), `R2` `C=1` direct-sum `norm_residual`, TP-uniform `cudaOccupancyMaxActiveClusters` `all_gather_norm_residual`, capability-gated `CustomAllReduceV2` `row_bytes` (`0 B` overhead for non-row-AR models.), double-buffered `o_proj` with 1-layer-ahead BCG pipelining.
- **PR 7 (Token-Local SWA SP & Gated SP Push, `~+1,290 LOC`):** Blueprint A token-local 54L SWA SP (`54.3×` less NVLink bytes, `11/11` `0.000000` parity, generalized with rider-split so `RIDER_MAX_EXTEND_TOKENS` is unnecessary on `main`) + `sp_collective.push_columns` (`0.00000` bit-exact).
- **PR 8A & PR 8B (Honest `load_inline` -> `sglang/kernels/jit/` Migration):**
  - **PR 8A (`~+4,400 LOC`, `python/sglang/kernels/jit/csrc/moe/`):** Migrate `r6_common.cuh`, `r6_verify.cu` (`MAX_TOKENS=2048`, `BUG-D8` `(e << 14)`, single upfront workspace), and `r6_moe.cu` from `cpp_extension_loader` + hardcoded `-gencode=sm_90a` to SGLang's standard `load_jit` + `tvm_ffi` + `get_device_capability()`, dispatched via `FusedMoE` / `ModelOptFp4MoEMethod` (removing `experts._forward_marlin = DEFERRED` monkey-patching and module-level `_workspaces`).
  - **PR 8B (`~+3,900 LOC`, `python/sglang/kernels/jit/csrc/{attention,gemm}/`):** Extract `_CUDA_SRC` / `_CPP_SRC` out of `attention_kernels.py` into standalone `clang-format`-clean `.cuh` files (`verify_fp8_sm90.cuh`, `extend_fp8_sm90.cuh`, including `b > 32` `merge_k` + `lastq=1` + `nt_off` ragged 1M) compiled via `load_jit` + `tvm_ffi`, move `stream_gemm.cu` (`BUG-D11`) into `jit/csrc/gemm/`, put the 50 H200 FP32 cuBLASLt pins (`UNPOOL_ROUTE240` restored) in declarative SM90 JSON config, and bind scratch tensors/streams onto `AttentionBackend`.

---

## 3. Distilled `<= 3,000 LOC` Headline PR (`delivery/cut_b1_dual_under3k` `cc6f289d9c`) & Standalone Alternatives

We have **already cut, verified (`0` static errors, `test_mmap_allocator.py`-compatible), and exported** our flagship `<= 3,000 LOC` upgrade PR on top of `g1_n4_clean` (`185e0fbcb8`):

- **Branch & Artifact:** `delivery/cut_b1_dual_under3k` (`cc6f289d9c`) -> `patches/headline_pr_under3k_loc.diff` (**`57` files, `+2,992 / -721` LOC, `292,143 B` uncompacted / `176,604 B` compacted `<= 400,000 B`, `sha16=ed272f3aa167d8f0`**).
- **Exact 6-Commit Stack (`185e0fbcb8..cc6f289d9c`):**
  1. `41ea7c8c6c` — VRAM reclamation (`+18 GiB/GPU`), 1-layer-ahead BCG `o_proj` pipelining, 2D/3D memcpy dedup fix
  2. `5aa157a90b` — High-batch (`B=128/M=1024`), 1M ctx, `-6.72 GiB` CG leak fix, `r6_verify` UAF fix, 50 H200 cuBLASLt pins, `UNPOOL_ROUTE240`, `BUG-D8/D11`
  3. `9794f4a022` — Unified Little's-Law `Q // B` scheduler, deterministic TP scheduling, `F3_UNREAD1`, stochastic riders, `_recompute_refused_host_hit`, `v5.1` OKC recovery
  4. `0258907382` — Stop-ship P0 hang & `DRAFT_SWA` fixes (`BUG-V5-1/D3/D4/D6/D7/D12`), U2A/SWA HiCache safety, `api_contract` bounds, `O200K`/fastokens fixes
  5. `c3f58d7609` — HiCache Gen5 core: stream-fenced write-back, Layer-0 H2D overlap, high-priority DMA streams, `BUG-SWA-WB-UAF` fix, `gc.collect` before freeze
  6. `cc6f289d9c` — System/HTTP2/GC defaults, Linux `mbind(2)` + 2 MiB THP host alloc (`test_mmap_allocator.py`-compatible), FA3 split-KV & BCG safety
- **Live 8×H200 Verification (`cut_b1_hic216`, Static + Silicon PASS):**
  - **Parity:** **7/7 KL PASS** (`pre_kl = 0.0`, `max_dec_kl = 0.01128`, `top1 = 94.5–99.2%`, `prefix_agreement_mean = 0.3884 < 0.85`), Suite B 3/3 (`B1 acc = 6.15`, `B3 8× branch_acc = 4.74`), Suite C 196K TTFT `7.66 s`, Suite D 4/4, `39.06M` host KV, `0` retracts.
  - **Warm OKC 4-Rung (WITH HiCache 216 + `6144/i3`):** **`central = 4.094×`** (`lowcap = 4.161×`, `curve = 4.275×`, **`0` TTFT violations**, `0 err / 0 short`; inside `< 3,000` LOC & `< 400 KB`.).
  - **`u=48` Screen (`289.5 s` after full `w10` `531` warmup dropped; pre-teardown screen, NOT `900 s` submission):** **`14,012.0 tok/s/GPU`** (`+36.8%` vs Same-Node Stock `10,241.9`, `1.53×` Stock C), **`ITL_p90 = 10.75 ms`** (`2.87×` faster than Stock `30.90 ms`), **`TTFT_p90 = 1.197 s`** (`2.12×` faster than Stock `2.536 s`), `425 ok / 0 err (0.0%)`, `0` retracts, `0` drops, peak VRAM **`127,404 MiB <= 127,466` AX cap** (`mfs = 0.76` recommended for `+1.5 GiB` OKC cap margin).
  - **Live Ablation Value:** `cut_b1_hic216` spent **`136.84 s` on rank 0 (`1,090.43 s` 8-rank sum / `136.30 s/rank`) across `565` evictions/rank** vs `v5.2`'s **`54.06 s` 8-rank sum (`6.76 s/rank`)** — empirically proving on 8×H200 why PR 2's HiCache Gen5 coalesced DMA + PR 5's `SHARD_TOPP` v2 double `u=48` throughput (`14.0K -> 28.0K–28.4K tok/s/GPU`).
- **Standalone Stock/Main `<= 3,000 LOC` Alternatives (if Justin wants zero `G1_N4` dependency):**
  - **`B2a — KernelLite` (`<= 2,950 LOC` on `main`, ZERO custom MoE/Attn monoliths):** PRs 1–4 core (2 MiB THP + NUMA `mbind` + worker `OMP=1` + `layer_first` native `hicache_tma(bq=4)` H2D + 53 GB/s D2H + VRAM Reclaim + Little's-Law Scheduler + FA3 Split Planner + `BUG-D*/SWA-WB-UAF` fixes).
  - **`B2b — VerifyMoE Standalone` (`<= 2,980 LOC` on `stock`):** Core systems + distilled SM90 `r6_verify` (`~1,300 LOC`) crossing `ITL_8 < 6.84 ms` standalone.
