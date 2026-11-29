# Single-Config Dual-Workload Unification Specification (`v5.1_champion` `cb11b59f5c`)

> Long-form working notes from the measurement campaign. [README.md](../README.md) is the corrected summary; where wording differs, the README is right.

**Target Codebase:** `sgl-project/sglang` (primary cut `v5.1_champion` `cb11b59f5c` on `release/v0.5.23` `297e54fd10`; proven `c48`/Rust-WB/`FUSED_AG_PRE_NORM=1` follow-up `v5.2_champion` `f27bc0ea91`; live-verified `<= 3,000 LOC` upgrade PR `delivery/cut_b1_dual_under3k` `cc6f289d9c` — `4.094×` Warm OKC with HiCache 216 & `14,012.0 tok/s/GPU` `u=48` `289.5 s` screen; upstream PR series rebased on `main`)  
**Status:** **MEASURED ON OUR 8×H200 NODE (`4.0764×` AgentX Stock C & `4.564×` OKC Warm No-HiCache)** using ONE single launch profile (toggling only `--enable-hierarchical-cache` as in the organizer harness).  
**Scope:** Documents why ONE clean, general, upstream-default SGLang launch profile excels across both short-output multi-turn coding workloads (**OKC**: `c1..c32`, greedy, 74K–86K Turn-0 cold arrivals, 220 OSL, 131K ctx) and long-horizon non-greedy agentic workloads (**AgentX**: `u1..u48/c128`, `T=1.0, top_p=0.95, top_k=64`, 219K mean / 990K max ISL, 1,077 OSL, 1M ctx) — **with ZERO `time.perf_counter()` TP divergence, ZERO `_is_cold_prefill_burst()` fingerprinting, ZERO `R2` non-lossless kernels, and ZERO separate "OKC flags" vs "AgentX flags".**

---

## 1. Core Design Principle: Infrastructure Bounds From Caller; Pure Runtime State Everywhere Else

In upstream SGLang deployments (and in both organizer harnesses), the caller/orchestrator supplies **only** hardware and SLA envelope parameters:

1. **HiCache Tier & Host RAM Budget:** `--enable-hierarchical-cache` (with `--hicache-size <GB>` when enabled; OFF at `u=1, 8` and ON at `u=16, 32, 48` in AgentX; OFF or ON with `write_back` in OKC).
2. **Concurrency / Context Envelope:** `--max-running-requests` and `--cuda-graph-max-bs-decode` (`32` for 32-slot serving, `64`/`128` for high-concurrency agentic serving), optional `--context-length` (unset = native 1M context), and `--mem-fraction-static` calibrated against real `smi.csv` peak memory.

Every runtime scheduling, memory, HiCache, speculative, and kernel dispatch policy is driven strictly by **general, deterministic, TP-uniform runtime invariants**:
- **Deterministic Step-Counter TP Scheduling** (`BUG-D1`/`BUG-D2` fixed: zero `time.perf_counter()` reads in any TP-replicated scheduling path.).
- **Pure Little's-Law Backlog-Proportional Chunking** (`Q // B` in `v5.1_champion` `a62104efc9` — `_is_cold_prefill_burst()` deleted completely.).
- **Stock-Precision Parity Measurements** (`LOSSLESS_AUDIT R2` `C=1` direct-sum `norm_residual` on SM90; deterministic TP-uniform `cudaOccupancyMaxActiveClusters` clamp on `all_gather_norm_residual`).
- **100% 2 MiB THP + NUMA `mbind` + Worker-Scoped `OMP_NUM_THREADS=1`** (eliminating 4 KiB IOMMU thrash and the `1,430×` multi-socket OpenMP host-sort stall).
- **GPU-Predicated Greedy/Non-Greedy Coexistence** (`a62104efc9` + `ceb3872235`): greedy `LatticeTree` and non-greedy `selector_onpath_walk_triton` + `SHARD_TOPP` v2 coexist cleanly on one server instance with zero mode flags.

---

## 2. Canonical Single Launch Profile (Exact Verified 8×H200 `v5.1_champion` Command)

```bash
ulimit -n 65536
OMP_NUM_THREADS=1 \
CUDA_DEVICE_MAX_CONNECTIONS=16 \
SGLANG_MUSE_SLOT_PROMPT_LOOKUP=1 \
SGLANG_MUSE_STOCHASTIC_PROPOSAL_CALIB=1 \
SGLANG_MUSE_SHARD_TOPP_FAST=1 \
SGLANG_MUSE_SHARD_TOPP_SYMM_MEM=0 \
SGLANG_HICACHE_STAGED_H2D=1 \
SGLANG_HICACHE_DUAL_WB=1 \
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 \
SGLANG_MUSE_FUSED_AG_PRE_NORM=0 \
python3 -m sglang.launch_server \
  --model-path <MODEL_PATH> \
  --tp-size 8 --ep-size 8 \
  --quantization modelopt_fp4 \
  --kv-cache-dtype fp8_e4m3 \
  --attention-backend fa3 \
  --mm-feature-transport cpu \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path <DFLASH_DRAFT_PATH> \
  --speculative-draft-attention-backend fa4 \
  --speculative-num-draft-tokens 8 \
  --speculative-use-block-verification \
  --cuda-graph-backend-prefill breakable \
  --cuda-graph-max-bs-prefill 4096 \
  --chunked-prefill-size 57344 \
  --max-prefill-tokens 57344 \
  --schedule-policy shortest-prefill-first \
  --adaptive-chunk-mid-bs 4 \
  --adaptive-chunk-mid-tokens 16384 \
  --adaptive-chunk-hi-bs 16 \
  --adaptive-chunk-hi-tokens 6144 \
  --prefill-decode-interval 2 \
  --prefill-decode-interval-chunk 3 \
  --shortest-prefill-age-sec 30.0 \
  --swa-full-tokens-ratio 0.10 \
  --hicache-write-policy write_back \
  --reasoning-parser muse --tool-call-parser muse \
  --enable-cache-report --enable-metrics --enable-http2 \
  # --- Caller-controlled infrastructure bounds ---
  --mem-fraction-static 0.77 \
  --max-running-requests <32|128> \
  --cuda-graph-max-bs-decode <32|64|128> \
  [--context-length 131072] \
  [--tokenizer-worker-num 4] \
  [--enable-hierarchical-cache --hicache-size <120|216>]
```

- **Verified Hard VRAM Compliance (`v5.1_champion` `cb11b59f5c`):**
  - Boot 1 (`v51_champion_hic216`, HiCache 216 ON): Peak **`126,682 MiB <= 127,466 MiB`** (`+784 MiB` margin).
  - Boot 2 (`v51_champion_nohic`, HiCache OFF): Peak **`125,476 MiB <= 127,297 MiB` OKC** (`+1,821 MiB` margin) / `<= 127,466 MiB` AgentX (`+1,990 MiB` margin).
- **Upstream CLI Naming Note on `--shortest-prefill-age-sec`:** In `v5.1`, `--shortest-prefill-age-sec 30.0` is deterministically converted to scheduler steps (`age_steps = max(1.0, age_sec * 10.0)`) so TP ranks never drift on wall clocks. For upstream `main`, we recommend exposing `--shortest-prefill-age-steps` (or documenting the exact step-conversion constant) so the CLI unit matches the deterministic step semantics cleanly.

---

## 3. Core `v5.1_champion` (`cb11b59f5c`) Unification Mechanisms & Honest State Notes

### 3.1 Deterministic Step-Counter TP Scheduling (Zero Wall-Clock Divergence.)
- **`ShortPrefillHold` (`BUG-D1`):** Removed `time.perf_counter()` wall-clock release; uses deterministic step-counter aging (`self._age`) identical across all TP ranks.
- **`SchedulePolicy._sort_by_shortest_prefill` (`BUG-D2`):** Stamps monotonic `_spf_step` at enqueue (identical across all TP ranks) and breaks ties strictly by `req.rid` (never local `wait_queue_entry_time`).

### 3.2 Pure Little's-Law Backlog-Proportional Chunking (`a62104efc9` + `ceb3872235`)
- Deleted `_is_cold_prefill_burst()` completely. `_effective_chunked_prefill_size` computes total uncached prefill backlog `Q = _queued_prefill_tokens()` across `chunked_req` and `waiting_queue`:
  - When `running_bs < mid_bs` (including `running_bs == 0`): uses full `base_chunk` (`57,344`).
  - Otherwise computes fair per-decoder backlog pressure `pressure_cap = Q // running_bs` (`a62104efc9`, upgraded from `Q // (2 * running_bs)`): smoothly scales up to `min(base_chunk, pressure_cap)` when backlog dominates (`pressure_cap > mid_cap`), and enforces interactive caps (`mid_cap` / `hi_cap`) + `PDI_chunk` when decoders dominate.
  - Coupled with `ceb3872235` TTFT recovery (bounded `CopyEntries` cap, active-seq prompt-lookup grid, bounded short-turn chunk yield, overlap pre-drain guard) and `MinFreeSlotsDelayer(..., release_queue_len=min_free_slots)`, this delivered **BOTH** `4.0764×` AgentX (`u=8 TTFT = 0.404 s`, `u=48 = 27,955.8 tok/s/GPU`) **AND** `4.564×` OKC (`c1 = 17,611.8`, `0` TTFT violations).

### 3.3 Strict `LOSSLESS_AUDIT R2` & Multi-Wave Cluster Safety
- **`norm_residual` (`R2` guard):** `cap[0] < 10 -> return 1` enforces 100% `OK_BITWISE` `C=1` direct-sum on SM90 Hopper (Harvest-02 SM90 clusters reverted; `04_comm_norm_sm90_microopt` hard-dropped).
- **`all_gather_norm_residual` (Incident 1 deadlock guard):** Deterministic TP-uniform H200 cluster sizing (`M<=8 -> C=8`, `M<=16 -> C=4`, `M<=32 -> C=2`, `M>32 -> C=1`) backed by C++ `cudaOccupancyMaxActiveClusters` `RuntimeCheck`.
- **`decode_gemm_sm90.cuh` (`BUG-D10`), `stream_gemm.cu` (`BUG-D11`), `r6_verify.cu` (`BUG-D8`):** `gp_half` snapshotted before `PDLTriggerSecondary<true>()`, `multimem.st.relaxed.sys`, `ar_conv_norm` cluster occupancy check, and `(e << 14)` expert-ID packing for `B > 64`.

### 3.4 100% 2 MiB THP + NUMA `mbind` + Worker-Scoped `OMP_NUM_THREADS=1`
- **`pool_host/common.py` (`test_mmap_allocator.py`-compatible):** Non-shared L2 host pools allocate with `MAP_PRIVATE | MAP_ANONYMOUS` + `madvise(MADV_HUGEPAGE)` + per-GPU NUMA `mbind` (graceful `EPERM` fallback): **`55.29–55.39 GB/s` 1-GPU H2D** (`4.18×` on K1) and **`421.52 GB/s` (`52.69 GB/s/GPU`) simultaneous all-8-GPU H2D** on 8×H200.
- **`OMP_NUM_THREADS=1` (`1,430×` host-sort fix):** Eliminates the `185.92 ms -> 0.13 ms` multi-socket OpenMP thread-fork stall inside `hicache._sort_staged_host_pages()` (`numel > 32768`). *(Upstream hygiene: scope strictly to SGLang worker subprocesses rather than mutating an embedding Python driver's global env.)*

### 3.5 Verified Resolution of Live `DRAFT_SWA` `acc=1.00` Collapse & 7-vs-1 Spinlocks (With Real 8×H200 Proof.)
Every single P0 root cause isolated during Phases 3A/3B was fixed in `v5.1_champion` (`cb11b59f5c`) and **proven clean across 4,215+ live AgentX requests (`900s w10` at `u=8/16/32/48` + `600s` at `u=1`) with ZERO hangs, ZERO retracts, and healthy post-reload `acc = 3.81` at `c48` (`4.56–4.95` on OKC)**:
1. **`BUG-D7` + `BUG-V5-1`:** Eager `tap_sharded = True` in `MuseSparkForConditionalGeneration.forward` + skip `_trim_logits_output` slicing when `tap_sharded=True`, ending 7/8-rank `DRAFT_SWA` corruption on post-cache-hit BCG follow-ups.
2. **`BUG-SWA-WB-UAF` + `CRASH-RUST-1/2` + `BUG-DRAFT-SWA-HOST-CAP` (`87a09c5345`):** Accumulate component `host_indices` into `written` in `_execute_and_commit_kv_backup` (plus partial-failure `_drain_write_back()`), guard Python-only tree attributes with `hasattr`, and pass explicit `host_token_capacity=target_swa_host_pool.size` in `build_swa_draft_pools`.
3. **`SGLANG_DFLASH_U2A_REACH_WITH_HICACHE=False` + `SGLANG_SWA_RETAIN_FIRST_CHUNK=False`:** Disables U2A reach pruning under HiCache until Rust `swa.rs` tracks per-node `draft_valid`; enables true `FOOW=True` on every chunk (giving `u=8` `TTFT_p90 = 0.404 s`, `8.4×` under Stock B's `3.38 s` cap.); wires `register_layer_transfer_counter`, `l2_transfer.py` `slot_valid`, `tp_worker.py` `set_hicache_consumer(-1)`, and `BUG-D12` `DFlashWorkerV2.draft_swa_window`.
4. **`BUG-D3`/`BUG-D4`/`BUG-D5`/`BUG-D6`:** Unconditional TP-sync of `ext_next_ids` and non-greedy `draft_tokens`/`selector_sample`; `_can_overlap_fc_with_main_nccl`; centralized `ForwardMode.MIXED -> EXTEND` inside `layernorm_sp.runs_sp()` during BCG; `Req.full_untruncated_fill_ids` fix (`cb11b59f5c`).

### 3.6 Honest Disclosure on `v5.1` vs `v5.2` (`f27bc0ea91`) & Upstream `main` HiCache Evolution
- **Honest `v5.1` State:** `v5.1_champion` (`cb11b59f5c`) ships `staged_load_back.cuh` on `page_first` host pools (`D2H=34.0 / H2D=34.5 GB/s` sustained at `c48`), and `SGLANG_HICACHE_PROACTIVE_WB` was guarded off (inactive) on `RustUnifiedTreeCore`.
- **Verified `v5.2_champion` (`f27bc0ea91`, `patches/optional_v52_c48_boost.patch`, `30,882 B`, 6 `.py` files, `0` CUDA recompiles):**
  - Unlocked Rust `PROACTIVE_WB=1` (`eviction_dur_s = 54.06 s` [`6.76 s/rank`] vs `v5.1 63.74 s` [`7.97 s/rank`] = **`-15.2%` faster.**, verifiable in `receipts/live_v52_champion_hic216_analysis_after_c48.json` vs `receipts/live_v51_champion_hic216_analysis_after_c48.json`) and `FUSED_AG_PRE_NORM=1` (**7/7 KL PASS**: `pre_kl = 0.0`, `dec_kl_mean = 0.0076`, `max = 0.0133 << 0.035`, `top1 = 97.7%`; free-rollout `prefix_agreement = 0.310 < 0.85`; **`196K exact_vs_base = True`**, cached TTFT `78.88 ms` `nohic` / `240.51 ms` `hic216`, `B1 acc_len = 7.27`, `AnonHugePages = 1.61 TiB`).
  - Set an **`u=48` (`900s w10, submission_valid=true`)**: **`28,368.2 tok/s/GPU`** (`+412.4` vs `v5.1`, **`+41.8%` vs `#1 notnitsuj 20,002`**, `3.09×` Stock C, `1,662 ok / 1 err (0.06%)`), **`TTFT_p90 = 3.995 s`** (`-16.1%`; `max = 46.36 s` vs `65.16 s`, `-28.9%`), `ITL_p90 = 18.09 ms` (pure decode `5.25 ms` vs `v5.1 5.34 ms`), `D2H=34.6 / H2D=35.6 GB/s`, `0` retracts, `0` drops, peak VRAM **`126,624 MiB`** (`-58 MiB` below `v5.1`).
  - **Honest Chunk-Size Tradeoff (`--adaptive-chunk-hi-tokens 4096` vs `6144`):** On Boot A OKC (`hi=4096`, no `PDI=2`), decode sped up (`c1 p50=589.0`, `c1 e2e_p50=471.0 [+4.1%]`, `c16 p50=176.0`, `c16 ttft_later=0.518s [-36%]`), but `4096` throttled OKC `c32` Turn-0 (`ttft_first=67.9s`, `central=4.351×`, `0` TTFT viol, peak `125,392 MiB`). This empirically confirms **`--adaptive-chunk-hi-tokens 6144` (`v5.1_champion`) as the balanced dual-workload default (`4.0764×` AgentX + `4.564×` OKC)** while retaining `patches/optional_v52_c48_boost.patch` + `FUSED_AG_PRE_NORM=1` as the proven `c48`/upstream follow-up.
- **Live 8×H200 Ablation (`delivery/cut_b1_dual_under3k` `cc6f289d9c` vs `v5.1`/`v5.2`):** On the same 8×H200 hardware with HiCache 216 ON, `cut_b1` (`+2,992 / -721` LOC `<= 3,000`, `292,143 B` uncompacted / `176,604 B` compacted `<= 400 KB`, **omitting** coalesced staged DMA & `SHARD_TOPP` v2) passed 7/7 KL parity (`max_dec_kl = 0.01128`, `prefix_agreement_mean = 0.3884 < 0.85`, Suite B 3/3 `B1 = 6.15`, `B3 branch_acc = 4.74`, 196K `7.66 s`, Suite D 4/4, `39.06M` host KV, `0` retracts), scored **`4.094×` Warm OKC** (`lowcap = 4.161×`, `curve = 4.275×`, `0` TTFT viol), and hit **`14,012.0 tok/s/GPU`** (`ITL_p90 = 10.75 ms`, `TTFT_p90 = 1.197 s`, `425 ok / 0 err`, peak `127,404 MiB <= 127,466` AX cap; `mfs = 0.76` recommended for OKC cap margin) in a `289.5 s` `u=48` screen (after `w10` `531` warmup dropped; NOT a `900 s` submission) — spending **`136.84 s` on rank 0 (`1,090.43 s` 8-rank sum / `136.30 s/rank`) across `565` evictions/rank** vs `v5.2`'s **`54.06 s` 8-rank sum (`6.76 s/rank`)**, empirically proving why HiCache Gen5 DMA + `SHARD_TOPP` v2 double `u=48` throughput (`14.0K -> 28.0K–28.4K tok/s/GPU`).
- **Upstream `main` PR 2:** Replaces `staged_load_back.cuh` (`-830` to `-1,022 LOC`) with K1 Phase 11A-proven `layer_first + native hicache_tma(bq=4)` (`51.29 GB/s` H2D on 4 SMs, `0 MiB` staging VRAM), keeping `staged_write_back.cuh` (`53.1 GB/s` D2H).

---

## 4. Verified Regime-by-Regime Behavior (`v5.1_champion` `cb11b59f5c`)

| Regime | Measured `v5.1_champion` 8×H200 Receipt | Pure Runtime Dispatch Active |
|---|---|---|
| **OKC `c1..c32` (Warm No-HiCache)** | **`4.564×` central** (`c1=17,611.8`, `c4=31,719.8`, `c16=45,534.2`, `c32=48,653.4`; `0` TTFT viol, peak `125,476 MiB`) | Little's-Law `Q // B` scales T0 chunks to 57K; greedy GPU predicate selects `PromptLookup` + calibrated 8-node `LatticeTree`; `r6_verify` (`96 regs`, `UNPOOL_ROUTE240`) + 1-layer-ahead BCG `o_proj` DMA; `R2` `C=1` `norm_residual` |
| **AgentX `u=1` & `u=8` (HiCache OFF)** | `u=1`: `3,769.4 @ 3.31ms, TTFT 0.406s`; **`u=8`: `6,223.3 @ 4.44ms, TTFT 0.404s`** (`8.4×` under `3.38s` cap.) | True FOOW (`SWA_RETAIN_FIRST_CHUNK=0`) prevents SWA pinning/thrash; deterministic `_spf_step` lets short cached turns bypass cold chunks; non-greedy predicate routes to `SHARD_TOPP` v2 (`M >= 48`) + `selector_onpath_walk_triton` (`0 MiB` dense lookup alloc) |
| **AgentX `u=16, 32, 48` (HiCache 216 ON)** | `u=16`: `10,214.5 @ 7.83ms`; `u=32`: `24,104.7 @ 14.51ms`; **`u=48`: `27,955.8 @ 17.39ms, TTFT 4.762s, acc=3.81`** (`0` retracts, peak `126,682 MiB`) -> **`4.0764×` Stock C.** | Little's-Law `Q // B` holds `16K/6K + PDI=2, PDI_c=3` during steady-state decode; 2 MiB THP + NUMA `mbind` + `OMP=1` + dual-stream D2H (`34.0 / 34.5 GB/s` sustained); M-tiled `decode_gemm_sm90` (`M=384..1024`) + `SHARD_TOPP` v2 (`+3.3 GiB` VRAM) + `BUG-D3/D4/D7/SWA-WB-UAF` fixes. |
