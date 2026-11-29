# Architecture, Competition-vs-Main Roadmap & Upstream Engineering Disclosures

*(Full detailed RFC, unification proof, upstream `main` PR separation, and hygiene audit are bundled in `docs/JUSTIN_RFC_DRAFT.md`, `docs/SINGLE_CONFIG_UNIFICATION_SPEC.md`, `docs/STACKED_PR_DESIGN.md`, and `docs/UPSTREAM_HYGIENE_CHECKLIST.md`.)*

## 1. Competition Bundle (`v0.5.23`) vs Net-New Upstream `main` PR Series

To eliminate every possible doc-vs-diff contradiction, we strictly distinguish what ships in the **frozen `v0.5.23` competition bundle** vs what lands in the **upstream `main` PR series**:

| Item | Frozen `v0.5.23` Competition Bundle (`champion_readable.diff`) | Upstream `main` PR Series (`docs/STACKED_PR_DESIGN.md`) |
|---|---|---|
| **15 Post-`v0.5.23` Upstream Fixes (`#46700..#53769`)** | Included for apples-to-apples harness comparison against `297e54fd10`. | **Excluded** (already merged on `main`). |
| **HiCache H2D (`staged_load_back.cuh`)** | **Shipped & active** (`SGLANG_HICACHE_STAGED_H2D=True`, `hicache.py:177`). | **Deleted (`-830 LOC` / `-1,022 LOC` total)** in PR 2 in favor of `layer_first` host pool + native `hicache_tma(bq=4)` (`51.29 GB/s`, 4 SMs, `0 MiB` VRAM, proven in K1 Phase 11A). |
| **HiCache `PROACTIVE_WB`** | Present for Python `RadixCache`, **inactive under Rust `RustUnifiedTreeCore`**. | **Pruned (`-290 LOC`)** from Rust-tree path in PR 2. |
| **`SHARD_TOPP` v1 vs v2 (`shard_topp.py`)** | Coexists with legacy v1 (`SGLANG_MUSE_SHARD_TOPP_FAST=True` runs certified v2; `SYMM_MEM=False`; `STOCHASTIC_PROPOSAL_CALIB` defaults `False` in `environ.py` and is opt-in enabled via launch env in `v5.1`). | **Legacy v1 + OFF `symm_mem` pruned, and opt-in `StochasticProposalCalibrator` deferred to follow-up PR (`-1,713 LOC` / `-47,521 B` compacted)** -> single clean certified v2 path in PR 5. |
| **Opt-In / Disabled Speculative Paths** | `SGLANG_MUSE_DFLASH_ONPATH_SELECTOR=False`, `NONGREEDY_LOOKUP=False`; `SGLANG_MUSE_SLOT_PROMPT_LOOKUP` defaults `False` in `environ.py` (opt-in enabled via launch env in `v5.1`). | **Disabled paths pruned & opt-in `SLOT_PROMPT_LOOKUP` deferred to follow-up PR (`-970 LOC`)** in PR 5. |
| **`SGLANG_MUSE_DECODE_GEMM_SINGLE`** | **Default `False`** (K1 measured `0.77×–0.81×` regression; paired `decode_gemm_sm90` active at `1.31×–1.79×`). | **Single-GEMM hook removed** in PR 6. |
| **SM90 MoE & FP8 Attn Packaging (`PR 8`)** | Preserves proven `srt/layers/muse_spark_kernels/` (`load_inline` embedded CUDA) for zero-risk silicon parity. | **Migrated to `python/sglang/kernels/jit/csrc/{moe,attention,gemm}/` via `load_jit` + `tvm_ffi`** (split into PR 8A NVFP4 MoE & PR 8B FP8 Attention; module globals attached to `ModelRunner`/`AttentionBackend`). |

### Upstream `main` Dead-Code Pruning & Follow-Up Deferral Ledger (`~-4,200 LOC` Total)
1. `shard_topp.py` dead v1 Triton/Python + OFF `symm_mem` + opt-in `StochasticProposalCalibrator` (default `False` in `environ.py`, enabled via `v5.1` env, deferred to follow-up PR 5B): **`-1,713 LOC`** (`-47,521 B` compacted)
2. `staged_load_back.cuh` + Staged-H2D Python wrappers (replaced by native `hicache_tma(bq=4)`): **`-830 LOC`** (`-15,383 B` `.cuh` + wrappers)
3. Disabled/opt-in speculative modules (`dflash_selector_transition.py`, `NONGREEDY_LOOKUP` hooks; plus `slot_prompt_lookup.py` / `dflash_slot_prompt_lookup.py` default `False` in `environ.py`, opt-in enabled via `v5.1` env, deferred as follow-up PR): **`-970 LOC`** (`-16,215 B` whole files + hooks)
4. Python-tree-only `PROACTIVE_WB` path inactive on `RustUnifiedTreeCore`: **`-290 LOC`**
5. Unused disagg/ngram backports & `DECODE_GEMM_SINGLE=False` hook: **`~-400 LOC`**

---

## 2. Explicit Upstream Engineering Disclosures (Zero Reviewer Surprises)

1. **Domain-Grouped Slices vs Independent Upstream PRs:** `patches/stacked/pr_01..pr_08.diff` partition the frozen competition bundle cleanly into 8 domains (Slices 1–4 have zero `muse_spark*` files), and applying all 8 together reproduces `champion_readable.diff` bit-for-bit. Independent per-PR merges onto `main` decouple the 27 cross-module imports documented in `docs/STACKED_PR_DESIGN.md`.
2. **`OMP_NUM_THREADS=1` Worker-Scoping Note (`entrypoints/engine.py`):** Fixes the K1 Phase 9 **`1,430×`** multi-socket OpenMP sort stall (`185.92 ms -> 0.13 ms` at `numel > 32768`). Uses `os.environ.setdefault` so explicit caller overrides are respected; the upstream PR scopes this strictly to spawned scheduler/TP worker subprocesses rather than mutating parent process env globally.
3. **`shm_cpu_all_reduce.py` Memory-Ordering Note (x86_64 TSO vs ARM64):** The POSIX-SHM two-buffer sequence-parity all-reduce relies on x86_64 TSO load/store ordering (H200 SXM5 host CPUs). Upstream `main` PR 2/3 guards activation to `x86_64` or replaces raw NumPy stores with explicit C11 `_Atomic` `memory_order_release`/`memory_order_acquire` fences for ARM64 / Grace-Hopper portability.
4. **`custom_all_reduce_v2.py` `row_bytes=pull_bytes` Gating Note:** Lazy row-AR buffer sizing (`row_bytes=pull_bytes`) avoids allocating unused AR workspaces on models that do not invoke row-allreduce; upstream PR 6 ties this explicitly to a model/parallel capability predicate.
5. **`mmap_allocator.py` Upstream Test Compatibility (`test_mmap_allocator.py`):** Switches non-shared L2 host pools to `MAP_PRIVATE | MAP_ANONYMOUS` + `madvise(MADV_HUGEPAGE)` + per-GPU NUMA `mbind` (100% 2 MiB THP -> `421.52 GB/s` all-8-GPU H2D) with graceful `EPERM`/seccomp fallback while preserving the stock `MAP_SHARED` path whenever shared file-backed storage is requested so upstream `test_mmap_allocator.py` stays green.
6. **`--shortest-prefill-age-sec` Deterministic Step-Counter Conversion (`schedule_policy.py`):** To eliminate `BUG-D1`/`BUG-D2` cross-rank TP divergence deadlocks from unsynchronized `time.perf_counter()` reads across 8 independent TP scheduler processes, `age_sec` is deterministically converted to `age_steps = max(1.0, age_sec * 10.0)` against the TP-lockstep monotonic `_spf_step` counter (tie-broken strictly by `req.rid`). Upstream PR 3 documents the conversion and exposes a clean `--shortest-prefill-age-steps` alias.
7. **`load_inline -> sglang/kernels/jit/` + `tvm_ffi` Migration (PR 8A / PR 8B):** Mainline SGLang avoids raw `torch.utils.cpp_extension.load_inline` embedded CUDA strings and module-level mutable workspace dicts; PR 8A (NVFP4 MoE) and PR 8B (FP8 Attention) extract standalone `.cuh` files under `python/sglang/kernels/jit/csrc/`, compile via `load_jit` + `tvm_ffi`, and attach workspaces to `ModelRunner` / `AttentionBackend`.

---

## 3. Core Performance Architecture (4 Pillars)

1. **HiCache Gen5 (`PR 2`):** 100% 2 MiB THP + NUMA `mbind` (`55.3 GB/s` 1-GPU, **`421.52 GB/s` all-8-GPU H2D**), `OMP=1` (`1,430×` sort fix), 53.1 GB/s coalesced dual-stream D2H (`staged_write_back.cuh`), true SWA `FOOW=True`, `BUG-SWA-WB-UAF` & `RustUnifiedTreeCore` guards, `-396 GiB/node` sidecar budget.
2. **Deterministic Little's-Law Unified Scheduler (`PR 3`):** Zero `time.perf_counter()` TP divergence, continuous `Q // (2 * running_bs)` backlog-proportional chunking (zero workload fingerprinting), stochastic verify riders, 60–80% host CPU fast path (`PrefixEncodeCache`, `json_schema_error` memo, coalesced detokenizer).
3. **Hopper VRAM Reclamation & Analytical FA3 Split Planner (`PR 4`):** `+16–18 GiB/GPU` VRAM reclamation (`GraphPoolPrecarve.fit()`, Hopper CG dedup, `_bcg_md` alias `-6.72 GiB`, `bs=36` bucket), H200-calibrated FA3 `plan_num_splits >= 576` (`1.128×` geo / `1.74×` peak, `0/100` reg) + `_gather_kv_rows` (`5.06×`), 1M `int64` metadata hardening.
4. **Certified `SHARD_TOPP` v2 + DFlash2 + SM90 Hopper Kernels (`PRs 5–8`):** 1-pass certified `SHARD_TOPP` v2 (`363–519 us` flat `M=48..1024`, `+3.3 GiB` VRAM), calibrated 8-node greedy tree, `dflash_commit_block` (`6.35×`), M-tiled paired `decode_gemm_sm90` (`1.31×–1.79×`), `LOSSLESS_AUDIT R2` `C=1` `norm_residual`, TP-uniform `all_gather_norm_residual`, Token-Local SWA SP (`54.3×` NVLink traffic cut, `max_abs=0.0`), and SM90 NVFP4 MoE (`r6_verify` `M<=2048` `4,305 GB/s`, `BUG-D8`) + FP8 attention.
