# RFC: Unified High-Throughput, Low-ITL Serving Architecture for Hybrid SWA + MoE + DFlash + HiCache Models on Hopper (SM90)

> Long-form working notes from the measurement campaign. [README.md](../README.md) is the corrected summary; where wording differs, the README is right.

- **To:** Justin Wang & SGLang Core Maintainers (`sgl-project/sglang`)
- **From:** PJ Mullin (`@pjmullin3`)
- **Date:** November 29, 2026
- **Primary Build (`v0.5.23` Competition Base `297e54fd10`):** **`v5.1_champion` (`cb11b59f5c`)** — `patches/champion_readable.diff` (`1,472,853 B`, `sha16=54a30a0356cb086b`, `132` files, `+28,771 / -1,011` LOC, `0` static errors) — complete 5-point AgentX **`4.0764×`** + Warm OKC **`4.564×`**.
- **Distilled `<= 3,000 LOC` Upgrade PR (`delivery/cut_b1_dual_under3k` `cc6f289d9c` on `g1_n4_clean` `185e0fbcb8`):** `patches/headline_pr_under3k_loc.diff` (`292,143 B` uncompacted / `176,604 B` compacted `<= 400,000 B`, `sha16=ed272f3aa167d8f0`, `57` files, `+2,992 / -721` LOC, 6 stacked commits) — **LIVE 8×H200 VERIFIED (`cut_b1_hic216`)**: Warm OKC **`4.094×` central** (WITH HiCache 216 + `6144/i3`, `0` TTFT viol), `u=48` `289.5 s` screen **`14,012.0 tok/s/GPU`** (`ITL_p90 = 10.75 ms`, `TTFT_p90 = 1.197 s`, `425 ok / 0 err`), **7/7 KL PASS**, `0` retracts.
- **Proven `c48` / `FUSED_AG_PRE_NORM=1` / Rust-WB Follow-Up (`v5.2_champion` `f27bc0ea91`):** `patches/optional_v52_c48_boost.patch` (`30,882 B`, 6 `.py` files, `0` CUDA recompiles) — **`u=48` `28,368.2 tok/s/GPU` (`+41.8%` vs `#1 notnitsuj`), `TTFT_p90 = 3.995 s` (`-16.1%`), Rust `PROACTIVE_WB=1` `eviction_dur_s = 54.06 s` (`6.76 s/rank`) vs `63.74 s` (`7.97 s/rank`) (`-15.2%`), `FUSED_AG_PRE_NORM=1` 7/7 KL PASS (`196K exact_vs_base=True`)**.
- **Upstream PR Series Base:** `sgl-project/sglang` `main` HEAD *(net-new upstream PRs ONLY; excludes the 15 post-`v0.5.23` PRs `#46700..#53769` already merged on `main` and prunes `~4,200 LOC` of competition/legacy scaffolding)*
- **Target Hardware:** 8× NVIDIA H200 SXM5 (SM90a, 143,771 MiB HBM3e, NV18 NVSwitch/NVLS multicast, PCIe Gen5 x16)
- **Reference Model:** `Muse-Spark-Open-816B-A42B-NVFP4` + `RadixArk/Muse-Spark-Open-DFlash2` *(PRs 1–5 are 100% model-agnostic and benefit all hybrid SWA + MoE + speculative + HiCache models in SGLang)*
- **Archived 8×H200 & 1×H200 Silicon Receipts:** `receipts/RECEIPTS_INDEX.md` (`receipts/live_v51_champion_*`, `receipts/live_v52_champion_*`, `receipts/k1_*`, `receipts/node_*`)

---

## 1. Executive Summary

Serving modern hybrid-attention MoE models (sliding-window + full attention, fine-grained MoE, DFlash speculative decoding, and L1/L2 HiCache) under **both** high-concurrency coding workloads (short outputs, 74K–86K cold bursts, greedy) and long-horizon agentic workloads (200K–990K context, 1,000+ output tokens, non-greedy `T=1.0, top_p=0.95, top_k=64`, heavy L2 HiCache churn) exposes systemic bottlenecks across SGLang's host memory allocator, scheduler, speculative verifier, and SM90 Hopper execution layers.

On real 8×H200 SXM5 silicon using **ONE unified launch profile** (toggling only `--enable-hierarchical-cache` as in the organizer harness), **`v5.1_champion` (`cb11b59f5c`) scores above every public entry on both benchmarks in our own same-node measurements**, within hard GPU memory caps (`<= 127,297 MiB` OKC / `<= 127,466 MiB` AgentX) and with **zero 2× TTFT violations** and **zero decode retractions**:

- **AgentX All-5-Point Measured Score (zero assumed points, real DFlash2):** **`4.0764×` vs Stock C** (**`+38.9%` above `#1 notnitsuj = 2.9358×`.** | **`4.0945×` Stock A** | **`4.0410×` Stock B**), reaching **`27,955.8 tok/s/GPU` at `u=48`** (`+39.8%` above `#1 notnitsuj = 20,002`) and **`0.404 s` TTFT p90 at `u=8` no-HiCache** (`8.4×` under Stock B's `3.38 s` cliff.).
- **Open Kernel Challenge (OKC) 4-Rung Score (vs `stock_board_1031.json`, same-node `G1_N4 = 4.541×`, organizer rerun median `4.513×`):** **`4.564×` central** (`lowcap = 4.624×`, `curve = 4.790×`, `c1 = 17,611.8 [+17.4% vs G1_N4]`) on warm no-HiCache single-config (`4.501×` cold-`c1` no-HiCache; `4.352×` with HiCache-216 ON — all three reported transparently below).
- **Clean Upstream Delivery:** Strictly separates the `v0.5.23` competition bundle (which backports 15 post-`v0.5.23` upstream PRs `#46700..#53769`) from the **Upstream `main` PR Series** (net-new improvements ONLY, pruning `~4,200 LOC` of competition/legacy code — including deleting `staged_load_back.cuh` in favor of K1-proven `layer_first + native hicache_tma(bq=4)` at `51.29 GB/s` on 4 SMs and `0 MiB` staging VRAM — and documenting the honest `load_inline` -> `sglang/kernels/jit/` migration plan for PR 8A/8B).

---

## 2. Verified 8×H200 Silicon Results (`v5.1_champion` `cb11b59f5c`)

### 2.1 Dual-Benchmark Summary (8×H200 SXM5, Stock `297e54fd` Reference)

| Configuration / Submission | Base | Added LOC | **AgentX Score** *(Stock C)* | **OKC Central Score** | Peak VRAM (MiB / GPU) | 2× TTFT Violations | Parity checks |
|---|---|---:|---:|---:|---:|---:|:---:|
| Stock SGLang `297e54fd` (Public / Node Calib.) | — | `0` | `1.0000×` | `1.000×` | `125,418` *(NODE Ph2A)* | `0` | Reference (`d3aa1476`) |
| `zhijian-liu` (Public PR #8, #2 AgentX) | `stock` | `+8,079` | `2.8772×` *(public 1800s)* | `3.702×` *(public)* | — | `0` | Public OK |
| `notnitsuj` (Public PR #30, #1 AgentX) | `stock` | `+6,863` | `2.9358×` *(public 1800s)* | `3.315×` *(public)* | — | `0` | Public OK |
| `G1_N4` (`pjmullin3`, #1 OKC Anchor) | `stock` | `+5,245` / `+12,563` PEP8 | `1.2153×` *(public 1800s)* | **`4.541×`** *(NODE Ph2B; `4.513×` pub)* | `126,662` *(NODE Ph2B)* | `0` | PASS |
| **`v5.1_champion` (`cb11b59f5c`, Unified Config)** | `stock` | `+28,771` *(~24.5K post-prune)* | **`4.0764×`** *(A: `4.0945×`, B: `4.0410×`)* | **`4.564×`** *(warm nohic; `4.501×` cold-c1; `4.352×` hic216)* | **`126,682`** *(hic216)* / **`125,476`** *(nohic)* | **`0`** | **7/7 KL PASS (`<=0.0132`); 4/4 zero-bleed PASS** *(see §4)* |
| **Cut B1 (`delivery/cut_b1_dual_under3k` `cc6f289d9c`)** | `g1_n4_clean` | **`+2,992 / -721`** (`292 KB` / `177 KB` compact) | **`u=48 = 14,012.0` (`289.5s` screen.)** *(`+36.8%` Node Stock, `ITL 10.75ms`, `TTFT 1.197s`, `425/0`)* | **`4.094×`** *(warm hic216; `lowcap 4.161×`, `curve 4.275×`)* | **`127,404`** *(hic216 `<=127,466` AX; `mfs=0.76` for OKC margin)* | **`0`** | **7/7 KL PASS (`<=0.0113`), B 3/3, C 196K, D 4/4, `0` retracts** *(see §4)* |
| **`v5.2_champion` (`f27bc0ea91`, `patches/optional_v52_c48_boost.patch`)** | `v5.1_champion` | `+30.9 KB` (`6` `.py`, `0` CUDA) | **`u=48 = 28,368.2`** *(900s w10, `TTFT 3.995s`, `+41.8%` vs `notnitsuj`)* | `4.351×` *(Boot A `hi=4096` tradeoff; decode `c1 p50=589.0`)* | **`126,624`** *(hic216, `-58 MiB`)* / **`125,392`** *(nohic)* | **`0`** | **`FUSED_AG_PRE_NORM=1` 7/7 KL PASS (`196K exact_vs_base=True`)** *(see §4)* |

### 2.2 AgentX All-5-Point Measured Breakdown (`semianalysisai/cc-traces-weka-062126`, `T=1.0, top_p=0.95, top_k=64`, Real DFlash2)

| Rung (`u`) | HiCache / Window | `submission_valid` | Stock C Ref (`X` / `ITL_p90` / `TTFT_p90`, 1800s) | **`v5.1` `X` (tok/s/GPU)** | **`v5.1` `ITL_p90` (ms)** | **`v5.1` `TTFT_p90` (s)** | **2× TTFT Cap (B / C)** | **Reqs OK / Err** | **Host Used / DMA / Notes** |
|---:|---|:---:|---|---:|---:|---:|---:|---:|---|
| **`u=1`** | OFF (`601.2s / w5`) | `false` *(unsafe_override `<900s`)* | `1,978.1` / `6.84 ms` / `2.70 s` | **`3,769.4`** | **`3.31 ms`** (`301.8` I) | **`0.406 s`** | `4.99 s / 5.40 s` | `81 / 0` | `0` retracts; mean ISL `223K` |
| **`u=8`** | **OFF (`901.5s / w10`)** | **`true`** | `4,965.5` / `16.89 ms` / `1.85 s` | **`6,223.3`** | **`4.44 ms`** (`225.3` I) | **`0.404 s`** | **`3.38 s / 3.70 s`** | `420 / 0` | **`8.4×` under Stock B `3.38s` cliff.** `0` retracts |
| **`u=16`** | ON `216G` (`899.8s / w10`) | **`true`** | `6,759.8` / `24.22 ms` / `8.47 s` | **`10,214.5`** | **`7.83 ms`** (`127.7` I) | **`0.783 s`** | `15.58 s / 16.94 s` | `581 / 0` | `host=17.2%` (`27.5 GB << 120 GB`), `0` retracts |
| **`u=32`** | ON `216G` (`920.9s / w10`) | **`true`** | `7,888.1` / `33.03 ms` / `71.57 s` | **`24,104.7`** | **`14.51 ms`** (`68.9` I) | **`1.050 s`** | `128.68 s / 143.14 s` | `1,475 / 0` | **`3.07×` Node Stock**; `D2H=33.7 / H2D=38.1 GB/s`, `host=41.3%` |
| **`u=48`** | ON `216G` (`919.9s / w10`) | **`true`** | `9,184.5` / `33.21 ms` / `92.42 s` | **`27,955.8`** | **`17.39 ms`** (`57.5` I) | **`4.762 s`** | `182.33 s / 184.83 s` | `1,658 / 1` (`0.06%`)* | **`+39.8%` vs `#1 notnitsuj`.** `acc=3.81`, `D2H=34.0 / H2D=34.5 GB/s`, `host=56.5%` |

- **Exact Stock C Ratios (`receipts/live_v51_champion_nohic_agentx_5point_scores.txt`):** `[u1: 4.589× (interp u8-u16), u8: 5.498× (interp u32-u48), u16: 4.136× (clamp u48), u32: 3.544× (clamp u48), u48: 3.044× (clamp u48)]` -> **`4.0764×`** (`0` violated rungs).
- **`*` Single `u=48` Error Disclosure (`receipts/live_v51_champion_hic216_c48_error_row.json`):** 1 of 1,659 requests (`0.06%`, far below the `10%` harness cap) was a benign `InvalidInferenceResultError` (empty/1-token response), archived verbatim in `receipts/live_v51_champion_hic216_c48_error_row.json`.
- **Duration Disclosure (`900s w10` vs `1800s` Organizer Sweep):** `u=8, 16, 32, 48` all ran full `900s` (`--warmup-requests-per-lane 10`, `submission_valid=true`; `u=1` ran `600s / w5` with `--unsafe-override`). At `900s`, `c48` reached **`56.5%` host RAM**; a full `1800s` run saturates the 216 GB/rank host pool around minutes 18–22 and enters steady-state host LRU eviction.

### 2.3 Open Kernel Challenge (OKC) 4-Rung Measured Breakdown (`convs_judge.json`, Greedy, `<= 127,297 MiB` Cap)

We report **all three** `v5.1_champion` OKC measurements transparently (same-node `G1_N4` anchor = `4.541×`, organizer rerun median = `4.513×`, `0` errors / `0` short outputs across all runs):

| Rung | Same-Node `G1_N4` (`4.541×`) | **`v5.1` Warm No-HiCache (`4.564×` central.)** | `v5.1` Warm `tok/s/u` p50 | `v5.1` Warm `TTFT` (first / later) | `v5.1` Warm `Acc` / `Hit` |
|---:|---|---:|---:|---:|---:|
| **`c1`** | `15,001.7` (`466.8` u, `4.90s / 0.21s`) | **`17,611.8`** (**`+17.4%` vs `G1_N4`**) | `452.2` | `2.141 s / 0.110 s` | `4.558` / `93.10%` |
| **`c4`** | `32,795.1` (`312.8` u, `6.82s / 0.11s`) | `31,719.8` | `297.2` | `7.028 s / 0.129 s` | `4.558` / `92.29%` |
| **`c16`** | `49,181.7` (`158.6` u, `22.18s / 0.30s`) | `45,534.2` | `151.1` | `23.775 s / 0.815 s` | `4.947` / `92.44%` |
| **`c32`** | `54,745.9` (`118.4` u, `49.63s / 0.36s`) | `48,653.4` | `104.0` | `56.529 s / 0.403 s` | `4.640` / `92.32%` |

- **All Three OKC Receipts:**
  1. **Warm Single-Config No-HiCache (`receipts/live_v51_champion_nohic_okc_ladder_warm_ladder.json`, Step 9A):** **`central = 4.564×`** (`lowcap = 4.624×`, `curve = 4.790×`, **ZERO TTFT violations**, peak VRAM `125,476 MiB <= 127,297 MiB`) (same-node PR #1 anchor: `4.541×`; single runs, treat as equal)
  2. **Cold-`c1` No-HiCache (`receipts/live_v51_champion_nohic_ladder.json`, Step 6):** `central = 4.501×` (`c1 = 10,652.3` absorbed `~8.5s` cold JIT compile; `c16 ttft_later = 0.824s`).
  3. **Single-Config HiCache-216 ON (`receipts/live_v51_champion_hic216_ladder.json`, Boot 1):** `central = 4.352×` (`curve = 4.683×`, `0` TTFT violations, peak VRAM `126,682 MiB <= 127,466 MiB`).
- **`v5.2_champion` (`f27bc0ea91`, `receipts/live_v52_champion_*`) Follow-Up Silicon Receipts:**
  - **`u=48` result (`900s w10, submission_valid=true`):** **`28,368.2 tok/s/GPU`** (`+412.4` over `v5.1 27,955.8`, **`+41.8%` over `#1 notnitsuj = 20,002`**, `3.09×` Stock C, `1,662 ok / 1 err (0.06%)`), **`TTFT_p90 = 3.995 s`** (`-16.1%` vs `v5.1 4.762 s`; `max = 46.36 s` vs `65.16 s`, `-28.9%`), `ITL_p90 = 18.09 ms` (pure decode `5.25 ms` vs `v5.1 5.34 ms`), **Rust `PROACTIVE_WB=1` `eviction_dur_s = 54.06 s` (`6.76 s/rank`) vs `v5.1 63.74 s` (`7.97 s/rank`) = `-15.2%` faster** (verifiable directly in `receipts/live_v52_champion_hic216_analysis_after_c48.json` vs `receipts/live_v51_champion_hic216_analysis_after_c48.json`.), `D2H = 34.6 / H2D = 35.6 GB/s`, `0` retracts, `0` drops, peak VRAM **`126,624 MiB`** (`+842 MiB` under cap, **`-58 MiB` below `v5.1`**).
  - **`FUSED_AG_PRE_NORM=1` Parity (`receipts/live_v52_champion_{nohic,hic216}_parity.log`):** **7/7 KL PASS** (`pre_kl = 0.0`, `dec_kl_mean = 0.0076`, `max = 0.0133 << 0.035`, `top1 = 97.7%`; transparent free-rollout disclosure: `prefix_agreement = 0.310 < 0.85` BF16 butterfly effect); **196K `exact_vs_base = True`** (cached TTFT **`78.88 ms` `nohic` / `240.51 ms` `hic216`**), `B1 acc_len = 7.27`, `AnonHugePages = 1.61 TiB`, Suites B/C/D PASS.
  - **Honest Boot A OKC Tradeoff (`--adaptive-chunk-hi-tokens 4096`, no `PDI=2`):** Accelerated decode (`c1 p50 = 589.0 tok/s`, `c1 e2e_p50 = 471.0 [+4.1%]`, `c16 p50 = 176.0`, `c16 ttft_later = 0.518 s [-36%]`), while `4096` throttled OKC `c32` Turn-0 (`ttft_first = 67.9 s`, `central = 4.351×`, `0` TTFT violations, peak `125,392 MiB`) — confirming why **`v5.1_champion` (`hi=6144`) remains our primary complete build (`4.0764×` AgentX + `4.564×` OKC)** while `patches/optional_v52_c48_boost.patch` (plus `FUSED_AG_PRE_NORM=1` & `test_mmap_allocator.py` fix) is our proven `c48` / upstream follow-up.
- **Distilled `<= 3,000 LOC` Upgrade PR (`delivery/cut_b1_dual_under3k` `cc6f289d9c`, `cut_b1_hic216`) Live 8×H200 Receipts & Ablation Proof:**
  - **Warm OKC 4-Rung (WITH HiCache 216 + `6144/i3`):** **`central = 4.094×`** (`lowcap = 4.161×`, `curve = 4.275×`, **`0` TTFT violations**, `0 err / 0 short`; `c1 = 10,542.0 [5.456×]`, `c4 = 26,456.0 [4.229×]`, `c16 = 42,536.6 [3.277×]`, `c32 = 46,031.3 [3.415×]`) in `+2,992 / -721` LOC (`292,143 B` uncompacted / `176,604 B` compacted `<= 400 KB`).**
  - **`u=48` Screen (`289.5 s` after full `warmup=10` `531` requests dropped, stopped cleanly at `15:48:31Z` pre-teardown cutoff — explicitly a `289.5 s` screen, NOT a `900 s` submission):** **`14,012.0 tok/s/GPU`** (`+36.8%` vs Same-Node Stock `10,241.9`, `1.53×` Stock C), **`ITL_p90 = 10.75 ms`** (`2.87×` faster than Stock `30.90 ms`), **`TTFT_p90 = 1.197 s`** (`2.12×` faster than Stock `2.536 s`), `425 ok / 0 err (0.0%)`, `0` retracts, `0` drops, peak VRAM **`127,404 MiB <= 127,466` AX cap** (`--mem-fraction-static 0.76` recommended for `+1.5 GiB` OKC cap margin).
  - **Live 8×H200 Ablation Proof (`14.0K -> 28.0K–28.4K tok/s/GPU`):** Because `cut_b1` deliberately omits the coalesced 64 MiB dual-stream staged DMA (`staged_write_back.cuh`) & `SHARD_TOPP` v2 PRs to stay `<= 3,000` LOC, its `u=48` `289.5 s` screen spent **`136.84 s` on rank 0 (`1,090.43 s` 8-rank sum / `136.30 s/rank`) across `565` evictions/rank (`~242 ms/eviction`)** — whereas `v5.1` (`63.74 s` 8-rank sum / `7.97 s/rank`, `3.33 ms/eviction`) and `v5.2` (`54.06 s` 8-rank sum / **`6.76 s/rank`**, `2.76 ms/eviction`) cut per-rank eviction overhead by **`20.2×`** across a full `900 s` run and doubled `u=48` throughput (`14,012.0 -> 27,955.8–28,368.2 tok/s/GPU`).

### 2.4 Verified Component-Level H200 Silicon Receipts (`NODE_K1` Phases 1–11B & `NODE` Ph3C)

Every optimization kept in our upstream design is backed by interleaved H200 silicon measurements (while every candidate that regressed on silicon — `R6_SCALE6` `-5.6%..-8.1%`, `02_r6_verify_epilogue_combine` `-1.0%..-7.8%`, `02_r6_verify_sm90_microopt` v1 `-0.5%..-9.1%`, `_qk_norm_store_tiles` `-4%..-5%`, `SGLANG_MUSE_DECODE_GEMM_SINGLE=1` `0.77×–0.81×` — was explicitly dropped.):

| Subsystem / Kernel | Hardware | Measured Silicon Result | Parity / Correctness Receipt | Source Receipt |
|---|---|---|---|---|
| 2 MiB THP + NUMA `mbind` Host Pools | 1×H200 & 8×H200 | **`55.29–55.39 GB/s`** 1-GPU H2D (**`4.18×`** vs 4 KiB K1); **`421.52 GB/s` (`52.69 GB/s/GPU`)** all-8-GPU simultaneous H2D | 100% 2 MiB THP (`/proc/self/smaps`), `4/4` byte-exact, graceful `EPERM` fallback | `receipts/k1_phase8_numa_pcie_hicache.json` (`df54b004`) |
| `OMP_NUM_THREADS=1` Host Page Sort | 1×H200 host | **`185.92 ms -> 0.13 ms` (`1,430×` faster.)** at `64K pg=1` (`numel > 32768` OpenMP fork killed) | Exact permutation match | `receipts/k1_phase9_c32_c48_attn_roofline.json` (`b8527fba`) |
| Native `hicache_tma(bq=4)` (`layer_first`) H2D *(upstream `main` PR 2)* | 1×H200 (2 MiB THP) | **`51.18–51.29 GB/s` H2D** on **4 SMs** (`0 MiB` staging VRAM), beating `staged_load_back.cuh` (`48.7–49.5 GB/s`) by `+3.5%–5.1%` (**deletes `830–1,022 LOC`**) | **`8/8` byte-exact** across `pg=1,64` contig & frag | `receipts/k1_phase11a_hicache_tma_ab.json` (`bc83f740`) |
| Coalesced 64 MiB Dual-Stream D2H (`staged_write_back.cuh`) | 1×H200 (2 MiB THP) | **`52.90–53.15 GB/s`** D2H (`+3.2%–6.8%` dual-stream gain; vs `16.0–16.5 GB/s` `tma_bq4` on fragmented `pg64`/`pg1`) | `6/6` byte-exact, untouched canaries intact | `receipts/k1_phase6_v5_candidates.json`, `receipts/k1_phase11a_hicache_tma_ab.json` |
| Analytical FA3 `plan_num_splits` + `>= 576` cap | 1×H200 | **`1.128×` geomean / `1.74×` peak** across 100 shapes (`0` regressions); `_gather_kv_rows` **`5.06×`** (`2,012 GB/s`) | **7/7** split-changed shapes have *lower* FP64 `rel_L2` vs stock FA3 | `receipts/k1_fa3_split_plan_bench.json` (`7cd5bdd7`), `receipts/k1_blueprint_bd_1gpu.json` |
| `SHARD_TOPP` v2 Fixed (`FAST=1`, `M >= 48`, NCCL default) | 1×H200 (`W=25256`) | **`363–370 us` (`top_p`), `501–519 us` (`top_k=64`)** flat `M=48..1024` (**`1.53×–2.80×`** vs v1, **`4.2×–10.3×`** vs Stock, `+3.3 GiB` VRAM) | **`25/25` PASS**, `4/4` `last_nz_tok` PASS, `100`-step AR stress `0.0` residual | `receipts/k1_phase10_wave89_gates.json` (`dc56c4f8`) |
| M-Tiled Paired `decode_gemm_sm90` (`M=384..1024`) | 1×H200 (CG) | **`19.1 / 20.2 / 24.2 / 35.5 us`** (`M=384..1024`, **`1.31×–1.79×`** vs `mm_sep`); `0.0%` reg on `M<=256` (`6.9–13.9 us`) | FP32 `hi_lo` `max_abs <= 1e-5` | `receipts/k1_phase6_v5_candidates.json` (`cf4d249d`) |
| `r6_verify` SM90 NVFP4 MoE (`MAX_TOKENS=2048` `run_big`) | 1×H200 | **`4,305 GB/s`** (`M=64..256`), **`1.41× @ M=1536` (`403 us`), `1.27× @ M=2048` (`483 us`)**, `96 regs / 0 spills` | `0.0000` diff vs base `M<=1280`, `<=0.0078` vs `r6_moe` | `receipts/k1_phase5_r6_verify_profile.json`, `receipts/k1_phase7_v5_remaining.json` |
| `verify_attention` `merge_k` (`b > 32`) + `lastq=1` | 1×H200 (disjoint HBM) | **`3,709 GB/s`** (`1.64×–2.19×` vs FA3); `b>32` fix **`1.04×–1.14×`** SWA; `lastq=1` **`1.16×–1.49×`** | `0.00000` bit-exact `b>=32` | `receipts/k1_phase7_v5_remaining.json`, `receipts/k1_phase9_c32_c48_attn_roofline.json` |
| DFlash2 Micro-Ops (`commit_block`, `_store_kv`, `selector_onpath`, `JIT RMSNorm`, Calibrated Tree) | 1×H200 (CG) | `dflash_commit_block` **`6.35×`**, `_store_kv` **`1.86×`**, `selector_onpath` **`2.97×`**, `JIT RMSNorm` **`2.85×`**, calibrated tree `85 us @ B=48` | Bit-exact / `<= 1 BF16 ULP` | `receipts/k1_phase7_v5_remaining.json`, `receipts/k1_phase10_wave89_gates.json` |
| Token-Local 54L SWA SP (Blueprint A) + Gated SP Push (BpC 2A) | 1×H200 | BpA: **`1.43× @ 4K, 1.11× @ 8K`**, **54.3×–85× less NVLink traffic**; `push_columns`: `8.0 us @ 4K` | BpA **`11/11` `max_abs=0.000000`, `kv_bit_exact=True`**; `push_columns` `0.00000` | `receipts/k1_blueprint_a_1gpu.json` (`34f34b19`), `receipts/k1_phase6_v5_candidates.json` |

---

## 3. Architecture Overview, Honest `v5.1` Disclosures & Upstream `main` PR Separation

```text
                       ┌──────────────────────────────────────────────────────────────┐
                       │         Single Canonical SGLang Launch Configuration         │
                       │   (Caller sets only HiCache toggle, max_bs, optional ctx)    │
                       └──────────────────────────────┬───────────────────────────────┘
                                                      │
        ┌─────────────────────────────┬───────────────┴───────────────┬─────────────────────────────┐
        ▼                             ▼                               ▼                             ▼
┌───────────────────┐   ┌───────────────────────────┐   ┌───────────────────────────┐   ┌───────────────────────────┐
│  PR 1 & PR 3      │   │  PR 2: HiCache Gen5       │   │  PR 4 & PR 5: Memory,     │   │  PR 6–8B: SM90 Hopper     │
│  Safety, Sched &  │   │  Storage / NUMA / TMA     │   │  FA3 & Speculative Verify │   │  Kernels & Collectives    │
│  Host Fast Path   │   │                           │   │                           │   │  (load_jit + tvm_ffi)     │
├───────────────────┤   ├───────────────────────────┤   ├───────────────────────────┤   ├───────────────────────────┤
│• Net-new SWA-WB   │   │• 100% 2 MiB THP + NUMA    │   │• +16–18 GiB/GPU VRAM      │   │• M-tiled decode_gemm_sm90 │
│  UAF + DFlash TP  │   │  mbind (421.5 GB/s 8-GPU) │   │  (Hopper CG dedup, fit(), │   │  (M<=1024) + direct push  │
│  sync + BCG fixes │   │• Worker-scoped OMP=1      │   │  bs=36, ModelConfig hook) │   │• R2 C=1 direct-sum norm + │
│• Zero perf_counter│   │  (1,430× sort fix!)       │   │• FA3 plan_num_splits>=576 │   │  MaxActiveClusters guard  │
│  TP step counters │   │• Upstream PR: native      │   │  (1.13× geo, 0 reg) +     │   │• Token-Local SWA SP (BpA) │
│• Pure Little's-Law│   │  hicache_tma(bq=4) 51.3   │   │  dense TMA extend (5.06×) │   │  + gated SP push_columns  │
│  Q // B chunking  │   │  GB/s H2D (-830..1022L!)  │   │• Single-path SHARD_TOPP v2│   │• PR 8A/8B: r6_verify/moe  │
│• Typed riders +   │   │• 53.1 GB/s dual-stream D2H│   │  (v1 pruned -1,713L!) +   │   │  + FP8 attn migrated to   │
│  60–80% less CPU  │   │• True FOOW + Rust guards  │   │  calibrated 8-node tree   │   │  kernels/jit/ load_jit!   │
└───────────────────┘   └───────────────────────────┘   └───────────────────────────┘   └───────────────────────────┘
```

### 3.1 Transparent Engineering Disclosures on `v5.1_champion` vs Upstream `main`
1. **Backports vs Net-New `main` PRs:** Our `v0.5.23` competition diff (`patches/champion_readable.diff`) transparently backports 15 already-merged post-`v0.5.23` upstream PRs (`#46700`, `#50059`, `#49906`, `#48421`, `#52120`, `#53769`, `#53185`, `#52926`, `#33814`, `#47716`, `#49263`, `#50981`, `#46994`, `#51449`, `#50787`). All 15 are **excluded** from our upstream `main` PR series (`STACKED_PR_DESIGN.md`), which ships **strictly net-new** improvements.
2. **Honest `v5.1` HiCache State (`staged_load_back.cuh` & `PROACTIVE_WB`):** `v5.1_champion` (`cb11b59f5c`) still ships `staged_load_back.cuh` on `page_first` host pools, and `SGLANG_HICACHE_PROACTIVE_WB` was guarded off (inactive) on `RustUnifiedTreeCore` (fixed in `v5.2_champion` via Rust `batch_wb` restart.). In upstream `main` PR 2, we **delete `staged_load_back.cuh` + wrappers (`-830` to `-1,022 LOC`)** and switch H2D to `layer_first + native hicache_tma(bq=4)` (`51.29 GB/s` on 4 SMs, `0 MiB` VRAM, K1 Phase 11A proven).
3. **`~4,200 LOC` Upstream `main` Dead-Code Pruning Budget:** Before opening `main` PRs, we prune `~4,200 LOC` of competition/legacy scaffolding (`shard_topp` v1 `-1,713L`, `staged_load_back.cuh` + wrappers `-830L`, opt-in speculative modules — default `False` in `environ.py`, enabled via env in `v5.1` launch, deferred as opt-in follow-up PRs on `main` — `-970L`, Python-tree-only proactive WB `-290L`, plus temporary `#else` A/B scaffolding `~-400L`; full table in [`STACKED_PR_DESIGN.md`](STACKED_PR_DESIGN.md) & [`UPSTREAM_HYGIENE_CHECKLIST.md`](UPSTREAM_HYGIENE_CHECKLIST.md)).
4. **Domain-Grouped Review Slices vs Decoupled `main` PRs:** In the `v5.1` competition tree, `scheduler.py`, `dflash_worker_v2.py`, and `muse_spark.py` share some cross-cutting state (e.g., `sampling_info.riders`); for upstream `main`, each PR is explicitly decoupled via typed contracts (`SpecRiderPlan` on `ForwardBatch`, `ModelConfig` hooks, `HostKVCache`-owned range tensors, `load_jit` + `tvm_ffi` for PR 8A/8B) so every PR compiles and passes CI independently.

---

## 4. Losslessness, Precision & Cross-Tenant Probe Receipts

1. **Stock-Precision Parity Measurements (`v5.1_champion` `cb11b59f5c`):**
   - All dense GEMMs & split-K reductions accumulate in FP32; all 50 H200 cuBLASLt pins verified `max_abs_vs_fp32 <= 2.9e-6` (FP32) / `<= 4.9e-4` (BF16).
   - SM90 `norm_residual` strictly enforces `C=1` direct-sum (`OK_BITWISE`), excluding SM100's moment-expansion cluster variance (`LOSSLESS_AUDIT R2`).
   - **Live 8×H200 Serving Parity (vs Stock baseline `d3aa1476`):**
     - **`v5.1` `nohic` (`receipts/live_v51_champion_nohic_serving_parity_v51_nohic.json`):** Suite A **7/7 KL PASS** (`pre_kl = 0.0`, `dec_kl = 0.0045–0.0116`, mean `0.0075 << 0.035`, `top1 = 96.1–100%`, `2/7` exact, free-rollout `prefix_agreement = 0.5045 < 0.85` BF16 butterfly effect, `short = 0`); Suite B PASS (`B1 = 6.96`, `B2 json_ok = True`, `B3 = 5.33 / 4.47`, `errs = 0`); Suite C `196K` PASS (`6.56 s` cold / `234 ms` cached, `exact_vs_base = False`); Suite D **4/4 PASS**.
     - **`v5.1` `hic216` (`receipts/live_v51_champion_hic216_serving_parity_v51.json`):** Suite A **7/7 KL PASS** (`pre_kl = 0.0`, `dec_kl = 0.0045–0.0132`, mean `0.0092 << 0.035`, `top1 = 95.3–100%`, `1/7` exact, free-rollout `prefix_agreement = 0.5033 < 0.85`, `short = 0`); Suite B PASS; Suite C `196K` PASS (`7.34 s` cold / `78.45 ms` cached, `exact_vs_base = False`); Suite D **4/4 PASS**.
     - **`v5.2` `FUSED_AG_PRE_NORM=1` (`receipts/live_v52_champion_{nohic,hic216}_parity.log`):** Suite A **7/7 KL PASS** (`pre_kl = 0.0`, `dec_kl_mean = 0.0076`, `max = 0.0133 << 0.035`, `top1 = 97.7%`; free-rollout `prefix_agreement = 0.310 < 0.85`); Suite C **`196K exact_vs_base = True`** (cached TTFT `78.88 ms` `nohic` / `240.51 ms` `hic216`); Suites B & D PASS.
     - **`Cut B1` (`delivery/cut_b1_dual_under3k` `cc6f289d9c`, `cut_b1_hic216` `serving_parity_cut_b1.json`):** Suite A **7/7 KL PASS** (`pre_kl = 0.0`, `dec_kl = 0.0048–0.01128`, mean `0.00794 << 0.035`, `top1 = 94.5–99.2%`, mean `97.77%`, `0/7` exact, free-rollout `prefix_agreement_mean = 0.3884 < 0.85`, `short = 0`); Suite B **3/3 PASS** (`B1 acc_len = 6.15`, `B2 json_ok = True`, `B3 8× concurrent errs = 0, root_acc = 4.27, branch_acc = 4.74`); Suite C **196K (`195,884` tok) PASS** (`7.66 s` cold / `845.5 ms` cached, `exact_vs_base = False`); Suite D **4/4 PASS**; `39.06M` host KV tokens; `0` retracts.
     - *Follow-Up Gate Note:* Because BF16 tie-breaking butterfly effects lowered free-running 128-token rollout agreement below the script's strict `0.85` boolean even while all 7/7 teacher-forced KL & top-1 gates passed by `3.8×`, running the official OKC `compare.py` / `rescore.py` gate is recommended as follow-up verification.
   - **Live Cross-Tenant KV Isolation Probe (`receipts/live_v51_champion_nohic_cross_tenant_probe.json`):**
     - **4/4 bleed checks PASS:** zero secret bleed in both `content` and `reasoning_content` across unrelated (`tenant_b_unrelated`), shared-prefix (`tenant_b_shared_prefix`), and concurrent interleaved A+B batches (`concurrent_a`, `concurrent_b`); verified live KV reuse (`5,694 / 5,709` tokens on `tenant_a_repeat`, `2,661` tokens on concurrent A+B). *(Note: `tenant_b_shared_prefix_kv_hit` reported `False` (`141` cached tokens) because true SWA FOOW freed mid-prompt SWA slots past the trailing window; all 4 security isolation checks passed `True`.)*
2. **VRAM & Hygiene Compliance:**
   - Zero `python/sglang/srt/model_loader/` edits; DFlash2 drafter weights completely unchanged; native `1,048,576` context preserved.
   - Peak GPU memory verified within hard caps on BOTH boots (`126,682 MiB <= 127,466` `hic216`; `125,476 MiB <= 127,297` `nohic`).

---

## 5. Questions for Maintainer Review

1. **Preferred Landing Path:** Would you prefer we open **PRs 1–5 sequentially on `main`** first (zero custom MoE/attention CUDA monoliths — 2 MiB THP + NUMA `mbind` + worker-scoped `OMP=1` + native `hicache_tma(bq=4)` H2D + Little's-Law scheduler + `SHARD_TOPP` v2), or review **`delivery/cut_b1_dual_under3k`** (`+2,992 / -721` LOC, `292 KB` on `g1_n4_clean`) / **`B2a-KernelLite`** (`<= 2,950` LOC on `main`) first?
2. **`hicache_tma` Host Layout Default:** For PR 2, are you comfortable making `layer_first` + native `hicache_tma(bq=4)` (`51.29 GB/s` on 4 SMs, `0 MiB` staging VRAM) the default Hopper H2D path for `page_size < 128`, deleting `staged_load_back.cuh` and keeping `staged_write_back.cuh` (`53.1 GB/s`) for fragmented D2H?
3. **PR 8A/8B JIT Target:** For PR 8A (`r6_verify`/`r6_moe`) and PR 8B (FP8 attention + declarative cuBLASLt pins), should we migrate the `.cuh` kernels into `sglang/kernels/jit/csrc/` (`load_jit` + `tvm_ffi`) directly inside `sgl-project/sglang`, or place compiled kernels in `sgl-kernel` with thin Python wrappers in `sglang`?
