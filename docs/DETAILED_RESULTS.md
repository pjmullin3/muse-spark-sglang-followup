# SGLang Unified High-Throughput, Low-ITL Serving Stack (Hopper SM90 · Hybrid SWA + MoE + DFlash2 + HiCache)

> Long-form working notes from the measurement campaign. [README.md](../README.md) is the corrected summary; where wording differs, the README is right.

- **Prepared for:** Justin Wang & SGLang Core Maintainers (`sgl-project/sglang`)
- **Author:** PJ Mullin (`@pjmullin3`)
- **Competition Bundle Base:** `297e54fd105e974cdf401e5b4d20253a22c16f90` (`lmsysorg/sglang:v0.5.23`) -> `v5.1_champion` (`cb11b59f5c`)
- **Upstream `main` PR Series:** Net-new upstream PRs ONLY (excludes the 15 post-`v0.5.23` PRs `#46700..#53769` already merged on `main`, prunes `~4,200 LOC` of competition-bundle dead/dual-path code, deletes `staged_load_back.cuh` in favor of native `hicache_tma(bq=4)`, and migrates PR 8A/8B from `load_inline` -> `sglang/kernels/jit/` + `tvm_ffi` — see [`docs/STACKED_PR_DESIGN.md`](STACKED_PR_DESIGN.md))
- **Generated (UTC):** `2026-11-29T15:25:24Z`

---

## Dual-Track Delivery Overview

This repository provides **two cleanly separated tracks** built from the exact same verified codebase:

1. **Track 1 — Primary Deliverable (Upstream-Grade Readable Patches, ZERO Byte-Compaction):**
   - **Full Champion (`patches/champion_readable.diff`):** Clean 4-space PEP-8 Python + Google 2-space CUDA (`132` files, `+28,771 / -1,011` LOC, `1,472,853 B`, `tabs=0`, `sha16=54a30a0356cb086b`).
   - **8 Domain-Grouped Review Slices (`patches/stacked/pr_01..pr_08.diff`):** Slices 1–4 are strictly **100% model-agnostic** SGLang infrastructure (**zero `muse_spark*` files**); Slice 5 isolates `SHARD_TOPP` v2 + DFlash2; Slices 6–8 isolate SM90 Hopper collectives, Muse Spark model/SWA-SP integration (`muse_spark_hook.py`, `muse_spark_qk_norm_rope_store.py`, `muse_spark_token_local_attn.py`), and `muse_spark_kernels/`.
     > **Important Stacking Note:** `patches/stacked/pr_01..pr_08.diff` are **domain-grouped review slices of the frozen competition champion bundle** — apply all 8 together onto `stock` (verified **100% bit-identical** to `champion_readable.diff`). Independent mergeable upstream `main` PRs decouple the 27 cross-module imports per [`docs/STACKED_PR_DESIGN.md`](STACKED_PR_DESIGN.md).
   - **`<= 3,000 LOC` Headline PR (`patches/headline_pr_under3k_loc.diff`):** Clean readable Cut B1 upgrade on `g1_n4_clean` (`57` files, **`+2,992 / -721` LOC <= `3,000`**, `292,143 B`, `tabs=0`, `sha16=ed272f3aa167d8f0`; companion full diff vs `stock` in `patches/cut_b1_full_on_stock.diff`, `783,329 B`). Live 8×H200 verified: **Warm OKC `4.094×`** + **`u=48` `289.5s` screen `14,012.0 tok/s/GPU` @ `10.75 ms` ITL, `1.197 s` TTFT** + `7/7` KL parity PASS (`receipts/live_cut_b1_hic216_*`).
   - **Optional Experimental `u=48` Boost (`patches/optional_v52_c48_boost.patch`):** Incremental `v5.2` delta on `v5.1_champion` (`6` files, `+203 / -225` LOC, `30,882 B`, `f27bc0ea91`, `sha16=6a51f33d75ee3c46`, `git apply --check` PASS on `cb11b59f5c`) pushing `u=48` to `28,368.2 tok/s/GPU` (`TTFT_p90=3.995 s`, `FUSED_AG_PRE_NORM=1`, Rust `PROACTIVE_WB=1`).
   - **Full Upstream Proposal Suite (`docs/`):** [`JUSTIN_RFC_DRAFT.md`](JUSTIN_RFC_DRAFT.md), [`SINGLE_CONFIG_UNIFICATION_SPEC.md`](SINGLE_CONFIG_UNIFICATION_SPEC.md), [`STACKED_PR_DESIGN.md`](STACKED_PR_DESIGN.md), and [`UPSTREAM_HYGIENE_CHECKLIST.md`](UPSTREAM_HYGIENE_CHECKLIST.md).
2. **Track 2 — Optional Bonus Star (`patches/bonus_star/`, Exact `<= 400,000 B` Accounting, Zero Overfitting):**
   - **Option C — Upgrade on top of PR #1 (`bonus_star_upgrade_on_g1n4_under400kb.diff`):** `g1_n4_clean..delivery/cut_b1_dual_under3k` fits inside `<= 400,000 B` **EVEN UNCOMPACTED** (`292,143 B`, `+107,857 B` free, saved at `bonus_star_upgrade_on_g1n4_uncompacted.diff`), and compacts losslessly via AST/bytecode/C-token verification to **`176,604 B`** (`+223,396 B` headroom, `py=54/54`, `c=3/3`, `dsl=54/54`, `apply=PASS`).
   - **Full Champion Compacted (`bonus_star_full_compacted.diff`):** Full `v5.1_champion` losslessly compacted = **`903,678 B`** (`py=117/117`, `c=15/15`, `dsl=117/117`, `apply=PASS`). As proven mathematically in [`patches/bonus_star/NOTES_400KB.md`](../patches/bonus_star/NOTES_400KB.md), `G1_N4` alone has an irreducible `401,755 B` (0-tab) floor and the true runtime-active floor for both workloads is `~804 KB` (`G1_N4` `401.8 KB` + active AgentX stack `~402 KB`), whereas Option B2 (omitting 7 prefill-only monoliths from `Cut B1`) fits standalone on `stock` in `~397 KB`.

---

## Measured 8×H200 Results (Same-Node Baselines & Champion Receipts)

| Submission / Cut | Base | Files | Added LOC | **AgentX Score** | **OKC Central Score** | Peak VRAM (MiB) | 2× TTFT Viol. | Lossless Parity |
|---|---|---:|---:|---|---|---:|:---:|---|
| Stock SGLang (`297e54fd`) | — | 0 | `0` | `1.0000×` | `1.000×` | `125,418` *(Ph2A)* | `0` | Reference (`d3aa1476`) |
| `zhijian-liu` (Public PR #8, #2 AX) | `stock` | 89 | `+8,079` | `2.8772×` *(pub 1800s)* | `3.702×` *(pub)* | — | `0` | Public OK |
| `notnitsuj` (Public PR #30, #1 AX) | `stock` | 71 | `+6,863` | `2.9358×` *(pub 1800s)* | `3.315×` *(pub)* | — | `0` | Public OK |
| `G1_N4` (`pjmullin3`, #1 OKC Anchor) | `stock` | 70 | `+5,245` / `+12,563` PEP8 | `1.2153×` *(pub 1800s)* | **`4.541×`** *(node; `4.513×` pub)* | `126,662` *(Ph2B)* | `0` | PASS |
| **Full Champion (`v5.1_champion`)** | `stock` | `132` | `+28,771` | **`4.0764×`** *(Stock C)* / `4.0945×` *(A)* / `4.0410×` *(B)* | **`4.564×`** *(warm nohic)* / `4.501×` *(cold)* / `4.352×` *(hic216)* | `126,682` | `0` | `7/7` KL PASS (`pre=0.0`, `dec=0.0075 << 0.035`, `top1=98.2%`, `pref=0.504`) |
| *Experimental `v5.2_champion` (`optional_v52_c48_boost.patch` on `v5.1`)* | `v5.1` (`f27bc0ea91`) | `6` | `+203 / -225` (`30,882 B`) | `u=48`: **`28,368.2 tok/s/GPU`** *(`+41.8%` vs `#1 notnitsuj`, `TTFT_p90=3.995s`, `ITL_p90=18.09ms`, Rust `PROACTIVE_WB=1` eviction `54.06s vs 63.74s` 8-rank sum = `6.76s vs 7.97s/rank`, **`-15.2%`** faster)* | `4.351×` *(nohic w/ `4096`)* | `126,624` | `0` | `7/7` KL PASS (`pre_kl=0.0`, `dec_kl_mean=0.0076`, `max=0.0133 << 0.035`, `top1=97.7%`; free-rollout `prefix_agreement=0.310 < 0.85`); `196K exact_vs_base=True` (`78.88 ms` nohic / `240.51 ms` hic216) |
| **Headline Cut B1 (`<= 3,000 LOC` on `G1_N4`)** | `g1_n4_clean` | `57` | `+2,992` (`292,143 B` / `176.6 KB` compact) | **`u=48` (`289.5s` screen, NOT 900s sub.):** **`14,012.0 tok/s/GPU`** *(`+36.8%` vs Node Stock `10,241.9`, `1.53×` Stock C; `ITL_p90=10.75 ms` `2.87×` faster; `TTFT_p90=1.197 s` `2.12×` faster; `425 ok / 0 err`)* | **`4.094×`** *(warm w/ HiC 216 + `6144/i3`; `lowcap=4.161×`, `curve=4.275×`)* | `127,404` *(<= AX cap; `mfs=0.76` rec. for +1.5 GiB OKC margin)* | `0` | `7/7` KL PASS (`pre=0.0`, `dec_mean=0.0079`, `max=0.01128`, `top1=94.5–99.2%`, `pref=0.388`); Suites B `3/3` (`B1 acc=6.15`, `B3 8×=4.74`), C `196K 7.66s`, D `4/4`, `39.06M` host KV, `0` retracts |

> **Full Measurement, Error, Ablation & Isolation Transparency:**
> - **Run Durations vs 1800s Reference:** Live 8×H200 `v5.1` AgentX rungs `u=8, 16, 32, 48` ran **`900s` with `--warmup-requests-per-lane 10`** (`submission_valid=true`, vs `1800s` reference); `u=1` ran **`601.2s` with `warmup=5`** (flagged `unsafe_override` by the duration validator; explicitly disclosed). `cut_b1_hic216` `u=48` ran a **`289.5s` screen** after full `warmup=10` (`531` requests dropped, stopped cleanly at pre-teardown cutoff `15:48:31Z`; explicitly labeled a `289.5s` screen, NOT a `900s` submission).
> - **Live Ablation Proof (`cut_b1` vs Full Champion `v5.1`/`v5.2`):** Because `cut_b1` (`<= 3,000 LOC` / `176.6 KB`) intentionally omits `DUAL_WB`, `PROACTIVE_WB`, `STAGED_H2D`, and `SHARD_TOPP` v2, its live `c48` run spent **`136.84 s` per rank across `565` evictions (`242.2 ms/eviction`**, 8-rank sum `1,090.43 s` / `4,520` evictions, `0` retracts, `0` drops; [`receipts/live_cut_b1_hic216_c48_metrics_after.txt`](../receipts/live_cut_b1_hic216_c48_metrics_after.txt)) vs `v5.1`/`v5.2` (`7.97 s` / `6.76 s` per rank -> **`27,955.8–28,368.2 tok/s/GPU`**), empirically proving why PRs 2 & 3 unlock the **`2.0×`** high-concurrency jump (`14,012 -> 27,956–28,368 tok/s/GPU`).
> - **Error Transparency (`c48`):** `u=48` recorded `1,658` OK and **`1` transient error (`1/1,659 = 0.06%`, `submission_valid=true` under `< 10%` cap, `agentx-harness` `failed_request_threshold=0.10`)** — archived verbatim in [`receipts/live_v51_champion_hic216_c48_error_row.json`](../receipts/live_v51_champion_hic216_c48_error_row.json) (`InvalidInferenceResultError` empty-content response on a `14,862`-tok aux turn, zero crash/OOM); `u=1, 8, 16, 32` recorded `0` errors.
> - **Cross-Tenant KV Isolation Probe:** Live 8×H200 probe ([`receipts/live_v51_champion_nohic_cross_tenant_probe.json`](../receipts/live_v51_champion_nohic_cross_tenant_probe.json)) verified **`4/4` zero cross-tenant bleed** checks PASS (`unrelated`, `shared_prefix`, `concurrent_a`, `concurrent_b`).
> - **Lossless Serving Parity Details:** `7/7` greedy prompts pass Stock-baseline top-20 logprob KL bounds (`pre_kl = 0.0`, `dec_kl = 0.0075` mean / `0.0116` max `<< 0.035`, `top1 = 98.2%`, `prefix_agreement_mean = 0.504` under allowed fp32 accumulation reordering; HiCache-ON parity `dec_kl = 0.0092`, `top1 = 98.0%`, `prefix = 0.503`; Suites B non-greedy streaming/reasoning/tool-call/8× branching, C `195,884`-tok long-context, and D `3/3 HTTP 400 + /health 200` security bounds all PASS; `retract_delta = 0.0`).

### AgentX 5-Rung Breakdown (`semianalysisai/cc-traces-weka-062126`, `T=1.0, top_p=0.95, top_k=64`)

| Rung (`u`) | HiCache | Stock C Ref (`X` / `ITL_p90` / `TTFT_p90`, 1800s) | Champion `X` (tok/s/GPU) | Champion `ITL_p90` (ms) | Champion `TTFT_p90` (s) | 2× TTFT Cap (Stock B / C) | Acc Len (`/metrics` delta) | Duration & Errors |
|---:|:---:|---|---:|---:|---:|---:|---:|---|
| **`u=1`** | OFF | `1,978.1` / `6.84 ms` / `2.70 s` | **`3,769.4`** | `3.31 ms` | `0.406 s` | `4.99 s / 5.40 s` | `3.43` *(log `3.66`)* | `601s` *(unsafe_override)* · err `0/81` |
| **`u=8`** | **OFF** | `4,965.5` / `16.89 ms` / `1.85 s` | **`6,223.3`** | `4.44 ms` | `0.404 s` | **`3.38 s / 3.70 s`** | `3.55` *(log `3.72`)* | `902s` · err `0/420` |
| **`u=16`** | ON (`216G`) | `6,759.8` / `24.22 ms` / `8.47 s` | **`10,214.5`** | `7.83 ms` | `0.783 s` | `15.58 s / 16.94 s` | `3.81` *(log `3.77`)* | `900s` · err `0/581` |
| **`u=32`** | ON (`216G`) | `7,888.1` / `33.03 ms` / `71.57 s` | **`24,104.7`** | `14.51 ms` | `1.050 s` | `128.68 s / 143.14 s` | `3.68` *(log `3.75`)* | `921s` · err `0/1475` |
| **`u=48`** | ON (`216G`) | `9,184.5` / `33.21 ms` / `92.42 s` | **`27,955.8`** | `17.39 ms` | `4.762 s` | `182.33 s / 184.83 s` | `3.61` *(log `3.81`)* | `920s` · err `1/1659` |

### OKC 4-Rung Serving Breakdown (`convs_judge.json`, Greedy, `<= 127,297 MiB` Cap)

| Rung | Same-Node `G1_N4` Anchor (`4.541×`, `e2e_p50`) | Champion `tok/s/GPU` | Champion `tok/s/user` `e2e_p50` *(decode `p50`)* | First-Turn TTFT p90 | Later-Turn TTFT p90 | Mean Acc Len |
|---:|---|---:|---:|---:|---:|---:|
| **`c1`** | `15,001.7` (`466.8` u, `4.90s / 0.21s`) | **`17,611.8`** | `452.2` *(575.8)* | `2.14 s` | `0.110 s` | `4.56` |
| **`c4`** | `32,795.1` (`312.8` u, `6.82s / 0.11s`) | **`31,719.8`** | `297.2` *(353.8)* | `7.03 s` | `0.129 s` | `4.56` |
| **`c16`** | `49,181.7` (`158.6` u, `22.18s / 0.30s`) | **`45,534.2`** | `151.1` *(171.1)* | `23.77 s` | **`0.815 s`** *(< 0.816s cap)* | `4.95` |
| **`c32`** | `54,745.9` (`118.4` u, `49.63s / 0.36s`) | **`48,653.4`** | `104.0` *(116.1)* | `56.53 s` | `0.403 s` | `4.64` |

---

## Domain-Grouped Review Slices (`patches/stacked/`)

*(Apply all 8 slices together onto `stock` -> verified 100% bit-identical to `champion_readable.diff`. Independent mergeable upstream `main` PRs decouple the 27 cross-module imports per [`docs/STACKED_PR_DESIGN.md`](STACKED_PR_DESIGN.md).)*

| Slice # | Patch File | Scope | Files | Added / Deleted LOC | Diff Size | SHA-16 |
|---:|---|---|---:|---:|---:|---|
| **1** | `pr_01_correctness_safety.diff` | 100% Model-Agnostic | 13 | `+412 / -62` | `41,564 B` | `1d491ca8a4a5ea69` |
| **2** | `pr_02_hicache_gen5.diff` | 100% Model-Agnostic | 28 | `+3,293 / -303` | `204,790 B` | `97af1da4b336ce45` |
| **3** | `pr_03_unified_scheduler_riders.diff` | 100% Model-Agnostic | 16 | `+1,715 / -188` | `130,501 B` | `49233982f60c12dc` |
| **4** | `pr_04_vram_reclaim_fa3_1m.diff` | 100% Model-Agnostic | 16 | `+947 / -80` | `72,884 B` | `b04c77401a576b42` |
| **5** | `pr_05_sharded_topp_dflash.diff` | Model-Agnostic Spec | 14 | `+9,313 / -158` | `430,667 B` | `e4b60b384e0945ee` |
| **6** | `pr_06_sm90_collectives_decode_gemm.diff` | SM90 Hopper / SP | 25 | `+2,298 / -112` | `136,489 B` | `1e5284e463dbcb85` |
| **7** | `pr_07_token_local_swa_sp.diff` | Hybrid SWA / Muse | 5 | `+2,066 / -100` | `115,046 B` | `6871066d765e89b2` |
| **8** | `pr_08_sm90_nvfp4_moe_fp8_attn.diff` | Isolated Provider | 15 | `+8,727 / -8` | `340,912 B` | `bfa0d73cd6061961` |

---

## Quick Verification (1 Command, Offline, Read-Only)

```bash
python3 tests/verify_package_local.py --sglang-repo /path/to/sglang
```

See [`ARCHITECTURE.md`](../ARCHITECTURE.md), [`NOTES.md`](../NOTES.md), [`REPRODUCE.md`](../REPRODUCE.md), [`patches/bonus_star/NOTES_400KB.md`](../patches/bonus_star/NOTES_400KB.md), [`docs/JUSTIN_RFC_DRAFT.md`](JUSTIN_RFC_DRAFT.md), and [`receipts/RECEIPTS_INDEX.md`](../receipts/RECEIPTS_INDEX.md) for full upstream RFC design, disclosures, silicon receipts, and 8×H200 reproduction commands.
