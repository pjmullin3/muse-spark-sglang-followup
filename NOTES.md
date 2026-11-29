# Release Notes, Artifact Accounting & Verification Proofs

- **Base Commit:** `297e54fd105e974cdf401e5b4d20253a22c16f90` (`lmsysorg/sglang:v0.5.23`)
- **Champion Ref:** `v5.1_champion` (`cb11b59f5c0ce161677c1e89fa26d1b70cb62645`)
- **Headline Cut B1 Ref:** `delivery/cut_b1_dual_under3k` on `g1_n4_clean` (`185e0fbcb8`)
- **Generated (UTC):** `2026-11-29T15:25:24Z`

## 1. Exact Artifact Accounting

| Artifact | Track | Base | Files | `+LOC / -LOC` | Exact Bytes | Margin / Budget | SHA-16 | Local Check |
|---|---|---|---:|---:|---:|---|---|---|
| `patches/champion_readable.diff` | Primary (Clean) | `stock` | 132 | `+28,771 / -1,011` | `1,472,853 B` | Dev/Upstream | `54a30a0356cb086b` | `PASS` |
| `patches/headline_pr_under3k_loc.diff` | Primary (`<= 3K LOC` Cut B1) | `g1_n4_clean` | 57 | **`+2,992 / -721`** | **`292,143 B`** | `<= 3,000 LOC` & `< 400 KB` | `ed272f3aa167d8f0` | `PASS` |
| `patches/cut_b1_full_on_stock.diff` | Primary (Cut B1 Full) | `stock` | 87 | `+15,025 / -483` | `783,329 B` | Live 8×H200: Warm OKC `4.094×` (0 TTFT viol., HiC 216), `u=48` `289.5s` screen `14,012.0 tok/s/GPU` @ `10.75ms` ITL / `1.197s` TTFT (`0` err, `127,404 MiB`), `7/7` KL PASS (`max=0.01128`, `pref=0.388`) | `02ef5d35c312669f` | `PASS` |
| `patches/optional_v52_c48_boost.patch` | Experimental (`v5.2` delta) | `v5.1_champion` | 6 | `+203 / -225` | `30,882 B` | `u=48 28,368.2 tok/s/GPU`, `TTFT 3.995s`, eviction `-15.2%` (`54.06s vs 63.74s`), `OKC 4.351×`, `7/7` KL PASS (`dec=0.0076`, `196K exact=True`) | `6a51f33d75ee3c46` | `PASS` |
| `patches/bonus_star/bonus_star_upgrade_on_g1n4_uncompacted.diff` | Bonus Star (Opt C Readable) | `g1_n4_clean` | 57 | `+2,992 / -721` | **`292,143 B`** | **YES (`+107,857 B` free.)** | `ed272f3aa167d8f0` | `PASS` |
| `patches/bonus_star/bonus_star_upgrade_on_g1n4_under400kb.diff` | Bonus Star (Opt C Compact) | `g1_n4_clean` | 57 | `+1,396 / -713` | **`176,604 B`** | **YES (`+223,396 B` free.)** | `b867ac6489a9f00a` | `PASS` |
| `patches/bonus_star/bonus_star_full_compacted.diff` | Bonus Star (Full Floor) | `stock` | 132 | `+10,367 / -1,013` | `903,678 B` | `~804 KB` active floor | `2f2351bf0e794a71` | `PASS` |

## 2. Domain-Grouped 8-Slice Sequential Equivalence Proof

- **Label:** Domain-grouped review slices of the frozen champion bundle (Slices 1–4 contain ZERO `muse_spark*` files; apply all 8 together onto `stock`. Independent mergeable upstream `main` PRs decouple the 27 cross-module imports per `docs/STACKED_PR_DESIGN.md`).
- **Sequential `git apply pr_01..pr_08` on `stock`:** `PASS`
- **Bit-Exact Tree Match vs `champion_readable.diff`:** `True`
- **Python `ast.parse` + `py_compile`:** `117` files PASS

## 3. Bundled Upstream Proposal Documents (`docs/`) & Bonus-Star Proof

- [`docs/JUSTIN_RFC_DRAFT.md`](docs/JUSTIN_RFC_DRAFT.md) — Executive upstream RFC & architecture rationale
- [`docs/SINGLE_CONFIG_UNIFICATION_SPEC.md`](docs/SINGLE_CONFIG_UNIFICATION_SPEC.md) — Single-config dual-workload launch & runtime dispatch proof
- [`docs/STACKED_PR_DESIGN.md`](docs/STACKED_PR_DESIGN.md) — Net-new upstream `main` PR separation, `load_inline -> load_jit` plan & Cut B matrix
- [`docs/UPSTREAM_HYGIENE_CHECKLIST.md`](docs/UPSTREAM_HYGIENE_CHECKLIST.md) — Env var consolidation, global state audit & silicon-kill exclusions
- [`patches/bonus_star/NOTES_400KB.md`](patches/bonus_star/NOTES_400KB.md) — Exact `~804 KB` active byte-floor proof & Option C / B2 comparison
