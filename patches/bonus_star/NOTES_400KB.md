# Bonus-Star `<= 400,000 B` Exact Byte-Floor Proof & Option Comparison

> **Zero-Overfitting Stance:** Track 1 (`patches/champion_readable.diff` + `patches/stacked/` + `patches/headline_pr_under3k_loc.diff`) is our primary, uncompacted, upstream-grade deliverable with ZERO byte-golfing and ZERO performance sacrifice. Track 2 (`patches/bonus_star/`) provides exact AST/bytecode/C-token-verified byte accounting for contest-margin comparison.

## 1. Exact Mathematical Byte Floor of the full build (`v5.1_champion` `4.0764×` AX + `4.564×` warm OKC)

| Accounting Layer (`stock..champion`, `max` tier, `0` tabs, `errs=0`) | Files | Compacted Bytes | vs `400,000 B` | Runtime Impact |
|---|---:|---:|---:|---|
| **Full `v5.1_champion` (`bonus_star_full_compacted.diff`)** | `132` | **`903,678 B`** | `+503,678 B` | Full `4.0764×` AX + `4.564×` warm OKC |
| `−` 6 Dead / Default-OFF-in-`environ.py` / Superseded Whole Files (`staged_load_back.cuh` `15.4K`, `dflash_selector_transition` `7.1K`, opt-in `slot_prompt_lookup`×2 `9.1K` [default `False` in `environ.py`, opt-in enabled via `v5.1` env & deferred on `main`], `disagg`/`ngram` `1.8K`) | `-6` | `-33,391 B` *(exact)* | `~870 KB` | `0.0%` default loss *(opt-in `SLOT_PROMPT_LOOKUP` deferred)* |
| `−` Dead `shard_topp.py` v1 (`41.0K`) + OFF `symm_mem` (`1.4K`) + opt-in `StochasticProposalCalibrator` (`5.1K`, default `False` in `environ.py`, opt-in enabled via `v5.1` env & deferred on `main`) | *sub-file* | `-47,521 B` *(exact)* | `~823 KB` | `0.0%` default loss (v2-only = `50,433 B`; opt-in calib deferred) |
| `−` Staged-H2D py wrappers (`~11K`) + `dflash_worker_v2` OFF hooks (`~8K`) | *sub-file* | `~-19,000 B` | **`~804 KB`** | `0.0%` loss |
| **RUNTIME-ACTIVE FLOOR FOR BOTH WORKLOADS** | **`126`** | **`~804 KB`** | **`~2.01×` cap** | **`G1_N4` (`401,755 B` 0-tab floor) + active AgentX stack (`~402 KB`)** |

**Why the full build Cannot Fit in `<= 400,000 B`:** `G1_N4` (`g1_n4_clean`, 70 files, `#1 OKC 4.541×`) alone has an irreducible `max`-tier floor of **`401,755 B`** (`0` tabs; original `G1_N4.ho.diff` with tabs was `399,226 B`, `+774 B` free). Adding the active post-`G1_N4` AgentX + Unified stack (`~402 KB` active net) puts the full build strictly at **`~804 KB`**.

## 2. Honest `<= 400,000 B` Cuts Comparison

| Cut | Base | Exact Bytes | Headroom vs `400 KB` | Verification | Notes |
|---|---|---:|---:|---|---|
| **Option C (Bundled, Uncompacted):** `bonus_star_upgrade_on_g1n4_uncompacted.diff` | `g1_n4_clean` | **`292,143 B`** | **`+107,857 B`** | `+2,992 LOC <= 3,000`, `tabs=0`, PASS | Full `G1_N4` upgrade Cut B1 upgrade fits `< 400 KB` **EVEN UNCOMPACTED.** |
| **Option C (Bundled, Compacted `max`):** `bonus_star_upgrade_on_g1n4_under400kb.diff` | `g1_n4_clean` | **`176,604 B`** | **`+223,396 B`** | `py=54/54`, `c=3/3`, `dsl=54/54`, `apply=PASS` | Zero-overfit contest-margin upgrade delta (`0` tabs, `maxL=384`). |
| **Option B2 (Standalone Preview Path):** `stock..Cut_B1` minus 7 prefill monoliths + HiCache Gen5 + FA3 SplitPlan (or `SHARD_TOPP v2`) | `stock` | `~397 KB` *(67-file `r6_verify` base = `283,845 B` measured, `0` err)* | `+~3 KB` | Retains `r6_verify.cu` (`ITL_8 < 6.84 ms`) + `dflash_worker_v2` + `muse_spark` + HiCache Gen5 | Drops 7 prefill/OKC monoliths (`attention_kernels`, `r6_moe.cu`, `stream_gemm.cu`, `dflash_prompt_lookup`, `layernorm_sp`, `sp_collective_gemm`). Not bundled unbenchmarked unless passed via `--compact-ref`. |

## 3. Compaction Rules & Automated Equivalence Proof (`compaction_proof.json`)

- **Python:** Strip patch-added comments, docstrings, blank lines -> 1-space indentation on all-added blocks (`0` tabs, preserving `textwrap.dedent` for Triton/CuTe `dslchk`) -> bytecode-verified local variable shortening (`exec_sig_nodoc`) -> bracketed joining, operator/paren cleanup, simple-suite inlining, and `;`-joining on non-JIT simple statements (`<= 385` cols).
- **CUDA/C++:** Strip patch-added comments & blank lines -> minimal token spacing -> macro/PTX-asm whitespace & block-scope scalar `const` stripping (proven 5/5 SM90a cubin bit-identical in `G1_N4`) -> line joining (`<= 385` cols), verified via `ctoks_pp` token-stream equality.
- **Diff Container:** `git diff --minimal` hybrid headers (`diff --git` + `new file mode 100644` for new files only; minimal 0/1 context verified via `git apply --summary` + `git apply --check` + `ast.parse` + `py_compile`).
