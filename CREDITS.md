# Credits

This build starts from my own Open Kernel Challenge entry (PR #1) and adds two kinds of work: new code, and code adapted from other public entries in the [challenge repository](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pulls). This file says which is which, as best I can tell.

Thank you to everyone whose entry is listed here. If something is missing or wrongly attributed, please tell me and I will fix it.

## How this list was built

I compared every added line of `patches/champion_readable.diff` against every added line of the 29 other public serving PRs, ignoring whitespace and lines shorter than 24 characters.

- Distinct substantial lines added by this build: about 11,900.
- Of those, already in my own PR #1: about 1,900.
- Of the rest, also present in another public PR: about 1,270.

That last figure is a lower bound. Many entries were byte-compacted to fit the challenge size limit and this build was reformatted, so adapted code that changed shape does not match line for line.

## Files adapted from other entries

| File in this build | Source entry | How close |
|---|---|---|
| `srt/distributed/device_communicators/shm_cpu_all_reduce.py` | PR #30 (`notnitsuj`) | Near copy (73 of 74 lines) |
| `kernels/jit/csrc/muse_spark/all_gather_rms_norm.cuh`, `kernels/ops/communication/muse_spark_all_gather.py` | PR #10 (`saarthak314`) | Near copy (104 of 109 lines in the kernel) |
| `srt/model_executor/runner_utils/pool.py` (graph pool pre-carve) | PR #5 (`gogowhy`) | Mostly theirs (35 of 44 lines) |
| `srt/model_executor/runner_backend/cuda_graph_dedup_mixin.py` (Hopper CUDA graph dedup) | PR #5 (`gogowhy`) | About half |
| `srt/entrypoints/openai/parallel_prompt_encode.py`, `serving_chat.py` (prefix encode cache, tokenizer fast paths) | PR #6 (`AlexCuadron`), with lines also in PR #29 (`solumos`) | About half |
| `srt/speculative/dflash_slot_prompt_lookup.py`, `kernels/ops/speculative/slot_prompt_lookup.py` (prompt lookup under sampling) | PR #30 (`notnitsuj`) | Their design, reworked to index by KV slot (about 45% shared) |
| `kernels/jit/csrc/gemm/decode_gemm_sm90.cuh` (paired decode GEMM) | PR #3 (`LeshengJin`) | Their kernel, extended to larger row counts (about a quarter shared) |
| `srt/layers/muse_spark/muse_spark_token_local_attn.py` (token-local sliding-window attention) | PR #6 (`AlexCuadron`) | Their design, extended (about a fifth shared) |
| `kernels/ops/memory/small_copy.py` | PR #7 (`Fangzhou66`) | Mostly theirs (12 of 16 lines) |
| `srt/managers/cache_controller.py` | PR #8 (`zhijian-liu`) | Some lines (14 of 55) |
| `kernels/jit/csrc/kvcacheio/staged_write_back.cuh` | PR #13 (`jt914`), PR #4 (`ZhimaoL`) | Some lines (about 13%) |

Paths are relative to `python/sglang/`.

## Ideas taken from reading other entries

These shaped the design even where little code matches:

- Freeing sliding-window KV slots behind the window, with a guard for the first chunk: PR #3 (`LeshengJin`) and PR #8 (`zhijian-liu`).
- Keeping speculative verify and prompt lookup active under sampling, and syncing draft tokens across ranks: PR #30 (`notnitsuj`).
- An on-path selector walk for the drafter under sampling: PR #14 (`YounesElhjouji`).

This list is probably incomplete. Reading all thirty entries shaped many smaller choices.

## What is new here

The larger pieces that do not come from another entry:

- The HiCache host path: huge-page and NUMA-bound host pools, coalesced write-back, the worker-scoped thread fix for the page sort, and the eviction work (slice 2).
- The sharded top-p sampler and its verify integration (slice 5).
- The queue-depth chunk scheduler and typed verify riders (slice 3).
- The high-batch extensions to the verify attention and NVFP4 MoE kernels from PR #1 (slices 6 and 8).
- The integration itself: one launch config that holds the OKC result while running the AgentX sweep.
