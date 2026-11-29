# Muse Spark on SGLang Patch Proposal: 
# Fit for both #1 on OKC and AgentX

Project prepared for Justin Wang and the SGLang maintainers. Works as an extension to my #1 serving patch to better fit AgentX.
Author: PJ (`pjmullin3`). Base: `lmsysorg/sglang:v0.5.23` (`297e54fd10`). Hardware: 8x H200.

An additional gift for such a great competition :)

This is a follow-up to my Open Kernel Challenge serving entry (PR #1). My entry scored first on the OKC serving ladder but 20th on the AgentX sweep: my patch never turned on HiCache, and several of its fast paths only ran under greedy decoding. This repo fixes that and combines it with the strongest ideas from the other public entries (credited in [CREDITS.md](CREDITS.md)).

Sharing this for it to be of use and maximize the Muse Spark work going into SGLang. Nothing here needs to land as a unit. Take whatever helps.

Every number is my own thorough measurement on one rented 8x H200 node. None of it is organizer-scored. Please read [What is not proven yet](#what-is-not-proven-yet) if you need to retest a number.

## What's New:

- **One launch config serves both workloads.** The same build and flags run the greedy OKC ladder and the sampled AgentX sweep. Only `--enable-hierarchical-cache` changes. Measured: OKC-style 4.35x to 4.56x, AgentX-style 4.08x. For reference, PR #1 was 4.51x and 1.22x, and the top AgentX entry (PR #30) was 3.31x and 2.94x.
- **HiCache holds up at 32 and 48 users** (slices 1 and 2, no Muse-specific files). Host KV pools sit on 2 MiB huge pages with NUMA binding, and GPU-to-host write-back is coalesced. Eviction costs about 3.3 ms each; a cut without this work measured about 242 ms each. At 48 users: 27,956 tok/s/GPU with TTFT p90 of 4.8 s.
- **A small host fix worth taking alone.** The HiCache page sort was forking OpenMP threads on every call. Scoping the worker to one thread took that sort from 185.9 ms to 0.13 ms at 64K pages.
- **Fast paths stay on under sampling** (`T=1.0`, `top_p=0.95`). In PR #1, speculative verify, prompt lookup and the unread-row skips were gated on greedy decoding, so AgentX never used them. Here they run for sampled requests, with a sharded top-p sampler (slice 5). At 8 users: ITL p90 4.4 ms and TTFT p90 0.40 s.
- **Prefill chunk size follows queue depth** (slice 3). Together with the HiCache work this gives TTFT p90 of 1.05 s at 32 users, against 13.0 s for PR #30 and 71.6 s for stock in the organizer sweep.
- **It fits the memory cap with 1M context left on.** Peak 126,682 MiB per GPU with HiCache on, under the stock + 2 GB cap of 127,466 MiB (slice 4).
- **High-batch kernels are extended toward the AgentX batch sizes** (slices 6 to 8, Hopper and Muse-specific). Verify attention, the NVFP4 MoE path and the paired decode GEMM now take 1,024 to 2,048 rows, where PR #1 stopped at smaller batches and fell back to the stock path.
- **A small version exists.** `patches/headline_pr_under3k_loc.diff` is +2,992 / -721 lines on top of PR #1 and measures 4.09x OKC-style with HiCache on. It leaves out the write-back and sampler work, which is why it reaches 14.0K tok/s/GPU at 48 users where the full build reaches 28.0K.

## Results

| Build | OKC-style score | AgentX-style score | Who measured |
|---|---:|---:|---|
| Stock SGLang v0.5.23 | 1.00x | 1.00x | organizers |
| PR #30 (`notnitsuj`), top AgentX entry | 3.31x | 2.94x | organizers |
| PR #8 (`zhijian-liu`) | 3.70x | 2.88x | organizers |
| PR #1 (`pjmullin3`), top OKC entry | 4.51x (4.54x on my node) | 1.22x | organizers |
| **This repo, full build** (`patches/champion_readable.diff`) | **4.35x to 4.56x** | **4.08x** | me, one node |
| This repo, small cut (`patches/headline_pr_under3k_loc.diff`) | 4.09x (HiCache on) | not measured | me, one node |

The three OKC-style runs of the full build were 4.35x (HiCache on), 4.50x (HiCache off, cold) and 4.56x (HiCache off, warm). PR #1 measured 4.54x on the same node. Treat the full build as equal to PR #1 on OKC, not better: each is a single run, and per-rung throughput at 4, 16 and 32 conversations is 3% to 11% below PR #1.

### AgentX Setup, per rung

Organizer columns are from the public sweep (1800 s). My column is 900 s per rung on my node (600 s at 1 user).

| Users | Stock reference: tok/s/GPU, ITL p90, TTFT p90 | PR #30 public | This repo, full build |
|---:|---|---|---|
| 1 | 1,978 / 6.84 ms / 2.70 s | 2,372 / 4.50 ms / 0.71 s | **3,769 / 3.31 ms / 0.41 s** |
| 8 | 4,965 / 16.89 ms / 1.85 s | 5,862 / 6.26 ms / 0.53 s | **6,223 / 4.44 ms / 0.40 s** |
| 16 | 6,760 / 24.22 ms / 8.47 s | 9,344 / 9.11 ms / 0.77 s | **10,215 / 7.83 ms / 0.78 s** |
| 32 | 7,888 / 33.03 ms / 71.57 s | 19,880 / 13.42 ms / 12.96 s | **24,105 / 14.51 ms / 1.05 s** |
| 48 | 9,185 / 33.21 ms / 92.42 s | 20,002 / 14.27 ms / 29.06 s | **27,956 / 17.39 ms / 4.76 s** |

Note that ITL p90 at 32 and 48 users is slightly worse than PR #30. The gain there is throughput and TTFT.

An optional follow-up patch (`patches/optional_v52_c48_boost.patch`, six Python files) measured 28,368 tok/s/GPU and TTFT p90 of 4.0 s at 48 users, at the cost of a lower OKC-style score (4.35x).

## Size

- The full build is 1.47 MB, +28,771 lines on v0.5.23. About 618 KB of that is PR #1 itself in readable form.
- New since PR #1: +17,015 / -1,526 lines.
- Two slices hold most of the new code: the sampler and drafter work (slice 5, 431 KB) and the Hopper MoE and attention kernels (slice 8, 341 KB).
- The HiCache host path is slice 2: 205 KB, about 3,100 added lines. The ablation in the first section points to it as the main source of the 48-user gain, so it is the piece I would look at first.
- The full diff is kept at this size on purpose. It is the exact build the measurements were taken on. A pruned and rebased version would be smaller but would need to be measured again.

## Angles for further proof

- **Self-measured, one node, one run per rung.** No repeats, so no run-to-run spread.
- **Shorter runs than the organizer sweep.** AgentX rungs ran 900 s where the organizers run 1800 s. The 1-user rung ran 600 s and the harness marks it invalid for that reason. At 900 s the host KV pool was 56% full at 48 users. A full 1800 s run would fill it and settle into steady eviction, which I have not measured.
- **The AgentX score leans on one rung.** Three of the five score points (four against one of the two stock machines) are set by the 48-user throughput alone, which is the rung most exposed to the duration caveat above.
- **The AgentX score is my own computation.** `tests/agentx_score.py` is a reimplementation of the scoring formula. It reproduces the 28 public scores to within 0.0013. It is not the organizers' tool.
- **Greedy outputs are not token-identical to stock.** Prefill logits match exactly. Decode logits are close (teacher-forced KL 0.0045 to 0.0132, top-1 agreement 95% to 100%). But free-running greedy outputs agree with stock for only about half of a 128-token continuation on average, and the parity script's overall verdict prints `FAIL` for that reason (see `receipts/*parity.log`). I have not run the same check on PR #1 or on stock against itself, so I do not know how much of this is ordinary floating-point reordering. The organizers' `compare.py` and `rescore.py` were not run. This should be settled before any kernel work merges.
- **The cross-tenant probe is a prompt-level check, not a security proof.** Its four bleed checks pass. Its overall flag reads `false` because one cache-hit-size threshold was not met.
- **The eight slices are review slices, not independent PRs.** `patches/stacked/` splits the full build by area and reproduces it exactly when all eight are applied. Each slice applies on its own, but the code has 27 cross-slice imports, so they do not run independently yet. Slices 1 to 5 touch no Muse-specific files, though slices 1 and 4 still define some `SGLANG_MUSE_*` flags.
- **It needs pruning and a rebase.** The base is v0.5.23 and includes backports of 15 PRs already on `main`. About 4,200 lines are dead or default-off code kept so the patch matches the measured build byte for byte. See `docs/STACKED_PR_DESIGN.md`.
- **One request failed at 48 users** (1 of 1,659, an empty response). It is archived in `receipts/live_v51_champion_hic216_c48_error_row.json`.

## Credits

A meaningful part of this build is adapted from other public challenge entries, including PR #30, PR #10, PR #6, PR #5, PR #3 and PR #8. [CREDITS.md](CREDITS.md) lists which files and from which PR.

## Where to look

| If you want | Open |
|---|---|
| The model-agnostic pieces first | `patches/stacked/pr_01` to `pr_05`, then `docs/STACKED_PR_DESIGN.md` |
| The whole build as one diff on v0.5.23 | `patches/champion_readable.diff` (132 files, +28,771 / -1,011) |
| The small version on top of PR #1 | `patches/headline_pr_under3k_loc.diff` |
| How the parts fit together | `ARCHITECTURE.md` |
| Full tables and per-component measurements | `docs/DETAILED_RESULTS.md`, `docs/JUSTIN_RFC_DRAFT.md` |
| Raw measurement files | `receipts/` (index in `receipts/RECEIPTS_INDEX.md`) |
| Commands to rerun on 8x H200 | `REPRODUCE.md` |
| Open questions for maintainers | `docs/JUSTIN_RFC_DRAFT.md`, section 5 |

## Check the package offline

This applies every patch to a clean v0.5.23 tree, parses the Python, and confirms the eight slices rebuild the same tree as the single diff. It needs no GPU.

```bash
python3 tests/verify_package_local.py --sglang-repo /path/to/sglang
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
