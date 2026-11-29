# Reproduction & Verification Guide (8×H200 SXM5)

## 1. Environment & Base Checkout

- **Container Image:** `lmsysorg/sglang:v0.5.23` (`torch 2.14.1+cu130`, `sglang` base `297e54fd105e974cdf401e5b4d20253a22c16f90`)
- **Hardware:** 8× NVIDIA H200 SXM5 (143,771 MiB HBM3e, NVSwitch multicast enabled, x86_64 host)
- **Models:** `Muse-Spark-Open-816B-A42B-NVFP4` + `RadixArk/Muse-Spark-Open-DFlash2` (unchanged weights)

## 2. Applying the Patches

```bash
git checkout 297e54fd105e974cdf401e5b4d20253a22c16f90
# Option A: Full readable champion in one diff
git apply --check patches/champion_readable.diff && git apply patches/champion_readable.diff

# Option B: Apply all 8 domain-grouped review slices together (verified bit-identical to Option A;
#           apply all 8 together — independent upstream `main` PRs decouple cross-module imports per docs/STACKED_PR_DESIGN.md)
for p in patches/stacked/pr_*.diff; do
  git apply --check "$p" && git apply "$p"
done

# Option C: Cut B1 <= 3,000 LOC Headline PR (also <= 400 KB uncompacted!) on top of `g1_n4_clean` (185e0fbcb8)
git checkout 185e0fbcb8bd76c8113c3c6e8647965271e5efd0
git apply --check patches/headline_pr_under3k_loc.diff && git apply patches/headline_pr_under3k_loc.diff
# Or apply the companion full Cut B1 diff directly onto `stock`:
# git checkout 297e54fd105e974cdf401e5b4d20253a22c16f90 && git apply patches/cut_b1_full_on_stock.diff

# Option D (Bonus Star Option C, compacted <= 200 KB): apply onto `g1_n4_clean` (185e0fbcb8)
git checkout 185e0fbcb8bd76c8113c3c6e8647965271e5efd0
git apply --check patches/bonus_star/bonus_star_upgrade_on_g1n4_under400kb.diff && \
  git apply patches/bonus_star/bonus_star_upgrade_on_g1n4_under400kb.diff
```

## 3. Offline Package Verification (< 5s, Zero GPU)

```bash
python3 tests/verify_package_local.py --sglang-repo /path/to/sglang
```

## 4. Pre-Boot 8-GPU Kernel & TP=8 Gate (< 2 min)

```bash
python3 tests/run_8gpu_gates.py --nproc 8 --out-dir /data/runs/gates_8gpu_final
```

## 5. Unified 8×H200 Server Launch (`v5.1_champion` Exact Profile)

```bash
ulimit -n 65536
export OMP_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=16
export SGLANG_MUSE_SLOT_PROMPT_LOOKUP=1
export SGLANG_MUSE_STOCHASTIC_PROPOSAL_CALIB=1
export SGLANG_MUSE_SHARD_TOPP_FAST=1
export SGLANG_MUSE_SHARD_TOPP_SYMM_MEM=0
export SGLANG_HICACHE_STAGED_H2D=1
export SGLANG_HICACHE_DUAL_WB=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_MUSE_FUSED_AG_PRE_NORM=0

python3 -m sglang.launch_server \
  --model-path /data/hf/Muse-Spark-Open-816B-A42B-NVFP4 \
  --tp-size 8 --ep-size 8 \
  --quantization modelopt_fp4 \
  --kv-cache-dtype fp8_e4m3 \
  --attention-backend fa3 \
  --mm-feature-transport cpu \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /data/hf/Muse-Spark-Open-DFlash2 \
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
  --mem-fraction-static 0.77 \
  --reasoning-parser muse --tool-call-parser muse \
  --enable-cache-report --enable-metrics --enable-http2 \
  --tokenizer-worker-num 4
  # Harness-controlled infrastructure bounds (see docs/SINGLE_CONFIG_UNIFICATION_SPEC.md):
  #   OKC:    --context-length 131072 --max-running-requests 32 --cuda-graph-max-bs-decode 32
  #   AgentX: --max-running-requests 128 --cuda-graph-max-bs-decode 64|128 [--enable-hierarchical-cache --hicache-size 120|216]
  # Note: `--shortest-prefill-age-sec 30.0` converts deterministically to `age_steps = max(1.0, 30.0 * 10.0) = 300`
  #       on the TP-uniform `_spf_step` counter (eliminating wall-clock TP divergence).
```

## 6. Live Serving Parity, OKC 4-Rung & AgentX 5-Rung Suites

```bash
# 1. Serving lossless parity vs stock baseline (Suites A-D)
python3 tests/test_lossless_parity_serving.py \
  --url http://127.0.0.1:30000 \
  --compare-baseline /data/runs/parity_stock.json \
  --live-security-probe \
  --json-out /data/runs/serving_parity_champion.json

# 2. OKC 4-rung ladder (c1, c4, c16, c32)
python3 /data/okc_bench/run_ladder.py \
  --rungs 1x1x2,4x1x2,16x1x2,32x1x1 --client ids --flush \
  --out-dir /data/runs/champion_okc

# 3. AgentX 5-rung sweep (u=1, 8 HiCache OFF; u=16, 32, 48 HiCache ON)
python3 tests/agentx_score.py score --csv /data/runs/champion_ax/points.csv --stock C
```
