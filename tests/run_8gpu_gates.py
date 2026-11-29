#!/usr/bin/env python3
"""8-GPU H200 Full TP=8 Verification & Microbench Gate Runner (<2 min inside `sglang_ax`).

Run BEFORE booting the 8-GPU SGLang server (uses all 8 H200s for real NVSwitch TP=8):
  1. `torchrun --standalone --nproc_per_node=8 test_shard_topp_gpu.py --mode dist`
     -> Real 8-GPU NVSwitch NCCL TP=8 verification (V=202,048, W=25,256, B=1..128),
        cross-rank bit-exactness across all 8 GPUs, all edge cases, and real 8-GPU
        SHARD_TOPP vs Stock full-gather + FlashInfer Top-P + Alg-2 latency speedup!
  2. `CUDA_VISIBLE_DEVICES=0 python3 test_kernels_highbatch_gpu.py`
     -> Full 1-GPU high-batch attention, ragged >2^21 extend, r6_verify, pre_norm_k,
        HiCache staged PCIe Gen5 DMA, and HTTP ingress security bounds.
  3. Optionally (`--with-gemm-bench`): runs `../highbatch_kernels/bench_highbatch_gemm.py --quick`
     to sweep missing `_PINS` (`M=288..1024`).

Usage:
  python3 run_8gpu_gates.py --out-dir /data/runs/gates_8gpu
  python3 run_8gpu_gates.py --quick --out-dir /data/runs/gates_8gpu_quick
  python3 run_8gpu_gates.py --nproc 8 --with-gemm-bench --out-dir /data/runs/gates_8gpu_full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _find_torchrun() -> List[str]:
    tr = shutil.which("torchrun")
    if tr:
        return [tr]
    return [sys.executable, "-m", "torch.distributed.run"]


def _run_step(name: str, cmd: List[str], env: Dict[str, str], json_path: Optional[Path]) -> Dict[str, Any]:
    print(f"\n{'=' * 78}\n>>> [8-GPU GATE: {name}] {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    elapsed = round(time.time() - t0, 2)
    payload: Optional[Dict[str, Any]] = None
    if json_path is not None and json_path.is_file():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            payload = {"parse_error": str(exc)}
    passed = proc.returncode == 0 and (payload is None or bool(payload.get("passed", True)))
    highlights: Dict[str, Any] = {}
    if isinstance(payload, dict):
        if name == "shard_topp_8gpu":
            bench = payload.get("benchmark") or []
            b48 = next((r for r in bench if r.get("bs") == 48), {})
            b128 = next((r for r in bench if r.get("bs") == 128), bench[-1] if bench else {})
            highlights = {
                "cases": f"{payload.get('cases_passed')}/{payload.get('cases_total')}",
                "b48_ms": f"{b48.get('stock_ms')}->{b48.get('shard_topp_ms')} ({b48.get('speedup_x')}x)" if b48 else None,
                "b128_ms": f"{b128.get('stock_ms')}->{b128.get('shard_topp_ms')} ({b128.get('speedup_x')}x)" if b128 else None,
                "b128_vram_mb": f"{b128.get('stock_peak_temp_mb')}->{b128.get('shard_topp_peak_temp_mb')}" if b128 else None,
            }
        elif name == "kernels_highbatch_gpu0":
            suites = payload.get("suites") or {}
            hc_cases = (suites.get("hicache") or {}).get("cases") or []
            d2h = next((c for c in hc_cases if c.get("name") == "staged_write_back_coalesced_full"), {})
            h2d = next((c for c in hc_cases if c.get("name") in ("staged_load_back_coalesced_full", "hicache_h2d_pf_to_lf_full")), {})
            highlights = {
                "subsuites": {k: bool(v.get("passed")) for k, v in suites.items()},
                "cta_b48": ((suites.get("verify") or {}).get("cta_checks") or {}).get("cta_b48_swa_actual"),
                "d2h_gbps": d2h.get("pcie_gbps"),
                "h2d_gbps": h2d.get("pcie_gbps"),
            }
    return {
        "name": name,
        "returncode": proc.returncode,
        "passed": passed,
        "elapsed_s": elapsed,
        "json_path": str(json_path) if (json_path and json_path.is_file()) else None,
        "sha256": payload.get("sha256") if isinstance(payload, dict) else None,
        "highlights": highlights,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="8-GPU H200 Full TP=8 Verification Gate Runner")
    ap.add_argument("--nproc", type=int, default=8, help="Number of GPUs for distributed TP=8 test (default: 8)")
    ap.add_argument("--master-port", type=int, default=29517, help="Rendezvous port for torchrun")
    ap.add_argument("--out-dir", default="/tmp/gpu_gates_8gpu", help="Directory for JSON receipts")
    ap.add_argument("--quick", action="store_true", help="Fast profile (<60s)")
    ap.add_argument("--shard-topp-path", default=None, help="Explicit path to shard_topp_kernels.py")
    ap.add_argument("--allow-unpatched-security", action="store_true", help="Warn on unpatched security gate")
    ap.add_argument("--with-gemm-bench", action="store_true", help="Also run bench_highbatch_gemm.py --quick on GPU 0")
    ap.add_argument("--skip-kernels", action="store_true", help="Only run 8-GPU distributed SHARD_TOPP gate")
    args = ap.parse_args()

    t0 = time.time()
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env.setdefault("NCCL_DEBUG", "WARN")
    base_env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    steps_out: List[Dict[str, Any]] = []

    # Step 1: Real 8-GPU NVSwitch TP=8 SHARD_TOPP Verification & Speedup Bench
    jp_dist = out_dir / "shard_topp_8gpu.json"
    cmd_dist = [
        *_find_torchrun(),
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={args.nproc}",
        f"--master_port={args.master_port}",
        str(here / "test_shard_topp_gpu.py"),
        "--mode",
        "dist",
        "--json-out",
        str(jp_dist),
    ]
    if args.quick:
        cmd_dist.append("--quick")
    if args.shard_topp_path:
        cmd_dist.extend(["--shard-topp-path", args.shard_topp_path])
    steps_out.append(_run_step("shard_topp_8gpu", cmd_dist, base_env, jp_dist))

    # Step 2: 1-GPU High-Batch Kernels, Long-Ctx Attention, HiCache DMA & Security Gate on GPU 0
    if not args.skip_kernels:
        jp_kern = out_dir / "kernels_highbatch_gpu0.json"
        env0 = base_env.copy()
        env0["CUDA_VISIBLE_DEVICES"] = "0"
        cmd_kern = [
            sys.executable,
            str(here / "test_kernels_highbatch_gpu.py"),
            "--json-out",
            str(jp_kern),
        ]
        if args.quick:
            cmd_kern.append("--quick")
        if args.allow_unpatched_security:
            cmd_kern.append("--allow-unpatched-security")
        steps_out.append(_run_step("kernels_highbatch_gpu0", cmd_kern, env0, jp_kern))

    # Step 3 (Optional): High-Batch GEMM _PINS Microbench on GPU 0
    if args.with_gemm_bench:
        gemm_script = here.parent / "highbatch_kernels" / "bench_highbatch_gemm.py"
        if gemm_script.is_file():
            env0 = base_env.copy()
            env0["CUDA_VISIBLE_DEVICES"] = "0"
            cmd_gemm = [sys.executable, str(gemm_script), "--quick"]
            steps_out.append(_run_step("bench_highbatch_gemm", cmd_gemm, env0, None))
        else:
            print(f"[WARN] bench_highbatch_gemm.py not found at {gemm_script}; skipping.", flush=True)

    all_passed = bool(steps_out) and all(s["passed"] for s in steps_out)
    summary = {
        "runner": "run_8gpu_gates",
        "nproc": args.nproc,
        "passed": all_passed,
        "elapsed_s": round(time.time() - t0, 2),
        "steps": steps_out,
    }
    summary["sha256"] = hashlib.sha256(
        json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]

    summary_path = out_dir / "summary_8gpu.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 78}\n=== 8-GPU GATE SUMMARY ({summary['elapsed_s']}s, sha16={summary['sha256']}) ===", flush=True)
    for s in steps_out:
        print(
            f"  [{'PASS' if s['passed'] else 'FAIL'}] {s['name']:24s} | {s['elapsed_s']:5.1f}s "
            f"| sha16={s['sha256']} | {json.dumps(s['highlights'])}",
            flush=True,
        )
    print(f"OVERALL VERDICT: {'PASS' if all_passed else 'FAIL'} | receipt -> {summary_path}\n{'=' * 78}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
