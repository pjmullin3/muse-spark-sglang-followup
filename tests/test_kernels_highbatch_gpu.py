#!/usr/bin/env python3
"""1-GPU H200 Verification & Microbench Suite for High-Batch Kernels, Long-Context
Attention, HiCache Staged PCIe DMA, and HTTP Ingress Security Bounds.

Sub-suites (all runnable together in <60s on 1x H200 inside `sglang_ax`):
  1. `verify_attention`: b in [1, 16, 32, 48, 64, 96, 128] x seq_len in [2K, 32K, 131K, 262K]
     (both SWA and Full layers) vs tiled FP32 + Stock FA3 reference; asserts max_abs,
     rel_L2 <= stock band, KV write-back parity, and exact CTA count 132 at b=48 (no dim3(0) at b>132).
  2. `extend_attention` (ragged `nt_off[B+1]`): 16x200K (>2^21!), extreme ragged 1x262K+15x4K,
     mixed SWA ragged, and compact `lastq=1` vs FP32 + Stock FA3 reference.
  3. `r6_verify` (M=256, 384, 512, 1024) + `pre_norm_k` (M=256, 512, 1024, odd M, 2048)
     vs r6_moe + FP32 PyTorch MoE dequant + FlashInfer rmsnorm.
  4. `staged_write_back.cuh` (+ optional `staged_load_back.cuh` & H2D baseline):
     coalesced runs, fragmented `dst_indices` with canary slots, and dual-`cudaHostRegister`
     chunk boundary straddle; bitwise equality + measured PCIe Gen5 GB/s.
  5. HTTP ingress security bounds: negative & >=vocab_size `input_ids` rejection check.

Usage:
  CUDA_VISIBLE_DEVICES=0 python3 test_kernels_highbatch_gpu.py --json-out /tmp/highbatch_1gpu.json
  CUDA_VISIBLE_DEVICES=0 python3 test_kernels_highbatch_gpu.py --quick
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

VOCAB_SIZE = 202_048
NUM_Q_HEADS = 16  # 128 / TP8
NUM_KV_HEADS = 2  # 16 / TP8
HEAD_DIM = 64
SWA_WINDOW = 2048  # effective window = 2047 (key >= pos - 2047)
MUSE_QK_SCALE = 5.4730064863875 * (HEAD_DIM**-0.5)  # exact Muse Spark Open scaling
NORM_EPS = 1e-5
FP8_MAX = 448.0

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


# ---------------------------------------------------------------------------
# Timing & Error Helpers
# ---------------------------------------------------------------------------
def bench_us(fn, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def err_metrics(actual: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    a = actual.float()
    r = ref.float()
    diff = a - r
    max_abs = float(diff.abs().max().item())
    denom = float(r.norm().item())
    rel_l2 = float(diff.norm().item()) / max(denom, 1e-12)
    return max_abs, rel_l2


def make_cos_sin_cache(max_pos: int, head_dim: int = HEAD_DIM, base: float = 500000.0, device: torch.device = None) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # [max_pos, head_dim/2]
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()  # [max_pos, head_dim] fp32


def _rms_norm_no_weight(x: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rstd


def _apply_interleaved_rope_fp32(x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE matching MuseSpark1x (is_neox_style=False, pairs (2j, 2j+1))."""
    d = x.shape[-1]
    cs = cos_sin[positions.long()].float()  # [..., d]
    cos = cs[..., : d // 2].unsqueeze(-2)  # [..., 1, d/2]
    sin = cs[..., d // 2 :].unsqueeze(-2)
    x_pair = x.float().reshape(*x.shape[:-1], d // 2, 2)
    x0, x1 = x_pair[..., 0], x_pair[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, y1], dim=-1).reshape_as(x)


def _norm_gate_fp32(attn_out: torch.Tensor, gate: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
    """Per-head weightless RMSNorm (eps=1e-5) * sigmoid(gate)."""
    normed = _rms_norm_no_weight(attn_out, eps=eps)
    return (normed * torch.sigmoid(gate.float())).to(torch.bfloat16)


@torch.no_grad()
def tiled_fp32_attention_ref(
    q_fp32: torch.Tensor,  # [L, 16, 64] fp32
    k_cache_fp8: torch.Tensor,  # [N_pool, 2, 64] fp8
    v_cache_fp8: torch.Tensor,  # [N_pool, 2, 64] fp8
    pt_row: torch.Tensor,  # [prefix + L] int32
    prefix_len: int,
    *,
    sliding_window: int,  # 2048 for SWA, 0 for Full
    scaling: float,
    k_new_fp32: Optional[torch.Tensor] = None,  # [L, 2, 64] fp32 (if verify hasn't written yet)
    v_new_fp32: Optional[torch.Tensor] = None,  # [L, 2, 64] fp32
    tile_k: int = 8192,
) -> torch.Tensor:
    """Memory-bounded exact FP32 online-softmax causal/SWA GQA reference.
    Handles seq_len up to 1M in <64 MB VRAM!"""
    L = q_fp32.shape[0]
    dev = q_fp32.device
    total_k = prefix_len + L
    k_lo_global = max(0, prefix_len - (sliding_window - 1)) if sliding_window > 0 else 0

    # Group Q as [2, 8, L, 64] for GQA (8 Q heads per KV head)
    q_g = q_fp32.view(L, NUM_KV_HEADS, NUM_Q_HEADS // NUM_KV_HEADS, HEAD_DIM).permute(1, 2, 0, 3).contiguous()
    # Online softmax accumulators: [2, 8, L, 64], [2, 8, L, 1], [2, 8, L, 1]
    acc = torch.zeros_like(q_g, dtype=torch.float32)
    m_i = torch.full((NUM_KV_HEADS, NUM_Q_HEADS // NUM_KV_HEADS, L, 1), -float("inf"), dtype=torch.float32, device=dev)
    l_i = torch.zeros_like(m_i)

    q_pos = torch.arange(prefix_len, prefix_len + L, device=dev, dtype=torch.int64)  # [L]

    for k_start in range(k_lo_global, total_k, tile_k):
        k_end = min(total_k, k_start + tile_k)
        k_pos = torch.arange(k_start, k_end, device=dev, dtype=torch.int64)  # [tk]

        if k_new_fp32 is not None and k_end > prefix_len:
            # Split cached prefix vs newly appended tokens
            k_parts = []
            v_parts = []
            if k_start < prefix_len:
                slots = pt_row[k_start:prefix_len].long()
                k_parts.append(k_cache_fp8[slots].float())
                v_parts.append(v_cache_fp8[slots].float())
            n0 = max(0, k_start - prefix_len)
            n1 = k_end - prefix_len
            k_parts.append(k_new_fp32[n0:n1].float())
            v_parts.append(v_new_fp32[n0:n1].float())
            kt = torch.cat(k_parts, dim=0)  # [tk, 2, 64]
            vt = torch.cat(v_parts, dim=0)
        else:
            slots = pt_row[k_start:k_end].long()
            kt = k_cache_fp8[slots].float()
            vt = v_cache_fp8[slots].float()

        # kt: [2, 1, tk, 64]
        kt_g = kt.permute(1, 0, 2).unsqueeze(1)
        vt_g = vt.permute(1, 0, 2).unsqueeze(1)

        # scores: [2, 8, L, tk]
        scores = torch.matmul(q_g, kt_g.transpose(-1, -2)) * scaling

        # Causal + optional SWA mask
        valid = k_pos[None, :] <= q_pos[:, None]
        if sliding_window > 0:
            valid = valid & (k_pos[None, :] >= q_pos[:, None] - (sliding_window - 1))
        scores = scores.masked_fill(~valid[None, None, :, :], -float("inf"))

        tile_m = scores.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m_i, tile_m)
        alpha = torch.where(m_i > -float("inf"), torch.exp(m_i - m_new), torch.zeros_like(m_i))
        p = torch.where(
            scores > -float("inf"),
            torch.exp(scores - m_new),
            torch.zeros_like(scores),
        )
        l_new = l_i * alpha + p.sum(dim=-1, keepdim=True)
        acc = acc * alpha + torch.matmul(p, vt_g)
        m_i = m_new
        l_i = l_new

    out_g = acc / l_i.clamp(min=1e-38)
    return out_g.permute(2, 0, 1, 3).reshape(L, NUM_Q_HEADS, HEAD_DIM)


def _try_import_fa3():
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        return flash_attn_with_kvcache
    except Exception:
        return None


def _run_fa3_ref(
    fa3_fn,
    qkv: torch.Tensor,  # [T, 2304] bf16
    positions: torch.Tensor,  # [T] int64
    k_cache: torch.Tensor,  # [N_pool, 2, 64] fp8
    v_cache: torch.Tensor,  # [N_pool, 2, 64] fp8
    page_table: torch.Tensor,  # [B, max_seq] int32
    cache_seqlens: torch.Tensor,  # [B] int32 (prefix + L)
    cu_seqlens_q: torch.Tensor,  # [B+1] int32
    max_seqlen_q: int,
    *,
    sliding: bool,
    scaling: float,
    cos_sin: Optional[torch.Tensor],
) -> torch.Tensor:
    T = qkv.shape[0]
    q_raw = qkv[:, :1024].view(T, NUM_Q_HEADS, HEAD_DIM)
    gate = qkv[:, 1280:2304].view(T, NUM_Q_HEADS, HEAD_DIM)
    q_n = _rms_norm_no_weight(q_raw).to(torch.bfloat16)
    if sliding and cos_sin is not None:
        q_n = _apply_interleaved_rope_fp32(q_n, positions, cos_sin).to(torch.bfloat16)
    q_fp8 = q_n.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

    kc_4d = k_cache.view(-1, 1, NUM_KV_HEADS, HEAD_DIM)
    vc_4d = v_cache.view(-1, 1, NUM_KV_HEADS, HEAD_DIM)
    win = (SWA_WINDOW - 1, 0) if sliding else (-1, -1)
    o = fa3_fn(
        q=q_fp8,
        k_cache=kc_4d,
        v_cache=vc_4d,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=scaling,
        causal=True,
        window_size=win,
        ver=3,
    )
    if isinstance(o, tuple):
        o = o[0]
    return _norm_gate_fp32(o.view(T, NUM_Q_HEADS, HEAD_DIM), gate).view(T, 1024)


# ---------------------------------------------------------------------------
# Sub-suite 1: verify_attention
# ---------------------------------------------------------------------------
def suite_verify_attention(device: torch.device, quick: bool) -> Dict[str, Any]:
    print("\n=== [Suite 1/5] verify_attention (b=1..128, seq=2K..262K, SWA & Full) ===", flush=True)
    from sglang.srt.layers.muse_spark_kernels import attention_kernels as ak

    ak.build()
    fa3_fn = _try_import_fa3()
    nsm = torch.cuda.get_device_properties(device).multi_processor_count

    # CTA count & high-batch invariant assertions
    cta_48 = ak._verify_ctas(48, 132, True)
    cta_133 = ak._verify_ctas(133, 132, True)
    cta_64 = ak._verify_ctas(64, 132, True)
    cta_96 = ak._verify_ctas(96, 132, True)
    cta_128 = ak._verify_ctas(128, 132, True)
    verify_maxb = int(ak.VERIFY_MAXB)

    cta_checks = {
        "verify_maxb": verify_maxb,
        "verify_maxb_ge_128": verify_maxb >= 128,
        "cta_b48_swa_132": cta_48 == 132,
        "cta_b48_swa_actual": cta_48,
        "cta_b133_swa_nonzero": cta_133 > 0,
        "cta_b133_swa_actual": cta_133,
        "cta_b64_swa": cta_64,
        "cta_b96_swa": cta_96,
        "cta_b128_swa": cta_128,
    }
    print(
        f"  CTA invariants (132 SMs): VERIFY_MAXB={verify_maxb}, "
        f"b=48->{cta_48} (expect 132), b=64->{cta_64}, b=96->{cta_96}, b=128->{cta_128}, b=133->{cta_133}",
        flush=True,
    )

    # Compact realistic FP8 KV pool: 300K slots -> ~77 MB total, supports up to 262,144 seq_len
    pool_slots = 300_000
    gen = torch.Generator(device=device)
    gen.manual_seed(20261129)
    k_raw_bf16 = torch.randn((pool_slots, NUM_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen)
    v_raw_bf16 = torch.randn((pool_slots, NUM_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    k_pool_base = _rms_norm_no_weight(k_raw_bf16).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    v_pool_base = v_raw_bf16.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    del k_raw_bf16, v_raw_bf16

    max_seq = 262_144
    cos_sin = make_cos_sin_cache(max_seq + 256, HEAD_DIM, 500000.0, device=device)

    bs_list = [1, 48, 128] if quick else [1, 16, 32, 48, 64, 96, 128]
    seq_list = [2048, 131072, 262144] if quick else [2048, 32768, 131072, 262144]

    results: List[Dict[str, Any]] = []
    all_cases_ok = True

    for sliding in (True, False):
        layer_tag = "SWA" if sliding else "Full"
        for seq_len in seq_list:
            for b in bs_list:
                if b > verify_maxb:
                    results.append({
                        "layer": layer_tag,
                        "b": b,
                        "seq_len": seq_len,
                        "passed": False,
                        "error": f"b={b} > VERIFY_MAXB={verify_maxb} (apply 02_attention_highbatch_longctx.patch)",
                    })
                    all_cases_ok = False
                    print(f"  [FAIL] {layer_tag:4s} b={b:3d} seq={seq_len:6d} | b > VERIFY_MAXB={verify_maxb}", flush=True)
                    continue

                kc = k_pool_base.clone()
                vc = v_pool_base.clone()

                # Reserve disjoint write slots at top of pool [pool_slots - b*8, pool_slots)
                hist_cap = pool_slots - b * 8 - 16
                loc = torch.arange(pool_slots - b * 8, pool_slots, dtype=torch.int64, device=device)
                seq = torch.full((b,), seq_len, dtype=torch.int32, device=device)

                # Build distinct page_table per batch item (1..hist_cap, never slot 0!)
                base_idx = torch.arange(seq_len, dtype=torch.int64, device=device)
                offsets = (torch.arange(b, dtype=torch.int64, device=device) * 997)[:, None]
                pt = torch.empty((b, seq_len + 8), dtype=torch.int32, device=device)
                pt[:, :seq_len] = (((base_idx[None, :] + offsets) % hist_cap) + 1).to(torch.int32)
                pt[:, seq_len : seq_len + 8] = loc.view(b, 8).to(torch.int32)

                qkv = torch.randn((b * 8, 2304), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
                nct = ak._verify_ctas(b, nsm, sliding)

                out_va = ak.verify_attention(
                    qkv, loc, seq, kc, vc, pt, sliding, MUSE_QK_SCALE, cos_sin if sliding else None
                )
                assert out_va is not None, f"verify_attention returned None for b={b}"
                out_va_2d = out_va.view(b, 8, 1024)

                # Check FP8 KV write-back parity on `loc`
                k_new_raw = qkv[:, 1024:1152].view(b * 8, NUM_KV_HEADS, HEAD_DIM)
                v_new_raw = qkv[:, 1152:1280].view(b * 8, NUM_KV_HEADS, HEAD_DIM)
                pos_new = (seq[:, None].long() + torch.arange(8, device=device, dtype=torch.int64)[None, :]).reshape(-1)
                k_new_norm = _rms_norm_no_weight(k_new_raw).to(torch.bfloat16)
                if sliding:
                    k_new_norm = _apply_interleaved_rope_fp32(k_new_norm, pos_new, cos_sin).to(torch.bfloat16)
                k_new_fp8_ref = k_new_norm.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                v_new_fp8_ref = v_new_raw.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                kv_k_err, _ = err_metrics(kc[loc], k_new_fp8_ref)
                kv_v_err, _ = err_metrics(vc[loc], v_new_fp8_ref)

                # Stock FA3 reference (runs on same kc/vc now containing the written loc slots!)
                out_fa3 = None
                fa3_us = None
                if fa3_fn is not None:
                    cu_q = torch.arange(0, (b + 1) * 8, 8, dtype=torch.int32, device=device)
                    out_fa3 = _run_fa3_ref(
                        fa3_fn,
                        qkv,
                        pos_new,
                        kc,
                        vc,
                        pt,
                        seq + 8,
                        cu_q,
                        8,
                        sliding=sliding,
                        scaling=MUSE_QK_SCALE,
                        cos_sin=cos_sin if sliding else None,
                    ).view(b, 8, 1024)

                # Exact tiled FP32 reference on sampled batch items (first, middle, last)
                sample_bs = sorted({0, b // 2, b - 1})
                va_max_abs = 0.0
                va_rel_l2 = 0.0
                fa3_rel_l2 = 0.0
                va_vs_fa3_max = 0.0
                for bi in sample_bs:
                    q_bi = _rms_norm_no_weight(qkv[bi * 8 : (bi + 1) * 8, :1024].view(8, NUM_Q_HEADS, HEAD_DIM))
                    if sliding:
                        q_bi = _apply_interleaved_rope_fp32(q_bi, pos_new[bi * 8 : (bi + 1) * 8], cos_sin)
                    o_fp32_raw = tiled_fp32_attention_ref(
                        q_bi,
                        kc,
                        vc,
                        pt[bi, : seq_len + 8],
                        seq_len,
                        sliding_window=SWA_WINDOW if sliding else 0,
                        scaling=MUSE_QK_SCALE,
                    )
                    gate_bi = qkv[bi * 8 : (bi + 1) * 8, 1280:2304].view(8, NUM_Q_HEADS, HEAD_DIM)
                    o_fp32 = _norm_gate_fp32(o_fp32_raw, gate_bi).view(8, 1024)

                    m_va, r_va = err_metrics(out_va_2d[bi], o_fp32)
                    va_max_abs = max(va_max_abs, m_va)
                    va_rel_l2 = max(va_rel_l2, r_va)
                    if out_fa3 is not None:
                        _, r_fa3 = err_metrics(out_fa3[bi], o_fp32)
                        m_vf, _ = err_metrics(out_va_2d[bi], out_fa3[bi])
                        fa3_rel_l2 = max(fa3_rel_l2, r_fa3)
                        va_vs_fa3_max = max(va_vs_fa3_max, m_vf)

                # Latency benchmark on representative points (b in 1, 48, 64, 128)
                va_us = None
                if b in (1, 48, 64, 128) and seq_len in (2048, 131072):
                    va_us = bench_us(
                        lambda: ak.verify_attention(
                            qkv, loc, seq, kc, vc, pt, sliding, MUSE_QK_SCALE, cos_sin if sliding else None
                        ),
                        warmup=2,
                        iters=8,
                    )
                    if fa3_fn is not None:
                        cu_q = torch.arange(0, (b + 1) * 8, 8, dtype=torch.int32, device=device)
                        fa3_us = bench_us(
                            lambda: _run_fa3_ref(
                                fa3_fn,
                                qkv,
                                pos_new,
                                kc,
                                vc,
                                pt,
                                seq + 8,
                                cu_q,
                                8,
                                sliding=sliding,
                                scaling=MUSE_QK_SCALE,
                                cos_sin=cos_sin if sliding else None,
                            ),
                            warmup=2,
                            iters=8,
                        )

                # Lossless FP8 attention parity bar:
                # rel_L2 within stock FA3 band AND finite AND KV store accurate
                rel_cap = max(fa3_rel_l2 * 1.35 + 0.008, 0.045) if out_fa3 is not None else 0.045
                finite_ok = bool(torch.isfinite(out_va).all().item())
                case_ok = (
                    finite_ok
                    and va_rel_l2 <= rel_cap
                    and va_max_abs <= 0.15
                    and kv_k_err <= 0.25
                    and kv_v_err <= 0.15
                )
                if not case_ok:
                    all_cases_ok = False

                entry = {
                    "layer": layer_tag,
                    "b": b,
                    "seq_len": seq_len,
                    "nct": nct,
                    "passed": case_ok,
                    "va_max_abs_vs_fp32": round(va_max_abs, 5),
                    "va_rel_l2_vs_fp32": round(va_rel_l2, 5),
                    "fa3_rel_l2_vs_fp32": round(fa3_rel_l2, 5) if out_fa3 is not None else None,
                    "va_vs_fa3_max_abs": round(va_vs_fa3_max, 5) if out_fa3 is not None else None,
                    "kv_write_max_abs_k": round(kv_k_err, 5),
                    "kv_write_max_abs_v": round(kv_v_err, 5),
                    "va_us": round(va_us, 2) if va_us is not None else None,
                    "fa3_us": round(fa3_us, 2) if fa3_us is not None else None,
                    "speedup_vs_fa3": round(fa3_us / va_us, 2) if (va_us and fa3_us) else None,
                }
                results.append(entry)
                st_str = "PASS" if case_ok else "FAIL"
                sp_str = f" | va={va_us:6.1f}us fa3={fa3_us:6.1f}us ({fa3_us/va_us:.2f}x)" if (va_us and fa3_us) else (f" | va={va_us:6.1f}us" if va_us else "")
                fa_str = f" fa3_rel={fa3_rel_l2:.4f}" if out_fa3 is not None else ""
                print(
                    f"  [{st_str}] {layer_tag:4s} b={b:3d} seq={seq_len:6d} nct={nct:3d} "
                    f"| max={va_max_abs:.4f} rel={va_rel_l2:.4f}{fa_str}{sp_str}",
                    flush=True,
                )

    passed = (
        all_cases_ok
        and cta_checks["verify_maxb_ge_128"]
        and cta_checks["cta_b48_swa_132"]
        and cta_checks["cta_b133_swa_nonzero"]
    )
    return {
        "name": "verify_attention",
        "passed": passed,
        "cta_checks": cta_checks,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Sub-suite 2: Ragged extend_attention (`nt_off[B+1]`, >2^21 context)
# ---------------------------------------------------------------------------
def suite_extend_attention_ragged(device: torch.device, quick: bool) -> Dict[str, Any]:
    print("\n=== [Suite 2/5] Ragged extend_attention (nt_off[B+1], 16x200K > 2^21) vs Stock FA3 ===", flush=True)
    from sglang.srt.layers.muse_spark_kernels import attention_kernels as ak

    ak.build()
    fa3_fn = _try_import_fa3()

    # Check if Patch 02 ragged `nt_off` is present in `_plan`
    probe_plan = ak._plan(2, 64, 256, 0, ((64, 128), (32, 64)))
    has_nt_off = len(probe_plan) >= 11
    print(f"  Ragged nt_off[B+1] detected in _plan: {has_nt_off} (tuple_len={len(probe_plan)})", flush=True)

    pool_slots = 300_000
    gen = torch.Generator(device=device)
    gen.manual_seed(20261201)
    k_raw = torch.randn((pool_slots, NUM_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen)
    v_raw = torch.randn((pool_slots, NUM_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    kc = _rms_norm_no_weight(k_raw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    vc = v_raw.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    del k_raw, v_raw

    cos_sin = make_cos_sin_cache(280_000, HEAD_DIM, 500000.0, device=device)

    scenarios = [
        # 1. 16 reqs x ~200K context -> h*wi = 3.33M > 2^21 (2.097M)! total_tiles ~ 25K <= 32768!
        (
            "ragged_16x200K_full_gt_2p21",
            0,  # window=0 (Full)
            0,  # lastq
            [(64 + 16 * (i % 4), 192_000 + 1024 * i) for i in range(16)],
        ),
        # 2. Extreme ragged: 1 req at 262K + 15 short reqs at 1K..4K (h*wi = 4.2M > 2^21, actual sum ~300K!)
        (
            "extreme_ragged_1x262K_15x4K_full",
            0,
            0,
            [(128, 262_016)] + [(64 + 32 * (i % 3), 1024 + 256 * i) for i in range(15)],
        ),
        # 3. Mixed long/short SWA (window=2048) with RoPE at up to 200K positions
        (
            "ragged_mixed_swa_200K",
            SWA_WINDOW,
            0,
            [(128, 200_000), (64, 150_000), (96, 4096), (64, 512), (160, 65_536), (64, 100)],
        ),
        # 4. Compact final-query (lastq=1) at 262K Full (tests ns split scaling on 132 SMs)
        (
            "compact_lastq1_262K_full",
            0,
            1,
            [(128, 262_016)],
        ),
    ]
    if quick:
        scenarios = [scenarios[0], scenarios[1], scenarios[2]]

    cases: List[Dict[str, Any]] = []
    all_ok = True

    for sname, window, lastq, var_list in scenarios:
        B = len(var_list)
        lens = [l for l, _ in var_list]
        prefixes = [p for _, p in var_list]
        total_q = sum(lens)
        wi = max(p + l for l, p in var_list)
        h_wi = B * wi
        total_tiles = sum(max(1, ((min(p + l, window - 1 + l) if window else p + l) + 127) // 128) for l, p in var_list)
        sliding = window > 0

        # Allocate disjoint write slots for the new extend tokens at top of pool
        hist_cap = pool_slots - total_q - 16
        pt = torch.zeros((B, wi), dtype=torch.int32, device=device)
        qkv = torch.randn((total_q, 2304), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        positions_list = []
        write_slot = pool_slots - total_q
        q_off = 0

        for bi, (l_b, p_b) in enumerate(var_list):
            if p_b > 0:
                hist_idx = (torch.arange(p_b, dtype=torch.int64, device=device) + bi * 1301) % hist_cap + 1
                pt[bi, :p_b] = hist_idx.to(torch.int32)
            new_slots = torch.arange(write_slot, write_slot + l_b, dtype=torch.int64, device=device)
            pt[bi, p_b : p_b + l_b] = new_slots.to(torch.int32)
            pos_b = torch.arange(p_b, p_b + l_b, dtype=torch.int64, device=device)
            positions_list.append(pos_b)

            # Store normed/RoPEd K and raw V into kc/vc (mirroring _qk_norm_and_store before extend_attention)
            k_b = _rms_norm_no_weight(qkv[q_off : q_off + l_b, 1024:1152].view(l_b, NUM_KV_HEADS, HEAD_DIM)).to(torch.bfloat16)
            if sliding:
                k_b = _apply_interleaved_rope_fp32(k_b, pos_b, cos_sin).to(torch.bfloat16)
            v_b = qkv[q_off : q_off + l_b, 1152:1280].view(l_b, NUM_KV_HEADS, HEAD_DIM)
            kc[new_slots] = k_b.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            vc[new_slots] = v_b.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

            write_slot += l_b
            q_off += l_b

        positions = torch.cat(positions_list, dim=0)
        pre_t = torch.tensor(prefixes, dtype=torch.int32, device=device)
        ql_t = torch.tensor(lens, dtype=torch.int32, device=device)
        out_ext = torch.empty((total_q, 1024), dtype=torch.bfloat16, device=device)

        is_uniform = len(set(lens)) == 1 and len(set(prefixes)) == 1
        var_arg = () if is_uniform else tuple(var_list)

        ext_us = None
        fa3_us = None
        try:
            ak.extend_attention(
                qkv,
                pre_t,
                pt,
                kc,
                vc,
                window,
                MUSE_QK_SCALE,
                out_ext,
                ql=None if is_uniform else ql_t,
                var=var_arg,
                lastq=lastq,
                cos_sin=cos_sin if sliding else None,
            )
            torch.cuda.synchronize()
            ext_us = bench_us(
                lambda: ak.extend_attention(
                    qkv,
                    pre_t,
                    pt,
                    kc,
                    vc,
                    window,
                    MUSE_QK_SCALE,
                    out_ext,
                    ql=None if is_uniform else ql_t,
                    var=var_arg,
                    lastq=lastq,
                    cos_sin=cos_sin if sliding else None,
                ),
                warmup=2,
                iters=6,
            )
        except Exception as exc:
            all_ok = False
            cases.append({
                "name": sname,
                "passed": False,
                "h_wi": h_wi,
                "total_tiles": total_tiles,
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  [FAIL] {sname:32s} | ERROR: {exc}", flush=True)
            continue

        # Stock FA3 reference
        out_fa3 = None
        if fa3_fn is not None:
            cu_q = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32, device=device)
            cache_seqlens = torch.tensor([p + l for l, p in var_list], dtype=torch.int32, device=device)
            out_fa3 = _run_fa3_ref(
                fa3_fn,
                qkv,
                positions,
                kc,
                vc,
                pt,
                cache_seqlens,
                cu_q,
                max(lens),
                sliding=sliding,
                scaling=MUSE_QK_SCALE,
                cos_sin=cos_sin if sliding else None,
            )
            fa3_us = bench_us(
                lambda: _run_fa3_ref(
                    fa3_fn,
                    qkv,
                    positions,
                    kc,
                    vc,
                    pt,
                    cache_seqlens,
                    cu_q,
                    max(lens),
                    sliding=sliding,
                    scaling=MUSE_QK_SCALE,
                    cos_sin=cos_sin if sliding else None,
                ),
                warmup=2,
                iters=6,
            )

        # Compare sampled requests (first, middle, last) against exact tiled FP32 & FA3
        sample_bs = sorted({0, B // 2, B - 1})
        q_starts = [0]
        for l_b in lens:
            q_starts.append(q_starts[-1] + l_b)

        max_abs_fp32 = 0.0
        rel_l2_fp32 = 0.0
        fa3_rel_l2 = 0.0
        ext_vs_fa3_max = 0.0

        for bi in sample_bs:
            l_b, p_b = var_list[bi]
            s0, s1 = q_starts[bi], q_starts[bi + 1]
            # For lastq=1, extend_attention guarantees ONLY the final token row of each request!
            check_slice = slice(l_b - 1, l_b) if lastq == 1 else slice(0, l_b)
            q_bi = _rms_norm_no_weight(qkv[s0:s1, :1024].view(l_b, NUM_Q_HEADS, HEAD_DIM))
            if sliding:
                q_bi = _apply_interleaved_rope_fp32(q_bi, positions[s0:s1], cos_sin)
            o_fp32_raw = tiled_fp32_attention_ref(
                q_bi[check_slice],
                kc,
                vc,
                pt[bi, : p_b + l_b],
                p_b + (l_b - 1 if lastq == 1 else 0),
                sliding_window=window,
                scaling=MUSE_QK_SCALE,
            )
            gate_bi = qkv[s0:s1, 1280:2304].view(l_b, NUM_Q_HEADS, HEAD_DIM)[check_slice]
            o_fp32 = _norm_gate_fp32(o_fp32_raw, gate_bi).view(-1, 1024)
            o_ext_s = out_ext[s0:s1][check_slice]

            m_e, r_e = err_metrics(o_ext_s, o_fp32)
            max_abs_fp32 = max(max_abs_fp32, m_e)
            rel_l2_fp32 = max(rel_l2_fp32, r_e)
            if out_fa3 is not None:
                o_f_s = out_fa3[s0:s1][check_slice]
                _, r_f = err_metrics(o_f_s, o_fp32)
                m_ef, _ = err_metrics(o_ext_s, o_f_s)
                fa3_rel_l2 = max(fa3_rel_l2, r_f)
                ext_vs_fa3_max = max(ext_vs_fa3_max, m_ef)

        rel_cap = max(fa3_rel_l2 * 1.35 + 0.008, 0.045) if out_fa3 is not None else 0.045
        case_ok = bool(torch.isfinite(out_ext[q_starts[0] + (lens[0] - 1 if lastq else 0) : q_starts[1]]).all().item()) and rel_l2_fp32 <= rel_cap and max_abs_fp32 <= 0.15
        if not case_ok:
            all_ok = False

        cases.append({
            "name": sname,
            "B": B,
            "h_wi": h_wi,
            "exceeds_2p21": h_wi > (1 << 21),
            "total_tiles": total_tiles,
            "window": window,
            "lastq": lastq,
            "passed": case_ok,
            "max_abs_vs_fp32": round(max_abs_fp32, 5),
            "rel_l2_vs_fp32": round(rel_l2_fp32, 5),
            "fa3_rel_l2_vs_fp32": round(fa3_rel_l2, 5) if out_fa3 is not None else None,
            "ext_vs_fa3_max_abs": round(ext_vs_fa3_max, 5) if out_fa3 is not None else None,
            "ext_us": round(ext_us, 2) if ext_us is not None else None,
            "fa3_us": round(fa3_us, 2) if fa3_us is not None else None,
            "speedup_vs_fa3": round(fa3_us / ext_us, 2) if (ext_us and fa3_us) else None,
        })
        st_str = "PASS" if case_ok else "FAIL"
        sp_str = f" | ext={ext_us:.0f}us fa3={fa3_us:.0f}us ({fa3_us/ext_us:.2f}x)" if (ext_us and fa3_us) else f" | ext={ext_us:.0f}us"
        print(
            f"  [{st_str}] {sname:32s} | h*wi={h_wi:,} tiles={total_tiles:,} "
            f"| max={max_abs_fp32:.4f} rel={rel_l2_fp32:.4f}{sp_str}",
            flush=True,
        )

    return {
        "name": "extend_attention_ragged",
        "passed": all_ok and has_nt_off,
        "has_nt_off_patch": has_nt_off,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Sub-suite 3: r6_verify (M=256..1024) + pre_norm_k (M=256..2048)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _dequant_nvfp4_expert_fp32(
    wq_u8: torch.Tensor,  # [R, D//2] uint8
    sf_fp8: torch.Tensor,  # [R, D//16] float8_e4m3fn
    gs_raw: float,
) -> torch.Tensor:
    """Exact FP32 dequantization of one NVFP4 expert weight matrix [R, D]."""
    dev = wq_u8.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)
    lo = (wq_u8 & 15).long()
    hi = (wq_u8 >> 4).long()
    R = wq_u8.shape[0]
    nibbles = torch.stack((lo, hi), dim=-1).view(R, 256, 16)
    vals = lut[nibbles] * sf_fp8.float().unsqueeze(-1) * float(gs_raw)
    return vals.view(R, 4096)


def suite_r6_verify_and_prenorm(device: torch.device, quick: bool) -> Dict[str, Any]:
    print("\n=== [Suite 3/5] pre_norm_k (M=256..2048) & r6_verify (M=256, 384, 512, 1024) ===", flush=True)
    from sglang.srt.layers.muse_spark_kernels import eplb, r6_moe
    from sglang.srt.layers.muse_spark_kernels.providers import gemm as gp

    vmod = gp._build_verify()
    rmod = r6_moe.build()

    try:
        from flashinfer.norm import rmsnorm as fi_rmsnorm
    except Exception:
        fi_rmsnorm = None

    # --- Part A: pre_norm_k ---
    prenorm_cases: List[Dict[str, Any]] = []
    prenorm_ok = True
    w_norm = (torch.randn((4096,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0).contiguous()
    ms_norm = [256, 512, 1024, 1025] if quick else [256, 257, 384, 512, 1024, 1025, 2048]
    for M in ms_norm:
        x = torch.randn((M, 4096), dtype=torch.bfloat16, device=device)
        out_p = torch.empty_like(x)
        vmod.pre_norm(x, w_norm, 1e-6, out_p)

        # Exact FP32 reference
        xf = x.float()
        ref_fp32 = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_norm.float()).to(torch.bfloat16)
        max_fp32, rel_fp32 = err_metrics(out_p, ref_fp32)

        max_fi, t_fi = None, None
        if fi_rmsnorm is not None:
            out_f = torch.empty_like(x)
            fi_rmsnorm(x, w_norm, 1e-6, out=out_f, enable_pdl=True)
            max_fi, _ = err_metrics(out_p, out_f)
            t_fi = bench_us(lambda: fi_rmsnorm(x, w_norm, 1e-6, out=out_f, enable_pdl=True), warmup=4, iters=20)
        t_p = bench_us(lambda: vmod.pre_norm(x, w_norm, 1e-6, out_p), warmup=4, iters=20)

        ok = bool(torch.isfinite(out_p).all().item()) and max_fp32 <= 0.04 and rel_fp32 <= 0.005
        if not ok:
            prenorm_ok = False
        prenorm_cases.append({
            "M": M,
            "passed": ok,
            "max_abs_vs_fp32": round(max_fp32, 5),
            "rel_l2_vs_fp32": round(rel_fp32, 6),
            "max_abs_vs_flashinfer": round(max_fi, 5) if max_fi is not None else None,
            "pre_norm_us": round(t_p, 2),
            "flashinfer_us": round(t_fi, 2) if t_fi is not None else None,
            "speedup_x": round(t_fi / t_p, 2) if t_fi else None,
        })
        st = "PASS" if ok else "FAIL"
        sp = f" | pre_norm={t_p:5.2f}us fi={t_fi:5.2f}us ({t_fi/t_p:.2f}x)" if t_fi else f" | pre_norm={t_p:5.2f}us"
        print(f"  [{st}] pre_norm_k M={M:4d} | max_fp32={max_fp32:.4f} rel={rel_fp32:.5f}{sp}", flush=True)

    # --- Part B: r6_verify (M = 256, 384, 512, 1024) ---
    # Construct 32 synthetic local NVFP4 experts encoded identically to production
    D = r6_moe.D  # 4096
    NLOC = r6_moe.NLOC  # 32
    slots = NLOC + eplb.REPLICAS  # 36
    G = torch.cuda.get_device_properties(device).multi_processor_count

    gen = torch.Generator(device=device)
    gen.manual_seed(20261202)
    w13_raw = torch.randint(0, 256, (NLOC, 2 * D, D // 2), dtype=torch.uint8, device=device, generator=gen)
    w2_raw = torch.randint(0, 256, (NLOC, D, D // 2), dtype=torch.uint8, device=device, generator=gen)
    # Positive normal FP8 E4M3 block scales (strictly inside encode_rows E5M3 range)
    s13_raw = (torch.rand((NLOC, 2 * D, D // 16), device=device, generator=gen) * 0.4 + 0.1).to(torch.float8_e4m3fn)
    s2_raw = (torch.rand((NLOC, D, D // 16), device=device, generator=gen) * 0.4 + 0.1).to(torch.float8_e4m3fn)
    gs13_raw = torch.full((NLOC, 1), 0.005, dtype=torch.float32, device=device)
    gs2_raw = torch.full((NLOC,), 0.005, dtype=torch.float32, device=device)

    w13_enc = torch.zeros((slots, 2 * D // 256, 64, r6_moe.UNIT), dtype=torch.uint8, device=device)
    w2_enc = torch.zeros((slots, D // 256, 64, r6_moe.UNIT), dtype=torch.uint8, device=device)
    gs13, gs2 = r6_moe.global_scales(gs13_raw, gs2_raw)
    r6_moe.encode_experts(w13_raw, s13_raw, w13_enc[:NLOC], r6_moe.w13_rows(device))
    r6_moe.encode_experts(w2_raw, s2_raw, w2_enc[:NLOC])
    tensors = eplb.layout_tensors(w13_enc, w2_enc, gs13, gs2)

    post_w = (torch.randn((D,), dtype=torch.float32, device=device, generator=gen) * 0.15 + 1.0).contiguous()
    max_tokens_cfg = int(gp.MAX_TOKENS)
    print(f"  providers/gemm.py MAX_TOKENS={max_tokens_cfg} (expect >= 1024 for B=128)", flush=True)

    r6_cases: List[Dict[str, Any]] = []
    r6_ok = max_tokens_cfg >= 1024
    # Allocate workspace large enough for M=1024 (8192 rows)
    rows_cap = 10240 if max_tokens_cfg >= 1280 else 8192
    ws_buf = torch.empty((2 * rows_cap, D), dtype=torch.bfloat16, device=device)
    act_ws, y_ws = ws_buf[:rows_cap], ws_buf[rows_cap : 2 * rows_cap]
    slot_of = torch.empty((rows_cap,), dtype=torch.int32, device=device)
    ctrl = torch.zeros((256,), dtype=torch.int32, device=device)
    plan_buf = torch.empty((288,), dtype=torch.uint8, device=device)

    ms_r6 = [256, 512, 1024] if quick else [256, 384, 512, 1024]
    for M in ms_r6:
        x = (torch.randn((M, D), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        # Route top-8 unique experts per token across global [0..255] (~1/8 local experts [0..31], like EP8!)
        # Ensure at least 1 local expert on sampled rows 0..7 so output is non-trivial
        scores_rand = torch.rand((M, 256), device=device, generator=gen)
        scores_rand[: min(M, 8), :NLOC] += 1.0
        topk_ids = torch.topk(scores_rand, k=8, dim=-1).indices.to(torch.int32).contiguous()
        topk_w = torch.softmax(torch.randn((M, 8), dtype=torch.float32, device=device, generator=gen), dim=-1).contiguous()

        out_v = torch.empty((M, D), dtype=torch.bfloat16, device=device)
        try:
            vmod.plan(topk_ids, tensors["r6e_rep"], slots, 0, plan_buf)
            vmod.run(
                tensors["r6e_w13"],
                tensors["r6e_w2"],
                tensors["r6e_gs13"],
                tensors["r6e_gs2"],
                x,
                topk_ids,
                topk_w,
                post_w,
                act_ws,
                y_ws,
                slot_of,
                ctrl,
                out_v,
                G,
                plan_buf,
                0,
            )
            torch.cuda.synchronize()
        except Exception as exc:
            r6_ok = False
            r6_cases.append({"M": M, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [FAIL] r6_verify M={M:4d} | ERROR: {exc}", flush=True)
            continue

        # Reference 1: independent `r6_moe.moe_r6` CUDA kernel (prefill/EPLB engine)
        out_r6m = torch.empty((M, D), dtype=torch.bfloat16, device=device)
        routes_m = r6_moe.route_r6(topk_ids, 0, slots, tensors["r6e_prim"], tensors["r6e_rep"], ext=rmod)
        r6_moe.moe_r6(
            x,
            topk_ids,
            topk_w,
            tensors["r6e_w13"],
            tensors["r6e_w2"],
            tensors["r6e_gs13"],
            tensors["r6e_gs2"],
            post_w,
            0,
            out_r6m,
            routes=routes_m,
            ext=rmod,
        )
        max_vs_r6m, rel_vs_r6m = err_metrics(out_v, out_r6m)

        # Reference 2: Pure PyTorch FP32 dequantized MoE on sampled tokens 0..min(M, 8)
        n_ref = min(M, 8)
        ref_out = torch.zeros((n_ref, D), dtype=torch.float32, device=device)
        needed_e = sorted({int(e) for e in topk_ids[:n_ref].reshape(-1).tolist() if 0 <= int(e) < NLOC})
        deq_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for e in needed_e:
            w13_f = _dequant_nvfp4_expert_fp32(w13_raw[e], s13_raw[e], float(gs13_raw[e, 0].item()))
            w2_f = _dequant_nvfp4_expert_fp32(w2_raw[e], s2_raw[e], float(gs2_raw[e].item()))
            deq_cache[e] = (w13_f[:D], w13_f[D:], w2_f)

        for t in range(n_ref):
            xt = x[t].float()
            acc_t = torch.zeros((D,), dtype=torch.float32, device=device)
            for k_i in range(8):
                e = int(topk_ids[t, k_i].item())
                if 0 <= e < NLOC:
                    wg, wu, wd = deq_cache[e]
                    g_val = torch.mv(wg, xt)
                    u_val = torch.mv(wu, xt)
                    act_t = (F.silu(g_val) * u_val).to(torch.bfloat16).float()
                    y_t = torch.mv(wd, act_t).to(torch.bfloat16).float()
                    # Weight-first post-expert RMSNorm (eps=1e-8)
                    yw = y_t * post_w
                    rstd = torch.rsqrt(yw.pow(2).mean() + 1e-8)
                    acc_t += (yw * rstd) * float(topk_w[t, k_i].item())
            ref_out[t] = acc_t
        max_vs_fp32, rel_vs_fp32 = err_metrics(out_v[:n_ref], ref_out.to(torch.bfloat16))

        # Benchmark r6_verify vs r6_moe
        t_ver = bench_us(
            lambda: (
                vmod.plan(topk_ids, tensors["r6e_rep"], slots, 0, plan_buf),
                vmod.run(
                    tensors["r6e_w13"],
                    tensors["r6e_w2"],
                    tensors["r6e_gs13"],
                    tensors["r6e_gs2"],
                    x,
                    topk_ids,
                    topk_w,
                    post_w,
                    act_ws,
                    y_ws,
                    slot_of,
                    ctrl,
                    out_v,
                    G,
                    plan_buf,
                    0,
                ),
            ),
            warmup=3,
            iters=10,
        )
        t_moe = bench_us(
            lambda: r6_moe.moe_r6(
                x,
                topk_ids,
                topk_w,
                tensors["r6e_w13"],
                tensors["r6e_w2"],
                tensors["r6e_gs13"],
                tensors["r6e_gs2"],
                post_w,
                0,
                out_r6m,
                ext=rmod,
            ),
            warmup=3,
            iters=10,
        )

        ok = bool(torch.isfinite(out_v).all().item()) and rel_vs_r6m <= 0.015 and rel_vs_fp32 <= 0.025
        if not ok:
            r6_ok = False
        r6_cases.append({
            "M": M,
            "passed": ok,
            "max_abs_vs_r6_moe": round(max_vs_r6m, 5),
            "rel_l2_vs_r6_moe": round(rel_vs_r6m, 5),
            "max_abs_vs_fp32": round(max_vs_fp32, 5),
            "rel_l2_vs_fp32": round(rel_vs_fp32, 5),
            "r6_verify_us": round(t_ver, 1),
            "r6_moe_us": round(t_moe, 1),
            "speedup_vs_r6_moe": round(t_moe / t_ver, 2),
        })
        st = "PASS" if ok else "FAIL"
        print(
            f"  [{st}] r6_verify  M={M:4d} | vs_r6moe(max={max_vs_r6m:.4f}, rel={rel_vs_r6m:.5f}) "
            f"| vs_fp32(rel={rel_vs_fp32:.5f}) | ver={t_ver:6.1f}us moe={t_moe:6.1f}us ({t_moe/t_ver:.2f}x)",
            flush=True,
        )

    del w13_raw, w2_raw, w13_enc, w2_enc, ws_buf
    torch.cuda.empty_cache()

    return {
        "name": "r6_verify_and_prenorm",
        "passed": prenorm_ok and r6_ok,
        "max_tokens_cfg": max_tokens_cfg,
        "pre_norm_cases": prenorm_cases,
        "r6_verify_cases": r6_cases,
    }


# ---------------------------------------------------------------------------
# Sub-suite 4: HiCache staged_write_back.cuh (+ optional staged_load_back.cuh)
# ---------------------------------------------------------------------------
def suite_hicache_staged_dma(device: torch.device, quick: bool) -> Dict[str, Any]:
    print("\n=== [Suite 4/5] HiCache staged_write_back.cuh (+ optional staged_load_back.cuh & H2D) ===", flush=True)
    from sglang.kernels.ops.kvcache import hicache as hc

    cases: List[Dict[str, Any]] = []
    all_ok = True

    # Muse Spark Full geometry: 16 layers x 2 KV heads x 64 head_dim x 1B (uint8/fp8) = 2048 B/tok K + 2048 B/tok V = 4096 B/tok
    # Also test SWA geometry: 46 layers x 2 x 64 x 1B = 5888 B/tok K + 5888 B/tok V = 11776 B/tok
    def _build_gpu_pool(n_layers: int, gpu_tokens: int, seed: int):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        k_layers = [
            torch.randint(0, 256, (gpu_tokens, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device, generator=gen)
            for _ in range(n_layers)
        ]
        v_layers = [
            torch.randint(0, 256, (gpu_tokens, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device, generator=gen)
            for _ in range(n_layers)
        ]
        k_ptrs = torch.tensor([t.data_ptr() for t in k_layers], dtype=torch.uint64, device=device)
        v_ptrs = torch.tensor([t.data_ptr() for t in v_layers], dtype=torch.uint64, device=device)
        return k_layers, v_layers, k_ptrs, v_ptrs

    def _naive_ref_d2h(k_layers, v_layers, src_idx_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Gather layer-first GPU tensors -> page-first CPU [num_tokens, num_layers, 2, 64]
        src_g = src_idx_cpu.to(device)
        k_ref = torch.stack([kl.index_select(0, src_g) for kl in k_layers], dim=1).cpu()
        v_ref = torch.stack([vl.index_select(0, src_g) for vl in v_layers], dim=1).cpu()
        return k_ref, v_ref

    # --- Case 4.1: Coalesced contiguous run (Full 16L, 16,384 tokens = 64 MiB D2H) ---
    n_tok_full = 8192 if quick else 16384
    n_layers_full = 16
    gpu_slots = n_tok_full + 256
    host_slots = n_tok_full + 512
    k_layers, v_layers, k_ptrs, v_ptrs = _build_gpu_pool(n_layers_full, gpu_slots, seed=4101)

    dst_k = torch.empty((host_slots, n_layers_full, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, pin_memory=True)
    dst_v = torch.empty((host_slots, n_layers_full, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, pin_memory=True)
    dst_k.fill_(0xA5)
    dst_v.fill_(0x5A)

    stg_cap = min(8192, n_tok_full)
    staging_k = torch.empty((stg_cap, n_layers_full, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device)
    staging_v = torch.empty((stg_cap, n_layers_full, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device)

    src_idx = torch.randperm(gpu_slots, dtype=torch.int64, device=device)[:n_tok_full].contiguous()
    dst_idx = torch.arange(128, 128 + n_tok_full, dtype=torch.int64)

    hc.transfer_hicache_all_layer_staged_lf_pf(
        k_ptrs, v_ptrs, src_idx, dst_idx, staging_k, staging_v, dst_k, dst_v, page_size=1
    )
    torch.cuda.synchronize()

    k_ref, v_ref = _naive_ref_d2h(k_layers, v_layers, src_idx.cpu())
    bit_eq_k = bool(torch.equal(dst_k[dst_idx], k_ref))
    bit_eq_v = bool(torch.equal(dst_v[dst_idx], v_ref))
    canary_ok = bool((dst_k[:128] == 0xA5).all().item() and (dst_k[128 + n_tok_full :] == 0xA5).all().item())

    t_us = bench_us(
        lambda: hc.transfer_hicache_all_layer_staged_lf_pf(
            k_ptrs, v_ptrs, src_idx, dst_idx, staging_k, staging_v, dst_k, dst_v, page_size=1
        ),
        warmup=2,
        iters=8,
    )
    total_bytes = n_tok_full * n_layers_full * NUM_KV_HEADS * HEAD_DIM * 2
    gbps_d2h_coal = (total_bytes / 1e9) / (t_us / 1e6)
    ok_41 = bit_eq_k and bit_eq_v and canary_ok
    all_ok &= ok_41
    cases.append({
        "name": "staged_write_back_coalesced_full",
        "tokens": n_tok_full,
        "bytes_mb": round(total_bytes / (1024**2), 2),
        "passed": ok_41,
        "bitwise_k": bit_eq_k,
        "bitwise_v": bit_eq_v,
        "canary_intact": canary_ok,
        "time_ms": round(t_us / 1e3, 3),
        "pcie_gbps": round(gbps_d2h_coal, 2),
    })
    print(
        f"  [{'PASS' if ok_41 else 'FAIL'}] staged_write_back coalesced (Full 16L, {total_bytes/(1024**2):.0f} MiB) "
        f"| bitwise={bit_eq_k and bit_eq_v} canary={canary_ok} | {t_us/1e3:.2f} ms -> {gbps_d2h_coal:.2f} GB/s",
        flush=True,
    )

    # --- Case 4.2: Fragmented / mixed run lengths + out-of-order dst_indices (SWA 46L geometry!) ---
    n_layers_swa = 46
    frag_runs = [1, 2, 7, 13, 64, 1, 3, 256, 5, 19, 512, 1, 128, 31, 4, 96]
    n_tok_frag = sum(frag_runs)
    k_l_swa, v_l_swa, k_p_swa, v_p_swa = _build_gpu_pool(n_layers_swa, n_tok_frag + 64, seed=4102)
    host_swa_slots = n_tok_frag * 3 + 128
    dst_k_swa = torch.empty((host_swa_slots, n_layers_swa, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, pin_memory=True)
    dst_v_swa = torch.empty((host_swa_slots, n_layers_swa, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, pin_memory=True)
    dst_k_swa.fill_(0x3C)
    dst_v_swa.fill_(0xC3)

    # Place fragmented runs at non-monotonic gaps with untouched canary slots between every run
    dst_list: List[int] = []
    cursor = 20
    run_starts = []
    for rlen in frag_runs:
        run_starts.append((cursor, rlen))
        cursor += rlen + 17  # 17-slot untouched canary gap between runs
    # Shuffle run order to exercise non-monotonic dst_indices & argsort coalescing if present
    perm_order = list(reversed(range(len(run_starts))))
    for idx_r in perm_order:
        st_pos, rlen = run_starts[idx_r]
        dst_list.extend(range(st_pos, st_pos + rlen))

    dst_idx_frag = torch.tensor(dst_list, dtype=torch.int64)
    src_idx_frag = torch.randperm(n_tok_frag + 64, dtype=torch.int64, device=device)[:n_tok_frag].contiguous()
    stg_k_swa = torch.empty((min(2048, n_tok_frag), n_layers_swa, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device)
    stg_v_swa = torch.empty((min(2048, n_tok_frag), n_layers_swa, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device)

    hc.transfer_hicache_all_layer_staged_lf_pf(
        k_p_swa, v_p_swa, src_idx_frag, dst_idx_frag, stg_k_swa, stg_v_swa, dst_k_swa, dst_v_swa, page_size=1
    )
    torch.cuda.synchronize()
    k_ref_f, v_ref_f = _naive_ref_d2h(k_l_swa, v_l_swa, src_idx_frag.cpu())
    bit_fk = bool(torch.equal(dst_k_swa[dst_idx_frag], k_ref_f))
    bit_fv = bool(torch.equal(dst_v_swa[dst_idx_frag], v_ref_f))
    written_mask = torch.zeros((host_swa_slots,), dtype=torch.bool)
    written_mask[dst_idx_frag] = True
    canary_frag_ok = bool((dst_k_swa[~written_mask] == 0x3C).all().item() and (dst_v_swa[~written_mask] == 0xC3).all().item())
    t_frag_us = bench_us(
        lambda: hc.transfer_hicache_all_layer_staged_lf_pf(
            k_p_swa, v_p_swa, src_idx_frag, dst_idx_frag, stg_k_swa, stg_v_swa, dst_k_swa, dst_v_swa, page_size=1
        ),
        warmup=2,
        iters=6,
    )
    frag_bytes = n_tok_frag * n_layers_swa * NUM_KV_HEADS * HEAD_DIM * 2
    gbps_frag = (frag_bytes / 1e9) / (t_frag_us / 1e6)
    ok_42 = bit_fk and bit_fv and canary_frag_ok
    all_ok &= ok_42
    cases.append({
        "name": "staged_write_back_fragmented_swa",
        "tokens": n_tok_frag,
        "num_runs": len(frag_runs),
        "bytes_mb": round(frag_bytes / (1024**2), 2),
        "passed": ok_42,
        "bitwise_k": bit_fk,
        "bitwise_v": bit_fv,
        "canary_intact": canary_frag_ok,
        "time_ms": round(t_frag_us / 1e3, 3),
        "pcie_gbps": round(gbps_frag, 2),
    })
    print(
        f"  [{'PASS' if ok_42 else 'FAIL'}] staged_write_back fragmented (SWA 46L, {len(frag_runs)} runs) "
        f"| bitwise={bit_fk and bit_fv} canary={canary_frag_ok} | {t_frag_us/1e3:.2f} ms -> {gbps_frag:.2f} GB/s",
        flush=True,
    )

    # --- Case 4.3: Dual-cudaHostRegister Chunk Boundary Straddle ---
    # Allocates ONE 4KB-page-aligned contiguous CPU tensor via mmap (matching alloc_mmap),
    # registers its two halves with TWO separate cudaHostRegister() calls on disjoint OS pages,
    # and writes a contiguous run straddling the exact boundary!
    import mmap

    n_tok_bnd = 2048
    half_tok = n_tok_bnd // 2
    row_bytes = n_layers_full * NUM_KV_HEADS * HEAD_DIM  # 2048 B -> half = 2 MiB (4KB page-aligned!)
    half_bytes = half_tok * row_bytes
    total_bnd_bytes = n_tok_bnd * row_bytes
    mm_k = mmap.mmap(-1, total_bnd_bytes)
    mm_v = mmap.mmap(-1, total_bnd_bytes)
    bnd_k = torch.frombuffer(mm_k, dtype=torch.uint8, count=total_bnd_bytes).view(
        n_tok_bnd, n_layers_full, NUM_KV_HEADS, HEAD_DIM
    )
    bnd_v = torch.frombuffer(mm_v, dtype=torch.uint8, count=total_bnd_bytes).view(
        n_tok_bnd, n_layers_full, NUM_KV_HEADS, HEAD_DIM
    )
    bnd_k.fill_(0x77)
    bnd_v.fill_(0x88)

    cudart = torch.cuda.cudart()
    reg_ranges: List[Tuple[int, int]] = []
    add_ranges_fn = getattr(hc, "add_registered_host_ranges", None)
    rm_ranges_fn = getattr(hc, "remove_registered_host_ranges", None)
    ok_43 = False
    err_43: Optional[str] = None
    try:
        for buf in (bnd_k, bnd_v):
            p0 = buf.data_ptr()
            p1 = p0 + half_bytes
            for ptr in (p0, p1):
                rc = int(cudart.cudaHostRegister(ptr, half_bytes, 0))
                if rc != 0:
                    raise RuntimeError(f"cudaHostRegister failed rc={rc}")
                reg_ranges.append((ptr, half_bytes))
        if add_ranges_fn is not None:
            add_ranges_fn(reg_ranges)

        # Single contiguous run crossing [half_tok - 256, half_tok + 256)
        dst_bnd = torch.arange(half_tok - 256, half_tok + 256, dtype=torch.int64)
        src_bnd = torch.arange(0, 512, dtype=torch.int64, device=device)
        hc.transfer_hicache_all_layer_staged_lf_pf(
            k_ptrs, v_ptrs, src_bnd, dst_bnd, staging_k[:512], staging_v[:512], bnd_k, bnd_v, page_size=1
        )
        torch.cuda.synchronize()
        kb_ref, vb_ref = _naive_ref_d2h(k_layers, v_layers, src_bnd.cpu())
        ok_43 = bool(torch.equal(bnd_k[dst_bnd], kb_ref) and torch.equal(bnd_v[dst_bnd], vb_ref))
    except Exception as exc:
        err_43 = f"{type(exc).__name__}: {exc}"
        ok_43 = False
    finally:
        if rm_ranges_fn is not None and reg_ranges:
            try:
                rm_ranges_fn(reg_ranges)
            except Exception:
                pass
        for ptr, _ in reversed(reg_ranges):
            try:
                cudart.cudaHostUnregister(ptr)
            except Exception:
                pass
        del bnd_k, bnd_v
        mm_k.close()
        mm_v.close()

    all_ok &= ok_43
    cases.append({
        "name": "staged_write_back_host_register_boundary",
        "passed": ok_43,
        "has_registered_host_ranges_api": add_ranges_fn is not None,
        "error": err_43,
    })
    print(
        f"  [{'PASS' if ok_43 else 'FAIL'}] staged_write_back cudaHostRegister boundary straddle "
        f"| range_api={add_ranges_fn is not None}" + (f" | ERROR: {err_43}" if err_43 else ""),
        flush=True,
    )

    # --- Case 4.4: Optional staged_load_back.cuh + Stock/TMA H2D Baseline ---
    csrc_dir = Path(hc.__file__).resolve().parents[2] / "jit" / "csrc" / "kvcacheio"
    staged_load_hdr = csrc_dir / "staged_load_back.cuh"
    staged_load_fn = getattr(hc, "transfer_hicache_all_layer_staged_pf_lf", None)

    # Allocate fresh GPU destination pool for H2D load-back verification
    k_dst_gpu = [torch.zeros((gpu_slots, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device) for _ in range(n_layers_full)]
    v_dst_gpu = [torch.zeros((gpu_slots, NUM_KV_HEADS, HEAD_DIM), dtype=torch.uint8, device=device) for _ in range(n_layers_full)]
    k_dst_ptrs = torch.tensor([t.data_ptr() for t in k_dst_gpu], dtype=torch.uint64, device=device)
    v_dst_ptrs = torch.tensor([t.data_ptr() for t in v_dst_gpu], dtype=torch.uint64, device=device)

    if staged_load_fn is not None:
        # Test staged_load_back.cuh bitwise + PCIe Gen5 H2D GB/s!
        dst_gpu_idx = torch.randperm(gpu_slots, dtype=torch.int64, device=device)[:n_tok_full].contiguous()
        try:
            staged_load_fn(
                k_dst_ptrs, v_dst_ptrs, dst_idx, dst_gpu_idx, staging_k, staging_v, dst_k, dst_v, page_size=1
            )
            torch.cuda.synchronize()
            loaded_k = torch.stack([kl.index_select(0, dst_gpu_idx) for kl in k_dst_gpu], dim=1).cpu()
            loaded_v = torch.stack([vl.index_select(0, dst_gpu_idx) for vl in v_dst_gpu], dim=1).cpu()
            ok_lb = bool(torch.equal(loaded_k, dst_k[dst_idx]) and torch.equal(loaded_v, dst_v[dst_idx]))
            t_lb_us = bench_us(
                lambda: staged_load_fn(
                    k_dst_ptrs, v_dst_ptrs, dst_idx, dst_gpu_idx, staging_k, staging_v, dst_k, dst_v, page_size=1
                ),
                warmup=2,
                iters=8,
            )
            gbps_h2d_staged = (total_bytes / 1e9) / (t_lb_us / 1e6)
            all_ok &= ok_lb
            cases.append({
                "name": "staged_load_back_coalesced_full",
                "present": True,
                "passed": ok_lb,
                "time_ms": round(t_lb_us / 1e3, 3),
                "pcie_gbps": round(gbps_h2d_staged, 2),
            })
            print(
                f"  [{'PASS' if ok_lb else 'FAIL'}] staged_load_back coalesced (Full 16L) "
                f"| {t_lb_us/1e3:.2f} ms -> {gbps_h2d_staged:.2f} GB/s",
                flush=True,
            )
        except Exception as exc:
            all_ok = False
            cases.append({"name": "staged_load_back_coalesced_full", "present": True, "passed": False, "error": str(exc)})
            print(f"  [FAIL] staged_load_back ERROR: {exc}", flush=True)
    else:
        cases.append({
            "name": "staged_load_back",
            "present": staged_load_hdr.is_file(),
            "passed": True,
            "skipped": True,
            "note": "staged_load_back.cuh / transfer_hicache_all_layer_staged_pf_lf not present in tree",
        })
        print("  [SKIP] staged_load_back.cuh not present in this tree; benchmarking transfer_hicache_all_layer H2D...", flush=True)

    # Always bitwise-verify & benchmark H2D `transfer_hicache_all_layer` (page_first host -> layer_first GPU)
    try:
        host_k_ptrs = torch.tensor(
            [dst_k[:, l].data_ptr() for l in range(n_layers_full)], dtype=torch.uint64, device=device
        )
        host_v_ptrs = torch.tensor(
            [dst_v[:, l].data_ptr() for l in range(n_layers_full)], dtype=torch.uint64, device=device
        )
        src_host_idx_gpu = dst_idx.to(device)
        dst_gpu_idx = torch.arange(0, n_tok_full, dtype=torch.int64, device=device)
        src_stride_bytes = dst_k.stride(0) * dst_k.element_size()  # page_first token stride (2048 B)
        dst_stride_bytes = k_dst_gpu[0].stride(0) * k_dst_gpu[0].element_size()  # layer_first token stride (128 B)
        elem_bytes = NUM_KV_HEADS * HEAD_DIM * 1  # 128 B

        hc.transfer_hicache_all_layer(
            k_dst_ptrs,
            v_dst_ptrs,
            dst_gpu_idx,
            host_k_ptrs,
            host_v_ptrs,
            src_host_idx_gpu,
            kv_cache_src_stride_bytes=src_stride_bytes,
            kv_cache_dst_stride_bytes=dst_stride_bytes,
            element_size=elem_bytes,
            page_size=1,
        )
        torch.cuda.synchronize()
        loaded_k = torch.stack([kl[:n_tok_full] for kl in k_dst_gpu], dim=1).cpu()
        loaded_v = torch.stack([vl[:n_tok_full] for vl in v_dst_gpu], dim=1).cpu()
        ok_h2d = bool(torch.equal(loaded_k, dst_k[dst_idx]) and torch.equal(loaded_v, dst_v[dst_idx]))
        t_h2d_us = bench_us(
            lambda: hc.transfer_hicache_all_layer(
                k_dst_ptrs,
                v_dst_ptrs,
                dst_gpu_idx,
                host_k_ptrs,
                host_v_ptrs,
                src_host_idx_gpu,
                kv_cache_src_stride_bytes=src_stride_bytes,
                kv_cache_dst_stride_bytes=dst_stride_bytes,
                element_size=elem_bytes,
                page_size=1,
            ),
            warmup=2,
            iters=8,
        )
        gbps_h2d = (total_bytes / 1e9) / (t_h2d_us / 1e6)
        all_ok &= ok_h2d
        cases.append({
            "name": "hicache_h2d_pf_to_lf_full",
            "tokens": n_tok_full,
            "bytes_mb": round(total_bytes / (1024**2), 2),
            "passed": ok_h2d,
            "time_ms": round(t_h2d_us / 1e3, 3),
            "pcie_gbps": round(gbps_h2d, 2),
        })
        print(
            f"  [{'PASS' if ok_h2d else 'FAIL'}] hicache H2D pf->lf (Full 16L, {total_bytes/(1024**2):.0f} MiB) "
            f"| bitwise={ok_h2d} | {t_h2d_us/1e3:.2f} ms -> {gbps_h2d:.2f} GB/s",
            flush=True,
        )
    except Exception as exc:
        all_ok = False
        cases.append({"name": "hicache_h2d_pf_to_lf_full", "passed": False, "error": str(exc)})
        print(f"  [FAIL] hicache H2D pf->lf ERROR: {exc}", flush=True)

    return {
        "name": "hicache_staged_dma",
        "passed": all_ok,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Sub-suite 5: HTTP Ingress Security Bounds (`input_ids` negative / >= vocab_size)
# ---------------------------------------------------------------------------
def suite_security_bounds(allow_unpatched: bool = False) -> Dict[str, Any]:
    print("\n=== [Suite 5/5] Security Bounds (HTTP Ingress input_ids Validation) ===", flush=True)
    from sglang.srt.entrypoints.api_contract import generate_contract_error

    sig = inspect.signature(generate_contract_error)
    accepts_vocab = "vocab_size" in sig.parameters

    def _call(body: dict) -> Optional[str]:
        if accepts_vocab:
            return generate_contract_error(body, vocab_size=VOCAB_SIZE)
        return generate_contract_error(body)

    probes = [
        ("valid_boundary_tokens", {"input_ids": [0, 42, VOCAB_SIZE - 1], "sampling_params": {"max_new_tokens": 1}}, False),
        ("negative_minus_1", {"input_ids": [-1, 10, 20], "sampling_params": {"max_new_tokens": 1}}, True),
        ("negative_huge", {"input_ids": [-10**9], "sampling_params": {"max_new_tokens": 1}}, True),
        ("oob_eq_vocab_size", {"input_ids": [0, VOCAB_SIZE], "sampling_params": {"max_new_tokens": 1}}, True),
        ("oob_gt_vocab_size", {"input_ids": [1, 999_999_999], "sampling_params": {"max_new_tokens": 1}}, True),
        ("oob_gt_int64", {"input_ids": [1, 1 << 63], "sampling_params": {"max_new_tokens": 1}}, True),
        ("bool_as_int", {"input_ids": [True, 1], "sampling_params": {"max_new_tokens": 1}}, True),
    ]

    cases: List[Dict[str, Any]] = []
    strict_ok = True
    for pname, body, expect_reject in probes:
        err = _call(body)
        rejected = err is not None
        ok = rejected == expect_reject
        if not ok:
            strict_ok = False
        cases.append({
            "name": pname,
            "expect_reject": expect_reject,
            "rejected": rejected,
            "error_msg": err,
            "passed": ok,
        })
        st = "PASS" if ok else ("WARN" if allow_unpatched else "FAIL")
        print(
            f"  [{st}] {pname:24s} | expect_reject={str(expect_reject):5s} got_reject={str(rejected):5s} "
            f"| msg={str(err)[:70]}",
            flush=True,
        )

    passed = strict_ok or allow_unpatched
    if not strict_ok:
        print(
            "  [NOTE] Stock 297e54fd / unpatched G1_N4 does not reject negative/>=vocab_size input_ids in "
            "api_contract.generate_contract_error (DESK-BEYOND-KERNELS Vuln #2). Apply bounds check patch!",
            flush=True,
        )
    return {
        "name": "security_bounds",
        "passed": passed,
        "strict_passed": strict_ok,
        "accepts_vocab_size_kwarg": accepts_vocab,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="1-GPU H200 High-Batch Kernel, DMA & Security Verification Suite")
    ap.add_argument("--quick", action="store_true", help="Fast smoke subset (<25s)")
    ap.add_argument("--only", default="", help="Comma-separated subset: verify,extend,r6,hicache,security")
    ap.add_argument(
        "--allow-unpatched-security",
        action="store_true",
        help="Warn instead of failing if api_contract.py lacks input_ids bounds patch (e.g. baseline check)",
    )
    ap.add_argument("--json-out", default=None, help="Write JSON receipt to file")
    args = ap.parse_args()

    t0 = time.time()
    if not torch.cuda.is_available():
        print("[ERROR] CUDA GPU required", file=sys.stderr)
        return 2

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    cc = torch.cuda.get_device_capability(device)
    print(f"=== test_kernels_highbatch_gpu.py | gpu={gpu_name} (SM{cc[0]}{cc[1]}) | quick={args.quick} ===", flush=True)

    selected = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else {
        "verify", "extend", "r6", "hicache", "security"
    }

    suites: Dict[str, Any] = {}
    dispatch = [
        ("verify", lambda: suite_verify_attention(device, args.quick)),
        ("extend", lambda: suite_extend_attention_ragged(device, args.quick)),
        ("r6", lambda: suite_r6_verify_and_prenorm(device, args.quick)),
        ("hicache", lambda: suite_hicache_staged_dma(device, args.quick)),
        ("security", lambda: suite_security_bounds(args.allow_unpatched_security)),
    ]

    for key, fn in dispatch:
        if key not in selected:
            continue
        try:
            suites[key] = fn()
        except Exception as exc:
            suites[key] = {
                "name": key,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-800:],
            }
            print(f"  [FAIL] Suite '{key}' raised {type(exc).__name__}: {exc}", flush=True)

    all_passed = all(s.get("passed", False) for s in suites.values())
    report: Dict[str, Any] = {
        "suite": "test_kernels_highbatch_gpu",
        "gpu": gpu_name,
        "sm": f"{cc[0]}{cc[1]}",
        "quick": args.quick,
        "passed": all_passed,
        "elapsed_s": round(time.time() - t0, 2),
        "suites": suites,
    }
    report["sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]

    print("\n=== HIGH-BATCH KERNELS SUMMARY ===", flush=True)
    for k, s in suites.items():
        print(f"  {k:12s}: {'PASS' if s.get('passed') else 'FAIL'}", flush=True)
    print(
        f"VERDICT: {'PASS' if all_passed else 'FAIL'} "
        f"({report['elapsed_s']}s, sha16={report['sha256']})",
        flush=True,
    )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote JSON receipt -> {args.json_out}", flush=True)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
