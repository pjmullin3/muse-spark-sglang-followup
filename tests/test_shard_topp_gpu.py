#!/usr/bin/env python3
"""GPU Verification & Microbench Suite for SHARD_TOPP (ShardedTopPVerifier).

Runs in BOTH:
  - 1-GPU mode (`python3 test_shard_topp_gpu.py --mode single`):
      1. Simulates exact WORLD=8 (W=25,256, V=202,048) sharded execution on GPU 0
         with pre-warmed Triton JIT caches and 8 barrier-synchronized worker threads
         to verify all 4 stages + cross-rank determinism on a single H200.
      2. Runs full batch sweep B in [1, 8, 16, 32, 48, 64, 128] (M=8..1024) and
         benchmarks SHARD_TOPP vs Stock full-gather + FlashInfer top_p_renorm_probs
         + Algorithm-2 rejection sampling.
  - 8-GPU distributed mode (`torchrun --standalone --nproc_per_node=8 test_shard_topp_gpu.py --mode dist`):
      Runs real TP=8 over NVSwitch/NCCL on 8x H200s across B in [1, 8, 16, 32, 48, 64, 128],
      all edge cases, cross-rank bit-exactness checks, and real 8-GPU latency & VRAM speedup.

Usage:
  CUDA_VISIBLE_DEVICES=0 python3 test_shard_topp_gpu.py --mode single --json-out /tmp/shard_topp_1gpu.json
  torchrun --standalone --nproc_per_node=8 test_shard_topp_gpu.py --mode dist --json-out /tmp/shard_topp_8gpu.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

VOCAB_SIZE = 202_048
TP_WORLD_DEFAULT = 8
SHARD_WIDTH_TP8 = VOCAB_SIZE // TP_WORLD_DEFAULT  # 25,256
NUM_SLOTS = 8
GAMMA = NUM_SLOTS - 1
K_SEL = 16
TOP_K_ALL = 1 << 30
BATCH_SWEEP_FULL = [1, 8, 16, 32, 48, 64, 128]
BATCH_SWEEP_QUICK = [1, 16, 48, 128]


# ---------------------------------------------------------------------------
# Module Loading (works both before and after patching SGLang)
# ---------------------------------------------------------------------------
def load_shard_topp_module(explicit_path: Optional[str] = None):
    if explicit_path:
        path = Path(explicit_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"shard_topp_kernels.py not found at {path}")
        spec = importlib.util.spec_from_file_location("shard_topp_kernels", str(path))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod, str(path)

    # 1. Try installed SGLang module first
    try:
        import sglang.kernels.ops.sampling.shard_topp as mod

        return mod, getattr(mod, "__file__", "sglang.kernels.ops.sampling.shard_topp")
    except ImportError:
        pass

    # 2. Try sibling work/nongreedy_cuda/shard_topp_kernels.py
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "nongreedy_cuda" / "shard_topp_kernels.py",
        here / "shard_topp_kernels.py",
        Path("/data/work/nongreedy_cuda/shard_topp_kernels.py"),
    ]
    for cand in candidates:
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("shard_topp_kernels", str(cand))
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)
            return mod, str(cand)

    raise ImportError(
        "Could not locate ShardedTopPVerifier (tried sglang.kernels.ops.sampling.shard_topp "
        f"and {[str(c) for c in candidates]}). Pass --shard-topp-path."
    )


# ---------------------------------------------------------------------------
# TP Group Adapters (Real NCCL 8-GPU, Single-GPU WORLD=1, Simulated WORLD=8)
# ---------------------------------------------------------------------------
class _SingleRankTPGroup:
    def __init__(self) -> None:
        self.world_size = 1
        self.rank_in_group = 0

    def all_gather_into_tensor(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor) -> None:
        output_tensor.copy_(input_tensor)

    def all_reduce(self, tensor: torch.Tensor) -> None:
        return None


class _DistTPGroup:
    def __init__(self, group=None) -> None:
        self.group = group
        self.world_size = dist.get_world_size(group=group)
        self.rank_in_group = dist.get_rank(group=group)

    def all_gather_into_tensor(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor) -> None:
        dist.all_gather_into_tensor(output_tensor, input_tensor, group=self.group)

    def all_reduce(self, tensor: torch.Tensor) -> None:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.group)


class _WarmupAsWorld8Group:
    """Single-thread dummy WORLD=8 group used solely to pre-compile Triton kernels
    for WORLD=8 on the main thread before launching 8-thread simulated TP8 tests."""

    def __init__(self, world_size: int = 8) -> None:
        self.world_size = world_size
        self.rank_in_group = 0

    def all_gather_into_tensor(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor) -> None:
        chunks = output_tensor.view(self.world_size, *input_tensor.shape)
        for r in range(self.world_size):
            chunks[r].copy_(input_tensor)

    def all_reduce(self, tensor: torch.Tensor) -> None:
        return None


class _Sim8Coordinator:
    """In-process barrier-synchronized 8-rank collective coordinator on GPU 0."""

    def __init__(self, world_size: int = 8) -> None:
        self.world_size = world_size
        self.b1 = threading.Barrier(world_size)
        self.b2 = threading.Barrier(world_size)
        self.slots: List[Optional[torch.Tensor]] = [None] * world_size

    def make_rank_group(self, rank: int) -> "_Sim8RankGroup":
        return _Sim8RankGroup(self, rank)


class _Sim8RankGroup:
    def __init__(self, coord: _Sim8Coordinator, rank: int) -> None:
        self._coord = coord
        self.world_size = coord.world_size
        self.rank_in_group = rank

    def all_gather_into_tensor(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor) -> None:
        # Ensure writes on this thread's stream are visible before peer reads
        torch.cuda.synchronize()
        self._coord.slots[self.rank_in_group] = input_tensor
        self._coord.b1.wait()
        chunks = output_tensor.view(self.world_size, *input_tensor.shape)
        for r in range(self.world_size):
            src = self._coord.slots[r]
            assert src is not None
            chunks[r].copy_(src)
        torch.cuda.synchronize()
        self._coord.b2.wait()

    def all_reduce(self, tensor: torch.Tensor) -> None:
        torch.cuda.synchronize()
        self._coord.slots[self.rank_in_group] = tensor.clone()
        self._coord.b1.wait()
        acc = self._coord.slots[0].clone()
        for r in range(1, self.world_size):
            acc.add_(self._coord.slots[r])
        tensor.copy_(acc)
        torch.cuda.synchronize()
        self._coord.b2.wait()


# ---------------------------------------------------------------------------
# Synthetic Logit & Draft Proposal Generators
# ---------------------------------------------------------------------------
def make_realistic_logits(
    num_rows: int,
    vocab_size: int,
    device: torch.device,
    *,
    kind: str = "realistic_mix",
    seed: int = 20261129,
) -> torch.Tensor:
    """Construct full [M, V] FP32 logits for realistic LLM & adversarial distributions."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if kind == "realistic_mix":
        # ~45% dominant singleton, ~52% Zipf/peaked, ~3% wider nucleus (mirrors AgentX)
        logits = torch.empty((num_rows, vocab_size), dtype=torch.float32, device=device)
        logits.uniform_(-10.0, -4.0, generator=gen)
        for r in range(num_rows):
            mod = r % 32
            if mod < 14:
                # Dominant singleton: p_max > 0.98
                hot = int(torch.randint(0, vocab_size, (1,), generator=gen, device=device).item())
                logits[r, hot] = 16.0
            elif mod < 31:
                # Sharp Zipf: 32 hot tokens spread across all 8 shards
                idxs = torch.randint(0, vocab_size, (32,), generator=gen, device=device)
                vals = torch.linspace(7.5, -1.5, 32, device=device)
                logits[r, idxs] = vals
            else:
                # Higher-entropy row (~80 active tokens)
                idxs = torch.randint(0, vocab_size, (80,), generator=gen, device=device)
                vals = torch.linspace(4.2, 0.5, 80, device=device)
                logits[r, idxs] = vals
        return logits

    if kind == "singleton":
        logits = torch.empty((num_rows, vocab_size), dtype=torch.float32, device=device)
        logits.uniform_(-9.0, -3.0, generator=gen)
        hot = torch.randint(0, vocab_size, (num_rows, 1), generator=gen, device=device)
        logits.scatter_(1, hot, 18.0)
        return logits

    if kind == "zipf":
        logits = torch.empty((num_rows, vocab_size), dtype=torch.float32, device=device)
        logits.uniform_(-11.0, -5.0, generator=gen)
        idxs = torch.randint(0, vocab_size, (num_rows, 40), generator=gen, device=device)
        vals = torch.linspace(7.0, -1.0, 40, device=device).unsqueeze(0).expand(num_rows, -1)
        logits.scatter_(1, idxs, vals)
        return logits

    if kind == "flat_uniform":
        # Nearly flat across all 202,048 tokens -> guarantees Stage-4A 5-pass radix fallback
        logits = torch.empty((num_rows, vocab_size), dtype=torch.float32, device=device)
        logits.uniform_(-0.02, 0.02, generator=gen)
        return logits

    if kind == "shard_overflow":
        # 120 high-probability tokens packed inside shard 3 (> K_MAX=64) -> Stage-4A fallback
        logits = torch.full((num_rows, vocab_size), -14.0, dtype=torch.float32, device=device)
        c0 = 3 * (vocab_size // 8)
        vals = torch.linspace(2.2, 1.9, 120, device=device).unsqueeze(0).expand(num_rows, -1)
        logits[:, c0 : c0 + 120] = vals
        return logits

    if kind == "exact_ties":
        # 2 strong tokens (~0.70 mass) + 32 EXACTLY tied tokens spread across all 8 shards
        logits = torch.full((num_rows, vocab_size), -15.0, dtype=torch.float32, device=device)
        W = vocab_size // 8
        for r in range(num_rows):
            logits[r, (13 + r * 37) % vocab_size] = 4.2
            logits[r, (vocab_size // 2 + 7 + r * 53) % vocab_size] = 3.7
            for j in range(32):
                idx = ((j % 8) * W + 19 + j * 13 + r * 7) % vocab_size
                logits[r, idx] = 1.25
        return logits

    if kind == "mixed_cert_uncert":
        # Within EVERY 8-slot request, mix certified (singleton/zipf/ties) + uncertified (flat/overflow)
        pattern = [
            "singleton",
            "zipf",
            "flat_uniform",
            "exact_ties",
            "shard_overflow",
            "zipf",
            "singleton",
            "flat_uniform",
        ]
        rows = []
        for r in range(num_rows):
            sub = make_realistic_logits(1, vocab_size, device, kind=pattern[r % 8], seed=seed + r)
            rows.append(sub)
        return torch.cat(rows, dim=0)

    if kind == "neg_inf_masked":
        # Mask out >50% of vocab including ENTIRE shards (shards 1, 4, 6) to -inf
        logits = torch.full((num_rows, vocab_size), float("-inf"), dtype=torch.float32, device=device)
        W = vocab_size // 8
        active_shards = [0, 2, 3, 5, 7]
        for r in range(num_rows):
            for sh in active_shards:
                base = sh * W
                idxs = base + torch.randint(0, W, (12,), generator=gen, device=device)
                vals = torch.linspace(5.0, -3.0, 12, device=device) + float(sh) * 0.1
                logits[r, idxs] = vals
        return logits

    if kind == "extreme_logits":
        # Mix of huge +/- logits (tests tanh saturation with softcap AND max-shift without softcap)
        logits = torch.empty((num_rows, vocab_size), dtype=torch.float32, device=device)
        logits.uniform_(-1000.0, -500.0, generator=gen)
        for r in range(num_rows):
            idxs = torch.randint(0, vocab_size, (24,), generator=gen, device=device)
            if r % 2 == 0:
                vals = torch.linspace(1e5, 5.0, 24, device=device)
            else:
                vals = torch.linspace(200.0, 180.0, 24, device=device)
            logits[r, idxs] = vals
            # Inject -1e20 on some columns
            neg_idxs = torch.randint(0, vocab_size, (16,), generator=gen, device=device)
            logits[r, neg_idxs] = -1e20
        return logits

    if kind == "nan_injected":
        logits = make_realistic_logits(num_rows, vocab_size, device, kind="zipf", seed=seed)
        # Poison row 0 (request 0) with NaN on shard 2 and shard 7; keep other requests valid
        W = vocab_size // 8
        logits[0, 2 * W + 17] = float("nan")
        logits[0, 7 * W + 99] = float("nan")
        return logits

    raise ValueError(f"Unknown logit kind: {kind}")


def make_candidates_and_selector_q(
    full_logits: torch.Tensor,
    bs: int,
    num_slots: int,
    k_sel: int,
    *,
    seed: int = 12345,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic DFlash2 selector candidates (top-k around target top tokens),
    valid proposal distributions q_rows, draft block candidates, and deterministic coins."""
    device = full_logits.device
    vocab_size = full_logits.shape[1]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    gamma = num_slots - 1

    # Anchor + draft block [B, L]
    candidates = torch.zeros((bs, num_slots), dtype=torch.int64, device=device)
    candidates[:, 0] = torch.randint(0, vocab_size, (bs,), generator=gen, device=device)

    sel_ids = torch.zeros((bs, gamma, k_sel), dtype=torch.int64, device=device)
    sel_q = torch.zeros((bs, gamma, k_sel), dtype=torch.float32, device=device)

    if gamma > 0:
        # Pick top-k_sel from logits with slight noise so acceptance rate is realistic (~50-75%)
        row_view = full_logits.view(bs, num_slots, vocab_size)[:, :gamma, :]
        safe_view = torch.nan_to_num(row_view, nan=-10.0, neginf=-1e4, posinf=1e4)
        top_vals, top_idx = torch.topk(safe_view, k=k_sel, dim=-1)
        # Perturb draft logits slightly so p/q spans both <1 and >1
        noise = torch.randn(top_vals.shape, generator=gen, device=device, dtype=torch.float32) * 0.6
        q_probs = torch.softmax(top_vals.clamp(-20.0, 20.0) + noise, dim=-1)
        sel_ids.copy_(top_idx)
        sel_q.copy_(q_probs)
        # Draw draft candidate from selector support (mostly rank 0..3)
        pick_k = torch.randint(0, min(4, k_sel), (bs, gamma, 1), generator=gen, device=device)
        candidates[:, 1:] = torch.gather(sel_ids, -1, pick_k).squeeze(-1)

    # Coins in (0.01, 0.99) to avoid trivial 0/1 boundary degeneracy
    coins = torch.empty((bs * num_slots,), dtype=torch.float32, device=device)
    coins.uniform_(0.01, 0.99, generator=gen)
    return candidates, sel_ids, sel_q, coins


# ---------------------------------------------------------------------------
# Exact Stock FP32 Reference on GPU
# ---------------------------------------------------------------------------
@torch.no_grad()
def stock_fp32_target_probs(
    full_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    num_slots: int,
    softcap: float,
    logit_scale: float = 1.0,
) -> torch.Tensor:
    """Exact stock FP32 full-vocab probability distribution:
      scale -> tanh(x/cap)*cap -> /T -> softmax -> tie-inclusive top-k -> tie-inclusive top-p.
    Returns [M, V] FP32 probabilities.
    """
    M, V = full_logits.shape
    bs = M // num_slots
    temps_row = temperatures.reshape(bs).to(torch.float32).repeat_interleave(num_slots)
    top_ps_row = top_ps.reshape(bs).to(torch.float32).repeat_interleave(num_slots)
    top_ks_row = top_ks.reshape(bs).to(torch.int32).repeat_interleave(num_slots)

    x = full_logits.to(torch.float32)
    if logit_scale != 1.0:
        x = x * logit_scale
    if softcap > 0.0:
        x = torch.tanh(x / softcap) * softcap

    t_eff = torch.where(temps_row > 0.0, temps_row, torch.ones_like(temps_row))
    x = x / t_eff[:, None]

    probs = torch.softmax(x, dim=-1)

    # Process greedy / top_k / top_p per row cleanly on GPU
    greedy_mask = top_ks_row <= 1
    if greedy_mask.any():
        argmax_ids = torch.argmax(x[greedy_mask], dim=-1)
        g_probs = torch.zeros_like(probs[greedy_mask])
        g_probs.scatter_(1, argmax_ids.unsqueeze(1), 1.0)
        probs[greedy_mask] = g_probs

    # Non-greedy rows needing top-k or top-p
    need_filter = (~greedy_mask) & ((top_ks_row < V) | (top_ps_row < 1.0))
    if need_filter.any():
        idxs = torch.nonzero(need_filter, as_tuple=False).squeeze(-1)
        sub_p = probs.index_select(0, idxs)
        sub_k = top_ks_row.index_select(0, idxs)
        sub_tp = top_ps_row.index_select(0, idxs)

        sorted_p, _ = torch.sort(sub_p, dim=-1, descending=True)

        # Top-k first (tie-inclusive)
        has_k = sub_k < V
        if has_k.any():
            k_pos = (sub_k - 1).clamp(min=0, max=V - 1).long()
            pi_k = sorted_p.gather(1, k_pos.unsqueeze(1))
            pi_k = torch.where(has_k.unsqueeze(1), pi_k, torch.zeros_like(pi_k))
            sub_p = torch.where(sub_p >= pi_k, sub_p, torch.zeros_like(sub_p))
            zk = sub_p.sum(dim=-1, keepdim=True).clamp(min=1e-38)
            sub_p = torch.where(has_k.unsqueeze(1), sub_p / zk, sub_p)
            sorted_p, _ = torch.sort(sub_p, dim=-1, descending=True)

        # Exact FlashInfer tie-inclusive top-p
        has_p = sub_tp < 1.0
        if has_p.any():
            csum = torch.cumsum(sorted_p, dim=-1)
            reached = csum >= sub_tp.unsqueeze(1)
            any_r = reached.any(dim=-1)
            k_star = torch.where(
                any_r,
                reached.to(torch.int64).argmax(dim=-1),
                torch.full((idxs.numel(),), V - 1, dtype=torch.int64, device=full_logits.device),
            )
            pivot = sorted_p.gather(1, k_star.unsqueeze(1))
            pivot = torch.where(has_p.unsqueeze(1), pivot, torch.zeros_like(pivot))
            kept = sub_p >= pivot
            sub_p = torch.where(kept, sub_p, torch.zeros_like(sub_p))
            zn = sub_p.sum(dim=-1, keepdim=True).clamp(min=1e-38)
            sub_p = torch.where(has_p.unsqueeze(1), sub_p / zn, sub_p)

        probs.index_copy_(0, idxs, sub_p)

    return probs


@torch.no_grad()
def stock_fp32_verify(
    target_probs: torch.Tensor,  # [B, L, V] fp32
    candidates: torch.Tensor,  # [B, L] int64
    coins: torch.Tensor,  # [B, L] fp32
    sel_ids: Optional[torch.Tensor],  # [B, L-1, K_SEL] int64
    sel_q: Optional[torch.Tensor],  # [B, L-1, K_SEL] fp32
    *,
    block_verification: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU PyTorch implementation of stock reject_sampling.py (token-wise + Alg-2).

    Returns (accept_len [B] int32, bonus [B] int64, min_coin_margin [B] fp32) where
    min_coin_margin tracks the closest distance between any uniform coin and a decision
    boundary (to distinguish real bugs from sub-1e-5 FP32 ULP coin ties).
    """
    bs, num_slots, V = target_probs.shape
    gamma = num_slots - 1
    dev = target_probs.device

    accept_len = torch.zeros((bs,), dtype=torch.int32, device=dev)
    bonus = torch.zeros((bs,), dtype=torch.int64, device=dev)
    min_margin = torch.full((bs,), float("inf"), dtype=torch.float32, device=dev)

    has_sel = sel_ids is not None and sel_q is not None

    # Build sparse-lookup dense q only per request step on the fly (avoids [B, 7, V] OOM)
    for b in range(bs):
        num_acc = 0
        res_scale = 1.0
        norm_sum = -1.0
        margin_b = float("inf")

        def _q_row_dense(step_idx: int) -> torch.Tensor:
            q_d = torch.zeros((V,), dtype=torch.float32, device=dev)
            if has_sel:
                q_vals = sel_q[b, step_idx].float()
                q_vals = torch.where((q_vals >= 0.0) & (q_vals <= 1.0), q_vals, torch.zeros_like(q_vals))
                q_d.scatter_(0, sel_ids[b, step_idx].long(), q_vals)
            else:
                q_d[int(candidates[b, step_idx + 1].item())] = 1.0
            return q_d

        def _q_scalar(step_idx: int, tok: int) -> float:
            if not has_sel:
                return 1.0 if tok == int(candidates[b, step_idx + 1].item()) else 0.0
            s_i = sel_ids[b, step_idx]
            s_q = sel_q[b, step_idx]
            hits = torch.nonzero(s_i == tok, as_tuple=False).squeeze(-1)
            if hits.numel() == 0:
                return 0.0
            # Match scatter_ last-duplicate-wins semantics
            return float(s_q[hits[-1]].item())

        if block_verification and has_sel and gamma > 0:
            prefix_prob = 1.0
            prefix_probs: List[float] = []
            for step in range(1, num_slots):
                tok = int(candidates[b, step].item())
                p = float(target_probs[b, step - 1, tok].item())
                q = _q_scalar(step - 1, tok)
                if 0.0 < q <= 1.0:
                    prefix_prob = min(prefix_prob * p / q, 1.0)
                else:
                    prefix_prob = 0.0
                prefix_probs.append(prefix_prob)

            for step in range(num_slots - 1, 0, -1):
                if num_acc == 0:
                    r_s = prefix_probs[step - 1]
                    coin = float(coins[b, step - 1].item())
                    margin_b = min(margin_b, abs(coin - r_s))
                    if coin < r_s:
                        accept_prob = r_s
                        rm = -1.0
                        if step < num_slots - 1 and 0.0 < r_s < 1.0:
                            qd = _q_row_dense(step)
                            rm = float(torch.clamp(r_s * target_probs[b, step] - qd, min=0.0).sum().item())
                            accept_prob = rm / (rm + 1.0 - r_s)
                        margin_b = min(margin_b, abs(coin - accept_prob))
                        if coin < accept_prob:
                            num_acc = step
                            res_scale = r_s
                            norm_sum = rm
        elif gamma > 0:
            for step in range(1, num_slots):
                tok = int(candidates[b, step].item())
                p = float(target_probs[b, step - 1, tok].item())
                coin = float(coins[b, step - 1].item())
                if has_sel:
                    q = _q_scalar(step - 1, tok)
                    if 0.0 < q <= 1.0:
                        margin_b = min(margin_b, abs(coin * q - p))
                        ok = coin * q < p
                    else:
                        ok = False
                else:
                    margin_b = min(margin_b, abs(coin - p))
                    ok = coin < p
                if ok:
                    num_acc = step
                else:
                    break

        all_acc = num_acc == gamma
        p_row = target_probs[b, num_acc]
        if all_acc:
            vals = p_row
        elif has_sel:
            qd = _q_row_dense(num_acc)
            vals = torch.clamp(res_scale * p_row - qd, min=0.0)
        else:
            vals = p_row.clone()
            vals[int(candidates[b, num_acc + 1].item())] = 0.0

        if norm_sum < 0.0:
            norm_sum = float(vals.sum().item())

        coin_final = float(coins[b, num_slots - 1].item())
        target_u = coin_final * norm_sum
        if norm_sum <= 0.0:
            final_tok = V - 1
        else:
            csum = torch.cumsum(vals, dim=0)
            hits = torch.nonzero(csum > target_u, as_tuple=False).squeeze(-1)
            if hits.numel() > 0:
                final_tok = int(hits[0].item())
                # Distance to the crossing step edges
                c_hi = float(csum[final_tok].item())
                c_lo = float(csum[final_tok - 1].item()) if final_tok > 0 else 0.0
                margin_b = min(margin_b, abs(c_hi - target_u), abs(target_u - c_lo))
            else:
                final_tok = V - 1

        accept_len[b] = num_acc
        bonus[b] = final_tok
        min_margin[b] = margin_b

    return accept_len, bonus, min_margin


@torch.no_grad()
def extract_verifier_dense_probs(
    verifier,
    full_logits: torch.Tensor,
    temperatures: torch.Tensor,
    num_slots: int,
    softcap: float,
    logit_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct exact [M, V] FP32 probability tensor implied by ShardedTopPVerifier's
    internal Stage-3A compact nucleus (row_cert==1) and Stage-4A radix pivot (row_cert in 0,2)."""
    M, V = full_logits.shape
    bs = M // num_slots
    dev = full_logits.device
    row_cert = verifier._row_cert[:M].clone()
    out_probs = torch.zeros((M, V), dtype=torch.float32, device=dev)

    # Certified rows (row_cert == 1): scatter exact compact nucleus
    cert_rows = torch.nonzero(row_cert == 1, as_tuple=False).squeeze(-1)
    if cert_rows.numel() > 0:
        n_lens = verifier._nuc_len[:M]
        n_ids = verifier._nuc_ids[:M]
        n_probs = verifier._nuc_probs[:M]
        for r in cert_rows.tolist():
            k = int(n_lens[r].item())
            if k > 0:
                ids = n_ids[r, :k].long()
                ps = n_probs[r, :k]
                out_probs[r].scatter_(0, ids, ps)

    # Uncertified / top_p==1 rows (row_cert in {0, 2}): reconstruct from exact (m_g, z_g, pivot_u, z_nuc)
    fb_rows = torch.nonzero(row_cert != 1, as_tuple=False).squeeze(-1)
    if fb_rows.numel() > 0:
        temps_row = temperatures.reshape(bs).to(torch.float32).repeat_interleave(num_slots)
        t_eff = torch.where(temps_row > 0.0, temps_row, torch.ones_like(temps_row))
        gmz = verifier._global_mz[:M]
        piv_all = verifier._prefix_u[:M]
        zn_all = verifier._z_nuc[:M]
        for r in fb_rows.tolist():
            m_g = float(gmz[r, 0].view(torch.float32).item())
            z_g = float(gmz[r, 1].view(torch.float32).item())
            piv_u = int(piv_all[r].item())
            zn = float(zn_all[r].item())
            x = full_logits[r].to(torch.float32)
            if logit_scale != 1.0:
                x = x * logit_scale
            if softcap > 0.0:
                x = torch.tanh(x / softcap) * softcap
            x = x / float(t_eff[r].item())
            p_raw = torch.clamp(torch.exp(x - m_g) / z_g, max=1.0)
            p_u = p_raw.view(torch.int32)
            kept = p_u >= piv_u
            out_probs[r] = torch.where(kept, p_raw / zn, torch.zeros_like(p_raw))

    return out_probs, row_cert


# ---------------------------------------------------------------------------
# Simulated 8-Rank Execution Helper (1-GPU Mode)
# ---------------------------------------------------------------------------
def warmup_world8_kernels(shard_mod, device: torch.device) -> None:
    """Compile all WORLD=8 Triton specializations sequentially on main thread
    so 8-thread simulated TP8 execution has ZERO Triton compiler races."""
    dummy_group = _WarmupAsWorld8Group(world_size=8)
    for softcap in (30.0, 20.0, 0.0):
        v = shard_mod.ShardedTopPVerifier(
            vocab_size=VOCAB_SIZE,
            tp_group=dummy_group,
            device=device,
            final_logit_softcapping=softcap,
            zero_sync_fallback=True,
            max_rows=16,
        )
        # Flat uniform forces Stage 1 + 2 + 3A + 3B + Stage 4A all to compile!
        shard_flat = torch.zeros((NUM_SLOTS, SHARD_WIDTH_TP8), dtype=torch.float32, device=device)
        cand = torch.zeros((1, NUM_SLOTS), dtype=torch.int64, device=device)
        temps = torch.ones((1,), dtype=torch.float32, device=device)
        top_ps = torch.full((1,), 0.95, dtype=torch.float32, device=device)
        top_ks = torch.full((1,), TOP_K_ALL, dtype=torch.int32, device=device)
        sel_ids = torch.arange(K_SEL, dtype=torch.int64, device=device).view(1, 1, K_SEL).expand(1, GAMMA, K_SEL).contiguous()
        sel_q = torch.full((1, GAMMA, K_SEL), 1.0 / K_SEL, dtype=torch.float32, device=device)
        coins = torch.full((NUM_SLOTS,), 0.5, dtype=torch.float32, device=device)
        for bv in (True, False):
            v.verify_accept(
                shard_logits=shard_flat,
                candidates=cand,
                temperatures=temps,
                top_ps=top_ps,
                top_ks=top_ks,
                selector_candidate_ids=sel_ids,
                selector_q_rows=sel_q,
                block_verification=bv,
                uniform_coins=coins,
            )
        # Also compile target-only (HAS_SELECTOR_Q=False) & L=1 prompt sample
        v.verify_accept(
            shard_logits=shard_flat,
            candidates=cand,
            temperatures=temps,
            top_ps=top_ps,
            top_ks=top_ks,
            selector_candidate_ids=None,
            selector_q_rows=None,
            block_verification=False,
            uniform_coins=coins,
        )
        v.sample_prompts(
            shard_logits=shard_flat[:1],
            temperatures=temps,
            top_ps=top_ps,
            top_ks=top_ks,
        )
    torch.cuda.synchronize()


def run_sim8_verify(
    shard_mod,
    full_logits: torch.Tensor,
    candidates: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    sel_ids: Optional[torch.Tensor],
    sel_q: Optional[torch.Tensor],
    coins: torch.Tensor,
    *,
    softcap: float,
    block_verification: bool,
    need_top_k_sampling: bool = False,
    zero_sync_fallback: bool = True,
    logit_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Any, bool]:
    """Run 8 barrier-synchronized ShardedTopPVerifier instances on GPU 0 (W=25,256 each).
    Returns (accept_len_r0, bonus_r0, verifier_r0, all_ranks_identical).
    """
    dev = full_logits.device
    M, V = full_logits.shape
    W = V // 8
    coord = _Sim8Coordinator(world_size=8)
    verifiers = [
        shard_mod.ShardedTopPVerifier(
            vocab_size=V,
            tp_group=coord.make_rank_group(r),
            device=dev,
            final_logit_softcapping=softcap,
            zero_sync_fallback=zero_sync_fallback,
            max_rows=max(M, 64),
        )
        for r in range(8)
    ]
    shards = [full_logits[:, r * W : (r + 1) * W].contiguous() for r in range(8)]
    results: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * 8
    errors: List[Optional[BaseException]] = [None] * 8

    def _worker(r: int) -> None:
        try:
            torch.cuda.set_device(dev)
            # Deliberately give non-zero ranks different local coins to prove rank-0 coin broadcast!
            rank_coins = coins if r == 0 else torch.full_like(coins, 0.1234 * (r + 1) % 0.99)
            acc, bon = verifiers[r].verify_accept(
                shard_logits=shards[r],
                candidates=candidates,
                temperatures=temperatures,
                top_ps=top_ps,
                top_ks=top_ks,
                selector_candidate_ids=sel_ids,
                selector_q_rows=sel_q,
                block_verification=block_verification,
                need_top_k_sampling=need_top_k_sampling,
                logit_scale=logit_scale,
                uniform_coins=rank_coins,
            )
            results[r] = (acc, bon)
        except BaseException as exc:
            errors[r] = exc
            # Abort barriers so sibling threads don't deadlock on error
            coord.b1.abort()
            coord.b2.abort()

    threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for r, err in enumerate(errors):
        if err is not None:
            raise RuntimeError(f"Simulated rank {r} failed: {err}") from err

    acc0, bon0 = results[0]
    all_eq = True
    for r in range(1, 8):
        acc_r, bon_r = results[r]
        if not (torch.equal(acc0, acc_r) and torch.equal(bon0, bon_r)):
            all_eq = False
    return acc0, bon0, verifiers[0], all_eq


# ---------------------------------------------------------------------------
# Case Runner & Assertions
# ---------------------------------------------------------------------------
def run_verification_case(
    *,
    name: str,
    shard_mod,
    mode: str,
    tp_group,
    device: torch.device,
    bs: int,
    num_slots: int,
    kind: str,
    softcap: float,
    temp: float,
    top_p: float,
    top_k: int,
    use_selector: bool,
    block_verification: bool,
    need_top_k_sampling: bool = False,
    zero_sync_fallback: bool = True,
    expect_row_cert: Optional[int] = None,
    seed: int = 20261129,
) -> Dict[str, Any]:
    M = bs * num_slots
    V = VOCAB_SIZE
    rank = tp_group.rank_in_group
    world = tp_group.world_size

    # Generate identical full logits & proposals on all ranks (same deterministic seed)
    full_logits = make_realistic_logits(M, V, device, kind=kind, seed=seed)
    candidates, sel_ids_t, sel_q_t, coins = make_candidates_and_selector_q(
        full_logits, bs, num_slots, K_SEL, seed=seed + 7
    )
    sel_ids = sel_ids_t if (use_selector and num_slots > 1) else None
    sel_q = sel_q_t if (use_selector and num_slots > 1) else None

    temps = torch.full((bs,), temp, dtype=torch.float32, device=device)
    top_ps = torch.full((bs,), top_p, dtype=torch.float32, device=device)
    top_ks = torch.full((bs,), top_k, dtype=torch.int32, device=device)

    t0 = time.perf_counter()

    # Special memory-safety case for NaN logits
    if kind == "nan_injected":
        if mode == "single":
            acc, bon, _, all_eq = run_sim8_verify(
                shard_mod,
                full_logits,
                candidates,
                temps,
                top_ps,
                top_ks,
                sel_ids,
                sel_q,
                coins,
                softcap=softcap,
                block_verification=block_verification,
            )
        else:
            W = V // world
            shard = full_logits[:, rank * W : (rank + 1) * W].contiguous()
            verifier = shard_mod.ShardedTopPVerifier(
                vocab_size=V,
                tp_group=tp_group,
                device=device,
                final_logit_softcapping=softcap,
                zero_sync_fallback=True,
                max_rows=max(M, 64),
            )
            acc, bon = verifier.verify_accept(
                shard_logits=shard,
                candidates=candidates,
                temperatures=temps,
                top_ps=top_ps,
                top_ks=top_ks,
                selector_candidate_ids=sel_ids,
                selector_q_rows=sel_q,
                block_verification=block_verification,
                uniform_coins=coins,
            )
            all_eq = _check_dist_equal(acc, bon, tp_group)

        torch.cuda.synchronize()
        in_bounds = bool(
            (bon >= 0).all().item()
            and (bon < V).all().item()
            and (acc >= 0).all().item()
            and (acc < num_slots).all().item()
        )
        # Verify non-poisoned requests (b >= 1) STILL match stock FP32 cleanly!
        ref_ok = True
        if bs > 1:
            ref_probs = stock_fp32_target_probs(
                full_logits[num_slots:],
                temps[1:],
                top_ps[1:],
                top_ks[1:],
                num_slots=num_slots,
                softcap=softcap,
            ).view(bs - 1, num_slots, V)
            ref_acc, ref_bon, _ = stock_fp32_verify(
                ref_probs,
                candidates[1:],
                coins[num_slots:].view(bs - 1, num_slots),
                sel_ids[1:] if sel_ids is not None else None,
                sel_q[1:] if sel_q is not None else None,
                block_verification=block_verification,
            )
            ref_ok = bool(torch.equal(acc[1:], ref_acc) and torch.equal(bon[1:], ref_bon))

        passed = in_bounds and all_eq and ref_ok
        return {
            "name": name,
            "bs": bs,
            "kind": kind,
            "passed": passed,
            "nan_safe_in_bounds": in_bounds,
            "cross_rank_identical": all_eq,
            "healthy_siblings_exact": ref_ok,
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
        }

    # Standard lossless numerical parity cases
    if mode == "single":
        acc, bon, verifier0, all_eq = run_sim8_verify(
            shard_mod,
            full_logits,
            candidates,
            temps,
            top_ps,
            top_ks,
            sel_ids,
            sel_q,
            coins,
            softcap=softcap,
            block_verification=block_verification,
            need_top_k_sampling=need_top_k_sampling,
            zero_sync_fallback=zero_sync_fallback,
        )
    else:
        W = V // world
        shard = full_logits[:, rank * W : (rank + 1) * W].contiguous()
        verifier0 = shard_mod.ShardedTopPVerifier(
            vocab_size=V,
            tp_group=tp_group,
            device=device,
            final_logit_softcapping=softcap,
            zero_sync_fallback=zero_sync_fallback,
            max_rows=max(M, 64),
        )
        # Deliberately differ coins on non-zero ranks to test rank-0 coin broadcast
        rank_coins = coins if rank == 0 else torch.full_like(coins, 0.1234 * (rank + 1) % 0.99)
        acc, bon = verifier0.verify_accept(
            shard_logits=shard,
            candidates=candidates,
            temperatures=temps,
            top_ps=top_ps,
            top_ks=top_ks,
            selector_candidate_ids=sel_ids,
            selector_q_rows=sel_q,
            block_verification=block_verification,
            need_top_k_sampling=need_top_k_sampling,
            uniform_coins=rank_coins,
        )
        all_eq = _check_dist_equal(acc, bon, tp_group)

    # Stock FP32 reference check (on rank 0 only in dist mode to avoid 8x redundant work)
    max_prob_err = 0.0
    max_tv = 0.0
    acc_mismatches = 0
    bon_mismatches = 0
    ulp_tie_mismatches = 0
    cert_counts: Dict[str, int] = {}
    cert_check_ok = True

    if rank == 0:
        ref_probs = stock_fp32_target_probs(
            full_logits,
            temps,
            top_ps,
            top_ks,
            num_slots=num_slots,
            softcap=softcap,
        )
        ref_acc, ref_bon, min_margin = stock_fp32_verify(
            ref_probs.view(bs, num_slots, V),
            candidates,
            coins.view(bs, num_slots),
            sel_ids,
            sel_q,
            block_verification=block_verification,
        )

        # Check probability parity directly when zero_sync_fallback=True (all rows have internal state)
        if zero_sync_fallback and not need_top_k_sampling:
            sh_probs, row_cert = extract_verifier_dense_probs(
                verifier0, full_logits, temps, num_slots, softcap
            )
            diff = (sh_probs - ref_probs).abs()
            max_prob_err = float(diff.max().item())
            max_tv = float((0.5 * diff.sum(dim=-1)).max().item())
            for cv in (0, 1, 2):
                cert_counts[str(cv)] = int((row_cert == cv).sum().item())
            if expect_row_cert is not None:
                cert_check_ok = bool((row_cert == expect_row_cert).all().item())
        else:
            row_cert = verifier0._row_cert[:M]
            for cv in (0, 1, 2):
                cert_counts[str(cv)] = int((row_cert == cv).sum().item())

        for b in range(bs):
            a_mis = int(acc[b].item()) != int(ref_acc[b].item())
            b_mis = int(bon[b].item()) != int(ref_bon[b].item())
            if a_mis or b_mis:
                # Only tolerate if probability agreement is < 1e-5 AND coin fell within 2e-5 of boundary
                if max_prob_err < 1e-5 and float(min_margin[b].item()) < 2e-5:
                    ulp_tie_mismatches += 1
                else:
                    if a_mis:
                        acc_mismatches += 1
                    if b_mis:
                        bon_mismatches += 1

    passed = (
        all_eq
        and acc_mismatches == 0
        and bon_mismatches == 0
        and max_prob_err < 1e-5
        and max_tv < 1e-4
        and cert_check_ok
    )
    return {
        "name": name,
        "bs": bs,
        "M": M,
        "kind": kind,
        "softcap": softcap,
        "temp": temp,
        "top_p": top_p,
        "top_k": top_k,
        "block_verification": block_verification,
        "passed": passed,
        "cross_rank_identical": all_eq,
        "acc_mismatches": acc_mismatches,
        "bon_mismatches": bon_mismatches,
        "ulp_tie_mismatches": ulp_tie_mismatches,
        "max_prob_err": max_prob_err,
        "max_tv_dist": max_tv,
        "row_cert_counts": cert_counts,
        "cert_check_ok": cert_check_ok,
        "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }


def _check_dist_equal(acc: torch.Tensor, bon: torch.Tensor, tp_group: _DistTPGroup) -> bool:
    if tp_group.world_size == 1:
        return True
    bs = acc.shape[0]
    acc_all = torch.empty((tp_group.world_size, bs), dtype=acc.dtype, device=acc.device)
    bon_all = torch.empty((tp_group.world_size, bs), dtype=bon.dtype, device=bon.device)
    dist.all_gather_into_tensor(acc_all, acc, group=tp_group.group)
    dist.all_gather_into_tensor(bon_all, bon, group=tp_group.group)
    return bool(
        (acc_all == acc_all[0:1]).all().item() and (bon_all == bon_all[0:1]).all().item()
    )


# ---------------------------------------------------------------------------
# Latency & Peak VRAM Benchmark: SHARD_TOPP vs Stock Non-Greedy Verify
# ---------------------------------------------------------------------------
def _try_import_stock_ops():
    fi_top_p = None
    chain_verify = None
    get_bufs = None
    try:
        from flashinfer.sampling import top_p_renorm_probs

        fi_top_p = top_p_renorm_probs
    except Exception:
        pass
    try:
        from sglang.kernels.ops.speculative.reject_sampling import (
            chain_speculative_sampling_triton,
        )
        from sglang.srt.speculative.dflash_utils import (
            _get_or_create_chain_verify_buffers,
        )

        chain_verify = chain_speculative_sampling_triton
        get_bufs = _get_or_create_chain_verify_buffers
    except Exception:
        pass
    return fi_top_p, chain_verify, get_bufs


def _bench_cuda_ms(fn, warmup: int = 5, iters: int = 20, sync_dist: bool = False) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if sync_dist:
        dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    peak_delta_mb = max(0.0, (torch.cuda.max_memory_allocated() - mem_before) / (1024.0 * 1024.0))
    return start.elapsed_time(end) / iters, peak_delta_mb


def run_latency_benchmark(
    *,
    shard_mod,
    batch_sizes: List[int],
    tp_group,
    device: torch.device,
    softcap: float = 20.0,
    iters: int = 20,
    is_dist: bool = False,
) -> List[Dict[str, Any]]:
    fi_top_p, chain_verify, get_bufs = _try_import_stock_ops()
    V = VOCAB_SIZE
    world = tp_group.world_size
    rank = tp_group.rank_in_group
    W = V // world

    verifier = shard_mod.ShardedTopPVerifier(
        vocab_size=V,
        tp_group=tp_group,
        device=device,
        final_logit_softcapping=softcap,
        zero_sync_fallback=True,
        max_rows=max(batch_sizes) * NUM_SLOTS,
    )

    rows: List[Dict[str, Any]] = []
    for bs in batch_sizes:
        M = bs * NUM_SLOTS
        full_logits = make_realistic_logits(M, V, device, kind="realistic_mix", seed=7000 + bs)
        shard = full_logits[:, rank * W : (rank + 1) * W].contiguous()
        candidates, sel_ids, sel_q, coins = make_candidates_and_selector_q(
            full_logits, bs, NUM_SLOTS, K_SEL, seed=8000 + bs
        )
        temps = torch.ones((bs,), dtype=torch.float32, device=device)
        top_ps = torch.full((bs,), 0.95, dtype=torch.float32, device=device)
        top_ks = torch.full((bs,), TOP_K_ALL, dtype=torch.int32, device=device)

        # Precompute stock buffers matching SGLang 297e54fd non-greedy verify
        exp_temps = temps.repeat_interleave(NUM_SLOTS)[:, None]
        exp_top_ps = top_ps.repeat_interleave(NUM_SLOTS)
        coins_v = coins.view(bs, NUM_SLOTS)[:, :-1].contiguous()
        coins_f = coins.view(bs, NUM_SLOTS)[:, -1].contiguous()
        if get_bufs is not None:
            ret_idx, ret_nt, ret_ns, predicts, acc_idx, acc_num = get_bufs(
                bs=bs, draft_token_num=NUM_SLOTS, device=device
            )

        def _stock_step(shard_in=shard):
            if world > 1:
                gathered = torch.empty((world, M, W), dtype=torch.float32, device=device)
                tp_group.all_gather_into_tensor(gathered.view(-1, W), shard_in)
                # Rank-major [W_world, M, shard] -> row-major [M, V]
                full = gathered.permute(1, 0, 2).reshape(M, V).contiguous()
            else:
                full = shard_in.clone()
            if softcap > 0.0:
                full = torch.tanh(full / softcap) * softcap
            scaled = full / exp_temps
            probs = F.softmax(scaled, dim=-1)
            if fi_top_p is not None:
                probs = fi_top_p(probs, exp_top_ps)
            else:
                sp, _ = torch.sort(probs, dim=-1, descending=True)
                cs = torch.cumsum(sp, dim=-1)
                ks = (cs >= exp_top_ps[:, None]).to(torch.int64).argmax(dim=-1)
                piv = sp.gather(1, ks[:, None])
                probs = torch.where(probs >= piv, probs, torch.zeros_like(probs))
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-38)
            probs_3d = probs.view(bs, NUM_SLOTS, V)
            draft_probs = torch.zeros((bs, GAMMA, V), dtype=torch.float32, device=device)
            draft_probs.scatter_(-1, sel_ids, sel_q)
            if chain_verify is not None:
                chain_verify(
                    predicts=predicts,
                    accept_index=acc_idx,
                    accept_token_num=acc_num,
                    candidates=candidates,
                    retrive_index=ret_idx,
                    retrive_next_token=ret_nt,
                    retrive_next_sibling=ret_ns,
                    uniform_samples=coins_v,
                    uniform_samples_for_final_sampling=coins_f,
                    target_probs=probs_3d,
                    draft_probs=draft_probs,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                    deterministic=True,
                    block_verification=True,
                )

        def _shard_step(shard_in=shard):
            return verifier.verify_accept(
                shard_logits=shard_in,
                candidates=candidates,
                temperatures=temps,
                top_ps=top_ps,
                top_ks=top_ks,
                selector_candidate_ids=sel_ids,
                selector_q_rows=sel_q,
                block_verification=True,
                uniform_coins=coins,
            )

        stock_ms, stock_mb = _bench_cuda_ms(_stock_step, warmup=3, iters=iters, sync_dist=is_dist)
        shard_ms, shard_mb = _bench_cuda_ms(_shard_step, warmup=5, iters=iters, sync_dist=is_dist)
        cert_pct = 100.0 * float((verifier._row_cert[:M] == 1).float().mean().item())
        rows.append(
            {
                "bs": bs,
                "M": M,
                "world_size": world,
                "stock_ms": round(stock_ms, 4),
                "shard_topp_ms": round(shard_ms, 4),
                "speedup_x": round(stock_ms / max(shard_ms, 1e-6), 2),
                "stock_peak_temp_mb": round(stock_mb, 1),
                "shard_topp_peak_temp_mb": round(shard_mb, 1),
                "cert_rate_pct": round(cert_pct, 1),
                "stock_backend": (
                    "flashinfer+triton_alg2"
                    if (fi_top_p is not None and chain_verify is not None)
                    else "pytorch_ref"
                ),
            }
        )
        del full_logits
        torch.cuda.empty_cache()

    return rows


# ---------------------------------------------------------------------------
# Main Suite Orchestrator
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="H200 GPU Verification & Microbench for SHARD_TOPP")
    ap.add_argument("--mode", choices=["auto", "single", "dist"], default="auto")
    ap.add_argument("--shard-topp-path", default=None, help="Explicit path to shard_topp_kernels.py")
    ap.add_argument("--quick", action="store_true", help="Reduced batch sweep & iterations (<20s)")
    ap.add_argument("--skip-bench", action="store_true", help="Skip latency microbench")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations per batch size")
    ap.add_argument("--json-out", default=None, help="Write machine-readable JSON receipt")
    args = ap.parse_args()

    t_start = time.time()
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    mode = ("dist" if world_env > 1 else "single") if args.mode == "auto" else args.mode
    if mode == "dist" and world_env <= 1:
        print(
            "[ERROR] --mode dist requires torchrun (e.g. torchrun --standalone --nproc_per_node=8 ...)",
            file=sys.stderr,
        )
        return 2

    if not torch.cuda.is_available():
        print("[ERROR] CUDA GPU required for test_shard_topp_gpu.py", file=sys.stderr)
        return 2

    if mode == "dist":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
        tp_group = _DistTPGroup()
    else:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        tp_group = _SingleRankTPGroup()

    rank = tp_group.rank_in_group
    is_rank0 = rank == 0

    def log(msg: str) -> None:
        if is_rank0:
            print(msg, flush=True)

    shard_mod, shard_src = load_shard_topp_module(args.shard_topp_path)
    gpu_name = torch.cuda.get_device_name(device)
    log(
        f"=== test_shard_topp_gpu.py | mode={mode} | world={tp_group.world_size} "
        f"| gpu={gpu_name} | src={shard_src} ==="
    )

    if mode == "single":
        log("[init] Pre-compiling WORLD=8 Triton kernels on GPU 0 (race-free warmup)...")
        warmup_world8_kernels(shard_mod, device)

    batch_sweep = BATCH_SWEEP_QUICK if args.quick else BATCH_SWEEP_FULL
    test_cases: List[Dict[str, Any]] = []

    # 1. Core batch sweep: B in [1, 8, 16, 32, 48, 64, 128], softcap=30.0, T=1.0, top_p=0.95
    log("\n--- [1/3] Batch Sweep Lossless Parity (V=202048, W=25256, softcap=30.0, T=1.0, top_p=0.95) ---")
    for bs in batch_sweep:
        # In single-GPU simulated 8-thread mode, test full B=1..128 (cap sim8 threads' M only if quick)
        res = run_verification_case(
            name=f"batch_sweep_B{bs}_cap30",
            shard_mod=shard_mod,
            mode=mode,
            tp_group=tp_group,
            device=device,
            bs=bs,
            num_slots=NUM_SLOTS,
            kind="realistic_mix",
            softcap=30.0,
            temp=1.0,
            top_p=0.95,
            top_k=TOP_K_ALL,
            use_selector=True,
            block_verification=True,
            seed=1000 + bs,
        )
        test_cases.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        log(
            f"  [{status}] {res['name']:24s} | M={res['M']:4d} | mis(acc/bon)={res['acc_mismatches']}/{res['bon_mismatches']} "
            f"(ulp={res['ulp_tie_mismatches']}) | max_p_err={res['max_prob_err']:.2e} | TV={res['max_tv_dist']:.2e} "
            f"| certs={res['row_cert_counts']} | xrank_eq={res['cross_rank_identical']} | {res['elapsed_ms']:.1f} ms"
        )

    # 2. Comprehensive Edge Cases (both softcap=30.0 & Muse Spark native softcap=20.0 & 0.0)
    log("\n--- [2/3] Edge Cases & Adversarial Logit Distributions ---")
    edge_specs = [
        # (name, bs, L, kind, softcap, temp, top_p, top_k, use_sel, blk_ver, need_tk, zsync, expect_cert)
        ("muse_native_cap20_B16", 16, 8, "realistic_mix", 20.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, None),
        ("top_p_1_0_direct_B8", 8, 8, "zipf", 30.0, 1.0, 1.0, TOP_K_ALL, True, True, False, True, 2),
        ("temp_0_6_sharp_B16", 16, 8, "realistic_mix", 30.0, 0.6, 0.95, TOP_K_ALL, True, True, False, True, None),
        ("singleton_fast_B8", 8, 8, "singleton", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, 1),
        ("flat_uniform_radix_alg2_B4", 4, 8, "flat_uniform", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, 0),
        ("flat_uniform_radix_tok_B4", 4, 8, "flat_uniform", 30.0, 1.0, 0.95, TOP_K_ALL, True, False, False, True, 0),
        ("shard_overflow_radix_B4", 4, 8, "shard_overflow", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, 0),
        ("exact_ties_boundary_B8", 8, 8, "exact_ties", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, 1),
        ("mixed_cert_uncert_req_B4", 4, 8, "mixed_cert_uncert", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, None),
        ("neg_inf_masked_cap30_B8", 8, 8, "neg_inf_masked", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, None),
        ("neg_inf_masked_nocap_B8", 8, 8, "neg_inf_masked", 0.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, None),
        ("extreme_logits_cap30_B8", 8, 8, "extreme_logits", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, None),
        ("tokenwise_selector_B8", 8, 8, "zipf", 30.0, 1.0, 0.95, TOP_K_ALL, True, False, False, True, None),
        ("target_only_no_sel_B8", 8, 8, "zipf", 30.0, 1.0, 0.95, TOP_K_ALL, False, False, False, True, None),
        ("greedy_topk1_B8", 8, 8, "zipf", 30.0, 1.0, 0.95, 1, True, True, False, True, 1),
        ("finite_topk16_B8", 8, 8, "zipf", 30.0, 1.0, 0.95, 16, True, True, True, False, 1),
        ("prompt_sample_L1_B16", 16, 1, "realistic_mix", 20.0, 1.0, 0.95, TOP_K_ALL, False, False, False, True, None),
        ("nan_safety_B4", 4, 8, "nan_injected", 30.0, 1.0, 0.95, TOP_K_ALL, True, True, False, True, None),
    ]
    for idx, spec in enumerate(edge_specs):
        (
            cname,
            bs,
            L,
            kind,
            cap,
            temp,
            tp,
            tk,
            use_sel,
            bv,
            need_tk,
            zsync,
            exp_cert,
        ) = spec
        try:
            res = run_verification_case(
                name=cname,
                shard_mod=shard_mod,
                mode=mode,
                tp_group=tp_group,
                device=device,
                bs=bs,
                num_slots=L,
                kind=kind,
                softcap=cap,
                temp=temp,
                top_p=tp,
                top_k=tk,
                use_selector=use_sel,
                block_verification=bv,
                need_top_k_sampling=need_tk,
                zero_sync_fallback=zsync,
                expect_row_cert=exp_cert,
                seed=2000 + idx * 17,
            )
        except Exception as exc:
            res = {
                "name": cname,
                "bs": bs,
                "kind": kind,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-600:],
            }
        test_cases.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        if kind == "nan_injected":
            log(
                f"  [{status}] {cname:28s} | in_bounds={res.get('nan_safe_in_bounds')} "
                f"| xrank_eq={res.get('cross_rank_identical')} | healthy_exact={res.get('healthy_siblings_exact')}"
            )
        elif "error" in res:
            log(f"  [{status}] {cname:28s} | ERROR: {res['error']}")
        else:
            log(
                f"  [{status}] {cname:28s} | mis={res['acc_mismatches']}/{res['bon_mismatches']} "
                f"| max_p_err={res['max_prob_err']:.2e} | certs={res['row_cert_counts']} "
                f"| xrank_eq={res['cross_rank_identical']}"
            )

    # 3. Latency & Peak Memory Benchmark
    bench_rows: List[Dict[str, Any]] = []
    if not args.skip_bench:
        log("\n--- [3/3] Latency & VRAM Benchmark (SHARD_TOPP vs Stock Full-Gather + FlashInfer Top-P + Alg-2) ---")
        bench_iters = 8 if args.quick else args.iters
        bench_rows = run_latency_benchmark(
            shard_mod=shard_mod,
            batch_sizes=batch_sweep,
            tp_group=tp_group,
            device=device,
            softcap=20.0,
            iters=bench_iters,
            is_dist=(mode == "dist"),
        )
        log(
            f"  {'B':>4} {'M':>5} {'Stock_ms':>10} {'Shard_ms':>10} {'Speedup':>9} "
            f"{'Stock_MB':>10} {'Shard_MB':>10} {'Cert%':>7}  Backend"
        )
        for br in bench_rows:
            log(
                f"  {br['bs']:4d} {br['M']:5d} {br['stock_ms']:10.3f} {br['shard_topp_ms']:10.3f} "
                f"{br['speedup_x']:8.2f}x {br['stock_peak_temp_mb']:10.1f} "
                f"{br['shard_topp_peak_temp_mb']:10.1f} {br['cert_rate_pct']:6.1f}%  {br['stock_backend']}"
            )

    n_pass = sum(1 for c in test_cases if c.get("passed"))
    n_total = len(test_cases)
    all_passed = n_pass == n_total

    report: Dict[str, Any] = {
        "suite": "test_shard_topp_gpu",
        "mode": mode,
        "world_size": tp_group.world_size,
        "gpu": gpu_name,
        "shard_topp_src": shard_src,
        "passed": all_passed,
        "cases_passed": n_pass,
        "cases_total": n_total,
        "elapsed_s": round(time.time() - t_start, 2),
        "cases": test_cases,
        "benchmark": bench_rows,
    }
    report["sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]

    if is_rank0:
        log(
            f"\n=== SHARD_TOPP GATE VERDICT: {'PASS' if all_passed else 'FAIL'} "
            f"({n_pass}/{n_total} cases, {report['elapsed_s']}s, sha16={report['sha256']}) ==="
        )
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            log(f"Wrote JSON receipt -> {args.json_out}")

    if mode == "dist":
        dist.barrier()
        dist.destroy_process_group()

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
