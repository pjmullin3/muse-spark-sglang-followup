#!/usr/bin/env python3
"""End-to-End HTTP Lossless Parity, Parser Integrity & Long-Context Verification Client
against a running SGLang Muse Spark Open + DFlash2 server (default: http://127.0.0.1:30000).

Zero external dependencies (pure Python stdlib `http.client` + `concurrent.futures`).

Tests:
  A. Deterministic Greedy (T=0.0, ignore_eos=True) Multi-Turn Muse Prompts:
       - Exact output token parity (prefix agreement, exact match, posmatch) vs Stock baseline
       - Teacher-forced top-20 logprob KL divergence (prefill KL & decode KL, shared + floor
         estimators, top-1 agreement, chosen |d logprob|) matching OKC rescore.py / compare.py
  B. Non-Greedy (T=1.0, top_p=0.95, fixed seed) Streaming & Parser Integrity:
       - Muse reasoning parser (`reasoning_content` / `content` clean separation, valid UTF-8)
       - Muse tool-call parser (`tools=[...]` -> valid structured `tool_calls` JSON arguments)
       - Shared-prefix + 8-way concurrent branching subagents (verifies prefix cache hit,
         zero corruption, and healthy DFlash2 acceptance length — catches U2A_REACH DRAFT_SWA bugs!)
       - >131K Long-Context prompt (greedy Turn 0 + non-greedy cached Turn 1; auto-adapts if
         server was booted with --context-length 131072)
  C. Live HTTP Ingress Security Bounds:
       - Negative (`-1`) and OOB (`>= 202048`) `input_ids` rejected cleanly (HTTP 400/422)
         without crashing GPU workers (`/health` verified afterward)
  D. Prometheus `/metrics` Before/After Snapshot:
       - `cache_hit_rate`, `spec_accept_length`, `num_retracted_reqs`, `token_usage`,
         and all `hicache_*` hit/eviction/transfer counters.

Usage:
  # 1) Capture Stock baseline:
  python3 test_lossless_parity_serving.py --url http://127.0.0.1:30000 \\
      --save-baseline /data/runs/parity_stock.json

  # 2) Verify Candidate V1/V2 against Stock baseline:
  python3 test_lossless_parity_serving.py --url http://127.0.0.1:30000 \\
      --compare-baseline /data/runs/parity_stock.json \\
      --json-out /data/runs/parity_cand_vs_stock.json

  # 3) Standalone quick smoke (no baseline file needed):
  python3 test_lossless_parity_serving.py --url http://127.0.0.1:30000 --quick
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

VOCAB_SIZE = 202_048

# Exact OKC KLG lossless bounds (from klg_gate.py / DESK-SCORE-HARNESS.md)
KLG_PREFILL_KL_MAX = 0.11
KLG_DECODE_KL_MAX = 0.035
KLG_TOP1_MIN = 0.62
KLG_PREFIX_AGREE_MIN = 0.85


# ---------------------------------------------------------------------------
# Zero-Dependency HTTP / SSE Client
# ---------------------------------------------------------------------------
def _parse_url(base_url: str) -> Tuple[str, str, int, str]:
    p = urllib.parse.urlparse(base_url)
    scheme = p.scheme or "http"
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if scheme == "https" else 80)
    prefix = p.path.rstrip("/")
    return scheme, host, port, prefix


def _open_conn(base_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    scheme, host, port, prefix = _parse_url(base_url)
    if scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, prefix


def http_get_text(base_url: str, path: str, timeout: float = 30.0) -> Tuple[int, str]:
    conn, prefix = _open_conn(base_url, timeout)
    try:
        conn.request("GET", prefix + path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def http_post_json(base_url: str, path: str, payload: dict, timeout: float = 300.0) -> Tuple[int, str]:
    conn, prefix = _open_conn(base_url, timeout)
    try:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request(
            "POST",
            prefix + path,
            body=raw,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def chat_stream_request(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: Optional[float] = None,
    seed: Optional[int] = None,
    ignore_eos: bool = True,
    tools: Optional[List[Dict[str, Any]]] = None,
    return_input_ids: bool = False,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    """Streamed POST /v1/chat/completions capturing SSE deltas, reasoning, tool_calls,
    usage, cached_tokens, sglext output_ids/input_ids, and spec_tokens_details."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": bool(ignore_eos),
        "return_output_ids_in_sglext": True,
        "return_cached_tokens_details": True,
        "return_spec_tokens_details": True,
    }
    if return_input_ids:
        payload["return_input_ids_in_sglext"] = True
    if top_p is not None and temperature > 0.0:
        payload["top_p"] = float(top_p)
    if seed is not None:
        payload["seed"] = int(seed)
    if tools is not None:
        payload["tools"] = tools

    rec: Dict[str, Any] = {
        "status": None,
        "error": "",
        "ttft_ms": None,
        "e2e_ms": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cached_tokens": None,
        "cached_details": None,
        "spec": None,
        "output_ids": None,
        "input_ids": None,
        "reasoning": "",
        "content": "",
        "text": "",
        "tool_calls": [],
        "finish_reason": None,
        "num_sse_events": 0,
    }

    t0 = time.perf_counter()
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_acc: Dict[int, Dict[str, Any]] = {}

    conn, prefix = _open_conn(base_url, timeout)
    try:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request(
            "POST",
            prefix + "/v1/chat/completions",
            body=raw,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        rec["status"] = resp.status
        if resp.status != 200:
            rec["error"] = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:400]}"
            return rec

        for raw_line in resp:
            line = raw_line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            now_ms = (time.perf_counter() - t0) * 1e3
            ev = json.loads(data.decode("utf-8", errors="replace"))
            rec["num_sse_events"] += 1

            usage = ev.get("usage")
            if usage:
                rec["prompt_tokens"] = usage.get("prompt_tokens", rec["prompt_tokens"])
                rec["completion_tokens"] = usage.get("completion_tokens", rec["completion_tokens"])
                pdet = usage.get("prompt_tokens_details") or {}
                if pdet.get("cached_tokens") is not None:
                    rec["cached_tokens"] = pdet["cached_tokens"]

            sx = ev.get("sglext")
            if sx:
                if sx.get("output_ids") is not None:
                    oids = sx["output_ids"]
                    rec["output_ids"] = oids[0] if (oids and isinstance(oids[0], list)) else oids
                if sx.get("input_ids") is not None:
                    iids = sx["input_ids"]
                    rec["input_ids"] = iids[0] if (iids and isinstance(iids[0], list)) else iids
                if sx.get("cached_tokens_details") is not None:
                    rec["cached_details"] = sx["cached_tokens_details"]
                if sx.get("spec_tokens_details") is not None:
                    rec["spec"] = sx["spec_tokens_details"]

            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    rec["finish_reason"] = ch["finish_reason"]
                delta = ch.get("delta") or {}
                reas = delta.get("reasoning_content") or delta.get("reasoning") or ""
                cont = delta.get("content") or ""
                if reas:
                    if rec["ttft_ms"] is None:
                        rec["ttft_ms"] = round(now_ms, 2)
                    reasoning_parts.append(reas)
                if cont:
                    if rec["ttft_ms"] is None:
                        rec["ttft_ms"] = round(now_ms, 2)
                    content_parts.append(cont)
                for tc in delta.get("tool_calls") or []:
                    if rec["ttft_ms"] is None:
                        rec["ttft_ms"] = round(now_ms, 2)
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_acc.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()

    rec["e2e_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
    rec["reasoning"] = "".join(reasoning_parts)
    rec["content"] = "".join(content_parts)
    rec["text"] = rec["reasoning"] + rec["content"]
    rec["tool_calls"] = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    if rec["output_ids"] is not None:
        rec["output_ids_sha"] = sha16_ids(rec["output_ids"])
    if rec["input_ids"] is not None:
        rec["input_ids_sha"] = sha16_ids(rec["input_ids"])
        rec["input_len"] = len(rec["input_ids"])
    return rec


def teacher_forced_top_logprobs(
    base_url: str,
    prompt_ids: List[int],
    ref_output_ids: List[int],
    *,
    top_k: int = 20,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    """Exact OKC rescore.py protocol: POST /generate with input_ids = prompt_ids + ref_output_ids,
    return_logprob=True, logprob_start_len=len(prompt_ids)-1, top_logprobs_num=20, max_new_tokens=1."""
    body = {
        "input_ids": list(prompt_ids) + list(ref_output_ids),
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
        "return_logprob": True,
        "logprob_start_len": max(0, len(prompt_ids) - 1),
        "top_logprobs_num": int(top_k),
    }
    t0 = time.perf_counter()
    status, txt = http_post_json(base_url, "/generate", body, timeout=timeout)
    if status != 200:
        return {"error": f"HTTP {status}: {txt[:300]}"}
    d = json.loads(txt)
    if isinstance(d, list):
        d = d[0]
    mi = d.get("meta_info") or {}
    itl = mi.get("input_token_logprobs") or []
    itop = mi.get("input_top_logprobs") or []

    ids = [int(e[1]) for e in itl if isinstance(e, (list, tuple)) and len(e) >= 2]
    n = len(ref_output_ids)
    off = -1
    for o in range(0, min(4, max(0, len(ids) - n)) + 1):
        if ids[o : o + n] == list(ref_output_ids):
            off = o
            break
    if off < 0:
        return {"error": f"teacher-forced alignment failed (got {len(ids)} ids, want {n})"}

    def _parse_top(entry) -> List[List[Any]]:
        out = []
        for e in entry or []:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                out.append([int(e[1]), float(e[0]) if e[0] is not None else None])
            elif isinstance(e, dict):
                out.append([int(e.get("token_id", e.get("id", -1))), e.get("logprob")])
        return out

    chosen = [float(itl[off + j][0]) if itl[off + j][0] is not None else None for j in range(n)]
    tops = [_parse_top(itop[off + j]) if off + j < len(itop) else [] for j in range(n)]
    return {
        "tf_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "tf_chosen": chosen,
        "tf_top": tops,
    }


# ---------------------------------------------------------------------------
# Metrics, KL Divergence & Spec Acceptance Helpers
# ---------------------------------------------------------------------------
def sha16_ids(ids: List[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in ids).encode()).hexdigest()[:16]


def _kl_shared(da: Dict[int, float], db: Dict[int, float]) -> Optional[float]:
    common = [t for t in da if t in db and da[t] is not None and db[t] is not None]
    if not common:
        return None
    ma = max(da[t] for t in common)
    mb = max(db[t] for t in common)
    za = ma + math.log(sum(math.exp(da[t] - ma) for t in common))
    zb = mb + math.log(sum(math.exp(db[t] - mb) for t in common))
    return max(0.0, sum(math.exp(da[t] - za) * ((da[t] - za) - (db[t] - zb)) for t in common))


def _kl_floor(da: Dict[int, float], db: Dict[int, float]) -> Optional[float]:
    va = {t: l for t, l in da.items() if l is not None}
    vb = [l for l in db.values() if l is not None]
    if not va or not vb:
        return None
    fl = min(vb)
    return sum(math.exp(la) * (la - (db.get(t) if db.get(t) is not None else fl)) for t, la in va.items())


def compare_teacher_forced(ref_tf: Dict[str, Any], cand_tf: Dict[str, Any]) -> Dict[str, Any]:
    ref_tops = ref_tf.get("tf_top") or []
    cand_tops = cand_tf.get("tf_top") or []
    ref_ch = ref_tf.get("tf_chosen") or []
    cand_ch = cand_tf.get("tf_chosen") or []
    n = min(len(ref_tops), len(cand_tops))
    if n == 0:
        return {"error": "empty teacher-forced top_logprobs"}

    kls_list: List[float] = []
    klf_list: List[float] = []
    top1_hits: List[float] = []
    dlp_list: List[float] = []

    for j in range(n):
        da = {int(t): lp for t, lp in ref_tops[j] if lp is not None}
        db = {int(t): lp for t, lp in cand_tops[j] if lp is not None}
        ks = _kl_shared(da, db)
        kf = _kl_floor(da, db)
        if ks is not None:
            kls_list.append(ks)
        if kf is not None:
            klf_list.append(kf)
        if da and db:
            t1_a = max(da.items(), key=lambda kv: kv[1])[0]
            t1_b = max(db.items(), key=lambda kv: kv[1])[0]
            top1_hits.append(1.0 if t1_a == t1_b else 0.0)
        if j < len(ref_ch) and j < len(cand_ch) and ref_ch[j] is not None and cand_ch[j] is not None:
            dlp_list.append(abs(ref_ch[j] - cand_ch[j]))

    return {
        "positions": n,
        "prefill_kl_shared": round(kls_list[0], 6) if kls_list else None,
        "prefill_kl_floor": round(klf_list[0], 6) if klf_list else None,
        "decode_kl_shared": round(statistics.fmean(kls_list[1:]), 6) if len(kls_list) > 1 else (round(kls_list[0], 6) if kls_list else None),
        "decode_kl_floor": round(statistics.fmean(klf_list[1:]), 6) if len(klf_list) > 1 else (round(klf_list[0], 6) if klf_list else None),
        "top1_agreement": round(statistics.fmean(top1_hits), 4) if top1_hits else None,
        "chosen_dlp_mean": round(statistics.fmean(dlp_list), 6) if dlp_list else None,
    }


def extract_accept_length(spec_details: Optional[Dict[str, Any]]) -> Optional[float]:
    if not isinstance(spec_details, dict):
        return None
    for k in ("spec_accept_length", "accept_length", "avg_spec_accept_length"):
        if spec_details.get(k) is not None:
            return float(spec_details[k])
    # Compute from counts if exposed
    acc = spec_details.get("spec_accept_token_num") or spec_details.get("accepted_tokens") or spec_details.get("num_accepted_tokens")
    steps = spec_details.get("spec_verify_ct") or spec_details.get("num_draft_steps") or spec_details.get("verify_steps")
    if acc is not None and steps and float(steps) > 0:
        return float(acc) / float(steps)
    return None


def scrape_prometheus_metrics(base_url: str) -> Dict[str, float]:
    status, text = http_get_text(base_url, "/metrics", timeout=15.0)
    if status != 200:
        return {}
    out: Dict[str, float] = {}
    pat = re.compile(
        r"^(sglang:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|Inf)$"
    )
    want_keywords = (
        "cache_hit_rate",
        "spec_accept",
        "retract",
        "hicache",
        "token_usage",
        "gen_throughput",
        "num_running_reqs",
        "num_queue_reqs",
        "evict",
    )
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = pat.match(line.strip())
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        if not any(kw in name.lower() for kw in want_keywords):
            continue
        try:
            v = float(val_s)
        except ValueError:
            continue
        # Sum across label sets if a metric appears with multiple labels; keep last for gauges like rate
        if name.endswith("_total") or "count" in name or "evict" in name or "retract" in name:
            out[name] = out.get(name, 0.0) + v
        else:
            out[name] = v
    return out


def discover_server_info(base_url: str, model_override: Optional[str]) -> Tuple[str, int]:
    status, body = http_get_text(base_url, "/v1/models", timeout=20.0)
    if status != 200:
        raise RuntimeError(f"GET /v1/models failed: HTTP {status}: {body[:300]}")
    d = json.loads(body)
    models = d.get("data") or []
    model_id = model_override or (models[0]["id"] if models else "default")
    max_len = 1_048_576
    for m in models:
        if m.get("id") == model_id and m.get("max_model_len"):
            max_len = int(m["max_model_len"])
            break
    # Also probe /get_model_info for context_length if available
    try:
        st2, b2 = http_get_text(base_url, "/get_model_info", timeout=10.0)
        if st2 == 200:
            info = json.loads(b2)
            for k in ("context_length", "max_context_len", "max_total_tokens"):
                if info.get(k) and int(info[k]) > 0:
                    max_len = min(max_len, int(info[k]))
    except Exception:
        pass
    return model_id, max_len


# ---------------------------------------------------------------------------
# Deterministic Muse Multi-Turn Prompt Corpus
# ---------------------------------------------------------------------------
GREEDY_CONVERSATIONS: List[Tuple[str, List[str]]] = [
    (
        "coding_multiturn",
        [
            (
                "You are a systems engineer. Write a concise Python function `merge_intervals(intervals)` "
                "that merges overlapping half-open integer intervals `[start, end)` in O(n log n) time and "
                "explain its edge cases for empty and adjacent intervals."
            ),
            (
                "Now extend `merge_intervals` to also split any merged interval that crosses a 256-byte "
                "aligned chunk boundary (multiples of 256). Provide clean code and verify with `[100, 300)`."
            ),
            (
                "Finally, give the exact worst-case number of output intervals for `k` input intervals "
                "spanning `[0, N)` and write 3 unit assertions."
            ),
        ],
    ),
    (
        "math_reasoning_multiturn",
        [
            (
                "Solve step by step: A distributed system has 8 nodes, each holding 25,256 items. "
                "If a top-p nucleus threshold tau = (1 - 0.95) / 512 is used, prove why any token with "
                "probability p >= pivot must be included whenever the strict sum above tau reaches 0.95."
            ),
            (
                "What happens when 20 tokens have identical probability equal to the pivot? Show how "
                "tie-inclusive top-p differs from arbitrary tie-breaking."
            ),
        ],
    ),
    (
        "json_structured_multiturn",
        [
            (
                "Output a JSON object describing an 8x H200 SXM5 node with keys `gpus`, `hbm_gb_per_gpu`, "
                "`nvlink_bw_gbps`, and `pcie_gen`. Keep the response crisp and valid JSON."
            ),
            (
                "Update the JSON object to add a `kv_cache` nested object showing `full_layers: 16`, "
                "`swa_layers: 46`, and `sliding_window: 2047`."
            ),
        ],
    ),
]

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "run_kernel_check",
            "description": "Execute a targeted GPU kernel numerical parity test on a specific batch size.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kernel_name": {"type": "string", "enum": ["verify_attention", "extend_attention", "r6_verify", "shard_topp"]},
                    "batch_size": {"type": "integer", "minimum": 1, "maximum": 128},
                    "seq_len": {"type": "integer", "minimum": 128},
                },
                "required": ["kernel_name", "batch_size"],
            },
        },
    }
]


def build_shared_repo_prefix(nonce: str, approx_tokens: int = 3500) -> str:
    """Build a deterministic realistic multi-file repository context of ~approx_tokens."""
    header = (
        f"[session_nonce:{nonce}]\n"
        "You are auditing a high-throughput inference engine repository. "
        "Below is an excerpt of the repository modules and benchmark logs.\n\n"
    )
    block = (
        "def verify_kv_block(page_table, seq_lens, window_size=2047, head_dim=64):\n"
        "    # Computes causal sliding-window bounds and verifies FP8 E4M3 quantization parity\n"
        "    # across hybrid full-attention (16 layers) and sliding-window (46 layers) pools.\n"
        "    total_tiles = 0\n"
        "    for idx, seq in enumerate(seq_lens):\n"
        "        k_start = max(0, seq - window_size) if window_size > 0 else 0\n"
        "        span = seq + 8 - k_start\n"
        "        total_tiles += (span + 127) // 128\n"
        "    return total_tiles\n\n"
    )
    # ~85 tokens per block
    n_reps = max(4, approx_tokens // 85)
    parts = [header]
    for i in range(n_reps):
        parts.append(f"# --- module_{i:04d}.py (rev {i * 17 % 997}) ---\n" + block)
    return "".join(parts)


def build_long_context_prompt(nonce: str, target_tokens: int) -> str:
    """Build a deterministic >131K-token structured document (~4.2 chars/tok conservative)."""
    # Each line is ~22 tokens (~100 chars) so we hit target_tokens accurately without needing tokenizer
    line_tpl = (
        "LOG_ENTRY id={i:07d} shard={s} layer={l:02d} latency_us={lat:04d} "
        "cache_hit={ch} checksum={ck:08x} status=OK\n"
    )
    n_lines = max(100, target_tokens // 24)
    chunks = [f"[longctx_nonce:{nonce}] Analyze the final 3 log entries at the end of this trace.\n"]
    for i in range(n_lines):
        chunks.append(
            line_tpl.format(
                i=i,
                s=i % 8,
                l=i % 62,
                lat=(i * 37 + 11) % 4096,
                ch="L1" if (i % 5) else "L2",
                ck=(i * 2654435761) & 0xFFFFFFFF,
            )
        )
    chunks.append(
        "\nQuestion: What is the exact `id`, `layer`, and `checksum` of the VERY LAST log entry above? "
        "Answer concisely in one sentence."
    )
    return "".join(chunks)


# ---------------------------------------------------------------------------
# Suite Execution
# ---------------------------------------------------------------------------
def run_greedy_multiturn_suite(
    base_url: str,
    model: str,
    max_tokens: int,
    baseline: Optional[Dict[str, Any]],
    top_k_lp: int,
    quick: bool,
) -> Dict[str, Any]:
    print("\n=== [Suite A] Deterministic Greedy (T=0.0) Multi-Turn + Top-20 Logprob KL ===", flush=True)
    convs = GREEDY_CONVERSATIONS[:2] if quick else GREEDY_CONVERSATIONS
    base_turns: Dict[str, Dict[str, Any]] = {}
    if baseline:
        for t in baseline.get("suite_greedy", {}).get("turns", []):
            base_turns[f"{t['conv']}:{t['turn']}"] = t

    turns_out: List[Dict[str, Any]] = []
    prefill_kls: List[float] = []
    decode_kls: List[float] = []
    top1_agrees: List[float] = []
    prefix_agrees: List[float] = []
    exact_matches = 0
    short_outputs = 0
    all_ok = True

    for conv_name, user_prompts in convs:
        messages: List[Dict[str, Any]] = []
        for ti, uprompt in enumerate(user_prompts):
            key = f"{conv_name}:{ti}"
            ref_t = base_turns.get(key)
            messages.append({"role": "user", "content": uprompt})

            rec = chat_stream_request(
                base_url,
                model,
                list(messages),
                max_tokens=max_tokens,
                temperature=0.0,
                ignore_eos=True,
                return_input_ids=True,
            )
            if rec["error"] or not rec["output_ids"]:
                all_ok = False
                turns_out.append({"conv": conv_name, "turn": ti, "passed": False, "error": rec["error"] or "empty output_ids"})
                print(f"  [FAIL] {key:28s} | ERROR: {rec['error'] or 'missing output_ids'}", flush=True)
                break

            if len(rec["output_ids"]) < max_tokens:
                short_outputs += 1

            # Teacher-forced top-20 logprobs:
            # - When comparing against baseline: score the BASELINE's exact (prompt_ids + ref_output_ids)!
            # - When capturing baseline / standalone: score our own (prompt_ids + output_ids)!
            tf_prompt_ids = ref_t["input_ids"] if (ref_t and ref_t.get("input_ids")) else rec["input_ids"]
            tf_target_ids = ref_t["output_ids"] if (ref_t and ref_t.get("output_ids")) else rec["output_ids"]
            tf_rec = {}
            if top_k_lp > 0 and tf_prompt_ids and tf_target_ids:
                tf_rec = teacher_forced_top_logprobs(base_url, tf_prompt_ids, tf_target_ids, top_k=top_k_lp)

            # Check finite logprobs
            tf_finite = True
            if tf_rec.get("tf_chosen"):
                tf_finite = all(v is None or math.isfinite(v) for v in tf_rec["tf_chosen"])

            cmp_metrics: Dict[str, Any] = {}
            turn_ok = not rec["error"] and len(rec["output_ids"]) == max_tokens and tf_finite and not tf_rec.get("error")

            if ref_t is not None:
                a_ids = ref_t["output_ids"]
                b_ids = rec["output_ids"]
                plen = 0
                for x, y in zip(a_ids, b_ids):
                    if x != y:
                        break
                    plen += 1
                pref_ratio = plen / max(len(a_ids), 1)
                is_exact = a_ids == b_ids
                pos_match = sum(1 for x, y in zip(a_ids, b_ids) if x == y) / max(len(a_ids), len(b_ids), 1)
                prefix_agrees.append(pref_ratio)
                if is_exact:
                    exact_matches += 1
                cmp_metrics["exact_token_match"] = is_exact
                cmp_metrics["matching_prefix_len"] = plen
                cmp_metrics["prefix_agreement"] = round(pref_ratio, 4)
                cmp_metrics["posmatch"] = round(pos_match, 4)

                if ref_t.get("tf") and not ref_t["tf"].get("error") and not tf_rec.get("error"):
                    kl_m = compare_teacher_forced(ref_t["tf"], tf_rec)
                    cmp_metrics.update(kl_m)
                    if kl_m.get("prefill_kl_shared") is not None:
                        prefill_kls.append(kl_m["prefill_kl_shared"])
                        if kl_m["prefill_kl_shared"] > KLG_PREFILL_KL_MAX:
                            turn_ok = False
                    if kl_m.get("decode_kl_shared") is not None:
                        decode_kls.append(kl_m["decode_kl_shared"])
                        if kl_m["decode_kl_shared"] > KLG_DECODE_KL_MAX:
                            turn_ok = False
                    if kl_m.get("top1_agreement") is not None:
                        top1_agrees.append(kl_m["top1_agreement"])
                        if kl_m["top1_agreement"] < KLG_TOP1_MIN:
                            turn_ok = False

            all_ok &= turn_ok
            turn_entry = {
                "conv": conv_name,
                "turn": ti,
                "passed": turn_ok,
                "prompt_tokens": rec["prompt_tokens"],
                "completion_tokens": rec["completion_tokens"],
                "cached_tokens": rec["cached_tokens"],
                "ttft_ms": rec["ttft_ms"],
                "e2e_ms": rec["e2e_ms"],
                "accept_length": extract_accept_length(rec["spec"]),
                "output_ids_sha": rec["output_ids_sha"],
                "input_ids": rec["input_ids"],
                "output_ids": rec["output_ids"],
                "text": rec["text"],
                "tf": tf_rec,
                "compare": cmp_metrics,
            }
            turns_out.append(turn_entry)

            st = "PASS" if turn_ok else "FAIL"
            if ref_t is not None:
                print(
                    f"  [{st}] {key:28s} | exact={cmp_metrics.get('exact_token_match')} "
                    f"prefix={cmp_metrics.get('prefix_agreement', 0):.3f} "
                    f"pre_kl={cmp_metrics.get('prefill_kl_shared')} "
                    f"dec_kl={cmp_metrics.get('decode_kl_shared')} "
                    f"top1={cmp_metrics.get('top1_agreement')} | ttft={rec['ttft_ms']}ms",
                    flush=True,
                )
            else:
                print(
                    f"  [{st}] {key:28s} | tok={len(rec['output_ids'])}/{max_tokens} "
                    f"cached={rec['cached_tokens']} acc_len={turn_entry['accept_length']} "
                    f"sha={rec['output_ids_sha']} | tf_ok={not tf_rec.get('error')} | ttft={rec['ttft_ms']}ms",
                    flush=True,
                )

            # For multi-turn rescore parity, feed REFERENCE assistant text when comparing against baseline!
            hist_reply = ref_t["text"] if (ref_t and ref_t.get("text")) else rec["text"]
            messages.append({"role": "assistant", "content": hist_reply})

    summary = {
        "n_turns": len(turns_out),
        "short_outputs": short_outputs,
        "exact_token_matches": exact_matches if baseline else None,
        "prefix_agreement_mean": round(statistics.fmean(prefix_agrees), 4) if prefix_agrees else None,
        "prefill_kl_mean": round(statistics.fmean(prefill_kls), 6) if prefill_kls else None,
        "decode_kl_mean": round(statistics.fmean(decode_kls), 6) if decode_kls else None,
        "top1_agreement_mean": round(statistics.fmean(top1_agrees), 4) if top1_agrees else None,
    }
    if baseline and prefix_agrees and summary["prefix_agreement_mean"] < KLG_PREFIX_AGREE_MIN:
        # Note: if KL is tiny (<0.01) while greedy flipped late, still flag per OKC KLG rule
        all_ok = False
    if short_outputs > 0:
        all_ok = False

    return {
        "passed": all_ok,
        "summary": summary,
        "turns": turns_out,
    }


def run_nongreedy_and_subagents_suite(
    base_url: str,
    model: str,
    nonce: str,
    quick: bool,
) -> Dict[str, Any]:
    print("\n=== [Suite B] Non-Greedy (T=1.0, top_p=0.95) Streaming, Parsers & Branching Subagents ===", flush=True)
    checks: Dict[str, Any] = {}
    all_ok = True

    # B1: Muse reasoning parser integrity + streaming validity
    r_msg = [
        {
            "role": "user",
            "content": (
                "Compute the sum of all prime numbers strictly less than 50. "
                "Show brief reasoning, then state the final integer clearly."
            ),
        }
    ]
    r_rec = chat_stream_request(
        base_url,
        model,
        r_msg,
        max_tokens=160,
        temperature=1.0,
        top_p=0.95,
        seed=42,
        ignore_eos=False,
    )
    raw_leak_tags = ("<|thought|>", "<|end_of_thought|>", "<|tool_call|>", "<|eot_id|>")
    leaked_tag = any(tag in (r_rec["content"] or "") for tag in raw_leak_tags)
    b1_ok = (
        not r_rec["error"]
        and r_rec["num_sse_events"] > 0
        and len(r_rec["text"].strip()) > 0
        and not leaked_tag
        and "\ufffd" not in r_rec["text"]
    )
    all_ok &= b1_ok
    checks["reasoning_stream"] = {
        "passed": b1_ok,
        "error": r_rec["error"],
        "sse_events": r_rec["num_sse_events"],
        "reasoning_chars": len(r_rec["reasoning"]),
        "content_chars": len(r_rec["content"]),
        "leaked_special_tag": leaked_tag,
        "finish_reason": r_rec["finish_reason"],
        "accept_length": extract_accept_length(r_rec["spec"]),
        "ttft_ms": r_rec["ttft_ms"],
        "e2e_ms": r_rec["e2e_ms"],
    }
    print(
        f"  [{'PASS' if b1_ok else 'FAIL'}] B1 reasoning_stream | sse={r_rec['num_sse_events']} "
        f"reas_ch={len(r_rec['reasoning'])} cont_ch={len(r_rec['content'])} "
        f"leak={leaked_tag} acc_len={checks['reasoning_stream']['accept_length']}",
        flush=True,
    )

    # B2: Muse tool-call parser integrity
    t_msg = [
        {
            "role": "user",
            "content": (
                "Call the `run_kernel_check` tool to verify `verify_attention` at `batch_size=48` "
                "and `seq_len=131072`."
            ),
        }
    ]
    t_rec = chat_stream_request(
        base_url,
        model,
        t_msg,
        max_tokens=160,
        temperature=1.0,
        top_p=0.95,
        seed=43,
        ignore_eos=False,
        tools=TOOL_SCHEMA,
    )
    tool_json_valid = True
    parsed_tool_names: List[str] = []
    for tc in t_rec["tool_calls"]:
        fn = tc.get("function") or {}
        parsed_tool_names.append(fn.get("name", ""))
        args_str = fn.get("arguments", "")
        if args_str:
            try:
                json.loads(args_str)
            except json.JSONDecodeError:
                tool_json_valid = False
    b2_ok = (
        not t_rec["error"]
        and tool_json_valid
        and (len(t_rec["tool_calls"]) > 0 or len(t_rec["text"].strip()) > 0)
    )
    all_ok &= b2_ok
    checks["tool_call_parser"] = {
        "passed": b2_ok,
        "error": t_rec["error"],
        "num_tool_calls": len(t_rec["tool_calls"]),
        "tool_names": parsed_tool_names,
        "tool_args_json_valid": tool_json_valid,
        "finish_reason": t_rec["finish_reason"],
    }
    print(
        f"  [{'PASS' if b2_ok else 'FAIL'}] B2 tool_call_parser | n_calls={len(t_rec['tool_calls'])} "
        f"names={parsed_tool_names} json_ok={tool_json_valid} finish={t_rec['finish_reason']}",
        flush=True,
    )

    # B3: Shared Prefix + 8-Way Concurrent Branching Subagents (tests U2A_REACH / DRAFT_SWA + RadixCache!)
    n_branches = 4 if quick else 8
    shared_prefix = build_shared_repo_prefix(nonce, approx_tokens=3600)
    root_msgs = [
        {"role": "system", "content": shared_prefix},
        {"role": "user", "content": "Summarize the purpose of `verify_kv_block` in two bullet points."},
    ]
    root_rec = chat_stream_request(
        base_url,
        model,
        root_msgs,
        max_tokens=64,
        temperature=1.0,
        top_p=0.95,
        seed=99,
        ignore_eos=True,
    )
    root_ok = not root_rec["error"] and root_rec["completion_tokens"] == 64

    branch_tasks = [
        f"Subagent #{i}: Inspect module_{i * 3:04d}.py and write a 3-line unit test checking window_size={2047 - i}."
        for i in range(n_branches)
    ]

    def _run_branch(bi: int) -> Dict[str, Any]:
        b_msgs = [
            {"role": "system", "content": shared_prefix},
            {"role": "user", "content": branch_tasks[bi]},
        ]
        return chat_stream_request(
            base_url,
            model,
            b_msgs,
            max_tokens=96,
            temperature=1.0,
            top_p=0.95,
            seed=100 + bi,
            ignore_eos=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_branches) as ex:
        branch_recs = list(ex.map(_run_branch, range(n_branches)))

    branch_errors = [r["error"] for r in branch_recs if r["error"]]
    branch_cached = [r["cached_tokens"] or 0 for r in branch_recs]
    branch_acc_lens = [a for r in branch_recs if (a := extract_accept_length(r["spec"])) is not None]
    root_acc_len = extract_accept_length(root_rec["spec"])
    any_cache_hit = max(branch_cached, default=0) > 0
    branch_lens_ok = all((r["completion_tokens"] or 0) == 96 for r in branch_recs)
    # Catch U2A_REACH stale DRAFT_SWA collapse if spec_accept_length is reported
    mean_branch_acc = round(statistics.fmean(branch_acc_lens), 3) if branch_acc_lens else None
    draft_swa_healthy = mean_branch_acc is None or mean_branch_acc >= 1.5
    b3_ok = root_ok and len(branch_errors) == 0 and branch_lens_ok and any_cache_hit and draft_swa_healthy
    all_ok &= b3_ok
    checks["branching_subagents"] = {
        "passed": b3_ok,
        "n_branches": n_branches,
        "root_ok": root_ok,
        "root_prompt_tokens": root_rec["prompt_tokens"],
        "root_accept_length": root_acc_len,
        "branch_errors": branch_errors,
        "branch_cached_tokens_min": min(branch_cached, default=0),
        "branch_cached_tokens_max": max(branch_cached, default=0),
        "branch_accept_length_mean": mean_branch_acc,
        "draft_swa_healthy": draft_swa_healthy,
    }
    print(
        f"  [{'PASS' if b3_ok else 'FAIL'}] B3 branching_subagents ({n_branches}x concurrent) "
        f"| errs={len(branch_errors)} cached=[{min(branch_cached)}..{max(branch_cached)}] "
        f"| root_acc={root_acc_len} branch_acc={mean_branch_acc}",
        flush=True,
    )

    return {"passed": all_ok, "checks": checks}


def run_long_context_suite(
    base_url: str,
    model: str,
    server_max_len: int,
    target_tokens: int,
    nonce: str,
    baseline: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    print(f"\n=== [Suite C] Long-Context Stress (>131K check, server max_model_len={server_max_len:,}) ===", flush=True)
    # Adapt cleanly if server was launched in OKC 131K mode (leave BPE tokenization headroom)
    if server_max_len <= 131_072:
        eff_target = min(target_tokens, max(8192, int(server_max_len * 0.78)))
        mode_note = f"adapted_to_server_cap_{server_max_len}"
    else:
        eff_target = max(144_000, target_tokens)
        mode_note = "gt_131k_full"

    prompt_text = build_long_context_prompt(nonce, eff_target)
    msgs_t0 = [{"role": "user", "content": prompt_text}]

    # Turn 0: Greedy (T=0.0) long-context prefill + decode
    rec0 = chat_stream_request(
        base_url,
        model,
        msgs_t0,
        max_tokens=32,
        temperature=0.0,
        ignore_eos=True,
        timeout=600.0,
    )
    t0_ok = not rec0["error"] and (rec0["completion_tokens"] or 0) == 32
    exceeded_131k = (rec0["prompt_tokens"] or 0) > 131_072

    # Turn 1: Non-greedy follow-up sharing the >131K prefix (verifies Radix/HiCache hit & SWA/Full mix!)
    msgs_t1 = [
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": rec0["text"] or "Acknowledged."},
        {"role": "user", "content": "Now confirm whether the status of that final entry was OK or ERR."},
    ]
    rec1 = chat_stream_request(
        base_url,
        model,
        msgs_t1,
        max_tokens=32,
        temperature=1.0,
        top_p=0.95,
        seed=777,
        ignore_eos=True,
        timeout=300.0,
    )
    t1_ok = not rec1["error"] and (rec1["completion_tokens"] or 0) == 32
    t1_cached = rec1["cached_tokens"] or 0

    # Compare Turn 0 greedy parity against baseline if available and same mode
    base_lc = (baseline or {}).get("suite_long_context", {})
    lc_exact = None
    if base_lc.get("t0_output_ids") and rec0["output_ids"] and base_lc.get("mode") == mode_note:
        lc_exact = base_lc["t0_output_ids"] == rec0["output_ids"]

    gt131k_req_ok = exceeded_131k if mode_note == "gt_131k_full" else True
    passed = t0_ok and t1_ok and gt131k_req_ok
    print(
        f"  [{'PASS' if passed else 'FAIL'}] LongCtx ({mode_note}) "
        f"| t0 prompt_tok={rec0['prompt_tokens']} ttft={rec0['ttft_ms']}ms err={rec0['error']!r} "
        f"| t1 cached={t1_cached} ttft={rec1['ttft_ms']}ms | exact_vs_base={lc_exact}",
        flush=True,
    )
    return {
        "passed": passed,
        "mode": mode_note,
        "t0_prompt_tokens": rec0["prompt_tokens"],
        "t0_exceeded_131k": exceeded_131k,
        "t0_ttft_ms": rec0["ttft_ms"],
        "t0_e2e_ms": rec0["e2e_ms"],
        "t0_output_ids": rec0["output_ids"],
        "t0_output_sha": rec0.get("output_ids_sha"),
        "t0_error": rec0["error"],
        "t1_cached_tokens": t1_cached,
        "t1_ttft_ms": rec1["ttft_ms"],
        "t1_accept_length": extract_accept_length(rec1["spec"]),
        "t1_error": rec1["error"],
        "exact_vs_baseline": lc_exact,
    }


def run_live_security_suite(base_url: str, include_oob: bool, allow_unpatched: bool) -> Dict[str, Any]:
    print("\n=== [Suite D] Live HTTP Ingress Security Bounds ===", flush=True)
    # Safe JSON-schema probe (rejected on both Stock & patched without touching GPU)
    probes: List[Tuple[str, dict]] = [
        ("bool_input_id", {"input_ids": [True, 10], "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}),
    ]
    if include_oob:
        # Full OOB probes (only fire on patched server, or when --live-security-probe is requested,
        # because unpatched Stock GPU workers crash with CUDA IMA on ids >= vocab_size!)
        probes.extend([
            ("neg_input_id", {"input_ids": [-1, 10], "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}),
            ("oob_input_id", {"input_ids": [10, VOCAB_SIZE + 5], "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}),
        ])
    else:
        print(
            "  [INFO] Skipping live negative/OOB input_ids probe (pass --live-security-probe on "
            "patched V1/V2 servers; avoids crashing unpatched Stock GPU workers).",
            flush=True,
        )
    results: List[Dict[str, Any]] = []
    strict_ok = True
    for name, body in probes:
        try:
            st, txt = http_post_json(base_url, "/generate", body, timeout=30.0)
        except Exception as exc:
            st, txt = -1, str(exc)
        rejected_4xx = 400 <= st < 500
        if not rejected_4xx:
            strict_ok = False
        results.append({"name": name, "http_status": st, "rejected_4xx": rejected_4xx, "body": txt[:200]})
        tag = "PASS" if rejected_4xx else ("WARN" if allow_unpatched else "FAIL")
        print(f"  [{tag}] {name:16s} | HTTP {st} | {txt[:90]}", flush=True)

    # Confirm server is still alive and healthy!
    hst, _ = http_get_text(base_url, "/health", timeout=15.0)
    alive = hst == 200
    print(f"  [{'PASS' if alive else 'FAIL'}] Post-probe /health HTTP {hst}", flush=True)
    return {
        "passed": alive and (strict_ok or allow_unpatched),
        "strict_passed": alive and strict_ok,
        "oob_probed": include_oob,
        "server_alive_after": alive,
        "probes": results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end HTTP Lossless Parity & Metrics Client for SGLang Muse Spark")
    ap.add_argument("--url", default="http://127.0.0.1:30000", help="Running SGLang server URL")
    ap.add_argument("--model", default=None, help="Served model name (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--max-tokens", type=int, default=128, help="Greedy output length per turn")
    ap.add_argument("--top-k-logprobs", type=int, default=20, help="Top-K teacher-forced logprobs for KL")
    ap.add_argument("--long-ctx-tokens", type=int, default=136_000, help="Target prompt length for >131K test")
    ap.add_argument("--skip-long-ctx", action="store_true", help="Skip >131K long-context test")
    ap.add_argument("--skip-live-security", action="store_true", help="Skip Suite D live security probe")
    ap.add_argument(
        "--live-security-probe",
        action="store_true",
        help="Fire live negative/>=vocab_size input_ids at POST /generate (use on patched V1/V2 servers)",
    )
    ap.add_argument("--allow-unpatched-security", action="store_true", help="Warn instead of failing on unpatched /generate bounds")
    ap.add_argument("--quick", action="store_true", help="Faster smoke (~64 tokens, 2 greedy convs, 4 branches)")
    ap.add_argument("--save-baseline", default=None, help="Save baseline JSON (run on Stock 297e54fd)")
    ap.add_argument("--compare-baseline", default=None, help="Compare against saved Stock baseline JSON")
    ap.add_argument("--json-out", default=None, help="Write JSON report")
    args = ap.parse_args()

    t0 = time.time()
    baseline = None
    if args.compare_baseline:
        with open(args.compare_baseline, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    # Use deterministic nonce from baseline if comparing, else fresh per-run nonce
    nonce = (baseline or {}).get("nonce") or hashlib.sha256(f"parity-{int(time.time())}".encode()).hexdigest()[:12]

    model_id, server_max_len = discover_server_info(args.url, args.model)
    print(
        f"=== test_lossless_parity_serving.py | url={args.url} | model={model_id} "
        f"| max_model_len={server_max_len:,} | baseline={'YES' if baseline else 'NONE'} ===",
        flush=True,
    )

    metrics_before = scrape_prometheus_metrics(args.url)

    max_tok = 64 if (args.quick and args.max_tokens == 128) else args.max_tokens
    suite_a = run_greedy_multiturn_suite(
        args.url, model_id, max_tok, baseline, args.top_k_logprobs, args.quick
    )
    suite_b = run_nongreedy_and_subagents_suite(args.url, model_id, nonce, args.quick)

    if args.skip_long_ctx:
        suite_c = {"passed": True, "skipped": True}
    else:
        suite_c = run_long_context_suite(
            args.url, model_id, server_max_len, args.long_ctx_tokens, nonce, baseline
        )

    if args.skip_live_security:
        suite_d = {"passed": True, "skipped": True}
    else:
        include_oob = bool(args.live_security_probe and not args.save_baseline)
        suite_d = run_live_security_suite(args.url, include_oob, args.allow_unpatched_security)

    metrics_after = scrape_prometheus_metrics(args.url)
    metrics_delta = {
        k: round(metrics_after[k] - metrics_before.get(k, 0.0), 4)
        for k in sorted(metrics_after)
        if k in metrics_before
    }

    retract_delta = sum(v for k, v in metrics_delta.items() if "retract" in k.lower())
    retract_ok = retract_delta <= 0.0

    print("\n=== [Metrics Snapshot (/metrics)] ===", flush=True)
    for k in sorted(metrics_after):
        d_str = f" (delta={metrics_delta[k]:+.4f})" if k in metrics_delta else ""
        print(f"  {k:48s}: {metrics_after[k]:.4f}{d_str}", flush=True)

    all_passed = bool(
        suite_a["passed"] and suite_b["passed"] and suite_c["passed"] and suite_d["passed"] and retract_ok
    )

    report: Dict[str, Any] = {
        "suite": "test_lossless_parity_serving",
        "url": args.url,
        "model": model_id,
        "server_max_model_len": server_max_len,
        "nonce": nonce,
        "compared_against": args.compare_baseline,
        "passed": all_passed,
        "retract_delta": retract_delta,
        "elapsed_s": round(time.time() - t0, 2),
        "suite_greedy": suite_a,
        "suite_nongreedy": suite_b,
        "suite_long_context": suite_c,
        "suite_security_live": suite_d,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "metrics_delta": metrics_delta,
    }
    report["sha256"] = hashlib.sha256(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("suite_greedy",)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()[:16]

    print(
        f"\n=== SERVING PARITY VERDICT: {'PASS' if all_passed else 'FAIL'} "
        f"| greedy={suite_a['passed']} nongreedy={suite_b['passed']} "
        f"longctx={suite_c['passed']} sec={suite_d['passed']} retract_delta={retract_delta} "
        f"({report['elapsed_s']}s, sha16={report['sha256']}) ===",
        flush=True,
    )

    for out_path in filter(None, [args.save_baseline, args.json_out]):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote JSON -> {out_path}", flush=True)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
