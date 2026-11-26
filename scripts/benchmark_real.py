"""
Real on-device LLM benchmark (llama.cpp / GGUF). No simulation.

Usage:
    pip install llama-cpp-python
    python -m scripts.benchmark_real --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
        --runs 20 --prompt-set tests/fixtures/bench_prompts.json

What it measures, per run (after 2 discarded warm-up runs):
  * TTFT: time from the request to the first streamed token (includes prompt
    prefill). The KV cache is reset before every run, so each run pays the
    full prefill.
  * Decode TPS: (generated tokens - 1) / (time from first to last token).
    Each streamed chunk from llama-cpp-python is counted as one token.
  * RSS: process RSS (psutil) before loading, after loading, and the highest
    value sampled after each run; plus the OS-reported peak where available.

With --prefix-cache-test it also measures TTFT when the KV cache is NOT reset
between runs, so the shared system-prompt prefix is reused (llama.cpp skips
re-evaluating a matching token prefix).

Writes results/benchmark_<label>.json (label defaults to the hostname).
"""

import argparse
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psutil  # noqa: E402

from scripts._common import REPO_ROOT, RESULTS_DIR, run_metadata, write_json  # noqa: E402

DEFAULT_PROMPT_SET = REPO_ROOT / "tests" / "fixtures" / "bench_prompts.json"
WARMUP_RUNS = 2


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested without a model)
# --------------------------------------------------------------------------- #

def percentile(values: List[float], pct: float) -> float:
    """Linear-interpolated percentile (same as numpy's default)."""
    if not values:
        raise ValueError("percentile() of empty list")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(values: List[float]) -> Dict[str, float]:
    return {
        "median": round(statistics.median(values), 3),
        "p95": round(percentile(values, 95), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "n": len(values),
    }


def time_stream(stream: Iterable[str], clock: Callable[[], float] = time.perf_counter, start: Optional[float] = None) -> Dict:
    """Consume a token stream and return TTFT / decode TPS for it."""
    t0 = clock() if start is None else start
    first = None
    last = None
    n = 0
    for _tok in stream:
        now = clock()
        if first is None:
            first = now
        last = now
        n += 1
    end = clock()
    if first is None:
        return {"ttft_ms": None, "decode_tps": None, "tokens": 0, "total_ms": (end - t0) * 1000}
    decode_s = last - first
    return {
        "ttft_ms": (first - t0) * 1000,
        "decode_tps": (n - 1) / decode_s if n > 1 and decode_s > 0 else None,
        "tokens": n,
        "total_ms": (end - t0) * 1000,
    }


# --------------------------------------------------------------------------- #
# Hardware info
# --------------------------------------------------------------------------- #

def cpu_model() -> str:
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif system == "Windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True
            ).strip()
            if out:
                return out.splitlines()[0]
    except Exception:
        pass
    return platform.processor() or "unknown"


def os_peak_rss_mb(proc: psutil.Process) -> Optional[float]:
    """OS-reported lifetime peak RSS, where the platform exposes it."""
    mi = proc.memory_info()
    if hasattr(mi, "peak_wset"):  # Windows
        return mi.peak_wset / 2**20
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if platform.system() == "Darwin" else peak / 1024  # bytes on macOS, KB on Linux
    except Exception:
        return None


def hardware_info(n_threads: int) -> Dict:
    vm = psutil.virtual_memory()
    return {
        "cpu_model": cpu_model(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 2**30, 2),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "threads_used": n_threads,
    }


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #

def _stream_tokens(llm, system_prompt: str, prompt: str, max_tokens: int):
    stream = llm.create_chat_completion(
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
        if delta:
            yield delta


def run_series(llm, prompt_set: Dict, runs: int, reset_each_run: bool, proc: psutil.Process) -> Dict:
    prompts = prompt_set["prompts"]
    system_prompt = prompt_set["system_prompt"]
    max_tokens = prompt_set.get("max_tokens", 128)
    records = []
    peak_sampled = proc.memory_info().rss / 2**20
    for i in range(WARMUP_RUNS + runs):
        prompt = prompts[i % len(prompts)]
        if reset_each_run:
            llm.reset()
        t0 = time.perf_counter()
        rec = time_stream(_stream_tokens(llm, system_prompt, prompt, max_tokens), start=t0)
        peak_sampled = max(peak_sampled, proc.memory_info().rss / 2**20)
        rec["warmup"] = i < WARMUP_RUNS
        rec["prompt_index"] = i % len(prompts)
        records.append(rec)

    measured = [r for r in records if not r["warmup"]]
    ttfts = [r["ttft_ms"] for r in measured if r["ttft_ms"] is not None]
    tps = [r["decode_tps"] for r in measured if r["decode_tps"] is not None]
    return {
        "ttft_ms": summarize(ttfts) if ttfts else None,
        "decode_tps": summarize(tps) if tps else None,
        "tokens_generated": summarize([r["tokens"] for r in measured]),
        "peak_rss_sampled_mb": round(peak_sampled, 1),
        "runs": records,
    }


def main(argv=None) -> Dict:
    parser = argparse.ArgumentParser(description="Benchmark a real GGUF model with llama-cpp-python.")
    parser.add_argument("--model", required=True, help="Path to a .gguf file")
    parser.add_argument("--runs", type=int, default=20, help="Measured runs (after 2 warm-up runs)")
    parser.add_argument("--prompt-set", default=str(DEFAULT_PROMPT_SET))
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=None, help="Default: physical core count")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="0 = CPU only (default), -1 = offload all")
    parser.add_argument("--prefix-cache-test", action="store_true", help="Also measure TTFT with KV prefix reuse")
    parser.add_argument("--label", default=None, help="Output name suffix (default: hostname)")
    args = parser.parse_args(argv)

    try:
        from llama_cpp import Llama
        from llama_cpp import __version__ as llama_cpp_version
    except ImportError:
        sys.exit("llama-cpp-python is not installed: pip install llama-cpp-python")

    model_path = Path(args.model)
    if not model_path.is_file():
        sys.exit(f"Model file not found: {model_path}")

    prompt_set = json.loads(Path(args.prompt_set).read_text(encoding="utf-8"))
    n_threads = args.threads or psutil.cpu_count(logical=False) or os.cpu_count() or 1
    proc = psutil.Process(os.getpid())

    rss_before = proc.memory_info().rss / 2**20
    t_load = time.perf_counter()
    llm = Llama(
        model_path=str(model_path),
        n_ctx=args.n_ctx,
        n_threads=n_threads,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )
    load_s = time.perf_counter() - t_load
    rss_after_load = proc.memory_info().rss / 2**20

    print(f"Loaded {model_path.name} in {load_s:.1f}s; RSS {rss_before:.0f} -> {rss_after_load:.0f} MB")
    print(f"Running {WARMUP_RUNS} warm-up + {args.runs} measured runs (KV cache reset each run)...")
    cold = run_series(llm, prompt_set, args.runs, reset_each_run=True, proc=proc)

    prefix = None
    if args.prefix_cache_test:
        print("Prefix-cache test: same runs without resetting the KV cache...")
        prefix = run_series(llm, prompt_set, args.runs, reset_each_run=False, proc=proc)

    label = args.label or socket.gethostname()
    out_path = RESULTS_DIR / f"benchmark_{label}.json"
    payload = {
        "metadata": run_metadata("python -m scripts.benchmark_real " + " ".join(argv or sys.argv[1:])),
        "simulated": False,
        "hardware": hardware_info(n_threads),
        "model": {
            "file": model_path.name,
            "size_bytes": model_path.stat().st_size,
            "size_gb": round(model_path.stat().st_size / 2**30, 3),
            "context_length": args.n_ctx,
            "n_gpu_layers": args.n_gpu_layers,
            "llama_cpp_python_version": llama_cpp_version,
        },
        "settings": {
            "measured_runs": args.runs,
            "warmup_runs_discarded": WARMUP_RUNS,
            "max_tokens": prompt_set.get("max_tokens", 128),
            "temperature": 0.0,
            "prompt_set": os.path.relpath(args.prompt_set, REPO_ROOT),
        },
        "memory": {
            "rss_before_load_mb": round(rss_before, 1),
            "rss_after_load_mb": round(rss_after_load, 1),
            "rss_model_delta_mb": round(rss_after_load - rss_before, 1),
            "peak_rss_sampled_mb": max(cold["peak_rss_sampled_mb"], (prefix or cold)["peak_rss_sampled_mb"]),
            "os_peak_rss_mb": round(os_peak_rss_mb(proc) or 0, 1) or None,
        },
        "load_time_s": round(load_s, 2),
        "cold_prefill": cold,
        "prefix_cache_reuse": prefix,
    }
    write_json(out_path, payload)

    def fmt(s):
        return f"median {s['median']:.1f}, p95 {s['p95']:.1f}" if s else "n/a"

    print(f"TTFT ms     : {fmt(cold['ttft_ms'])}")
    print(f"Decode tok/s: {fmt(cold['decode_tps'])}")
    if prefix:
        print(f"TTFT ms with prefix reuse: {fmt(prefix['ttft_ms'])}")
    print(f"RSS after load: {rss_after_load:.0f} MB (model delta {rss_after_load - rss_before:.0f} MB)")
    print(f"Wrote {out_path}")
    return payload


if __name__ == "__main__":
    main()
