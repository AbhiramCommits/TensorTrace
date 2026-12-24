#!/usr/bin/env python3
"""Profile one model under different settings, each in a fresh process, in turns."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from tensortrace.analysis.hotspots import ipc
from tensortrace.profilers.schema import RunResult

# Command-line options, and environment variables on top of the current ones.
SETTINGS: dict[str, tuple[list[str], dict[str, str]]] = {
    "default": ([], {}),
    "bf16": (["--bf16"], {}),
    "1 thread": (["--threads", "1"], {}),
    "1 thread, bf16": (["--threads", "1", "--bf16"], {}),
    "2 threads": (["--threads", "2"], {}),
    "8 threads": (["--threads", "8"], {}),
    "keep freed memory": (
        [], {"MALLOC_TOP_PAD_": "536870912", "MALLOC_MMAP_THRESHOLD_": "1073741824",
             "MALLOC_TRIM_THRESHOLD_": "1073741824"}),
    "huge pages": ([], {"THP_MEM_ALLOC_ENABLE": "1"}),
}


def profile(model: str, backend: str, setting: str, iters: int) -> RunResult:
    options, env = SETTINGS[setting]
    with tempfile.TemporaryDirectory() as out:
        subprocess.run(
            [sys.executable, "-m", "tensortrace.cli", "run", "--model", model, "--backend", backend,
             "--iters", str(iters), "--warmup", "5", "--out", out, *options],
            env=os.environ | env, check=True, stdout=subprocess.DEVNULL)
        return RunResult.load(next(Path(out).glob("run-*.json")))


def middle(values: list[float | None]) -> float | None:
    return None if None in values else round(statistics.median(values), 3)


def per_run(results: list[RunResult], event: str) -> float | None:
    """Median count of one event per measured iteration."""
    counts = [r.perf["counters"].get(event, {}).get("value") for r in results]
    return middle([None if c is None else c / r.latency["count"]
                   for c, r in zip(counts, results, strict=True)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("reports/tuning.json"))
    args = parser.parse_args()
    rows = []
    for model in ("resnet50", "bert-base"):
        for backend in ("torch", "onnx"):
            runs: dict[str, list[RunResult]] = {name: [] for name in SETTINGS}
            for _ in range(args.rounds):
                for name in SETTINGS:
                    if backend == "torch" or "bf16" not in name:
                        runs[name].append(profile(model, backend, name, args.iters))
            for name, results in runs.items():
                if not results:
                    continue
                row = {
                    "model": model, "backend": backend, "setting": name,
                    "median_ms": middle([r.latency["median_ms"] for r in results]),
                    "all_medians_ms": [round(r.latency["median_ms"], 3) for r in results],
                    "peak_rss_mb": middle(
                        [r.time_series_summary["rss_peak_mb"] for r in results]),
                    "cores_busy": middle(
                        [r.time_series_summary["process_cpu_mean_percent"] / 100 for r in results]),
                    "ipc": middle([ipc(r.perf) for r in results]),
                    "page_faults_per_run": per_run(results, "page-faults"),
                    "context_switches_per_run": per_run(results, "context-switches"),
                    "cache_misses_per_run": per_run(results, "cache-misses"),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
