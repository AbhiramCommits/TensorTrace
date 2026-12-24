#!/usr/bin/env python3
"""Check TensorTrace's numbers against other sources on this Linux machine.

- layer times against torch.profiler, which times the operators itself
- operator times against the raw ONNX Runtime trace and the wall clock
- memory against /proc/<pid>/status, read by another process
- counters against a plain `perf stat` of whole processes
- latency with and without each part of the profiler
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch

from tensortrace.config import RunConfig
from tensortrace.profilers.models import build_torch_model, make_input
from tensortrace.profilers.runner import MeasurementWindow, profile_run
from tensortrace.profilers.torch_profiler import configure_torch_threads, tensor_bytes
from tensortrace.system.perf import DEFAULT_EVENTS, parse_perf_stat_csv
from tensortrace.system.sysfs import collect_sysinfo

# The operator that does the work of each module type.
OPERATORS = {
    "Conv2d": "aten::conv2d",
    "BatchNorm2d": "aten::batch_norm",
    "ReLU": "aten::relu_",
    "MaxPool2d": "aten::max_pool2d",
    "AdaptiveAvgPool2d": "aten::adaptive_avg_pool2d",
    "Linear": "aten::linear",
    "LayerNorm": "aten::layer_norm",
    "GELU": "aten::gelu",
    "Embedding": "aten::embedding",
}


def run_config(model: str, backend: str, threads: int, iterations: int, out: Path) -> RunConfig:
    return RunConfig(model=model, backend=backend, threads=threads, iterations=iterations,
                     warmup=5, output_dir=out)


def layer_times(model_name: str, threads: int, iterations: int, out: Path) -> dict:
    """Mean time per module type: TensorTrace's hooks against torch.profiler's operators."""
    config = run_config(model_name, "torch", threads, iterations, out)
    ours: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)
    for layer in profile_run(config).layers:
        ours[layer.op_type] += layer.mean_ms
        calls[layer.op_type] += layer.calls // iterations
    model, _ = build_torch_model(model_name, config.seed)
    data = make_input(model_name, 1, config.seed)
    with torch.inference_mode():
        for _ in range(5):
            model(data)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            for _ in range(iterations):
                model(data)
    theirs = {e.key: (e.cpu_time_total / 1000 / iterations, e.count // iterations)
              for e in profiler.key_averages()}
    rows = []
    for kind, value in sorted(ours.items(), key=lambda item: -item[1]):
        if kind not in OPERATORS or OPERATORS[kind] not in theirs:
            continue
        other, count = theirs[OPERATORS[kind]]
        rows.append({"module": kind, "calls": calls[kind], "profiler_calls": count,
                     "tensortrace_ms": round(value, 3), "torch_profiler_ms": round(other, 3),
                     "ratio": round(value / other, 3)})
    return {"model": model_name, "rows": rows}


def operator_times(model_name: str, threads: int, iterations: int, out: Path) -> dict:
    """Operator totals against a separate reading of the raw trace, and against wall time."""
    import tensortrace.profilers.onnx_profiler as onnx_profiler

    raw: list[dict] = []
    parse = onnx_profiler.parse_ort_profile

    def keep(trace):
        raw.extend(trace)
        return parse(trace)

    onnx_profiler.parse_ort_profile = keep
    try:
        config = run_config(model_name, "onnx", threads, iterations, out)
        result = profile_run(config)
    finally:
        onnx_profiler.parse_ort_profile = parse
    runs = sorted((e for e in raw if e["name"] == "model_run"), key=lambda e: e["ts"])
    measured = runs[config.warmup:]
    totals: dict[str, float] = defaultdict(float)
    for event in raw:
        if event.get("cat") == "Node" and event["ts"] >= measured[0]["ts"]:
            totals[event["args"]["op_name"]] += event["dur"] / 1000
    worst = max(abs(row.total_ms - totals[row.op_type]) for row in result.op_types)
    return {
        "model": model_name,
        "operators": len(totals),
        "largest_difference_ms": round(worst, 4),
        "runs_in_trace": len(measured),
        "nodes_over_wall_time": round(sum(totals.values()) / sum(result.iteration_latencies_ms), 4),
        "ort_run_over_wall_time": round(
            sum(e["dur"] for e in measured) / 1000 / sum(result.iteration_latencies_ms), 4),
    }


WATCHER = """
import sys, time
pid, seconds = sys.argv[1], float(sys.argv[2])
end = time.time() + seconds
while time.time() < end:
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS"):
            print(time.time(), line.split()[1])
    time.sleep(0.005)
"""


def memory(model_name: str, threads: int, iterations: int) -> dict:
    """The sampler's RSS against VmRSS as another process reads it at nearly the same time."""
    model, _ = build_torch_model(model_name, 42)
    data = make_input(model_name, 8, 42)
    window = MeasurementWindow(use_perf=False)
    with torch.inference_mode():
        model(data)
        watcher = subprocess.Popen([sys.executable, "-c", WATCHER, str(os.getpid()), "8"],
                                   stdout=subprocess.PIPE, text=True)
        time.sleep(0.5)
        with window:
            end = time.time() + 6
            while time.time() < end:
                model(data)
    seen = [tuple(map(float, line.split())) for line in watcher.communicate()[0].splitlines()]
    differences = []
    for sample in window.samples:
        when, value = min(seen, key=lambda item: abs(item[0] - sample["timestamp"]))
        if abs(when - sample["timestamp"]) < 0.004:
            differences.append(abs(sample["rss_kb"] - value) / 1024)
    return {
        "model": model_name,
        "samples_compared": len(differences),
        "median_difference_mb": round(statistics.median(differences), 3),
        "p95_difference_mb": round(sorted(differences)[int(0.95 * (len(differences) - 1))], 3),
        "sampler_peak_mb": round(
            max(s["rss_kb"] for s in window.samples) / 1024, 1),
        "status_peak_mb": round(max(value for _, value in seen) / 1024, 1),
    }


LOOP = """
import sys, torch
from tensortrace.profilers.models import build_torch_model, make_input
torch.set_num_threads(int(sys.argv[2]))
model, _ = build_torch_model(sys.argv[1], 42)
data = make_input(sys.argv[1], 1, 42)
with torch.inference_mode():
    for _ in range(5 + int(sys.argv[3])):
        model(data)
"""


def counters(model_name: str, threads: int, iterations: int, out: Path) -> dict:
    """The window's counters against the difference of two whole processes under perf stat."""

    def whole(count: int) -> dict[str, float]:
        done = subprocess.run(
            ["perf", "stat", "-x,", "-e", ",".join(DEFAULT_EVENTS), "--", sys.executable, "-c",
             LOOP, model_name, str(threads), str(count)],
            capture_output=True, text=True, check=True)
        return {k: v[0] for k, v in parse_perf_stat_csv(done.stderr).items() if v[0] is not None}

    short = [whole(0) for _ in range(3)]
    long = [whole(iterations) for _ in range(3)]
    window = [profile_run(run_config(model_name, "torch", threads, iterations, out)).perf
              for _ in range(3)]
    rows = []
    for event in DEFAULT_EVENTS:
        if event not in long[0]:
            rows.append({"event": event, "status": "not supported"})
            continue
        plain = (statistics.median(r[event] for r in long)
                 - statistics.median(r[event] for r in short))
        ours = statistics.median(w["counters"][event]["value"] for w in window)
        rows.append({"event": event, "tensortrace": ours, "perf_stat": plain,
                     "ratio": round(ours / plain, 3) if plain else None})
    return {"model": model_name, "iterations": iterations, "rows": rows}


def overhead(model_name: str, threads: int, iterations: int) -> dict:
    """Median latency with each part of the profiler switched on, in turns."""
    model, _ = build_torch_model(model_name, 42)
    data = make_input(model_name, 1, 42)
    leaves = [m for m in model.modules() if not list(m.children())]

    def timed(hooks: bool, sampler: bool, perf: bool) -> list[float]:
        starts: dict = {}
        spent: list = []
        handles = []

        def before(module, _inputs):
            starts[module] = time.perf_counter_ns()

        def after(module, _inputs, output):
            spent.append((time.perf_counter_ns() - starts.pop(module), tensor_bytes(output)))

        if hooks:
            for leaf in leaves:
                handles.append(leaf.register_forward_pre_hook(before))
                handles.append(leaf.register_forward_hook(after))
        window = MeasurementWindow(use_perf=perf) if sampler else nullcontext()
        values = []
        with window:
            for _ in range(iterations):
                started = time.perf_counter_ns()
                model(data)
                values.append((time.perf_counter_ns() - started) / 1e6)
        for handle in handles:
            handle.remove()
        return values

    variants = {"nothing": (False, False, False), "layer hooks": (True, False, False),
                "sampler": (False, True, False), "sampler and perf": (False, True, True),
                "everything": (True, True, True)}
    medians: dict[str, list[float]] = defaultdict(list)
    with torch.inference_mode():
        for _ in range(10):
            model(data)
        for _ in range(7):
            for name, settings in variants.items():
                medians[name].append(statistics.median(timed(*settings)))
    base = medians["nothing"]
    return {
        "model": model_name,
        "rows": [{
            "variant": name,
            "median_ms": round(statistics.median(values), 3),
            "overhead_percent": round(
                100 * statistics.median(v / b - 1 for v, b in zip(values, base, strict=True)), 2),
        } for name, values in medians.items()],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("reports/validation.json"))
    args = parser.parse_args()
    threads = args.threads or RunConfig().effective_threads()
    configure_torch_threads(RunConfig(threads=threads))
    scratch = Path(tempfile.mkdtemp())
    report = {"system": collect_sysinfo(), "threads": threads}
    steps = {
        "layer_times": [lambda m=m: layer_times(m, threads, args.iters, scratch)
                        for m in ("resnet50", "bert-base")],
        "operator_times": [lambda m=m: operator_times(m, threads, args.iters, scratch)
                           for m in ("resnet50", "bert-base")],
        "memory": [lambda: memory("resnet50", threads, args.iters)],
        "counters": [lambda m=m: counters(m, threads, args.iters, scratch)
                     for m in ("resnet50", "bert-base")],
        "overhead": [lambda m=m: overhead(m, threads, args.iters)
                     for m in ("resnet50", "bert-base", "mlp")],
    }
    for name, runs in steps.items():
        report[name] = [run() for run in runs]
        print(json.dumps({name: report[name]}, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
