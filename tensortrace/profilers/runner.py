"""Run orchestration: framework timings surrounded by system telemetry and perf."""

from __future__ import annotations

import os
import platform
import socket
import sys
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tensortrace.config import RunConfig
from tensortrace.profilers.schema import RunResult
from tensortrace.system.perf import PerfWindow
from tensortrace.system.procfs import SystemSnapshot, TelemetrySampler, summarize_samples
from tensortrace.system.sysfs import collect_sysinfo


class MeasurementWindow:
    """Records the system while the measured iterations run, and only then.

    The backend enters it after building the model and warming up. The model runs in
    this process, so perf, /proc and the sampler all see the threads that do the work.
    """

    def __init__(self, interval_ms: int = 25, use_perf: bool = True) -> None:
        self.snapshot = SystemSnapshot()
        self.sampler = TelemetrySampler(interval_ms=interval_ms)
        self.perf = PerfWindow() if use_perf else None
        self.samples: list[dict[str, Any]] = []

    def __enter__(self) -> MeasurementWindow:
        if self.perf:
            self.perf.attach()  # before the sampler, whose own thread is then not counted
        self.sampler.start()
        self.snapshot.start()
        if self.perf:
            self.perf.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.perf:
            self.perf.stop()
        self.snapshot.stop()
        self.samples = self.sampler.stop()
        if self.perf:
            self.perf.close()


def profile_backend(config: RunConfig, window: AbstractContextManager | None = None) -> RunResult:
    """Run the requested inference backend; ``window`` surrounds the measured iterations."""
    if config.backend == "torch":
        if config.bf16:  # oneDNN reads this once, so a process stays in this mode
            os.environ["DNNL_DEFAULT_FPMATH_MODE"] = "BF16"
        from tensortrace.profilers.torch_profiler import profile_torch

        return profile_torch(config, window)
    if config.backend == "onnx":
        from tensortrace.profilers.onnx_profiler import profile_onnx

        return profile_onnx(config, window=window)
    raise ValueError(f"unknown backend {config.backend!r}; choose torch or onnx")


def collect_environment() -> dict[str, Any]:
    """Collect interpreter, host, and package versions for a run result."""
    packages: dict[str, str] = {}
    try:
        import torch

        packages["torch"] = torch.__version__
    except ImportError:  # pragma: no cover - torch is a required dependency
        pass
    try:
        import onnxruntime

        packages["onnxruntime"] = onnxruntime.__version__
    except ImportError:  # pragma: no cover - onnxruntime is a required dependency
        pass
    try:
        import psutil

        packages["psutil"] = psutil.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        import numpy

        packages["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover
        pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "variables": {
            name: value
            for name, value in sorted(os.environ.items())
            if name.startswith(("OMP_", "MKL_", "DNNL_", "ONEDNN_", "MALLOC_", "KMP_"))
            or name in ("LD_PRELOAD", "THP_MEM_ALLOC_ENABLE", "GLIBC_TUNABLES")
        },
    }


def run_id_for(config: RunConfig, output_dir: Path | None = None) -> str:
    """Build a filesystem-safe run ID, adding a suffix if the name already exists."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = f"run-{timestamp}-{config.backend}-{config.model}"
    if output_dir is None:
        return base
    candidate = base
    counter = 2
    while (output_dir / f"{candidate}.json").exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def save_result(result: RunResult, output_dir: Path) -> Path:
    """Persist a run result inside ``output_dir`` and return the written path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not result.run_id:
        result.run_id = run_id_for(
            RunConfig(
                model=result.model,
                backend=result.backend,
                batch_size=int(result.config.get("batch_size", 1)),
                iterations=int(result.config.get("iterations", 1)),
                warmup=int(result.config.get("warmup", 0)),
                threads=int(result.config.get("threads", 0)),
                output_dir=output_dir,
                seed=int(result.config.get("seed", 42)),
            ),
            output_dir,
        )
    return result.save(output_dir / f"{result.run_id}.json")


def profile_run(config: RunConfig) -> RunResult:
    """Run one backend and combine its timings with what the kernel recorded."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    window = MeasurementWindow()
    result = profile_backend(config, window)
    result.run_id = run_id_for(config, output_dir)
    result.config = config.to_dict()
    result.environment = collect_environment()
    result.system = collect_sysinfo()
    result.snapshot = window.snapshot.diff()
    result.time_series = window.samples
    result.time_series_summary = summarize_samples(window.samples)
    result.perf = window.perf.result.to_dict()
    busy = (result.time_series_summary.get("process_cpu_mean_percent") or 0) / 100
    threads = config.effective_threads()
    if busy > 1.2 * threads:
        result.warnings.append(
            f"the process kept {busy:.1f} cores busy with {threads} threads requested; "
            "set OMP_NUM_THREADS before Python starts"
        )
    return result
