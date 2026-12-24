"""Integration tests that execute real inference through the full pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import tensortrace.system.perf as perf_module
from tensortrace.config import RunConfig
from tensortrace.profilers.runner import profile_run
from tensortrace.report.render import render_report

SCHEMA_KEYS = {
    "schema_version",
    "run_id",
    "backend",
    "model",
    "config",
    "environment",
    "layers",
    "op_types",
    "operators",
    "iteration_latencies_ms",
    "latency",
    "snapshot",
    "time_series",
    "time_series_summary",
    "perf",
    "system",
    "warnings",
    "extra",
}


@pytest.mark.slow
def test_profile_run_real_tiny_model(tmp_path: Path) -> None:
    config = RunConfig(
        model="mlp",
        backend="torch",
        batch_size=1,
        iterations=2,
        warmup=1,
        threads=1,
        output_dir=tmp_path,
        seed=42,
    )
    result = profile_run(config)
    payload = result.to_dict()
    assert set(payload) == SCHEMA_KEYS
    assert payload["schema_version"] == 1
    assert payload["backend"] == "torch"
    assert payload["model"] == "mlp"
    assert payload["iteration_latencies_ms"]
    assert payload["latency"]["mean_ms"] > 0
    assert payload["latency"]["count"] == 2
    assert payload["layers"]
    assert isinstance(payload["perf"]["available"], bool)
    assert payload["environment"]["packages"]["torch"]
    assert payload["system"]["cpu"]["model"]
    assert payload["time_series_summary"]["count"] >= 1
    json.dumps(payload)

    saved = result.save(tmp_path / f"{result.run_id}.json")
    assert saved.is_file()
    assert json.loads(saved.read_text())["run_id"] == result.run_id


def test_pipeline_degrades_gracefully_without_perf(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(perf_module, "perf_available", lambda: False)
    monkeypatch.setattr(
        perf_module, "perf_unavailable_reason", lambda: "test: perf disabled"
    )
    config = RunConfig(
        model="mlp",
        backend="torch",
        batch_size=1,
        iterations=1,
        warmup=0,
        threads=1,
        output_dir=tmp_path,
        seed=7,
    )
    result = profile_run(config)
    assert result.perf["available"] is False
    assert result.perf["reason"] == "test: perf disabled"
    assert result.latency["mean_ms"] > 0

    markdown_path, html_path = render_report(result, tmp_path)
    markdown = markdown_path.read_text()
    html = html_path.read_text()
    assert "perf stat unavailable: test: perf disabled" in markdown
    assert "PERF_UNAVAILABLE" in markdown
    assert "PERF_UNAVAILABLE" in html
    assert "unavailable" in html


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["torch", "onnx"])
def test_telemetry_covers_exactly_the_measured_iterations(backend, tmp_path: Path) -> None:
    config = RunConfig(model="resnet18", backend=backend, iterations=8, threads=2,
                       output_dir=tmp_path)
    result = profile_run(config)
    measured = sum(result.iteration_latencies_ms) / 1000
    assert result.snapshot["window_seconds"] == pytest.approx(measured, rel=0.25, abs=0.05)
    # The samples are of the process that runs the model.
    assert result.time_series_summary["process_cpu_mean_percent"] > 60
    if result.perf["available"] and "cycles" in result.perf["counters"]:
        assert result.perf["counters"]["page-faults"]["value"] is not None


@pytest.mark.slow
@pytest.mark.skipif(not Path("/proc/stat").is_file(), reason="needs Linux")
@pytest.mark.parametrize("backend", ["torch", "onnx"])
def test_one_thread_means_one_core(backend, tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "tensortrace.cli", "run", "--backend", backend, "--iters", "20",
         "--threads", "1", "--out", str(tmp_path)],
        check=True, stdout=subprocess.DEVNULL,
    )
    result = json.loads(next(tmp_path.glob("run-*.json")).read_text())
    assert result["time_series_summary"]["process_cpu_mean_percent"] < 115
    assert result["warnings"] == []
