"""Tests for perf CSV parsing and graceful perf degradation."""

from __future__ import annotations

import threading
import time

import pytest

import tensortrace.system.perf as perf_module
from tensortrace.system.perf import (
    PerfResult,
    PerfWindow,
    parse_perf_stat_csv,
    perf_available,
    perf_unavailable_reason,
)


def test_parse_perf_csv_mixed_supported_and_unsupported(fixtures_dir) -> None:
    counters = parse_perf_stat_csv((fixtures_dir / "perf_stat.csv").read_text())
    assert counters["cycles"] == (None, "<not supported>", None)
    assert counters["instructions"] == (None, "<not supported>", None)
    assert counters["cache-references"] == (None, "<not supported>", None)
    assert counters["cache-misses"] == (None, "<not supported>", None)
    assert counters["page-faults"] == (725.0, "", 100.0)
    assert counters["context-switches"] == (31.0, "", 100.0)
    assert len(counters) == 6


def test_parse_perf_csv_not_counted_and_summary_rows() -> None:
    text = (
        "seconds time elapsed,0.123,,\n"
        "<not counted>,,task-clock,0,0.00,,\n"
        "1234,,cycles,100,99.50,,\n"
        "# comment\n"
        "malformed\n"
    )
    counters = parse_perf_stat_csv(text)
    assert counters == {
        "task-clock": (None, "<not counted>", None),
        "cycles": (1234.0, "", 99.5),
    }


def test_parse_perf_csv_empty() -> None:
    assert parse_perf_stat_csv("") == {}


def test_perf_result_to_dict_shape() -> None:
    result = PerfResult(
        available=True,
        counters={"cycles": (100.0, "", 99.0)},
        command=["perf", "stat"],
        returncode=0,
        raw="raw text",
    )
    payload = result.to_dict()
    assert payload["available"] is True
    assert payload["counters"]["cycles"] == {"value": 100.0, "unit": "", "run_pct": 99.0}
    assert payload["command"] == ["perf", "stat"]


def test_window_without_perf_reports_the_reason(monkeypatch) -> None:
    monkeypatch.setattr(perf_module, "perf_available", lambda: False)
    monkeypatch.setattr(perf_module, "perf_unavailable_reason", lambda: "no perf here")
    window = PerfWindow()
    window.attach()
    window.start()
    window.stop()
    result = window.close()
    assert result.available is False
    assert result.reason == "no perf here"
    assert result.counters == {}


def test_parse_output_of_perf_7(fixtures_dir) -> None:
    counters = parse_perf_stat_csv((fixtures_dir / "perf_stat_neoverse_n2.csv").read_text())
    assert counters["cycles"] == (225262423.0, "", 100.0)
    assert counters["task-clock"] == (66.66, "msec", 100.0)
    assert counters["LLC-load-misses"] == (None, "<not supported>", None)
    assert len(counters) == 8


def test_event_modifiers_are_dropped() -> None:
    """With perf_event_paranoid=2 perf counts user space only and says so in the name."""
    counters = parse_perf_stat_csv(
        "12,,cycles:u,100,100.00,,\n<not counted>,,instructions:uP,0,0,,"
    )
    assert counters == {
        "cycles": (12.0, "", 100.0),
        "instructions": (None, "<not counted>", None),
    }


@pytest.mark.skipif(not perf_available(), reason="needs perf")
def test_window_counts_only_what_runs_inside() -> None:
    """Work before start and after stop is not counted, work in other threads is."""

    def spin(seconds: float) -> None:
        end = time.thread_time() + seconds
        while time.thread_time() < end:
            pass

    window = PerfWindow(events=("task-clock",))
    window.attach()
    assert window.result.reason == "not started"
    spin(0.5)
    window.start()
    spin(0.2)
    thread = threading.Thread(target=spin, args=(0.2,))
    thread.start()
    thread.join()
    window.stop()
    spin(0.5)
    result = window.close()
    assert result.available, result.reason
    assert result.counters["task-clock"][0] == pytest.approx(400, rel=0.15)


def test_perf_available_is_boolean_on_this_host() -> None:
    assert isinstance(perf_available(), bool)
    if not perf_available():
        assert isinstance(perf_unavailable_reason(), str)
        assert perf_unavailable_reason()


def test_probe_reports_missing_binary(monkeypatch) -> None:
    perf_module._probe_perf.cache_clear()
    monkeypatch.setattr(perf_module.shutil, "which", lambda _name: None)
    try:
        assert perf_available() is False
        assert "not found" in perf_unavailable_reason()
    finally:
        perf_module._probe_perf.cache_clear()


def test_parse_perf_csv_rejects_bad_numeric_value() -> None:
    counters = parse_perf_stat_csv("not-a-number,,cycles,0,0,,\n")
    assert counters == {}
