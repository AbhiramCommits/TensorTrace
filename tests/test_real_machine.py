"""The parsers against files copied from a GitHub ubuntu-24.04-arm machine."""

from __future__ import annotations

import pytest

from tensortrace.system.procfs import (
    cpu_has_bf16,
    parse_cpuinfo,
    parse_meminfo,
    parse_proc_stat,
    parse_proc_status,
)
from tensortrace.system.sysfs import cache_topology, numa_topology


@pytest.fixture
def machine(fixtures_dir):
    return fixtures_dir / "neoverse_v3"


def test_procfs(machine) -> None:
    stat = parse_proc_stat((machine / "stat").read_text())
    assert set(stat) == {"cpu", "cpu0", "cpu1", "cpu2", "cpu3"}
    assert parse_meminfo((machine / "meminfo").read_text())["MemTotal"] == 16324084
    status = parse_proc_status((machine / "status").read_text())
    assert status["VmRSS_kb"] > 0 and status["Threads"] == 1


def test_bf16_is_read_from_the_cpu_features(machine) -> None:
    info = parse_cpuinfo((machine / "cpuinfo").read_text())
    assert cpu_has_bf16(info)
    assert not cpu_has_bf16({"Features": "fp asimd svebf16"})
    assert not cpu_has_bf16({"flags": "avx512f"})


def test_sysfs(machine) -> None:
    numa = numa_topology(machine / "sysfs/node")
    assert numa["nodes"]["node0"]["cpus"] == [0, 1, 2, 3]
    assert numa["nodes"]["node0"]["distance"] == [10]
    caches = cache_topology(machine / "sysfs/cpu")["caches"]
    first = {(c["level"], c["type"]): c["size_bytes"] for c in caches if 0 in c["shared_cpus"]}
    assert first[(1, "Data")] == 64 * 1024
    assert first[(2, "Unified")] == 3 * 1024 * 1024
    assert not any(c["missing_fields"] for c in caches)
