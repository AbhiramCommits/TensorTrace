"""``perf stat`` discovery, attachment to this process, and CSV parsing.

The parser is independent of the subprocess wrapper so captured
CSV text can be tested exactly. Missing binaries, restrictive
``perf_event_paranoid`` settings, and unsupported PMU events all degrade to an
explicit ``available``/``reason`` pair instead of an exception.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_EVENTS: tuple[str, ...] = (
    "cycles",
    "instructions",
    "cache-references",
    "cache-misses",
    "page-faults",
    "context-switches",
)

PerfCounter = tuple[float | None, str, float | None]

# perf 6.10 and newer print a sentence instead of a CSV row for these.
_UNSUPPORTED = re.compile(r"^The (\S+) event is not supported")


def _event_name(text: str) -> str:
    """Drop the modifier perf adds to an event, such as ``:u`` when only user space counts."""
    return re.sub(r":[a-zA-Z]+$", "", text.strip())


@dataclass
class PerfResult:
    """Outcome of a ``perf stat`` invocation."""

    available: bool
    reason: str = ""
    counters: dict[str, PerfCounter] = field(default_factory=dict)
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible primitives."""
        return {
            "available": self.available,
            "reason": self.reason,
            "counters": {
                event: {"value": value, "unit": unit, "run_pct": run_pct}
                for event, (value, unit, run_pct) in self.counters.items()
            },
            "command": self.command,
            "returncode": self.returncode,
            "raw": self.raw,
        }


@lru_cache(maxsize=1)
def _probe_perf() -> tuple[bool, str]:
    """Probe once for a usable ``perf`` binary and return ``(available, reason)``."""
    binary = shutil.which("perf")
    if binary is None:
        return False, "perf binary was not found on PATH"
    try:
        version = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if version.returncode != 0:
            detail = (version.stderr or version.stdout).strip().splitlines()
            return False, f"perf --version failed: {detail[-1] if detail else 'unknown error'}"
        # A permission probe catches perf_event_paranoid and container seccomp blocks.
        probe = subprocess.run(
            [binary, "stat", "-x,", "-e", "task-clock", "--", "true"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip().splitlines()
            message = detail[-1] if detail else f"exit {probe.returncode}"
            return (
                False,
                "perf stat is not permitted in this environment "
                f"(check /proc/sys/kernel/perf_event_paranoid): {message}",
            )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"perf probe failed: {exc}"
    return True, ""


def perf_available() -> bool:
    """Return whether ``perf stat`` can be executed successfully on this host."""
    return _probe_perf()[0]


def perf_unavailable_reason() -> str:
    """Return a human-readable reason when perf is unusable (empty otherwise)."""
    return _probe_perf()[1]


def parse_perf_stat_csv(text: str) -> dict[str, PerfCounter]:
    """Parse ``perf stat -x,`` CSV output into ``{event: (value, unit, run_pct)}``.

    Rows marked ``<not supported>`` or ``<not counted>`` become
    ``(None, "<not supported>", None)`` so callers can distinguish "zero" from
    "the PMU cannot count this".
    """
    counters: dict[str, PerfCounter] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        unsupported = _UNSUPPORTED.match(line)
        if unsupported:
            counters[_event_name(unsupported.group(1))] = (None, "<not supported>", None)
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        value_text = parts[0].strip()
        unit = parts[1].strip()
        event = _event_name(parts[2])
        if not event or " " in event:
            # Summary rows such as "seconds time elapsed" are not counters.
            continue
        lowered = value_text.lower()
        if "not supported" in lowered:
            counters[event] = (None, "<not supported>", None)
            continue
        if "not counted" in lowered:
            counters[event] = (None, "<not counted>", None)
            continue
        run_pct: float | None = None
        if len(parts) >= 5 and parts[4].strip():
            try:
                run_pct = float(parts[4].strip())
            except ValueError:
                run_pct = None
        try:
            value = float(value_text.replace(",", ""))
        except ValueError:
            continue
        counters[event] = (value, unit, run_pct)
    return counters


class PerfWindow:
    """Counts this process, all its threads included, between ``start`` and ``stop``.

    ``perf stat`` attaches to the process with counting switched off. Start and stop
    are commands on a pipe that perf acknowledges, so its own startup is not counted.
    """

    def __init__(self, events: tuple[str, ...] | list[str] = DEFAULT_EVENTS) -> None:
        self.events = tuple(events)
        self.result = PerfResult(available=False, reason="not started")
        self._child: subprocess.Popen[bytes] | None = None

    def attach(self) -> None:
        """Start perf. Call this after the worker threads exist."""
        if not perf_available():
            self.result = PerfResult(available=False, reason=perf_unavailable_reason())
            return
        control_read, self._control = os.pipe()
        self._ack, ack_write = os.pipe()
        handle, name = tempfile.mkstemp(prefix="tensortrace-perf-")
        os.close(handle)
        self._output = Path(name)
        self._command = [
            shutil.which("perf") or "perf",
            "stat",
            "-x,",
            "-D",
            "-1",
            f"--control=fd:{control_read},{ack_write}",
            "-o",
            name,
            "-e",
            ",".join(self.events),
            "-p",
            str(os.getpid()),
        ]
        self._child = subprocess.Popen(
            self._command,
            pass_fds=(control_read, ack_write),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(control_read)
        os.close(ack_write)
        if not self._send("ping"):
            self._finish()
            detail = self.result.raw.strip().splitlines()
            self.result = PerfResult(
                available=False,
                reason=f"perf could not attach: {detail[-1] if detail else 'no message'}",
                command=self._command,
                returncode=self.result.returncode,
            )

    def _send(self, command: str) -> bool:
        """Send one command and wait for perf to confirm it."""
        try:
            os.write(self._control, f"{command}\n".encode())
            return b"ack" in os.read(self._ack, 16)  # empty when perf has exited
        except OSError:
            return False

    def start(self) -> None:
        """Begin counting."""
        if self._child is not None:
            self._send("enable")

    def stop(self) -> None:
        """Stop counting; :meth:`close` reads the result."""
        if self._child is not None:
            self._send("disable")

    def _finish(self) -> None:
        """End perf and parse what it wrote."""
        assert self._child is not None
        if self._child.poll() is None:
            self._child.send_signal(signal.SIGINT)
        try:
            self._child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._child.kill()
            self._child.wait()
        os.close(self._control)
        os.close(self._ack)
        raw = self._output.read_text(encoding="utf-8", errors="replace")
        self._output.unlink()
        counters = parse_perf_stat_csv(raw)
        counted = any(value is not None for value, _, _ in counters.values())
        self.result = PerfResult(
            available=counted,
            reason="" if counted else "perf counted none of the events",
            counters=counters,
            command=self._command,
            returncode=self._child.returncode,
            raw=raw,
        )
        self._child = None

    def close(self) -> PerfResult:
        """End perf if it runs and return the counters."""
        if self._child is not None:
            self._finish()
        return self.result
