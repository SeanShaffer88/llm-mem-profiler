"""Render monitor state in the Prometheus text exposition format (0.0.4).

Stdlib-only so the exporter has no third-party dependencies. The exporter
endpoint is intended to be scraped by a local Prometheus server and should
be bound to loopback (see ``exporter.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .report import _linear_growth_rate, estimate_seconds_to_limit

if TYPE_CHECKING:
    from .monitor import MemoryMonitor

METRIC_PREFIX = "llm_mem_profiler"


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _gauge(name: str, help_text: str, value: float) -> list[str]:
    return [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} gauge",
        f"{name} {value}",
    ]


def render_metrics(monitor: "MemoryMonitor") -> str:
    """Render the monitor's current state as Prometheus exposition text."""
    p = METRIC_PREFIX
    lines: list[str] = [
        f"# HELP {p}_up Whether the llm-mem-profiler exporter is running.",
        f"# TYPE {p}_up gauge",
        f"{p}_up 1",
        f"# HELP {p}_backend_info Build/backend info; value is always 1.",
        f"# TYPE {p}_backend_info gauge",
        f'{p}_backend_info{{backend="{_escape_label(monitor.backend_name)}"}} 1',
        f"# HELP {p}_samples_total Number of VRAM samples collected.",
        f"# TYPE {p}_samples_total counter",
    ]
    history = monitor.history
    lines.append(f"{p}_samples_total {len(history)}")

    counts = {"warning": 0, "critical": 0}
    for alert in monitor.alerts:
        counts[alert.level] = counts.get(alert.level, 0) + 1
    lines += [
        f"# HELP {p}_alerts_total Threshold alerts emitted, by level.",
        f"# TYPE {p}_alerts_total counter",
    ]
    for level in ("warning", "critical"):
        lines.append(f'{p}_alerts_total{{level="{level}"}} {counts[level]}')

    if not history:
        lines.append(f"# HELP {p}_vram_used_bytes VRAM currently in use (no samples yet).")
        return "\n".join(lines) + "\n"

    latest = history[-1]
    lines += _gauge(
        f"{p}_vram_used_bytes", "VRAM currently in use, in bytes.", latest.used_bytes
    )
    lines += _gauge(
        f"{p}_vram_total_bytes", "Total VRAM on the device, in bytes.", latest.total_bytes
    )
    lines += _gauge(
        f"{p}_vram_free_bytes", "Free VRAM on the device, in bytes.", latest.free_bytes
    )
    lines += _gauge(
        f"{p}_vram_used_fraction", "Fraction of total VRAM in use (0..1).", latest.used_fraction
    )
    lines += _gauge(
        f"{p}_vram_peak_used_bytes",
        "Peak VRAM usage observed this session, in bytes.",
        max(s.used_bytes for s in history),
    )
    lines += _gauge(
        f"{p}_vram_growth_bytes_per_second",
        "Least-squares VRAM growth rate over the session, bytes/sec.",
        _linear_growth_rate(history),
    )
    eta = estimate_seconds_to_limit(history, monitor.limit_fraction)
    if eta is not None:
        lines += _gauge(
            f"{p}_vram_seconds_to_limit",
            "Estimated seconds until VRAM reaches the limit, based on current trend.",
            eta,
        )
    return "\n".join(lines) + "\n"
