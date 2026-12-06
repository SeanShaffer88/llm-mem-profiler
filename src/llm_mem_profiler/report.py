"""Aggregate statistics computed from a series of VRAM samples."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .samplers import VRAMSample, format_bytes


@dataclass
class MemoryReport:
    """Summary of a monitored session."""

    backend: str
    sample_count: int
    duration_sec: float
    total_bytes: int
    current_used_bytes: int
    peak_used_bytes: int
    mean_used_bytes: float
    growth_bytes_per_sec: float
    seconds_to_limit: Optional[float] = field(default=None)

    @property
    def peak_fraction(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return self.peak_used_bytes / self.total_bytes

    @property
    def current_fraction(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return self.current_used_bytes / self.total_bytes

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "sample_count": self.sample_count,
            "duration_sec": round(self.duration_sec, 3),
            "total_bytes": self.total_bytes,
            "current_used_bytes": self.current_used_bytes,
            "peak_used_bytes": self.peak_used_bytes,
            "mean_used_bytes": round(self.mean_used_bytes, 1),
            "growth_bytes_per_sec": round(self.growth_bytes_per_sec, 1),
            "peak_fraction": round(self.peak_fraction, 4),
            "current_fraction": round(self.current_fraction, 4),
            "seconds_to_limit": (
                None if self.seconds_to_limit is None else round(self.seconds_to_limit, 2)
            ),
        }

    def format(self) -> str:
        eta = (
            "n/a (not growing)"
            if self.seconds_to_limit is None
            else f"{self.seconds_to_limit:.1f} s"
        )
        return (
            f"backend            : {self.backend}\n"
            f"samples            : {self.sample_count} over {self.duration_sec:.1f} s\n"
            f"VRAM total         : {format_bytes(self.total_bytes)}\n"
            f"VRAM current       : {format_bytes(self.current_used_bytes)} "
            f"({self.current_fraction:.1%})\n"
            f"VRAM peak          : {format_bytes(self.peak_used_bytes)} "
            f"({self.peak_fraction:.1%})\n"
            f"VRAM mean          : {format_bytes(self.mean_used_bytes)}\n"
            f"growth rate        : {format_bytes(self.growth_bytes_per_sec)}/s\n"
            f"est. time to limit : {eta}"
        )


def _linear_growth_rate(samples: list[VRAMSample]) -> float:
    """Least-squares slope of used_bytes vs. time (bytes/sec)."""
    n = len(samples)
    if n < 2:
        return 0.0
    t0 = samples[0].timestamp
    xs = [s.timestamp - t0 for s in samples]
    ys = [float(s.used_bytes) for s in samples]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom


def estimate_seconds_to_limit(
    samples: list[VRAMSample], limit_fraction: float = 1.0
) -> Optional[float]:
    """Estimate seconds until usage reaches ``limit_fraction`` of total.

    Returns ``None`` when usage is not growing or already at/above the limit.
    """
    if len(samples) < 2 or samples[-1].total_bytes <= 0:
        return None
    rate = _linear_growth_rate(samples)
    current = samples[-1].used_bytes
    limit = limit_fraction * samples[-1].total_bytes
    if current >= limit:
        return 0.0
    if rate <= 0:
        return None
    return (limit - current) / rate


def build_report(
    backend: str,
    samples: list[VRAMSample],
    limit_fraction: float = 1.0,
) -> MemoryReport:
    if not samples:
        raise ValueError("cannot build a report from zero samples")
    used = [s.used_bytes for s in samples]
    duration = samples[-1].timestamp - samples[0].timestamp
    return MemoryReport(
        backend=backend,
        sample_count=len(samples),
        duration_sec=duration,
        total_bytes=samples[-1].total_bytes,
        current_used_bytes=used[-1],
        peak_used_bytes=max(used),
        mean_used_bytes=sum(used) / len(used),
        growth_bytes_per_sec=_linear_growth_rate(samples),
        seconds_to_limit=estimate_seconds_to_limit(samples, limit_fraction),
    )


def format_live_line(sample: VRAMSample) -> str:
    return (
        f"[{time.strftime('%H:%M:%S')}] VRAM {format_bytes(sample.used_bytes)}"
        f" / {format_bytes(sample.total_bytes)} ({sample.used_fraction:.1%})"
    )


__all__ = [
    "MemoryReport",
    "build_report",
    "estimate_seconds_to_limit",
    "format_live_line",
]
