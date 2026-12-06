"""llm-mem-profiler: real-time VRAM monitoring to prevent OOM crashes.

Monitors VRAM usage during complex reasoning or context-heavy local model
runs, alerts when usage crosses configurable thresholds, predicts time to
out-of-memory from the usage trend, and exposes hooks to free memory before
a crash occurs.
"""

from .exporter import MetricsExporter
from .metrics import render_metrics
from .monitor import Alert, MemoryMonitor
from .profiler import TaskProfile, profiled, profile_task
from .report import MemoryReport, build_report, estimate_seconds_to_limit
from .samplers import (
    MIB,
    GIB,
    MockSampler,
    NVMLSampler,
    Sampler,
    SamplerUnavailableError,
    TorchCUDASampler,
    VRAMSample,
    available_backends,
    format_bytes,
    get_sampler,
)

__version__ = "1.0.0"

__all__ = [
    "Alert",
    "MemoryMonitor",
    "MemoryReport",
    "MetricsExporter",
    "MockSampler",
    "NVMLSampler",
    "Sampler",
    "SamplerUnavailableError",
    "TaskProfile",
    "TorchCUDASampler",
    "VRAMSample",
    "available_backends",
    "build_report",
    "estimate_seconds_to_limit",
    "format_bytes",
    "get_sampler",
    "profiled",
    "profile_task",
    "render_metrics",
    "MIB",
    "GIB",
    "__version__",
]
