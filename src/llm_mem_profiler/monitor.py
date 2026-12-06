"""Real-time VRAM monitor with threshold alerts and OOM prediction."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional

from .report import MemoryReport, build_report, estimate_seconds_to_limit
from .samplers import Sampler, VRAMSample, get_sampler


@dataclass
class Alert:
    """A threshold-crossing event emitted by the monitor."""

    level: str  # "warning" or "critical"
    fraction: float
    sample: VRAMSample


Callback = Callable[[Alert], None]


@dataclass
class MemoryMonitor:
    """Samples VRAM in a background thread and reacts to thresholds.

    Parameters
    ----------
    sampler:
        A :class:`~llm_mem_profiler.samplers.Sampler` instance. When ``None``,
        one is created via :func:`get_sampler` with ``backend``.
    interval:
        Seconds between samples.
    warn_threshold / critical_threshold:
        Fractions of total VRAM (0..1) at which alerts fire.
    history_size:
        Maximum number of retained samples (ring buffer).
    on_alert:
        Optional callback invoked with every :class:`Alert`. Register a
        handler here to free memory (e.g. empty CUDA cache, truncate context)
        before an out-of-memory crash.
    """

    sampler: Optional[Sampler] = None
    backend: str = "auto"
    device_index: int = 0
    interval: float = 0.5
    warn_threshold: float = 0.80
    critical_threshold: float = 0.92
    history_size: int = 2000
    on_alert: Optional[Callback] = None
    limit_fraction: float = 1.0
    _owns_sampler: bool = field(default=False, repr=False)
    _history: Deque[VRAMSample] = field(default_factory=lambda: deque(maxlen=2000), repr=False)
    _alerts: Deque[Alert] = field(default_factory=lambda: deque(maxlen=500), repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.warn_threshold < self.critical_threshold <= 1.0:
            raise ValueError(
                "thresholds must satisfy 0 < warn_threshold < critical_threshold <= 1.0"
            )
        if self.interval <= 0:
            raise ValueError("interval must be positive")
        self._history = deque(maxlen=self.history_size)
        if self.sampler is None:
            self.sampler = get_sampler(self.backend, device_index=self.device_index)
            self._owns_sampler = True

    @property
    def backend_name(self) -> str:
        return getattr(self.sampler, "name", "unknown")

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def sample_now(self) -> VRAMSample:
        """Take a single sample, record it, and check thresholds."""
        sample = self.sampler.sample()
        with self._lock:
            self._history.append(sample)
        self._check_thresholds(sample)
        return sample

    def _check_thresholds(self, sample: VRAMSample) -> None:
        frac = sample.used_fraction
        if frac >= self.critical_threshold:
            level = "critical"
        elif frac >= self.warn_threshold:
            level = "warning"
        else:
            return
        alert = Alert(level=level, fraction=frac, sample=sample)
        with self._lock:
            self._alerts.append(alert)
        if self.on_alert is not None:
            self.on_alert(alert)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sample_now()
            except Exception:
                pass
            self._stop_event.wait(self.interval)

    def start(self) -> "MemoryMonitor":
        if self.is_running:
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="llm-mem-profiler", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        if self._owns_sampler and self.sampler is not None:
            self.sampler.close()

    def __enter__(self) -> "MemoryMonitor":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    @property
    def latest(self) -> Optional[VRAMSample]:
        with self._lock:
            return self._history[-1] if self._history else None

    @property
    def history(self) -> list[VRAMSample]:
        with self._lock:
            return list(self._history)

    @property
    def alerts(self) -> list[Alert]:
        with self._lock:
            return list(self._alerts)

    def estimate_seconds_to_limit(self, limit_fraction: Optional[float] = None) -> Optional[float]:
        """Seconds until VRAM reaches the limit, based on the recent trend."""
        return estimate_seconds_to_limit(
            self.history, limit_fraction or self.limit_fraction
        )

    def report(self) -> MemoryReport:
        """Aggregate report over everything sampled so far."""
        return build_report(self.backend_name, self.history, self.limit_fraction)
