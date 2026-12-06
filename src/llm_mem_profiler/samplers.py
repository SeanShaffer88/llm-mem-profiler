"""VRAM sampling backends.

Each sampler produces :class:`VRAMSample` readings. Real backends (NVML,
PyTorch CUDA) are used when their dependencies and hardware are present;
otherwise :class:`MockSampler` provides a deterministic simulation that is
useful for demos and tests.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

MIB = 1024 * 1024
GIB = 1024 * MIB


class SamplerUnavailableError(RuntimeError):
    """Raised when a requested sampler backend cannot be initialised."""


@dataclass(frozen=True)
class VRAMSample:
    """A single point-in-time VRAM reading."""

    timestamp: float
    used_bytes: int
    total_bytes: int

    @property
    def free_bytes(self) -> int:
        return max(0, self.total_bytes - self.used_bytes)

    @property
    def used_fraction(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return self.used_bytes / self.total_bytes


@runtime_checkable
class Sampler(Protocol):
    name: str

    def sample(self) -> VRAMSample: ...

    def close(self) -> None: ...


class NVMLSampler:
    """Samples VRAM via NVIDIA's NVML library (pynvml)."""

    name = "nvml"

    def __init__(self, device_index: int = 0) -> None:
        try:
            import pynvml
        except ImportError as exc:
            raise SamplerUnavailableError(
                "pynvml is not installed; install with 'pip install pynvml'"
            ) from exc
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._pynvml = pynvml
        except Exception as exc:
            raise SamplerUnavailableError(f"NVML initialisation failed: {exc}") from exc
        self.device_index = device_index

    def sample(self) -> VRAMSample:
        info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
        return VRAMSample(
            timestamp=time.time(),
            used_bytes=int(info.used),
            total_bytes=int(info.total),
        )

    def close(self) -> None:
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass


class TorchCUDASampler:
    """Samples VRAM via torch.cuda (allocated + reserved memory)."""

    name = "torch"

    def __init__(self, device_index: int = 0) -> None:
        try:
            import torch
        except ImportError as exc:
            raise SamplerUnavailableError(
                "torch is not installed; install with 'pip install torch'"
            ) from exc
        if not torch.cuda.is_available():
            raise SamplerUnavailableError("CUDA is not available to torch")
        self._torch = torch
        self.device_index = device_index

    def sample(self) -> VRAMSample:
        torch = self._torch
        device = torch.device(f"cuda:{self.device_index}")
        free, total = torch.cuda.mem_get_info(device)
        return VRAMSample(
            timestamp=time.time(),
            used_bytes=int(total - free),
            total_bytes=int(total),
        )

    def close(self) -> None:
        return None


class MockSampler:
    """Deterministic simulated VRAM sampler (no GPU required).

    Usage grows linearly at ``growth_bytes_per_sec`` from ``base_bytes`` and
    is capped at ``total_bytes``. A small optional noise term makes output
    realistic without affecting test determinism when ``noise`` is 0.
    """

    name = "mock"

    def __init__(
        self,
        total_bytes: int = 24 * GIB,
        base_bytes: int = 4 * GIB,
        growth_bytes_per_sec: float = 0.0,
        noise: float = 0.0,
        seed: Optional[int] = 0,
    ) -> None:
        if total_bytes <= 0:
            raise ValueError("total_bytes must be positive")
        self.total_bytes = int(total_bytes)
        self.base_bytes = min(int(base_bytes), self.total_bytes)
        self.growth_bytes_per_sec = float(growth_bytes_per_sec)
        self.noise = float(noise)
        self._rng = random.Random(seed)
        self._start = time.monotonic()

    def sample(self) -> VRAMSample:
        elapsed = time.monotonic() - self._start
        used = self.base_bytes + self.growth_bytes_per_sec * elapsed
        if self.noise:
            used += self._rng.uniform(-self.noise, self.noise)
        used = max(0, min(self.total_bytes, int(used)))
        return VRAMSample(
            timestamp=time.time(),
            used_bytes=used,
            total_bytes=self.total_bytes,
        )

    def close(self) -> None:
        return None


def available_backends() -> list[str]:
    """Return the names of backends that can be initialised right now."""
    names = ["mock"]
    try:
        NVMLSampler()
        names.append("nvml")
    except SamplerUnavailableError:
        pass
    try:
        TorchCUDASampler()
        names.append("torch")
    except SamplerUnavailableError:
        pass
    return names


def get_sampler(backend: str = "auto", device_index: int = 0) -> Sampler:
    """Create a sampler for ``backend`` ('auto', 'nvml', 'torch' or 'mock')."""
    if backend == "auto":
        for candidate in ("nvml", "torch"):
            try:
                return get_sampler(candidate, device_index=device_index)
            except SamplerUnavailableError:
                continue
        return MockSampler()
    if backend == "nvml":
        return NVMLSampler(device_index=device_index)
    if backend == "torch":
        return TorchCUDASampler(device_index=device_index)
    if backend == "mock":
        return MockSampler()
    raise ValueError(f"unknown backend: {backend!r}")


def format_bytes(nbytes: float) -> str:
    """Human-readable byte size, e.g. ``12.4 GiB``."""
    if not math.isfinite(nbytes):
        return "n/a"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(nbytes) < 1024 or unit == "TiB":
            return f"{nbytes:.1f} {unit}" if unit != "B" else f"{int(nbytes)} B"
        nbytes /= 1024
    return f"{nbytes:.1f} TiB"
