"""Task-level profiling helpers: wrap reasoning/context-heavy work and
measure the VRAM it consumes, with alerts before an OOM crash."""

from __future__ import annotations

import functools
import time
from typing import Callable, Optional, TypeVar

from .monitor import Callback, MemoryMonitor
from .report import MemoryReport
from .samplers import Sampler

F = TypeVar("F", bound=Callable)


class TaskProfile(MemoryMonitor):
    """A monitor scoped to a single task, with a result attached."""

    def __init__(self, name: str = "task", **kwargs) -> None:
        super().__init__(**kwargs)
        self.name = name

    def report(self) -> MemoryReport:
        rep = super().report()
        return rep


def profile_task(
    name: str = "task",
    sampler: Optional[Sampler] = None,
    backend: str = "auto",
    on_alert: Optional[Callback] = None,
    **monitor_kwargs,
):
    """Context manager that monitors VRAM while a block of work runs.

    Usage::

        with profile_task("long-reasoning", on_alert=free_cache) as prof:
            run_model(context)
        print(prof.report().format())
    """

    class _TaskContext:
        def __enter__(self) -> TaskProfile:
            self.prof = TaskProfile(
                name=name,
                sampler=sampler,
                backend=backend,
                on_alert=on_alert,
                **monitor_kwargs,
            )
            self.prof.start()
            return self.prof

        def __exit__(self, *exc_info) -> None:
            self.prof.stop()

    return _TaskContext()


def profiled(
    name: Optional[str] = None,
    sampler: Optional[Sampler] = None,
    backend: str = "auto",
    on_alert: Optional[Callback] = None,
    **monitor_kwargs,
) -> Callable[[F], F]:
    """Decorator form of :func:`profile_task`.

    The wrapped function gains a ``.last_report`` attribute with the
    :class:`MemoryReport` from its most recent call.
    """

    def decorator(func: F) -> F:
        task_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.monotonic()
            with profile_task(
                task_name,
                sampler=sampler,
                backend=backend,
                on_alert=on_alert,
                **monitor_kwargs,
            ) as prof:
                try:
                    return func(*args, **kwargs)
                finally:
                    elapsed = time.monotonic() - start
                    wrapper.last_report = prof.report()
                    wrapper.last_report.duration_sec = elapsed

        wrapper.last_report = None
        return wrapper  # type: ignore[return-value]

    return decorator
