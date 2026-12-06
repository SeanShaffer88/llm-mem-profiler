"""Command-line interface for the LLM memory profiler.

Examples
--------
Watch real VRAM usage live::

    llm-mem-profiler watch --backend auto --interval 0.5

Run a simulated context-heavy task to see alerts and OOM prediction::

    llm-mem-profiler demo --growth 200 --duration 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional

from .exporter import MetricsExporter
from .monitor import Alert, MemoryMonitor
from .report import format_live_line
from .samplers import GIB, MIB, MockSampler, available_backends, format_bytes, get_sampler


def _add_monitor_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--backend",
        choices=["auto", "nvml", "torch", "mock"],
        default="auto",
        help="VRAM sampling backend (default: auto-detect, fall back to mock)",
    )
    p.add_argument("--device", type=int, default=0, help="GPU device index")
    p.add_argument("--interval", type=float, default=0.5, help="seconds between samples")
    p.add_argument(
        "--warn", type=float, default=0.80, help="warning threshold (fraction of VRAM)"
    )
    p.add_argument(
        "--critical", type=float, default=0.92, help="critical threshold (fraction of VRAM)"
    )
    p.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = run until Ctrl+C)")
    p.add_argument("--json", action="store_true", help="emit one JSON object per sample")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-mem-profiler",
        description=(
            "Monitor real-time VRAM usage during complex reasoning or "
            "context-heavy tasks to prevent out-of-memory crashes."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    backends_p = sub.add_parser("backends", help="list VRAM backends available on this machine")
    backends_p.set_defaults(func=_cmd_backends)

    watch_p = sub.add_parser("watch", help="watch VRAM usage in real time")
    _add_monitor_args(watch_p)
    watch_p.set_defaults(func=_cmd_watch)

    demo_p = sub.add_parser("demo", help="run a simulated context-heavy task (no GPU needed)")
    _add_monitor_args(demo_p)
    demo_p.add_argument("--total-gib", type=float, default=24.0, help="simulated VRAM size in GiB")
    demo_p.add_argument("--base-gib", type=float, default=4.0, help="simulated starting usage in GiB")
    demo_p.add_argument(
        "--growth",
        type=float,
        default=0.0,
        help="simulated growth in MiB per second (e.g. 200)",
    )
    demo_p.set_defaults(func=_cmd_demo)

    export_p = sub.add_parser(
        "export", help="serve Prometheus metrics over HTTP for Grafana/Prometheus"
    )
    _add_monitor_args(export_p)
    export_p.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address — keep 127.0.0.1 (loopback) unless intentionally exposing metrics",
    )
    export_p.add_argument("--port", type=int, default=8000, help="bind port (0 = ephemeral)")
    export_p.set_defaults(func=_cmd_export)
    return parser


def _cmd_backends(args: argparse.Namespace) -> int:
    for name in available_backends():
        print(name)
    return 0


def _emit_sample(args: argparse.Namespace, sample) -> None:
    if args.json:
        print(
            json.dumps(
                {
                    "ts": sample.timestamp,
                    "used_bytes": sample.used_bytes,
                    "total_bytes": sample.total_bytes,
                    "used_fraction": round(sample.used_fraction, 4),
                }
            ),
            flush=True,
        )
    else:
        print(format_live_line(sample), flush=True)


def _emit_alert(alert: Alert, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                {
                    "alert": alert.level,
                    "fraction": round(alert.fraction, 4),
                    "used_bytes": alert.sample.used_bytes,
                }
            ),
            flush=True,
        )
    else:
        marker = "CRITICAL" if alert.level == "critical" else "WARNING"
        print(
            f"*** {marker}: VRAM at {alert.fraction:.1%} "
            f"({format_bytes(alert.sample.used_bytes)} / "
            f"{format_bytes(alert.sample.total_bytes)}) — consider freeing memory "
            f"or truncating context ***",
            file=sys.stderr,
            flush=True,
        )


def _cmd_watch(args: argparse.Namespace) -> int:
    monitor = MemoryMonitor(
        backend=args.backend,
        device_index=args.device,
        interval=args.interval,
        warn_threshold=args.warn,
        critical_threshold=args.critical,
        on_alert=lambda a: _emit_alert(a, args.json),
    )
    if not args.json:
        print(f"backend: {monitor.backend_name} | interval: {args.interval}s | Ctrl+C to stop", flush=True)
    with monitor:
        deadline = time.monotonic() + args.duration if args.duration > 0 else None
        try:
            while True:
                sample = monitor.sample_now()
                _emit_sample(args, sample)
                eta = monitor.estimate_seconds_to_limit()
                if not args.json and eta is not None and args.duration == 0:
                    print(f"    est. time to OOM: {eta:.1f} s", flush=True)
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(max(0.0, args.interval - 0.01))
        except KeyboardInterrupt:
            pass
    if not args.json:
        print("\n--- session summary ---")
        print(monitor.report().format())
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    growth = args.growth * MIB
    sampler = MockSampler(
        total_bytes=int(args.total_gib * GIB),
        base_bytes=int(args.base_gib * GIB),
        growth_bytes_per_sec=growth,
        noise=0.5 * MIB,
    )
    monitor = MemoryMonitor(
        sampler=sampler,
        interval=args.interval,
        warn_threshold=args.warn,
        critical_threshold=args.critical,
        on_alert=lambda a: _emit_alert(a, args.json),
    )
    if not args.json:
        print(
            f"demo: {format_bytes(sampler.total_bytes)} simulated VRAM, "
            f"growing {format_bytes(growth)}/s — Ctrl+C to stop",
            flush=True,
        )
    with monitor:
        deadline = time.monotonic() + args.duration if args.duration > 0 else None
        try:
            while True:
                sample = monitor.sample_now()
                _emit_sample(args, sample)
                eta = monitor.estimate_seconds_to_limit()
                if not args.json and eta is not None:
                    print(f"    est. time to OOM: {eta:.1f} s", flush=True)
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(max(0.0, args.interval - 0.01))
        except KeyboardInterrupt:
            pass
    if not args.json:
        print("\n--- session summary ---")
        print(monitor.report().format())
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    monitor = MemoryMonitor(
        backend=args.backend,
        device_index=args.device,
        interval=args.interval,
        warn_threshold=args.warn,
        critical_threshold=args.critical,
        on_alert=lambda a: _emit_alert(a, args.json),
    )
    exporter = MetricsExporter(monitor, host=args.host, port=args.port)
    with exporter:
        print(f"serving Prometheus metrics at {exporter.url} (Ctrl+C to stop)", flush=True)
        deadline = time.monotonic() + args.duration if args.duration > 0 else None
        try:
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
    if monitor.history:
        print(monitor.report().format())
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
