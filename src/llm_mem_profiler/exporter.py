"""HTTP exporter that serves monitor metrics in Prometheus format.

Binds to loopback (``127.0.0.1``) by default so the metrics endpoint is not
exposed beyond the local machine; Prometheus scrapes it from the same host.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .metrics import render_metrics
from .monitor import MemoryMonitor

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def make_handler(monitor: MemoryMonitor):
    class MetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
            path = self.path.split("?", 1)[0]
            if path == "/metrics":
                body = render_metrics(monitor).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPE)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/", "/healthz"):
                body = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b"not found\n"
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return None

    return MetricsHandler


class MetricsExporter:
    """Runs a :class:`MemoryMonitor` and serves its metrics over HTTP.

    Parameters
    ----------
    monitor:
        The monitor to expose. Started/stopped with the exporter.
    host:
        Bind address. Defaults to ``127.0.0.1`` (loopback only).
    port:
        Bind port. ``0`` picks a free ephemeral port (useful in tests).
    """

    def __init__(
        self,
        monitor: MemoryMonitor,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        self.monitor = monitor
        self.host = host
        self._server = ThreadingHTTPServer((host, port), make_handler(monitor))
        self._server.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/metrics"

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> "MetricsExporter":
        if self.is_running:
            return self
        self.monitor.start()
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="llm-mem-profiler-exporter",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.monitor.stop()

    def __enter__(self) -> "MetricsExporter":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()
