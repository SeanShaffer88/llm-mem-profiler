import json
import time
import urllib.error
import urllib.request

import pytest

from llm_mem_profiler.cli import main
from llm_mem_profiler.exporter import MetricsExporter
from llm_mem_profiler.metrics import render_metrics
from llm_mem_profiler.monitor import MemoryMonitor
from llm_mem_profiler.samplers import GIB, MIB, MockSampler


def make_monitor(**kwargs):
    defaults = dict(
        sampler=MockSampler(total_bytes=8 * GIB, base_bytes=2 * GIB,
                            growth_bytes_per_sec=10 * MIB),
        interval=0.01,
        warn_threshold=0.8,
        critical_threshold=0.9,
    )
    defaults.update(kwargs)
    return MemoryMonitor(**defaults)


def test_render_metrics_contains_core_gauges():
    mon = make_monitor()
    for _ in range(4):
        mon.sample_now()
    text = render_metrics(mon)
    assert "llm_mem_profiler_up 1" in text
    assert 'llm_mem_profiler_backend_info{backend="mock"} 1' in text
    assert "llm_mem_profiler_samples_total 4" in text
    assert "llm_mem_profiler_vram_used_bytes" in text
    assert "llm_mem_profiler_vram_total_bytes 8589934592" in text
    assert "llm_mem_profiler_vram_used_fraction" in text
    assert "llm_mem_profiler_vram_growth_bytes_per_second" in text
    assert "llm_mem_profiler_vram_seconds_to_limit" in text
    assert "# TYPE llm_mem_profiler_vram_used_bytes gauge" in text


def test_render_metrics_counts_alerts_by_level():
    alerts = []
    total = 1024 * MIB
    mon = make_monitor(
        sampler=MockSampler(total_bytes=total, base_bytes=int(0.95 * total)),
        on_alert=alerts.append,
    )
    mon.sample_now()
    mon.sampler.base_bytes = int(0.85 * total)
    mon.sample_now()
    text = render_metrics(mon)
    assert 'llm_mem_profiler_alerts_total{level="critical"} 1' in text
    assert 'llm_mem_profiler_alerts_total{level="warning"} 1' in text


def test_render_metrics_without_samples():
    mon = make_monitor()
    text = render_metrics(mon)
    assert "llm_mem_profiler_up 1" in text
    assert "llm_mem_profiler_samples_total 0" in text
    assert "llm_mem_profiler_vram_used_fraction" not in text


def test_exporter_serves_metrics_over_loopback():
    mon = make_monitor()
    with MetricsExporter(mon, host="127.0.0.1", port=0) as exporter:
        time.sleep(0.05)
        assert exporter.is_running
        url = f"http://127.0.0.1:{exporter.port}/metrics"
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            assert "version=0.0.4" in resp.headers["Content-Type"]
            body = resp.read().decode()
        assert "llm_mem_profiler_vram_used_bytes" in body
        with urllib.request.urlopen(
            f"http://127.0.0.1:{exporter.port}/healthz", timeout=5
        ) as resp:
            assert resp.status == 200
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{exporter.port}/nope", timeout=5)
        assert exc.value.code == 404
    assert not exporter.is_running
    assert not mon.is_running


def test_cli_export_runs_and_stops(capsys):
    rc = main([
        "export", "--backend", "mock", "--interval", "0.01",
        "--duration", "0.15", "--port", "0",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "serving Prometheus metrics at http://127.0.0.1:" in out
    assert "VRAM peak" in out


def test_cli_export_json_flag_accepted(capsys):
    rc = main([
        "export", "--backend", "mock", "--interval", "0.01",
        "--duration", "0.1", "--port", "0", "--json",
    ])
    assert rc == 0
    assert "serving Prometheus metrics" in capsys.readouterr().out
