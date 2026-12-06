import time

import pytest

from llm_mem_profiler.monitor import MemoryMonitor
from llm_mem_profiler.samplers import MIB, MockSampler


def make_sampler(growth_mib_per_sec=0.0, total=8 * 1024 * MIB, base=1 * 1024 * MIB):
    return MockSampler(
        total_bytes=total,
        base_bytes=base,
        growth_bytes_per_sec=growth_mib_per_sec * MIB,
    )


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        MemoryMonitor(sampler=make_sampler(), warn_threshold=0.95, critical_threshold=0.9)
    with pytest.raises(ValueError):
        MemoryMonitor(sampler=make_sampler(), interval=0)


def test_sample_now_records_history():
    mon = MemoryMonitor(sampler=make_sampler(), interval=0.01)
    for _ in range(5):
        mon.sample_now()
    assert len(mon.history) == 5
    assert mon.latest is not None
    assert mon.backend_name == "mock"


def test_background_thread_collects_samples():
    mon = MemoryMonitor(sampler=make_sampler(), interval=0.02)
    with mon:
        assert mon.is_running
        time.sleep(0.15)
    assert not mon.is_running
    assert len(mon.history) >= 3


def test_warning_and_critical_alerts_fire():
    alerts = []
    total = 1024 * MIB
    sampler = MockSampler(total_bytes=total, base_bytes=int(0.5 * total), growth_bytes_per_sec=0)
    mon = MemoryMonitor(
        sampler=sampler,
        interval=0.01,
        warn_threshold=0.6,
        critical_threshold=0.9,
        on_alert=alerts.append,
    )
    mon.sample_now()
    assert alerts == []
    sampler.base_bytes = int(0.95 * total)
    mon.sample_now()
    levels = [a.level for a in mon.alerts]
    assert levels == ["critical"]
    sampler.base_bytes = int(0.7 * total)
    mon.sample_now()
    assert [a.level for a in mon.alerts][-1] == "warning"


def test_estimate_seconds_to_limit_with_steady_growth():
    total = 1024 * MIB
    sampler = MockSampler(
        total_bytes=total, base_bytes=100 * MIB, growth_bytes_per_sec=10 * MIB
    )
    mon = MemoryMonitor(sampler=sampler, interval=0.01)
    for _ in range(10):
        mon.sample_now()
        time.sleep(0.01)
    eta = mon.estimate_seconds_to_limit()
    assert eta is not None
    assert 50 < eta < 200  # ~(1024-100)/10 s, with slack for timing jitter


def test_estimate_returns_none_when_not_growing():
    mon = MemoryMonitor(sampler=make_sampler(growth_mib_per_sec=0), interval=0.01)
    mon.sample_now()
    mon.sample_now()
    assert mon.estimate_seconds_to_limit() is None


def test_report_aggregates_session():
    sampler = make_sampler(growth_mib_per_sec=5)
    mon = MemoryMonitor(sampler=sampler, interval=0.01)
    for _ in range(6):
        mon.sample_now()
        time.sleep(0.01)
    rep = mon.report()
    assert rep.backend == "mock"
    assert rep.sample_count == 6
    assert rep.peak_used_bytes >= rep.current_used_bytes or rep.peak_used_bytes >= rep.mean_used_bytes
    assert rep.peak_fraction <= 1.0
    text = rep.format()
    assert "VRAM peak" in text and "growth rate" in text
    d = rep.to_dict()
    assert d["sample_count"] == 6


def test_context_manager_stops_cleanly():
    with MemoryMonitor(sampler=make_sampler(), interval=0.01) as mon:
        time.sleep(0.05)
    assert not mon.is_running
