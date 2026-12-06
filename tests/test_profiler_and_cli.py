import json
import time

import pytest

from llm_mem_profiler.cli import main
from llm_mem_profiler.profiler import profiled, profile_task
from llm_mem_profiler.samplers import MIB, MockSampler


def slow_task():
    time.sleep(0.05)
    return "done"


def test_profile_task_context_manager():
    sampler = MockSampler(total_bytes=8 * 1024 * MIB, base_bytes=1024 * MIB)
    with profile_task("reasoning", sampler=sampler, interval=0.01) as prof:
        slow_task()
    rep = prof.report()
    assert rep.sample_count >= 1
    assert rep.backend == "mock"


def test_profiled_decorator_sets_last_report():
    sampler = MockSampler(total_bytes=8 * 1024 * MIB, base_bytes=1024 * MIB)

    @profiled(sampler=sampler, interval=0.01)
    def task():
        time.sleep(0.03)
        return 42

    assert task() == 42
    assert task.last_report is not None
    assert task.last_report.sample_count >= 1
    assert task.last_report.duration_sec >= 0.03


def test_profile_task_alert_hook():
    fired = []
    total = 1024 * MIB
    sampler = MockSampler(total_bytes=total, base_bytes=int(0.95 * total))
    with profile_task(
        "heavy", sampler=sampler, interval=0.005, warn_threshold=0.8,
        critical_threshold=0.9, on_alert=fired.append,
    ):
        time.sleep(0.03)
    assert any(a.level == "critical" for a in fired)


def test_cli_backends(capsys):
    rc = main(["backends"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mock" in out.split()


def test_cli_watch_mock_json(capsys):
    rc = main([
        "watch", "--backend", "mock", "--interval", "0.01",
        "--duration", "0.05", "--json",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    lines = [l for l in out.strip().splitlines() if l.startswith("{")]
    assert len(lines) >= 1
    payload = json.loads(lines[0])
    assert payload["used_fraction"] == pytest.approx(4 / 24, abs=1e-3)  # mock defaults: 4 GiB of 24 GiB


def test_cli_demo_runs_and_summarizes(capsys):
    rc = main([
        "demo", "--interval", "0.01", "--duration", "0.06",
        "--growth", "50", "--total-gib", "8", "--base-gib", "1",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "VRAM" in out
    assert "session summary" in out
