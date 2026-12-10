# llm-mem-profiler

Watch GPU memory use while a local AI model runs, and get warnings as it fills up.

**On this page:** [Start here](#start-here) · [Guide](#help-and-reference)

## Start here

[![Release](https://img.shields.io/github/v/release/SeanShaffer88/llm-mem-profiler)](https://github.com/SeanShaffer88/llm-mem-profiler/releases)
[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue)](pyproject.toml)

Monitors real-time VRAM usage during complex reasoning or context-heavy local
model tasks to warn before some out-of-memory (OOM) failures.

It samples VRAM in a background thread, warns you as usage crosses configurable
thresholds, predicts how long until the GPU runs out of memory based on the
current growth trend, and gives you an alert hook where you can free memory
(empty the CUDA cache, truncate context, offload layers) **before** the crash.

## Install

From the latest release tag (v1.0.0):

```bash
pip install "llm-mem-profiler @ git+https://github.com/SeanShaffer88/llm-mem-profiler.git@v1.0.0"
pip install "llm-mem-profiler[nvml] @ git+https://github.com/SeanShaffer88/llm-mem-profiler.git@v1.0.0"   # + NVIDIA GPU sampling
```

Or from a source checkout:

```bash
pip install -e .            # core (stdlib only)
pip install -e .[nvml]      # + NVIDIA GPU sampling via pynvml
pip install -e .[torch]     # + sampling via torch.cuda
```

## Help and reference

<details>
<summary>Usage and troubleshooting</summary>

## Features

- **Real-time monitoring** of VRAM used/total with a ring-buffer history.
- **Multiple backends**: NVIDIA NVML (`pynvml`), PyTorch CUDA, or a built-in
  deterministic simulator (`mock`) that works on machines with no GPU.
- **Threshold alerts** (warning / critical) delivered to your callback.
- **OOM prediction**: least-squares trend of usage → estimated seconds to limit.
- **Task profiling**: context manager / decorator that measures peak, mean and
  growth of VRAM for a specific reasoning run.
- **CLI** for live watching and a no-GPU demo.

## Releases

See the [releases page](https://github.com/SeanShaffer88/llm-mem-profiler/releases) for tagged versions and release notes. Current stable: **v1.0.0**.

## Grafana / Prometheus exporter

`llm-mem-profiler export` runs the monitor and serves metrics in Prometheus
text format at `http://127.0.0.1:8000/metrics` (plus `/healthz`). It binds to
**loopback by default** — keep it that way unless you deliberately put an
authenticated proxy in front.

Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: llm-mem-profiler
    scrape_interval: 2s
    static_configs:
      - targets: ['127.0.0.1:8000']
```

Exported metrics (prefix `llm_mem_profiler_`):

| Metric | Type | Meaning |
|--------|------|---------|
| `vram_used_bytes` / `vram_total_bytes` / `vram_free_bytes` | gauge | current VRAM state |
| `vram_used_fraction` | gauge | 0..1 utilization |
| `vram_peak_used_bytes` | gauge | session peak |
| `vram_growth_bytes_per_second` | gauge | trend (bytes/s) |
| `vram_seconds_to_limit` | gauge | estimated time to OOM |
| `samples_total` | counter | samples collected |
| `alerts_total{level="warning\|critical"}` | counter | threshold alerts |
| `backend_info{backend="..."}` | gauge | active backend |
| `up` | gauge | exporter liveness |

In Grafana, graph `llm_mem_profiler_vram_used_fraction` (alert at 0.8/0.92) and
`llm_mem_profiler_vram_seconds_to_limit` for early OOM warning.

Library form:

```python
from llm_mem_profiler import MemoryMonitor, MetricsExporter

with MemoryMonitor(backend="auto") as mon, MetricsExporter(mon, port=8000):
    run_complex_reasoning()   # scraped at http://127.0.0.1:8000/metrics
```

## Library usage

```python
from llm_mem_profiler import MemoryMonitor, profile_task

# 1. Watch a long reasoning run, freeing memory on critical alerts
def on_alert(alert):
    if alert.level == "critical":
        torch.cuda.empty_cache()          # your OOM-prevention action
        truncate_context_to_fit()

with MemoryMonitor(backend="auto", interval=0.5,
                   warn_threshold=0.80, critical_threshold=0.92,
                   on_alert=on_alert) as mon:
    run_complex_reasoning()

print(mon.report().format())              # peak / mean / growth / time-to-OOM
print(mon.estimate_seconds_to_limit())    # seconds until VRAM is exhausted

# 2. Profile a single task
with profile_task("context-heavy-summarization", backend="auto") as prof:
    summarize(huge_context)
print(prof.report().to_dict())

# 3. Decorator form
@profiled(backend="nvml")
def chain_of_thought(question):
    ...

chain_of_thought(q)
print(chain_of_thought.last_report.peak_fraction)
```

## Backends

| Backend | Requires | Notes |
|---------|----------|-------|
| `nvml`  | `pynvml`, NVIDIA GPU | preferred; direct hardware readings |
| `torch` | `torch` with CUDA     | uses `torch.cuda.mem_get_info` |
| `mock`  | nothing               | deterministic simulation for demos/tests |
| `auto`  | —                     | tries `nvml`, then `torch`, then `mock` |

## License

MIT — see [LICENSE](LICENSE).

</details>

<details>
<summary>Build, tests and automation</summary>

## CLI

```bash
# Which VRAM backends are available on this machine?
llm-mem-profiler backends

# Watch live VRAM usage (Ctrl+C to stop, prints a session summary)
llm-mem-profiler watch --backend auto --interval 0.5 --warn 0.80 --critical 0.92

# Stream machine-readable samples
llm-mem-profiler watch --backend nvml --json

# Simulated context-heavy task (no GPU required) — watch alerts fire
llm-mem-profiler demo --total-gib 24 --base-gib 4 --growth 200 --duration 30

# Serve Prometheus metrics for Grafana (loopback only by default)
llm-mem-profiler export --backend auto --host 127.0.0.1 --port 8000 --interval 0.5
```

## Development

```bash
pip install -e .[dev]
pytest
```

</details>
