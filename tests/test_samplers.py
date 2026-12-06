import pytest

from llm_mem_profiler.samplers import (
    GIB,
    MIB,
    MockSampler,
    SamplerUnavailableError,
    VRAMSample,
    available_backends,
    format_bytes,
    get_sampler,
)


def test_vram_sample_properties():
    s = VRAMSample(timestamp=1.0, used_bytes=3 * GIB, total_bytes=8 * GIB)
    assert s.free_bytes == 5 * GIB
    assert s.used_fraction == pytest.approx(0.375)


def test_vram_sample_zero_total():
    s = VRAMSample(timestamp=1.0, used_bytes=0, total_bytes=0)
    assert s.used_fraction == 0.0
    assert s.free_bytes == 0


def test_mock_sampler_grows_and_caps():
    import time

    s = MockSampler(total_bytes=10 * MIB, base_bytes=2 * MIB, growth_bytes_per_sec=1 * MIB)
    first = s.sample()
    assert first.used_bytes >= 2 * MIB
    capped = MockSampler(
        total_bytes=3 * MIB, base_bytes=2 * MIB, growth_bytes_per_sec=1000 * MIB
    )
    time.sleep(0.01)  # 1000 MiB/s reaches the 3 MiB cap in ~1 ms
    assert capped.sample().used_bytes == 3 * MIB


def test_mock_sampler_rejects_bad_total():
    with pytest.raises(ValueError):
        MockSampler(total_bytes=0)


def test_get_sampler_mock():
    sampler = get_sampler("mock")
    assert sampler.name == "mock"
    assert sampler.sample().total_bytes == 24 * GIB


def test_get_sampler_unknown_backend():
    with pytest.raises(ValueError):
        get_sampler("nonexistent")


def test_get_sampler_auto_falls_back_to_mock_without_gpu():
    sampler = get_sampler("auto")
    assert sampler.name in ("nvml", "torch", "mock")


def test_available_backends_includes_mock():
    assert "mock" in available_backends()


def test_unavailable_backends_raise():
    try:
        sampler = get_sampler("nvml")
    except SamplerUnavailableError:
        return
    assert sampler.sample().total_bytes > 0


def test_format_bytes():
    assert format_bytes(512) == "512 B"
    assert format_bytes(2 * MIB) == "2.0 MiB"
    assert format_bytes(3 * GIB) == "3.0 GiB"
