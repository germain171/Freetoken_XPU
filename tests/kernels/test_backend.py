"""default_device_type()'s priority order and its CPU-only fallback.

kernel/backend.py's other probes (is_flashinfer_installed etc.) are exercised
indirectly by whatever calls them; this one gets its own test because it's the
seam the Intel-port work hangs off of (see gpu_select.bind_assigned_gpu)."""

import types

import pytest

from freetoken.kernel import backend


@pytest.fixture(autouse=True)
def _clear_cache():
    # default_device_type is @functools.cache'd process-wide; each case here
    # fakes a different machine, so the cache must not leak between them.
    yield
    backend.default_device_type.cache_clear()


def test_prefers_cuda_over_xpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backend.torch, "xpu", types.SimpleNamespace(is_available=lambda: True), raising=False)
    backend.default_device_type.cache_clear()
    assert backend.default_device_type() == "cuda"


def test_falls_back_to_xpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(backend.torch, "xpu", types.SimpleNamespace(is_available=lambda: True), raising=False)
    backend.default_device_type.cache_clear()
    assert backend.default_device_type() == "xpu"


def test_none_on_cpu_only_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend.torch.cuda, "is_available", lambda: False)
    monkeypatch.delattr(backend.torch, "xpu", raising=False)
    backend.default_device_type.cache_clear()
    assert backend.default_device_type() is None


def test_survives_a_probe_that_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # torch.xpu can exist as a module without a working driver under it (seen
    # for real: an XPU build of torch on a machine with no Arc GPU present).
    def _boom():
        raise RuntimeError("no XPU driver")

    monkeypatch.setattr(backend.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(backend.torch, "xpu", types.SimpleNamespace(is_available=_boom), raising=False)
    backend.default_device_type.cache_clear()
    assert backend.default_device_type() is None
