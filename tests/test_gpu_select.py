"""bind_assigned_gpu()'s device-generic default path.

The --gpu-by-UUID path (set_assigned_gpu with a physical UUID) stays CUDA-only
on purpose -- NVML has no XPU equivalent -- and isn't retested here beyond the
one regression case; this file is about the "nothing published" default path,
which now resolves its device type through kernel.backend.default_device_type
instead of hardcoding "cuda"."""

import types

import pytest
import torch

from freetoken import gpu_select


@pytest.fixture(autouse=True)
def _reset_assignment():
    # _assigned_physical/_assigned_visible are process-globals by design (see
    # the module docstring) -- each test needs a clean slate, not the previous
    # test's assignment.
    gpu_select._assigned_physical = None
    gpu_select._assigned_visible = None
    yield
    gpu_select._assigned_physical = None
    gpu_select._assigned_visible = None


def test_default_path_uses_resolved_device_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing published, machine resolves to XPU: bind_assigned_gpu must not
    hardcode "cuda" and must not touch torch.cuda at all in this branch."""
    from freetoken.kernel import backend

    monkeypatch.setattr(backend, "default_device_type", lambda: "xpu")

    calls = {}

    def _set_device(device):
        calls["device"] = device

    fake_xpu = types.SimpleNamespace(device_count=lambda: 1, set_device=_set_device)
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)

    def _cuda_should_not_be_touched():
        raise AssertionError("bind_assigned_gpu used torch.cuda on an XPU-only machine")

    monkeypatch.setattr(torch.cuda, "device_count", _cuda_should_not_be_touched)

    device = gpu_select.bind_assigned_gpu(default=0)

    assert device == torch.device("xpu", 0)
    assert calls["device"] == torch.device("xpu", 0)


def test_default_path_raises_with_no_accelerator(monkeypatch: pytest.MonkeyPatch) -> None:
    from freetoken.kernel import backend

    monkeypatch.setattr(backend, "default_device_type", lambda: None)

    with pytest.raises(RuntimeError, match="No CUDA or XPU device available"):
        gpu_select.bind_assigned_gpu(default=0)


def test_xpu_bounds_error_does_not_mention_cuda_visible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA_VISIBLE_DEVICES means nothing on the XPU path -- citing it in the
    error there would send someone chasing the wrong env var."""
    from freetoken.kernel import backend

    monkeypatch.setattr(backend, "default_device_type", lambda: "xpu")
    fake_xpu = types.SimpleNamespace(device_count=lambda: 1, set_device=lambda device: None)
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)

    with pytest.raises(RuntimeError) as exc_info:
        gpu_select.bind_assigned_gpu(default=5)  # only 1 device visible, ordinal 5 is out of range

    assert "CUDA_VISIBLE_DEVICES" not in str(exc_info.value)


def test_published_uuid_path_is_still_cuda_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a published physical UUID must resolve through CUDA/NVML
    exactly as before, ignoring default_device_type entirely."""
    from freetoken.kernel import backend

    monkeypatch.setattr(
        backend, "default_device_type",
        lambda: (_ for _ in ()).throw(AssertionError("UUID path must not consult default_device_type")),
    )
    monkeypatch.setattr(gpu_select, "_visible_of_physical", lambda uuid: 0)

    calls = {}
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.setdefault("device", device))

    gpu_select._assigned_physical = "GPU-deadbeef"
    device = gpu_select.bind_assigned_gpu(default=0)

    assert device == torch.device("cuda", 0)
    assert calls["device"] == torch.device("cuda", 0)
