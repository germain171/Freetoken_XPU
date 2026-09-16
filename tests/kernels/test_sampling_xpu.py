"""kernel/triton/sampling.py on Intel XPU (Milestone 2 of the Intel-port effort).

Flagged as the highest-risk file before touching any of its code -- see
docs/intel-port/README.md for the pre-investigation writeup. All the
concerns raised there turned out fixable or non-issues, checked one at a
time on real hardware before writing a single test:

- launch_cooperative_grid: the real hazard (a wrong guess here risks a
  hang, not a clean error) -- tested in isolation with a subprocess +
  hard timeout first. Works correctly: accepted, no deadlock, the
  cross-CTA atomic spin-barrier (_row_barrier's exact pattern) actually
  synchronizes.
- _num_sm() called torch.cuda.get_device_properties().multi_processor_count
  unconditionally. Intel's own architecture docs: "for subslice read SM,
  and for EU read CUDA core" -- gpu_subslice_count is the right analog,
  not max_compute_units (which is EU/CUDA-core count, a finer
  granularity). This only affects grid-sizing heuristics, not
  correctness, so an imperfect value would cost performance, not
  wrong answers.
- torch.cuda.is_current_stream_capturing() in _gen_u: torch.xpu mirrors
  this exact API under the same name, so this only needed dispatching to
  the tensor's own device.type, not a real portability gap.
- The `.cg` cache_modifier hint on tl.load: accepted without error,
  correct results, whether honored or silently ignored.

This file covers softmax() only, the simplest entry point (no cooperative
launch, no bit-pattern histogramming) -- a deliberately narrow first slice
given the file's overall risk profile. The fused top-k/top-p kernels
(_topk_fused, _topp_fused) are NOT covered here; that's real remaining
scope, not an oversight."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("shape", [(3, 2000), (5, 50000)])  # 50000 forces multi-CTA (> _MIN_CHUNK)
def test_softmax_matches_reference_on_xpu(temperature: float, shape: tuple[int, int]) -> None:
    from freetoken.kernel.triton.sampling import softmax

    torch.manual_seed(0)
    logits = torch.randn(*shape, device="xpu", dtype=torch.float32) * 5  # wide range, stresses the online-softmax merge

    out = softmax(logits, temperature=temperature)
    expected = torch.softmax(logits / temperature, dim=-1)

    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


def test_softmax_per_row_temperature_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.sampling import softmax

    torch.manual_seed(1)
    B, V = 4, 30000
    logits = torch.randn(B, V, device="xpu", dtype=torch.float32) * 3
    temperature = torch.tensor([0.5, 1.0, 1.5, 2.0], device="xpu", dtype=torch.float32)

    out = softmax(logits, temperature=temperature)
    expected = torch.softmax(logits / temperature[:, None], dim=-1)

    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


def test_softmax_empty_batch_on_xpu() -> None:
    from freetoken.kernel.triton.sampling import softmax

    logits = torch.empty(0, 100, device="xpu", dtype=torch.float32)
    out = softmax(logits)
    assert out.shape == (0, 100)
