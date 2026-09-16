"""kernel/radix.py's fast_compare_key native-build fallback (Milestone 3 of the
Intel-port effort). Not a GPU-vendor concern at all -- fast_compare_key always
operates on 1D CPU int tensors -- but the native tvm_ffi AOT build (radix.cpp)
failed on this machine for a reason unrelated to CUDA/XPU (a broken MSVC
toolchain: vswhere.exe missing from PATH), and that took down engine startup
for every prefix-cache lookup. Fixed by falling back to a pure-Python/Torch
implementation whenever the native build fails for any reason, rather than
requiring a fully working native toolchain just to start the engine."""

import torch

from freetoken.kernel.radix import _portable_fast_compare_key, fast_compare_key


def test_portable_fast_compare_key_matches_common_prefix_length() -> None:
    a = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
    b = torch.tensor([1, 2, 3, 9, 9], dtype=torch.int64)
    assert _portable_fast_compare_key(a, b) == 3


def test_portable_fast_compare_key_full_match() -> None:
    a = torch.tensor([7, 8, 9], dtype=torch.int32)
    b = torch.tensor([7, 8, 9], dtype=torch.int32)
    assert _portable_fast_compare_key(a, b) == 3


def test_portable_fast_compare_key_no_match() -> None:
    a = torch.tensor([1, 2, 3], dtype=torch.int64)
    b = torch.tensor([9, 2, 3], dtype=torch.int64)
    assert _portable_fast_compare_key(a, b) == 0


def test_portable_fast_compare_key_handles_different_lengths() -> None:
    # shorter tensor fully matches the longer one's prefix -> common_len, not an error
    a = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
    b = torch.tensor([1, 2, 3], dtype=torch.int64)
    assert _portable_fast_compare_key(a, b) == 3


def test_portable_fast_compare_key_empty() -> None:
    a = torch.tensor([], dtype=torch.int64)
    b = torch.tensor([1, 2], dtype=torch.int64)
    assert _portable_fast_compare_key(a, b) == 0


def test_fast_compare_key_dispatches_to_something_matching_the_reference() -> None:
    """Whichever path fast_compare_key actually takes on this machine (native
    extension or the portable fallback), it must agree with the reference."""
    a = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
    b = torch.tensor([4, 5, 8, 7], dtype=torch.int64)
    assert int(fast_compare_key(a, b)) == 2
