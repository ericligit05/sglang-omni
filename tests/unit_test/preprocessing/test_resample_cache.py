# SPDX-License-Identifier: Apache-2.0
"""The cached resample path must match torchaudio's sinc resample."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")

from sglang_omni.utils.audio import cached_resample, resample_kernel

# note (ericligit05): the CPU path sums each output in a different order than torchaudio's conv1d, so it can differ in the last float bit.
ATOL = 1e-6


@pytest.mark.parametrize(
    "orig,target,samples",
    [
        (44100, 16000, 44100),
        (16000, 24000, 16000),
        (24000, 16000, 24000 * 3 + 7),
        (48000, 16000, 48000 * 2 + 1),
        (22050, 16000, 1),
    ],
)
def test_matches_torchaudio(orig, target, samples):
    rng = np.random.default_rng(0)
    wav = torch.from_numpy(rng.standard_normal(samples, dtype=np.float32))
    expected = torchaudio.functional.resample(wav, orig, target)
    got = cached_resample(wav, orig, target, None)
    assert got.shape == expected.shape
    torch.testing.assert_close(got, expected, rtol=0.0, atol=ATOL)


def test_keeps_leading_dimensions():
    rng = np.random.default_rng(3)
    wav = torch.from_numpy(rng.standard_normal((2, 3, 24000), dtype=np.float32))
    expected = torchaudio.functional.resample(wav, 24000, 16000)
    got = cached_resample(wav, 24000, 16000, None)
    assert got.shape == expected.shape
    torch.testing.assert_close(got, expected, rtol=0.0, atol=ATOL)


def test_cpu_path_does_not_run_conv1d(monkeypatch):
    # oneDNN's conv1d creates new primitives on every call and is slower still on a clip length it has not seen.
    def no_conv1d(*args, **kwargs):
        raise AssertionError("cached_resample ran conv1d on CPU")

    monkeypatch.setattr(torch.nn.functional, "conv1d", no_conv1d)
    wav = torch.zeros(24000)
    assert cached_resample(wav, 24000, 16000, None).shape == (16000,)


def test_kwargs_are_honoured_and_keyed():
    rng = np.random.default_rng(1)
    wav = torch.from_numpy(rng.standard_normal(16000, dtype=np.float32))
    kwargs = {"lowpass_filter_width": 16}
    expected = torchaudio.functional.resample(wav, 16000, 8000, **kwargs)
    got = cached_resample(wav, 16000, 8000, kwargs)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=ATOL)
    # A different option must not reuse the first kernel.
    other = cached_resample(wav, 16000, 8000, {"lowpass_filter_width": 64})
    assert not torch.equal(got, other)


def test_kernel_is_reused_across_calls():
    resample_kernel.cache_clear()
    rng = np.random.default_rng(2)
    wav = torch.from_numpy(rng.standard_normal(16000, dtype=np.float32))
    for _ in range(5):
        cached_resample(wav, 44100, 16000, None)
    info = resample_kernel.cache_info()
    assert info.misses == 1
    assert info.hits == 4
