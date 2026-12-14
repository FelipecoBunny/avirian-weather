"""Unit tests for deterministic SplitMix64 RNG and procedural noise."""

import numpy as np

from avw.rng import fbm_2d, gradient_noise_2d, keyed, keyed_array, ridged_multifractal_2d, splitmix64, splitmix64_array


def test_vectorized_splitmix64_matches_scalar_reference() -> None:
    inputs = [0, 1, 42, 0x4156495249414E31, (1 << 64) - 1, 1234567890123456789]
    scalar = [splitmix64(x) for x in inputs]
    vec = splitmix64_array(np.array(inputs, dtype=np.uint64)).tolist()
    assert vec == scalar


def test_keyed_array_matches_scalar() -> None:
    seed = 0x4156495249414E31
    buckets = [0, 1, 7, 999, 10**12]
    scalar = [keyed(seed, b) for b in buckets]
    vec = keyed_array(seed, np.array(buckets, dtype=np.uint64)).tolist()
    assert vec == scalar


def test_noise_determinism_and_bounds() -> None:
    xs = np.linspace(-3.0, 3.0, 40)
    ys = np.linspace(-2.0, 2.0, 30)
    xx, yy = np.meshgrid(xs, ys)

    g1 = gradient_noise_2d(xx, yy, 12345)
    g2 = gradient_noise_2d(xx, yy, 12345)
    assert np.array_equal(g1, g2)
    assert np.all(np.abs(g1) <= 1.5)

    f = fbm_2d(xx, yy, 12345, octaves=4)
    r = ridged_multifractal_2d(xx, yy, 12345, octaves=4)
    assert float(r.min()) >= 0.0 and float(r.max()) <= 1.0
    assert not np.array_equal(f, r)
