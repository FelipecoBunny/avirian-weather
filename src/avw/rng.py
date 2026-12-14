"""Deterministic SplitMix64 hashing and procedural 2-D noise generators.

All pseudo-randomness in the pipeline must originate here. Never use Python's
`random`, `numpy.random`, or built-in `hash()`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

M: int = (1 << 64) - 1
_C_ADD = np.uint64(0x9E3779B97F4A7C15)
_C_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_C_MUL2 = np.uint64(0x94D049BB133111EB)
_PRIME_X = np.uint64(0xD1B54A32D192ED03)
_PRIME_Y = np.uint64(0x94D049BB133111EB)
_INV_2P53 = 1.0 / float(1 << 53)


def splitmix64(x: int) -> int:
    """Reference 64-bit SplitMix64 mixing function."""
    z = (x + 0x9E3779B97F4A7C15) & M
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return z ^ (z >> 31)


def keyed(seed: int, bucket: int) -> int:
    """Derive a deterministic 64-bit hash from an integer seed and bucket."""
    return splitmix64((bucket & M) ^ splitmix64(seed))


def splitmix64_array(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Vectorized SplitMix64 matching the scalar reference bit-for-bit."""
    arr = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = arr + _C_ADD
        z = (z ^ (z >> np.uint64(30))) * _C_MUL1
        z = (z ^ (z >> np.uint64(27))) * _C_MUL2
        z = z ^ (z >> np.uint64(31))
    return z


def keyed_array(seed: int, buckets: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Vectorized version of `keyed(seed, bucket)` over a uint64 array."""
    s = np.uint64(splitmix64(seed))
    return splitmix64_array(np.asarray(buckets, dtype=np.uint64) ^ s)


def u64_to_unit_float(u: NDArray[np.uint64]) -> NDArray[np.float64]:
    """Map uint64 hashes uniformly into [0.0, 1.0) using the top 53 bits."""
    return (np.asarray(u, dtype=np.uint64) >> np.uint64(11)).astype(np.float64) * _INV_2P53


def _hash_grid_2d(
    ix: NDArray[np.int64],
    iy: NDArray[np.int64],
    seed: int,
) -> NDArray[np.uint64]:
    """Hash 2-D integer lattice coordinates into uint64 values."""
    with np.errstate(over="ignore"):
        ux = ix.astype(np.uint64)
        uy = iy.astype(np.uint64)
        bucket = (ux * _PRIME_X) ^ (uy * _PRIME_Y)
    return keyed_array(seed, bucket)


def _fade(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quintic Perlin smoothstep curve 6t^5 - 15t^4 + 10t^3."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def gradient_noise_2d(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    seed: int,
) -> NDArray[np.float64]:
    """Deterministic 2-D Perlin-style gradient noise in approximately [-1, 1].

    Each integer lattice corner gets a SplitMix64-derived unit gradient vector,
    producing smooth, isotropic hills with zero grid-axis artifacts.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    ix0 = np.floor(x_arr).astype(np.int64)
    iy0 = np.floor(y_arr).astype(np.int64)
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    fx = x_arr - ix0
    fy = y_arr - iy0
    u = _fade(fx)
    v = _fade(fy)

    def corner_dot(cx: NDArray[np.int64], cy: NDArray[np.int64], dx: NDArray[np.float64], dy: NDArray[np.float64]) -> NDArray[np.float64]:
        angle = 2.0 * np.pi * u64_to_unit_float(_hash_grid_2d(cx, cy, seed))
        return np.cos(angle) * dx + np.sin(angle) * dy

    n00 = corner_dot(ix0, iy0, fx, fy)
    n10 = corner_dot(ix1, iy0, fx - 1.0, fy)
    n01 = corner_dot(ix0, iy1, fx, fy - 1.0)
    n11 = corner_dot(ix1, iy1, fx - 1.0, fy - 1.0)

    nx0 = n00 + u * (n10 - n00)
    nx1 = n01 + u * (n11 - n01)
    # Scale by sqrt(2) so extrema approach [-1, 1].
    return (nx0 + v * (nx1 - nx0)) * np.sqrt(2.0)


def fbm_2d(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    seed: int,
    octaves: int = 5,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> NDArray[np.float64]:
    """Fractional Brownian motion (multi-scale smooth terrain noise) in [-1, 1]."""
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        oct_seed = keyed(seed, oct_idx + 1)
        total += amp * gradient_noise_2d(x * freq, y * freq, oct_seed)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def ridged_multifractal_2d(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    seed: int,
    octaves: int = 5,
    lacunarity: float = 2.05,
    gain: float = 0.5,
) -> NDArray[np.float64]:
    """Ridged multifractal noise in [0, 1] for sharp mountain crests and volcanic arcs.

    Higher octaves are weighted by the previous octave's ridge height so valleys
    stay smooth while high crests develop rugged sub-ridges.
    """
    total = np.zeros_like(x, dtype=np.float64)
    weight = np.ones_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        oct_seed = keyed(seed, 1000 + oct_idx)
        n = gradient_noise_2d(x * freq, y * freq, oct_seed)
        signal = 1.0 - np.abs(np.clip(n, -1.0, 1.0))
        signal = signal * signal * weight
        weight = np.clip(signal * 1.8, 0.0, 1.0)
        total += signal * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return np.clip(total / norm, 0.0, 1.0)