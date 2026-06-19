"""Synthetic signals for the Volterra-PMM verification harness."""

from __future__ import annotations

import numpy as np
from scipy import signal

from spectral_metrics import normalize_rms


def qam16_symbols(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random 16-QAM symbols normalized to unit average power."""
    levels = np.array([-3.0, -1.0, 1.0, 3.0])
    real = rng.choice(levels, size=n)
    imag = rng.choice(levels, size=n)
    z = real + 1j * imag
    return z / np.sqrt(np.mean(np.abs(z) ** 2))


def ofdm_real(
    rng: np.random.Generator,
    n: int,
    nfft: int = 256,
    subcarriers: int = 64,
) -> np.ndarray:
    """Real-valued OFDM-like signal with active subcarriers spread across the band."""
    active = np.unique(np.round(np.linspace(2, nfft // 2 - 2, subcarriers)).astype(int))
    blocks = int(np.ceil(n / nfft))
    chunks = []
    for _ in range(blocks):
        freq = np.zeros(nfft // 2 + 1, dtype=complex)
        freq[active] = qam16_symbols(rng, active.size)
        block = np.fft.irfft(freq, n=nfft)
        chunks.append(block)
    return normalize_rms(np.concatenate(chunks)[:n])


def _innovations(rng: np.random.Generator, n: int, distribution: str) -> np.ndarray:
    if distribution == "gaussian":
        return rng.normal(size=n)
    if distribution == "laplace":
        return rng.laplace(size=n)
    if distribution == "uniform":
        return rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n)
    if distribution == "bipolar":
        return rng.choice([-1.0, 1.0], size=n)
    if distribution == "chisquare":
        z = rng.chisquare(df=3, size=n)
        return z - np.mean(z)
    if distribution == "lognormal":
        z = rng.lognormal(mean=0.0, sigma=0.6, size=n)
        return z - np.mean(z)
    raise ValueError(f"unknown distribution: {distribution}")


def filtered_noise(
    rng: np.random.Generator,
    n: int,
    cutoff_norm: float = 0.4,
    distribution: str = "gaussian",
    order: int = 4,
) -> np.ndarray:
    """Filtered noise with cutoff normalized to Nyquist, matching the VOTTP convention."""
    raw = _innovations(rng, n + 3 * 512, distribution)
    b, a = signal.butter(order, cutoff_norm, btype="low")
    y = signal.filtfilt(b, a, raw)
    start = 512
    return normalize_rms(y[start : start + n])


def harmonic_plus_noise(
    rng: np.random.Generator,
    n: int,
    fs: float,
    noise_distribution: str = "gaussian",
    snr_db: float = 6.0,
) -> np.ndarray:
    """Harmonic plus filtered-noise hybrid."""
    t = np.arange(n) / fs
    harmonic = np.sin(2.0 * np.pi * 95_000.0 * t) + 0.35 * np.sin(2.0 * np.pi * 180_000.0 * t)
    noise = filtered_noise(rng, n, cutoff_norm=0.4, distribution=noise_distribution)
    signal_power = np.mean(harmonic**2)
    noise_power = np.mean(noise**2)
    scale = np.sqrt(signal_power / (noise_power * 10.0 ** (snr_db / 10.0)))
    return normalize_rms(harmonic + scale * noise)


def nonlinear_channel(x: np.ndarray, alpha3: float = 0.2, memory_mix: float = 0.05) -> np.ndarray:
    """Weak nonlinear channel with a small memory interaction."""
    x = normalize_rms(x)
    lag = np.concatenate([[0.0], x[:-1]])
    y = x + alpha3 * (x**3) + memory_mix * x * lag
    return normalize_rms(y)
