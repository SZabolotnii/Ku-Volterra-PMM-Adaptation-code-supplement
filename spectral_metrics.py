"""Spectral and moment metrics for the Volterra-PMM verification harness."""

from __future__ import annotations

import numpy as np


def center(x: np.ndarray) -> np.ndarray:
    """Return a zero-mean copy of a real-valued signal."""
    x = np.asarray(x, dtype=float)
    return x - np.mean(x)


def normalize_rms(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale a signal to unit RMS after centering."""
    x = center(x)
    rms = float(np.sqrt(np.mean(x * x)))
    return x / max(rms, eps)


def power_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectrum for a real-valued signal."""
    x = center(np.asarray(x, dtype=float))
    spec = np.fft.rfft(x)
    power = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    return freqs, power


def effective_bandwidth(x: np.ndarray, fs: float, energy_fraction: float = 0.99) -> float:
    """Return the smallest one-sided bandwidth containing `energy_fraction` energy."""
    freqs, power = power_spectrum(x, fs)
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    cumulative = np.cumsum(power)
    idx = int(np.searchsorted(cumulative, energy_fraction * total, side="left"))
    idx = min(idx, freqs.size - 1)
    return float(freqs[idx])


def bandwidth_report(before: np.ndarray, after: np.ndarray, fs: float) -> dict[str, float]:
    """Compute B_eff and constant-rate spectral-efficiency deltas."""
    b_before = effective_bandwidth(before, fs)
    b_after = effective_bandwidth(after, fs)
    if b_before <= 0.0 or b_after <= 0.0:
        delta_b = np.nan
        delta_eta = np.nan
    else:
        delta_b = 100.0 * (b_after / b_before - 1.0)
        delta_eta = 100.0 * (b_before / b_after - 1.0)
    return {
        "B_before_hz": b_before,
        "B_after_hz": b_after,
        "DeltaB_pct": float(delta_b),
        "DeltaEta_pct": float(delta_eta),
    }


def high_frequency_energy_ratio(
    x: np.ndarray, fs: float, cutoff_hz: float | None = None
) -> float:
    """Fraction of spectral energy above `cutoff_hz`.

    If `cutoff_hz` is omitted, use the 99% effective bandwidth of `x`.
    """
    freqs, power = power_spectrum(x, fs)
    if cutoff_hz is None:
        cutoff_hz = effective_bandwidth(x, fs)
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    return float(np.sum(power[freqs > cutoff_hz]) / total)


def standardized_moments(x: np.ndarray) -> dict[str, float]:
    """Return standardized skewness, excess kurtosis, and sixth cumulant."""
    x = normalize_rms(x)
    m2 = float(np.mean(x**2))
    m3 = float(np.mean(x**3))
    m4 = float(np.mean(x**4))
    m6 = float(np.mean(x**6))
    if m2 <= 0.0:
        return {"gamma3": np.nan, "gamma4": np.nan, "gamma6": np.nan}
    gamma3 = m3 / (m2 ** 1.5)
    gamma4 = m4 / (m2**2) - 3.0
    # Sixth cumulant for centered data: k6 = mu6 - 15 mu4 mu2 - 10 mu3^2 + 30 mu2^3.
    k6 = m6 - 15.0 * m4 * m2 - 10.0 * (m3**2) + 30.0 * (m2**3)
    gamma6 = k6 / (m2**3)
    return {
        "gamma3": float(gamma3),
        "gamma4": float(gamma4),
        "gamma6": float(gamma6),
    }


def correlation_length(x: np.ndarray, max_lag: int = 512, threshold: float = 0.05) -> int:
    """First lag where absolute autocorrelation falls below `threshold`."""
    x = normalize_rms(x)
    max_lag = min(max_lag, x.size - 2)
    if max_lag <= 1:
        return 1
    denom = float(np.dot(x, x))
    if denom <= 0.0:
        return 1
    for lag in range(1, max_lag + 1):
        corr = float(np.dot(x[:-lag], x[lag:]) / denom)
        if abs(corr) < threshold:
            return lag
    return max_lag
