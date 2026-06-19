"""Decision helpers and candidate estimators for Volterra-PMM verification.

The module contains two tested D1 candidates:
- a weak moment-cumulant weighted Volterra surrogate;
- a PMM-regression candidate with theta=h and residual-score estimating equations.

Neither candidate proves spectral optimality. The negative G3/G6 evidence is part of the
manuscript result and motivates a later PMM criterion tied directly to B_eff or leakage.
"""

from __future__ import annotations

import numpy as np

from spectral_metrics import effective_bandwidth, normalize_rms, standardized_moments
from volterra_models import condition_number, predict, volterra_features, weighted_compensate


def dispatch_mode(
    gamma3: float,
    gamma4: float,
    gamma6: float | None = None,
    skew_threshold: float = 0.10,
    kurt_threshold: float = 0.20,
    sixth_threshold: float = 2.0,
) -> str:
    """Select a conservative moment-cumulant mode."""
    if gamma6 is not None and abs(gamma6) > sixth_threshold * 10:
        return "MOMENT_UNSTABLE"
    if abs(gamma3) < skew_threshold and abs(gamma4) < kurt_threshold:
        return "MMSE_GAUSSIAN_FALLBACK"
    if abs(gamma3) >= skew_threshold:
        return "PMM2_ASYMMETRIC_CANDIDATE"
    if abs(gamma4) >= kurt_threshold:
        return "PMM3_SYMMETRIC_CANDIDATE"
    return "MMSE_GAUSSIAN_FALLBACK"


D1_STATUS = {
    "decision": "not_full_pmm_yet",
    "method_name": "moment-cumulant weighted Volterra candidate",
    "reason": "theta, F_S(theta), and b(theta) remain to be specified for a full PMM claim",
}


D1_PMM_REGRESSION_STATUS = {
    "decision": "theta_is_kernel_vector_h",
    "method_name": "PMM regression Volterra candidate",
    "theta": "h in y[n] = <h, Phi(x_n)> + eps[n]",
    "estimating_equation": "Phi^T psi((y - Phi h)/sigma) = 0",
    "scope": "candidate implementation for PMM2/PMM3 residual-score equations; not yet a proof of spectral optimality",
}


D1_SPECTRAL_STATUS = {
    "decision": "theta_is_kernel_vector_h_with_spectral_proxy",
    "method_name": "spectral-objective Volterra-PMM candidate",
    "theta": "h in y[n] = <h, Phi(x_n)> + eps[n]",
    "objective": "min_h sum_f w_f |FFT(Phi h - clean)_f|^2 + lambda ||h||^2",
    "spectral_proxy": "w_f increases above the clean-reference B_eff cutoff",
    "scope": "candidate D1 linked to spectral leakage; still empirical, not a proof of PMM optimality",
}


D1_FAST_SPECTRAL_STATUS = {
    "decision": "theta_is_kernel_vector_h_with_fast_highpass_proxy",
    "method_name": "fast high-pass Volterra-PMM spectral proxy",
    "theta": "h in y[n] = <h, Phi(x_n)> + eps[n]",
    "objective": (
        "min_h ||Phi h - clean||^2 + rho ||Delta^2(Phi h - clean)||^2 "
        "+ lambda ||h||^2"
    ),
    "spectral_proxy": "second differences approximate a high-frequency leakage penalty",
    "scope": (
        "computational approximation to the FFT-weighted spectral objective; empirical "
        "candidate, not a proof of PMM optimality"
    ),
}


def moment_weights(x: np.ndarray) -> tuple[np.ndarray, dict[str, float | str]]:
    """Sample weights for the MCW Volterra candidate.

    This is deliberately weaker than full PMM. It uses the PMM2/PMM3 dispatch idea to form
    bounded score-like sample weights while keeping the same second-order Volterra basis.
    """
    z = normalize_rms(x)
    stats = standardized_moments(z)
    mode = dispatch_mode(**stats)
    if mode == "MMSE_GAUSSIAN_FALLBACK" or mode == "MOMENT_UNSTABLE":
        weights = np.ones_like(z)
        strength = 0.0
    elif mode == "PMM2_ASYMMETRIC_CANDIDATE":
        strength = min(0.75, abs(float(stats["gamma3"])) / 2.0)
        weights = 1.0 + strength * np.sign(float(stats["gamma3"])) * z
    else:
        strength = min(0.75, abs(float(stats["gamma4"])) / 3.0)
        weights = 1.0 + strength * np.sign(float(stats["gamma4"])) * (z * z - 1.0)
    weights = np.clip(weights, 0.25, 4.0)
    weights = weights / np.mean(weights)
    return weights, {
        **stats,
        "dispatch_mode": mode,
        "weight_strength": float(strength),
        "weight_min": float(np.min(weights)),
        "weight_max": float(np.max(weights)),
    }


def mcw_compensate(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    ridge: float = 1e-4,
) -> dict[str, np.ndarray | float | str]:
    """Moment-cumulant weighted Volterra candidate."""
    weights, info = moment_weights(observed)
    fit = weighted_compensate(clean=clean, observed=observed, memory=memory, weights=weights, ridge=ridge)
    return {**fit, **info}


def _score_coefficients(stats: dict[str, float]) -> tuple[str, float, dict[str, float | str]]:
    """Select PMM2/PMM3 residual-score polynomial and coefficient.

    PMM2 uses psi(z)=z+a(z^2-1), a=-gamma3/(gamma4+2).
    PMM3 uses psi(z)=z+a(z^3-3z), a=-gamma4/(gamma6+9gamma4+6).
    """
    gamma3 = float(stats["gamma3"])
    gamma4 = float(stats["gamma4"])
    gamma6 = float(stats["gamma6"])
    if abs(gamma3) >= 0.10 and gamma4 + 2.0 > 0.10:
        a = -gamma3 / (gamma4 + 2.0)
        return "PMM2_RESIDUAL_SCORE", float(a), {"score_denominator": float(gamma4 + 2.0)}
    denom3 = gamma6 + 9.0 * gamma4 + 6.0
    if abs(gamma4) >= 0.20 and abs(gamma6) < 100.0 and denom3 > 0.10:
        a = -gamma4 / denom3
        return "PMM3_RESIDUAL_SCORE", float(a), {"score_denominator": float(denom3)}
    return "MMSE_RESIDUAL_FALLBACK", 0.0, {"score_denominator": 0.0}


def _psi(z: np.ndarray, mode: str, a: float) -> np.ndarray:
    if mode == "PMM2_RESIDUAL_SCORE":
        return z + a * (z * z - 1.0)
    if mode == "PMM3_RESIDUAL_SCORE":
        return z + a * (z**3 - 3.0 * z)
    return z


def _psi_prime(z: np.ndarray, mode: str, a: float) -> np.ndarray:
    if mode == "PMM2_RESIDUAL_SCORE":
        return 1.0 + 2.0 * a * z
    if mode == "PMM3_RESIDUAL_SCORE":
        return 1.0 + a * (3.0 * z * z - 3.0)
    return np.ones_like(z)


def pmm_regression_compensate(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    initial_coef: np.ndarray,
    ridge: float = 1e-4,
    max_iter: int = 8,
    damping: float = 0.5,
) -> dict[str, np.ndarray | float | str]:
    """PMM-regression candidate for the Volterra kernel vector h.

    The parameter is theta=h in y=Phi h + eps. We solve a damped Newton version of
    Phi^T psi((y-Phi h)/sigma)=0 using PMM2/PMM3 residual-score polynomials.
    """
    Phi = volterra_features(observed, memory=memory, include_bias=True)
    target = np.asarray(clean, dtype=float)[memory - 1 :]
    h = np.asarray(initial_coef, dtype=float).copy()
    initial_resid = target - predict(Phi, h)
    scale = float(np.std(initial_resid))
    if not np.isfinite(scale) or scale < 1e-10:
        scale = 1.0
    stats = standardized_moments(initial_resid)
    mode, a, info = _score_coefficients(stats)
    if mode == "MMSE_RESIDUAL_FALLBACK":
        yhat = predict(Phi, h)
        return {
            "output": yhat,
            "target": target,
            "coef": h,
            "mse": float(np.mean((target - yhat) ** 2)),
            "residual_mode": mode,
            "score_a": float(a),
            **stats,
            **info,
            "iterations": 0,
        }

    for iteration in range(1, max_iter + 1):
        resid = target - predict(Phi, h)
        z = resid / scale
        psi_z = _psi(z, mode, a)
        deriv = _psi_prime(z, mode, a)
        # Keep Newton system numerically stable. Negative derivatives are allowed in the
        # analytic score, but clipping makes this a conservative candidate rather than a
        # fragile root finder.
        w = np.clip(deriv, 0.05, 20.0)
        lhs = Phi.T @ (w[:, None] * Phi) + ridge * np.eye(Phi.shape[1])
        lhs[0, 0] -= ridge
        rhs = scale * (Phi.T @ psi_z)
        try:
            step = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            break
        h = h + damping * step
        if float(np.linalg.norm(step)) < 1e-8:
            break

    yhat = predict(Phi, h)
    return {
        "output": yhat,
        "target": target,
        "coef": h,
        "mse": float(np.mean((target - yhat) ** 2)),
        "residual_mode": mode,
        "score_a": float(a),
        **stats,
        **info,
        "iterations": iteration,
    }


def _frequency_weights(
    target: np.ndarray,
    fs: float,
    leakage_strength: float,
    energy_fraction: float = 0.99,
    weight_power: float = 2.0,
    max_weight: float = 32.0,
) -> tuple[np.ndarray, float]:
    cutoff_hz = effective_bandwidth(target, fs=fs, energy_fraction=energy_fraction)
    freqs = np.fft.rfftfreq(target.size, d=1.0 / fs)
    if cutoff_hz <= 0.0:
        return np.ones_like(freqs), float(cutoff_hz)
    scaled = np.maximum(freqs / cutoff_hz - 1.0, 0.0)
    weights = 1.0 + leakage_strength * (scaled**weight_power)
    return np.clip(weights, 1.0, max_weight), float(cutoff_hz)


def spectral_objective_compensate(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    fs: float,
    ridge: float = 1e-4,
    base_strength: float = 1.0,
    energy_fraction: float = 0.99,
    weight_power: float = 2.0,
    max_weight: float = 32.0,
) -> dict[str, np.ndarray | float | str]:
    """Fit a Volterra kernel using a differentiable spectral-leakage proxy.

    This candidate keeps theta=h, but the least-squares equations are assembled after an
    FFT transform. Frequencies above the clean-reference B_eff cutoff receive larger
    weights, so the fitted kernel is selected for spectral leakage rather than residual
    moments alone.
    """
    Phi = volterra_features(observed, memory=memory, include_bias=True)
    target = np.asarray(clean, dtype=float)[memory - 1 :]
    stats = standardized_moments(observed)
    moment_size = min(6.0, abs(float(stats["gamma3"])) + 0.25 * abs(float(stats["gamma4"])))
    leakage_strength = base_strength * (1.0 + moment_size)
    weights, cutoff_hz = _frequency_weights(
        target,
        fs=fs,
        leakage_strength=leakage_strength,
        energy_fraction=energy_fraction,
        weight_power=weight_power,
        max_weight=max_weight,
    )

    f_phi = np.fft.rfft(Phi, axis=0)
    f_target = np.fft.rfft(target)
    one_sided_factor = np.ones_like(weights)
    if weights.size > 2:
        one_sided_factor[1:-1] = 2.0
    w = weights * one_sided_factor

    lhs_complex = f_phi.conj().T @ (w[:, None] * f_phi)
    rhs_complex = f_phi.conj().T @ (w * f_target)
    lhs = np.real(lhs_complex) / target.size
    rhs = np.real(rhs_complex) / target.size
    penalty = ridge * np.eye(lhs.shape[0])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(lhs + penalty, rhs)
    yhat = predict(Phi, coef)
    return {
        "output": yhat,
        "target": target,
        "coef": coef,
        "mse": float(np.mean((target - yhat) ** 2)),
        "spectral_mode": "SPECTRAL_LEAKAGE_WEIGHTED",
        "spectral_cutoff_hz": cutoff_hz,
        "leakage_strength": float(leakage_strength),
        "energy_fraction": float(energy_fraction),
        "weight_power": float(weight_power),
        "max_weight": float(max_weight),
        "condition_number": condition_number(Phi, ridge=ridge),
        **stats,
    }


def fast_highpass_proxy_compensate(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    ridge: float = 1e-4,
    base_strength: float = 0.05,
    diff_order: int = 2,
    penalty_mode: str = "residual_diff",
) -> dict[str, np.ndarray | float | str]:
    """Fit a Volterra kernel with a cheap high-frequency residual proxy.

    The full spectral candidate forms FFT(Phi) and applies frequency-dependent weights.
    This approximation uses Parseval-style intuition in the time domain: second differences
    emphasize high-frequency residual content, so the ridge system gets one additional
    normal-equation block for Delta^2(Phi h - clean). It is intended to revisit the G6
    complexity gate while preserving the same scientific target, not to replace the
    formally clearer FFT-weighted diagnostic.
    """
    if diff_order < 1:
        raise ValueError("diff_order must be >= 1")
    if penalty_mode not in {"residual_diff", "output_diff"}:
        raise ValueError("penalty_mode must be 'residual_diff' or 'output_diff'")

    Phi = volterra_features(observed, memory=memory, include_bias=True)
    target = np.asarray(clean, dtype=float)[memory - 1 :]
    stats = standardized_moments(observed)
    moment_size = min(6.0, abs(float(stats["gamma3"])) + 0.25 * abs(float(stats["gamma4"])))
    leakage_strength = base_strength * (1.0 + moment_size)

    lhs = Phi.T @ Phi
    rhs = Phi.T @ target
    d_phi = np.diff(Phi, n=diff_order, axis=0)
    lhs = lhs + leakage_strength * (d_phi.T @ d_phi)
    if penalty_mode == "residual_diff":
        d_target = np.diff(target, n=diff_order)
        rhs = rhs + leakage_strength * (d_phi.T @ d_target)

    penalty = ridge * np.eye(lhs.shape[0])
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(lhs + penalty, rhs)
    yhat = predict(Phi, coef)
    return {
        "output": yhat,
        "target": target,
        "coef": coef,
        "mse": float(np.mean((target - yhat) ** 2)),
        "spectral_mode": "FAST_HIGHPASS_DIFFERENCE",
        "leakage_strength": float(leakage_strength),
        "diff_order": int(diff_order),
        "penalty_mode": penalty_mode,
        **stats,
    }
