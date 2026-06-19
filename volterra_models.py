"""Volterra feature construction and MMSE/ridge fitting utilities."""

from __future__ import annotations

import numpy as np


def symmetric_pairs(memory: int) -> list[tuple[int, int]]:
    """Pairs for a symmetric second-order Volterra kernel."""
    return [(i, j) for i in range(memory) for j in range(i, memory)]


def feature_count(memory: int, include_bias: bool = False) -> int:
    """Number of first- and second-order symmetric Volterra features."""
    count = memory + memory * (memory + 1) // 2
    return count + (1 if include_bias else 0)


def lag_matrix(x: np.ndarray, memory: int) -> np.ndarray:
    """Return rows [x[n], x[n-1], ..., x[n-M+1]] for n=M-1..N-1."""
    x = np.asarray(x, dtype=float)
    if memory < 1:
        raise ValueError("memory must be >= 1")
    if x.size < memory:
        raise ValueError("signal length must be >= memory")
    rows = x.size - memory + 1
    out = np.empty((rows, memory), dtype=float)
    for i in range(memory):
        out[:, i] = x[memory - 1 - i : x.size - i]
    return out


def volterra_features(x: np.ndarray, memory: int, include_bias: bool = True) -> np.ndarray:
    """Build symmetric second-order Volterra feature matrix."""
    lags = lag_matrix(x, memory)
    cols = []
    if include_bias:
        cols.append(np.ones(lags.shape[0]))
    for i in range(memory):
        cols.append(lags[:, i])
    for i, j in symmetric_pairs(memory):
        cols.append(lags[:, i] * lags[:, j])
    return np.column_stack(cols)


def fit_ridge(Phi: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Fit ridge-normal equations for Volterra/MMSE coefficients."""
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float)
    gram = Phi.T @ Phi
    rhs = Phi.T @ y
    penalty = ridge * np.eye(gram.shape[0])
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, rhs)


def fit_weighted_ridge(
    Phi: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Fit weighted ridge-normal equations."""
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or weights.size != y.size:
        raise ValueError("weights must be a vector aligned with y")
    sqrt_w = np.sqrt(np.clip(weights, 1e-8, None))
    Phi_w = Phi * sqrt_w[:, None]
    y_w = y * sqrt_w
    return fit_ridge(Phi_w, y_w, ridge=ridge)


def predict(Phi: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Evaluate a fitted Volterra model."""
    return np.asarray(Phi, dtype=float) @ np.asarray(coef, dtype=float)


def condition_number(Phi: np.ndarray, ridge: float = 0.0) -> float:
    """Condition number of the Gram matrix."""
    gram = np.asarray(Phi, dtype=float).T @ np.asarray(Phi, dtype=float)
    if ridge:
        gram = gram + ridge * np.eye(gram.shape[0])
    return float(np.linalg.cond(gram))


def mmse_compensate(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    ridge: float = 1e-4,
) -> dict[str, np.ndarray | float]:
    """Fit a second-order Volterra model from observed signal to clean target.

    This is a conservative baseline harness for source-replication work; it is not a PMM
    implementation.
    """
    Phi = volterra_features(observed, memory=memory, include_bias=True)
    target = np.asarray(clean, dtype=float)[memory - 1 :]
    coef = fit_ridge(Phi, target, ridge=ridge)
    yhat = predict(Phi, coef)
    mse = float(np.mean((target - yhat) ** 2))
    return {
        "output": yhat,
        "target": target,
        "coef": coef,
        "mse": mse,
        "condition_number": condition_number(Phi, ridge=ridge),
    }


def weighted_compensate(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    weights: np.ndarray,
    ridge: float = 1e-4,
) -> dict[str, np.ndarray | float]:
    """Fit a weighted second-order Volterra model from observed signal to clean target."""
    Phi = volterra_features(observed, memory=memory, include_bias=True)
    target = np.asarray(clean, dtype=float)[memory - 1 :]
    aligned_weights = np.asarray(weights, dtype=float)[memory - 1 :]
    coef = fit_weighted_ridge(Phi, target, aligned_weights, ridge=ridge)
    yhat = predict(Phi, coef)
    mse = float(np.mean((target - yhat) ** 2))
    return {
        "output": yhat,
        "target": target,
        "coef": coef,
        "mse": mse,
        "condition_number": condition_number(Phi, ridge=ridge),
    }
