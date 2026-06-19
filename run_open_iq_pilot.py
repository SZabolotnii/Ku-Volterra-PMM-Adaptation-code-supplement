#!/usr/bin/env python3
"""Open-IQ pilot benchmark for Volterra-Kunchenko spectral adaptation.

This script starts the external-validation layer without relying on the incompletely
specified VOTTP pipeline. It uses reproducible complex-IQ scenarios that mirror public
RF datasets we plan to use next:

- Mendeley AMR-like frames: OFDM and QAM, 1024-IQ frame scale;
- Sub-GHz/SUN-OFDM-like frames: 2.048 MHz sampling scale;
- WiFi/ORACLE-like OFDM frames with longer memory.

The experiment is still controlled: clean IQ frames are passed through a known weak
complex nonlinear channel, so MSE/distortion to the clean reference can be reported. This
is the guard needed after the 54-variant sweep selected the aggressive output-difference
penalty.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

from spectral_metrics import standardized_moments


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 2026


def normalize_complex(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.complex128)
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    return x / max(rms, eps)


def qam_symbols(rng: np.random.Generator, n: int, order: int = 16) -> np.ndarray:
    if order == 4:
        levels = np.array([-1.0, 1.0])
    elif order == 16:
        levels = np.array([-3.0, -1.0, 1.0, 3.0])
    elif order == 64:
        levels = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0])
    else:
        raise ValueError("order must be one of {4, 16, 64}")
    z = rng.choice(levels, size=n) + 1j * rng.choice(levels, size=n)
    return normalize_complex(z)


def complex_ofdm(
    rng: np.random.Generator,
    n: int,
    nfft: int,
    subcarriers: int,
    qam_order: int = 16,
    cp: int = 0,
) -> np.ndarray:
    active_pos = np.unique(np.round(np.linspace(2, nfft // 2 - 2, subcarriers // 2)).astype(int))
    active_neg = nfft - active_pos
    active = np.concatenate([active_pos, active_neg])
    block_len = nfft + cp
    blocks = int(np.ceil(n / block_len))
    out = []
    for _ in range(blocks):
        freq = np.zeros(nfft, dtype=np.complex128)
        freq[active] = qam_symbols(rng, active.size, order=qam_order)
        block = np.fft.ifft(freq)
        if cp:
            block = np.concatenate([block[-cp:], block])
        out.append(block)
    return normalize_complex(np.concatenate(out)[:n])


def single_carrier_qam(
    rng: np.random.Generator,
    n: int,
    samples_per_symbol: int = 4,
    qam_order: int = 16,
    beta: float = 0.35,
) -> np.ndarray:
    n_symbols = int(np.ceil(n / samples_per_symbol)) + 16
    symbols = qam_symbols(rng, n_symbols, order=qam_order)
    up = np.zeros(n_symbols * samples_per_symbol, dtype=np.complex128)
    up[::samples_per_symbol] = symbols
    taps = signal.firwin(
        numtaps=8 * samples_per_symbol + 1,
        cutoff=(1.0 - beta) / samples_per_symbol,
        window="hann",
    )
    y = signal.lfilter(taps, [1.0], up)
    delay = len(taps) // 2
    return normalize_complex(y[delay : delay + n])


def complex_filtered_noise(
    rng: np.random.Generator,
    n: int,
    cutoff_norm: float = 0.35,
    distribution: str = "gaussian",
) -> np.ndarray:
    size = n + 1024
    if distribution == "gaussian":
        raw = rng.normal(size=size) + 1j * rng.normal(size=size)
    elif distribution == "laplace":
        raw = rng.laplace(size=size) + 1j * rng.laplace(size=size)
    else:
        raise ValueError("unknown distribution")
    b, a = signal.butter(4, cutoff_norm, btype="low")
    y = signal.filtfilt(b, a, raw.real) + 1j * signal.filtfilt(b, a, raw.imag)
    return normalize_complex(y[512 : 512 + n])


def complex_nonlinear_channel(
    x: np.ndarray,
    alpha3: float = 0.18,
    memory_mix: float = 0.04,
    iq_imbalance: complex = 0.04 - 0.02j,
) -> np.ndarray:
    x = normalize_complex(x)
    lag = np.concatenate([[0.0 + 0.0j], x[:-1]])
    y = x + alpha3 * x * np.abs(x) ** 2 + memory_mix * x * np.conj(lag)
    y = y + iq_imbalance * np.conj(y)
    return normalize_complex(y)


def iq_lag_features(x: np.ndarray, memory: int, include_bias: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=np.complex128)
    if x.size < memory:
        raise ValueError("signal length must be >= memory")
    rows = x.size - memory + 1
    lags = np.empty((rows, 2 * memory), dtype=float)
    for i in range(memory):
        lag = x[memory - 1 - i : x.size - i]
        lags[:, 2 * i] = lag.real
        lags[:, 2 * i + 1] = lag.imag
    cols = []
    if include_bias:
        cols.append(np.ones(rows))
    for i in range(lags.shape[1]):
        cols.append(lags[:, i])
    for i in range(lags.shape[1]):
        for j in range(i, lags.shape[1]):
            cols.append(lags[:, i] * lags[:, j])
    return np.column_stack(cols)


def fit_ridge(Phi: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    gram = Phi.T @ Phi
    rhs = Phi.T @ y
    penalty = ridge * np.eye(gram.shape[0])
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, rhs)


def fit_complex_ridge(Phi: np.ndarray, target: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    coef_re = fit_ridge(Phi, target.real, ridge)
    coef_im = fit_ridge(Phi, target.imag, ridge)
    return coef_re, coef_im


def predict_complex(Phi: np.ndarray, coef_re: np.ndarray, coef_im: np.ndarray) -> np.ndarray:
    return Phi @ coef_re + 1j * (Phi @ coef_im)


def complex_fit(
    clean: np.ndarray,
    observed: np.ndarray,
    memory: int,
    ridge: float,
    variant: str,
    base_strength: float = 1.0,
    diff_order: int = 3,
    penalty_mode: str = "output_diff",
) -> dict[str, Any]:
    Phi = iq_lag_features(observed, memory=memory, include_bias=True)
    target = np.asarray(clean, dtype=np.complex128)[memory - 1 :]
    stats_re = standardized_moments(observed.real)
    stats_im = standardized_moments(observed.imag)
    moment_size = min(
        6.0,
        0.5 * (abs(float(stats_re["gamma3"])) + abs(float(stats_im["gamma3"])))
        + 0.125 * (abs(float(stats_re["gamma4"])) + abs(float(stats_im["gamma4"]))),
    )
    leakage_strength = base_strength * (1.0 + moment_size)

    if variant == "mmse":
        coef_re, coef_im = fit_complex_ridge(Phi, target, ridge)
    elif variant == "fast_highpass":
        lhs = Phi.T @ Phi
        rhs_re = Phi.T @ target.real
        rhs_im = Phi.T @ target.imag
        d_phi = np.diff(Phi, n=diff_order, axis=0)
        lhs = lhs + leakage_strength * (d_phi.T @ d_phi)
        if penalty_mode == "residual_diff":
            d_target_re = np.diff(target.real, n=diff_order)
            d_target_im = np.diff(target.imag, n=diff_order)
            rhs_re = rhs_re + leakage_strength * (d_phi.T @ d_target_re)
            rhs_im = rhs_im + leakage_strength * (d_phi.T @ d_target_im)
        penalty = ridge * np.eye(lhs.shape[0])
        penalty[0, 0] = 0.0
        coef_re = np.linalg.solve(lhs + penalty, rhs_re)
        coef_im = np.linalg.solve(lhs + penalty, rhs_im)
    else:
        raise ValueError(f"unknown variant: {variant}")

    output = predict_complex(Phi, coef_re, coef_im)
    mse = float(np.mean(np.abs(target - output) ** 2))
    evm = float(np.sqrt(mse / max(float(np.mean(np.abs(target) ** 2)), 1e-12)))
    return {
        "output": output,
        "target": target,
        "coef_re": coef_re,
        "coef_im": coef_im,
        "mse": mse,
        "evm": evm,
        "leakage_strength": float(leakage_strength),
        "gamma3_re": float(stats_re["gamma3"]),
        "gamma4_re": float(stats_re["gamma4"]),
        "gamma3_im": float(stats_im["gamma3"]),
        "gamma4_im": float(stats_im["gamma4"]),
        "feature_count": int(Phi.shape[1]),
    }


def complex_effective_bandwidth(x: np.ndarray, fs: float, energy_fraction: float = 0.99) -> float:
    x = normalize_complex(x)
    spec = np.fft.fft(x)
    power = np.abs(spec) ** 2
    freqs = np.fft.fftfreq(x.size, d=1.0 / fs)
    order = np.argsort(np.abs(freqs))
    cumulative = np.cumsum(power[order])
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    idx = int(np.searchsorted(cumulative, energy_fraction * total, side="left"))
    return float(np.abs(freqs[order[min(idx, order.size - 1)]]))


def bandwidth_report_complex(before: np.ndarray, after: np.ndarray, fs: float) -> dict[str, float]:
    b_before = complex_effective_bandwidth(before, fs)
    b_after = complex_effective_bandwidth(after, fs)
    if b_before <= 0.0 or b_after <= 0.0:
        delta_b = np.nan
        delta_eta = np.nan
    else:
        delta_b = 100.0 * (b_after / b_before - 1.0)
        delta_eta = 100.0 * (b_before / b_after - 1.0)
    return {
        "B_before_hz": float(b_before),
        "B_after_hz": float(b_after),
        "DeltaB_pct": float(delta_b),
        "DeltaEta_pct": float(delta_eta),
    }


def scenario_grid() -> list[dict[str, Any]]:
    return [
        {
            "scenario": "mendeley_like_ofdm_1024",
            "source_family": "Mendeley AMR style",
            "fs": 2_400_000.0,
            "n": 1024,
            "memory": 4,
            "alpha3": 0.18,
            "generator": "ofdm",
            "nfft": 128,
            "subcarriers": 48,
            "qam_order": 16,
            "cp": 8,
        },
        {
            "scenario": "mendeley_like_qam_1024",
            "source_family": "Mendeley AMR style",
            "fs": 2_400_000.0,
            "n": 1024,
            "memory": 4,
            "alpha3": 0.18,
            "generator": "qam",
            "samples_per_symbol": 4,
            "qam_order": 16,
        },
        {
            "scenario": "subghz_sun_ofdm_2048",
            "source_family": "Sub-GHz SUN-OFDM style",
            "fs": 2_048_000.0,
            "n": 2048,
            "memory": 5,
            "alpha3": 0.20,
            "generator": "ofdm",
            "nfft": 256,
            "subcarriers": 72,
            "qam_order": 4,
            "cp": 16,
        },
        {
            "scenario": "oracle_wifi_like_ofdm_4096",
            "source_family": "ORACLE/WiSig WiFi style",
            "fs": 5_000_000.0,
            "n": 4096,
            "memory": 6,
            "alpha3": 0.16,
            "generator": "ofdm",
            "nfft": 256,
            "subcarriers": 64,
            "qam_order": 16,
            "cp": 16,
        },
        {
            "scenario": "complex_laplace_noise_4096",
            "source_family": "noise-like control",
            "fs": 2_400_000.0,
            "n": 4096,
            "memory": 4,
            "alpha3": 0.20,
            "generator": "noise",
            "distribution": "laplace",
        },
    ]


def make_clean(cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    if cfg["generator"] == "ofdm":
        return complex_ofdm(
            rng,
            n=int(cfg["n"]),
            nfft=int(cfg["nfft"]),
            subcarriers=int(cfg["subcarriers"]),
            qam_order=int(cfg["qam_order"]),
            cp=int(cfg.get("cp", 0)),
        )
    if cfg["generator"] == "qam":
        return single_carrier_qam(
            rng,
            n=int(cfg["n"]),
            samples_per_symbol=int(cfg["samples_per_symbol"]),
            qam_order=int(cfg["qam_order"]),
        )
    if cfg["generator"] == "noise":
        return complex_filtered_noise(
            rng,
            n=int(cfg["n"]),
            distribution=str(cfg.get("distribution", "gaussian")),
        )
    raise ValueError(f"unknown generator: {cfg['generator']}")


def run_one(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    clean = make_clean(cfg, rng)
    observed = complex_nonlinear_channel(clean, alpha3=float(cfg["alpha3"]))
    memory = int(cfg["memory"])
    before = observed[memory - 1 :]

    t0 = time.perf_counter()
    mmse = complex_fit(clean, observed, memory=memory, ridge=1e-4, variant="mmse")
    mmse_time = time.perf_counter() - t0
    mmse_metrics = bandwidth_report_complex(before, mmse["output"], fs=float(cfg["fs"]))

    variants = variant_grid()
    rows = []
    for variant in variants:
        t0 = time.perf_counter()
        fit = complex_fit(
            clean,
            observed,
            memory=memory,
            ridge=1e-4,
            variant="fast_highpass",
            base_strength=float(variant["base_strength"]),
            diff_order=int(variant["diff_order"]),
            penalty_mode=str(variant["penalty_mode"]),
        )
        fit_time = time.perf_counter() - t0
        metrics = bandwidth_report_complex(before, fit["output"], fs=float(cfg["fs"]))
        rows.append(
            {
                "scenario": str(cfg["scenario"]),
                "source_family": str(cfg["source_family"]),
                "seed": int(seed),
                "n": int(cfg["n"]),
                "memory": memory,
                "fs": float(cfg["fs"]),
                "variant": str(variant["variant"]),
                "mmse_DeltaB_pct": float(mmse_metrics["DeltaB_pct"]),
                "candidate_DeltaB_pct": float(metrics["DeltaB_pct"]),
                "improvement_DeltaB_pp": float(mmse_metrics["DeltaB_pct"] - metrics["DeltaB_pct"]),
                "mmse_DeltaEta_pct": float(mmse_metrics["DeltaEta_pct"]),
                "candidate_DeltaEta_pct": float(metrics["DeltaEta_pct"]),
                "improvement_DeltaEta_pp": float(metrics["DeltaEta_pct"] - mmse_metrics["DeltaEta_pct"]),
                "mmse_mse": float(mmse["mse"]),
                "candidate_mse": float(fit["mse"]),
                "mse_ratio_candidate_over_mmse": float(fit["mse"] / max(float(mmse["mse"]), 1e-18)),
                "mmse_evm": float(mmse["evm"]),
                "candidate_evm": float(fit["evm"]),
                "mmse_time_s": float(mmse_time),
                "candidate_time_s": float(fit_time),
                "runtime_ratio": float(fit_time / max(mmse_time, 1e-12)),
                "feature_count": int(fit["feature_count"]),
                "leakage_strength": float(fit["leakage_strength"]),
                "gamma3_re": float(fit["gamma3_re"]),
                "gamma4_re": float(fit["gamma4_re"]),
                "gamma3_im": float(fit["gamma3_im"]),
                "gamma4_im": float(fit["gamma4_im"]),
            }
        )
    return rows


def variant_grid() -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for base_strength in (0.01, 0.02, 0.05, 0.10, 0.20):
        variants.append(
            {
                "variant": f"fast_residual_diff_d2_b{base_strength:g}",
                "base_strength": base_strength,
                "diff_order": 2,
                "penalty_mode": "residual_diff",
            }
        )
    for penalty_mode in ("output_diff",):
        for diff_order in (1, 2, 3):
            for base_strength in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00):
                variants.append(
                    {
                        "variant": f"fast_{penalty_mode}_d{diff_order}_b{base_strength:g}",
                        "base_strength": base_strength,
                        "diff_order": diff_order,
                        "penalty_mode": penalty_mode,
                    }
                )
    return variants


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["scenario", "source_family", "variant"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            median_mmse_DeltaB=("mmse_DeltaB_pct", "median"),
            median_candidate_DeltaB=("candidate_DeltaB_pct", "median"),
            median_improvement_DeltaB_pp=("improvement_DeltaB_pp", "median"),
            median_mmse_DeltaEta=("mmse_DeltaEta_pct", "median"),
            median_candidate_DeltaEta=("candidate_DeltaEta_pct", "median"),
            median_improvement_DeltaEta_pp=("improvement_DeltaEta_pp", "median"),
            median_mse_ratio=("mse_ratio_candidate_over_mmse", "median"),
            max_mse_ratio=("mse_ratio_candidate_over_mmse", "max"),
            median_candidate_evm=("candidate_evm", "median"),
            median_runtime_ratio=("runtime_ratio", "median"),
            share_spectral_worse=("improvement_DeltaB_pp", lambda s: float(np.mean(np.asarray(s) < 0.0))),
        )
    )


def rank(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, sub in summary.groupby("variant"):
        spectral_pass = sub[
            (sub["median_improvement_DeltaB_pp"] >= 5.0)
            | (sub["median_improvement_DeltaEta_pp"] >= 5.0)
        ]
        distortion_pass = sub[sub["median_mse_ratio"] <= 1.25]
        rows.append(
            {
                "variant": variant,
                "spectral_pass_cells": int(spectral_pass.shape[0]),
                "distortion_pass_cells": int(distortion_pass.shape[0]),
                "total_cells": int(sub.shape[0]),
                "median_improvement_DeltaB_pp": float(sub["median_improvement_DeltaB_pp"].median()),
                "median_improvement_DeltaEta_pp": float(sub["median_improvement_DeltaEta_pp"].median()),
                "max_median_mse_ratio": float(sub["median_mse_ratio"].max()),
                "max_share_spectral_worse": float(sub["share_spectral_worse"].max()),
                "max_median_runtime_ratio": float(sub["median_runtime_ratio"].max()),
            }
        )
    ranking = pd.DataFrame(rows)
    ranking["passes_open_iq_pilot"] = (
        (ranking["spectral_pass_cells"] >= 3)
        & (ranking["distortion_pass_cells"] == ranking["total_cells"])
        & (ranking["max_share_spectral_worse"] <= 0.25)
    )
    ranking["comparison_score"] = (
        ranking["passes_open_iq_pilot"].astype(int) * 10_000
        + ranking["median_improvement_DeltaB_pp"]
        + 0.20 * ranking["median_improvement_DeltaEta_pp"]
        - 10.0 * np.maximum(ranking["max_median_mse_ratio"] - 1.0, 0.0)
        - 0.05 * ranking["max_median_runtime_ratio"]
    )
    return ranking.sort_values("comparison_score", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    for cfg_idx, cfg in enumerate(scenario_grid()):
        for seed_idx in range(args.seeds):
            rows.extend(run_one(cfg, SEED + cfg_idx * 1000 + seed_idx))

    runs = pd.DataFrame(rows)
    summary = summarize(runs)
    ranking = rank(summary)

    runs_path = RESULTS / "open_iq_pilot_runs.csv"
    summary_path = RESULTS / "open_iq_pilot_summary.csv"
    ranking_path = RESULTS / "open_iq_pilot_ranking.csv"
    report_path = RESULTS / "open_iq_pilot_report.json"
    runs.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)
    ranking.to_csv(ranking_path, index=False)
    report = {
        "seed": SEED,
        "n_scenarios": len(scenario_grid()),
        "n_variants": len(variant_grid()),
        "n_seeds_per_scenario": int(args.seeds),
        "n_runs": int(runs.shape[0]),
        "method_note": (
            "Controlled complex-IQ pilot using public-dataset-like signal families; "
            "real HDF5/SigMF dataset ingestion is the next validation layer."
        ),
        "distortion_guard": "median candidate MSE must be <= 1.25x MMSE for pilot pass",
        "outputs": {
            "runs": str(runs_path),
            "summary": str(summary_path),
            "ranking": str(ranking_path),
        },
        "top_variants": ranking.head(3).to_dict(orient="records"),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
