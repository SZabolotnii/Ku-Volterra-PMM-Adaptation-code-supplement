#!/usr/bin/env python3
"""Controlled benchmark for the fast high-pass Volterra-PMM spectral proxy.

This candidate approximates the FFT-weighted spectral objective with a time-domain
second-difference penalty. Its purpose is to test whether the positive G3/G4/G5 result of
the spectral-objective candidate can be retained while revisiting the G6 complexity gate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pmm_volterra import D1_FAST_SPECTRAL_STATUS, fast_highpass_proxy_compensate
from run_controlled_benchmark import BENCHMARKS, FS, ROBUSTNESS_GRID, SEED, make_clean_signal
from signal_generators import nonlinear_channel
from spectral_metrics import bandwidth_report
from volterra_models import mmse_compensate


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def one_run(cfg: dict, seed: int) -> dict[str, float | str | int]:
    rng = np.random.default_rng(seed)
    clean = make_clean_signal(cfg, rng)
    observed = nonlinear_channel(clean, alpha3=float(cfg["alpha3"]))
    memory = int(cfg["memory"])

    t0 = time.perf_counter()
    mmse = mmse_compensate(clean=clean, observed=observed, memory=memory, ridge=1e-4)
    mmse_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast = fast_highpass_proxy_compensate(
        clean=clean,
        observed=observed,
        memory=memory,
        ridge=1e-4,
        base_strength=0.05,
        diff_order=2,
    )
    fast_time = time.perf_counter() - t0

    before = observed[memory - 1 :]
    mmse_metrics = bandwidth_report(before, np.asarray(mmse["output"], dtype=float), FS)
    fast_metrics = bandwidth_report(before, np.asarray(fast["output"], dtype=float), FS)
    coef_mmse = np.asarray(mmse["coef"], dtype=float)
    coef_fast = np.asarray(fast["coef"], dtype=float)
    return {
        "scenario": str(cfg["scenario"]),
        "family": str(cfg["family"]),
        "seed": seed,
        "memory": memory,
        "n": int(cfg["n"]),
        "alpha3": float(cfg["alpha3"]),
        "signal_gamma3": float(fast["gamma3"]),
        "signal_gamma4": float(fast["gamma4"]),
        "signal_gamma6": float(fast["gamma6"]),
        "fast_mode": str(fast["spectral_mode"]),
        "leakage_strength": float(fast["leakage_strength"]),
        "diff_order": int(fast["diff_order"]),
        "mmse_DeltaB_pct": mmse_metrics["DeltaB_pct"],
        "fast_DeltaB_pct": fast_metrics["DeltaB_pct"],
        "mmse_DeltaEta_pct": mmse_metrics["DeltaEta_pct"],
        "fast_DeltaEta_pct": fast_metrics["DeltaEta_pct"],
        "improvement_DeltaB_pp": mmse_metrics["DeltaB_pct"] - fast_metrics["DeltaB_pct"],
        "improvement_DeltaEta_pp": fast_metrics["DeltaEta_pct"] - mmse_metrics["DeltaEta_pct"],
        "mmse_mse": float(mmse["mse"]),
        "fast_mse": float(fast["mse"]),
        "mmse_time_s": mmse_time,
        "fast_time_s": fast_time,
        "runtime_ratio": fast_time / max(mmse_time, 1e-12),
        **{f"mmse_coef_{i}": float(v) for i, v in enumerate(coef_mmse)},
        **{f"fast_coef_{i}": float(v) for i, v in enumerate(coef_fast)},
    }


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    def dominant_mode(s: pd.Series) -> str:
        return str(s.value_counts().index[0])

    summary = (
        rows.groupby(["scenario", "family"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            dominant_fast_mode=("fast_mode", dominant_mode),
            median_mmse_DeltaB=("mmse_DeltaB_pct", "median"),
            median_fast_DeltaB=("fast_DeltaB_pct", "median"),
            median_improvement_DeltaB_pp=("improvement_DeltaB_pp", "median"),
            median_mmse_DeltaEta=("mmse_DeltaEta_pct", "median"),
            median_fast_DeltaEta=("fast_DeltaEta_pct", "median"),
            median_improvement_DeltaEta_pp=("improvement_DeltaEta_pp", "median"),
            share_fast_worse=("improvement_DeltaB_pp", lambda s: float(np.mean(np.asarray(s) < 0))),
            median_runtime_ratio=("runtime_ratio", "median"),
            median_signal_gamma3=("signal_gamma3", "median"),
            median_signal_gamma4=("signal_gamma4", "median"),
            median_leakage_strength=("leakage_strength", "median"),
        )
    )
    coef_rows = []
    for scenario, sub in rows.groupby("scenario"):
        mmse_cols = [c for c in rows.columns if c.startswith("mmse_coef_")]
        fast_cols = [c for c in rows.columns if c.startswith("fast_coef_")]
        mmse_var = float(np.nanmean(np.var(sub[mmse_cols].to_numpy(dtype=float), axis=0)))
        fast_var = float(np.nanmean(np.var(sub[fast_cols].to_numpy(dtype=float), axis=0)))
        coef_rows.append(
            {
                "scenario": scenario,
                "kernel_variance_ratio_fast_over_mmse": fast_var / max(mmse_var, 1e-18),
            }
        )
    return summary.merge(pd.DataFrame(coef_rows), on="scenario", how="left")


def robustness_rows(n_seeds: int) -> pd.DataFrame:
    rows = []
    for idx, (name, dist, n, memory, alpha3) in enumerate(ROBUSTNESS_GRID):
        cfg = {
            "scenario": name,
            "family": "robustness",
            "distribution": dist,
            "n": n,
            "memory": memory,
            "alpha3": alpha3,
        }
        for seed_idx in range(n_seeds):
            rows.append(one_run(cfg, SEED + 40_000 + idx * 100 + seed_idx))
    return pd.DataFrame(rows)


def gate_report(summary: pd.DataFrame, robustness: pd.DataFrame) -> dict:
    non_gaussian = summary.loc[summary["family"] == "non_gaussian_noise_like"].copy()
    payoff = non_gaussian[
        (non_gaussian["median_improvement_DeltaB_pp"] >= 5.0)
        | (non_gaussian["median_improvement_DeltaEta_pp"] >= 5.0)
    ].copy()
    payoff = payoff[
        (payoff["kernel_variance_ratio_fast_over_mmse"] <= 0.90)
        & (payoff["share_fast_worse"] <= 0.25)
    ]
    g3_status = "PASS" if payoff.shape[0] >= 2 else "FAIL"

    structured = summary.loc[summary["scenario"] == "ofdm_full"].iloc[0]
    g4_status = (
        "PASS"
        if structured["median_fast_DeltaB"] <= structured["median_mmse_DeltaB"] + 1.0
        and structured["median_fast_DeltaEta"] >= structured["median_mmse_DeltaEta"] - 1.0
        else "FAIL"
    )

    robust_summary = summarize(robustness)
    robust_pass_cells = robust_summary[
        (robust_summary["median_improvement_DeltaB_pp"] >= 0.0)
        | (robust_summary["median_improvement_DeltaEta_pp"] >= 0.0)
    ]
    g5_status = "PASS" if robust_pass_cells.shape[0] == robust_summary.shape[0] and g3_status == "PASS" else "FAIL"

    max_runtime = float(summary["median_runtime_ratio"].max())
    g6_status = "PASS" if max_runtime <= 2.0 else "FAIL"
    return {
        "seed": SEED,
        "method": D1_FAST_SPECTRAL_STATUS,
        "G3_non_gaussian_payoff": {
            "status": g3_status,
            "passing_scenarios": payoff["scenario"].tolist(),
            "required_passing_scenarios": 2,
        },
        "G4_structured_non_regression": {
            "status": g4_status,
            "ofdm_median_mmse_DeltaB": float(structured["median_mmse_DeltaB"]),
            "ofdm_median_fast_DeltaB": float(structured["median_fast_DeltaB"]),
            "ofdm_median_mmse_DeltaEta": float(structured["median_mmse_DeltaEta"]),
            "ofdm_median_fast_DeltaEta": float(structured["median_fast_DeltaEta"]),
        },
        "G5_robustness": {
            "status": g5_status,
            "passing_cells": int(robust_pass_cells.shape[0]),
            "total_cells": int(robust_summary.shape[0]),
        },
        "G6_complexity": {
            "status": g6_status,
            "max_median_runtime_ratio": max_runtime,
        },
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    n_seeds = 30
    for cfg_idx, cfg in enumerate(BENCHMARKS):
        for seed_idx in range(n_seeds):
            rows.append(one_run(cfg, SEED + cfg_idx * 100 + seed_idx))
    runs = pd.DataFrame(rows)
    summary = summarize(runs)
    robustness = robustness_rows(n_seeds=12)
    robustness_summary = summarize(robustness)
    report = gate_report(summary, robustness)

    runs.to_csv(RESULTS / "fast_spectral_proxy_benchmark_runs.csv", index=False)
    summary.to_csv(RESULTS / "fast_spectral_proxy_benchmark_summary.csv", index=False)
    robustness.to_csv(RESULTS / "fast_spectral_proxy_robustness_runs.csv", index=False)
    robustness_summary.to_csv(RESULTS / "fast_spectral_proxy_robustness_summary.csv", index=False)
    (RESULTS / "fast_spectral_proxy_gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
