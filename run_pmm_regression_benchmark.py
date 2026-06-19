#!/usr/bin/env python3
"""Controlled benchmark for the D1 PMM-regression Volterra candidate.

This script uses theta=h in y=Phi h + eps and solves PMM2/PMM3 residual-score estimating
equations. It is closer to a PMM formulation than the MCW weighted-ridge surrogate, but it
still tests spectral payoff empirically rather than assuming it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pmm_volterra import D1_PMM_REGRESSION_STATUS, pmm_regression_compensate
from run_controlled_benchmark import BENCHMARKS, FS, ROBUSTNESS_GRID, SEED, make_clean_signal
from signal_generators import filtered_noise, nonlinear_channel
from spectral_metrics import bandwidth_report, standardized_moments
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
    pmm = pmm_regression_compensate(
        clean=clean,
        observed=observed,
        memory=memory,
        initial_coef=np.asarray(mmse["coef"], dtype=float),
        ridge=1e-4,
    )
    pmm_time = time.perf_counter() - t0

    before = observed[memory - 1 :]
    mmse_metrics = bandwidth_report(before, np.asarray(mmse["output"], dtype=float), FS)
    pmm_metrics = bandwidth_report(before, np.asarray(pmm["output"], dtype=float), FS)
    signal_stats = standardized_moments(observed)
    resid_stats = {
        "residual_gamma3": float(pmm["gamma3"]),
        "residual_gamma4": float(pmm["gamma4"]),
        "residual_gamma6": float(pmm["gamma6"]),
    }
    coef_mmse = np.asarray(mmse["coef"], dtype=float)
    coef_pmm = np.asarray(pmm["coef"], dtype=float)
    return {
        "scenario": str(cfg["scenario"]),
        "family": str(cfg["family"]),
        "seed": seed,
        "memory": memory,
        "n": int(cfg["n"]),
        "alpha3": float(cfg["alpha3"]),
        **{f"signal_{k}": v for k, v in signal_stats.items()},
        **resid_stats,
        "residual_mode": str(pmm["residual_mode"]),
        "score_a": float(pmm["score_a"]),
        "iterations": int(pmm["iterations"]),
        "mmse_DeltaB_pct": mmse_metrics["DeltaB_pct"],
        "pmm_DeltaB_pct": pmm_metrics["DeltaB_pct"],
        "mmse_DeltaEta_pct": mmse_metrics["DeltaEta_pct"],
        "pmm_DeltaEta_pct": pmm_metrics["DeltaEta_pct"],
        "improvement_DeltaB_pp": mmse_metrics["DeltaB_pct"] - pmm_metrics["DeltaB_pct"],
        "improvement_DeltaEta_pp": pmm_metrics["DeltaEta_pct"] - mmse_metrics["DeltaEta_pct"],
        "mmse_mse": float(mmse["mse"]),
        "pmm_mse": float(pmm["mse"]),
        "mmse_time_s": mmse_time,
        "pmm_time_s": pmm_time,
        "runtime_ratio": pmm_time / max(mmse_time, 1e-12),
        **{f"mmse_coef_{i}": float(v) for i, v in enumerate(coef_mmse)},
        **{f"pmm_coef_{i}": float(v) for i, v in enumerate(coef_pmm)},
    }


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    def dominant_mode(s: pd.Series) -> str:
        return str(s.value_counts().index[0])

    summary = (
        rows.groupby(["scenario", "family"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            dominant_residual_mode=("residual_mode", dominant_mode),
            median_mmse_DeltaB=("mmse_DeltaB_pct", "median"),
            median_pmm_DeltaB=("pmm_DeltaB_pct", "median"),
            median_improvement_DeltaB_pp=("improvement_DeltaB_pp", "median"),
            median_mmse_DeltaEta=("mmse_DeltaEta_pct", "median"),
            median_pmm_DeltaEta=("pmm_DeltaEta_pct", "median"),
            median_improvement_DeltaEta_pp=("improvement_DeltaEta_pp", "median"),
            share_pmm_worse=("improvement_DeltaB_pp", lambda s: float(np.mean(np.asarray(s) < 0))),
            median_runtime_ratio=("runtime_ratio", "median"),
            median_signal_gamma3=("signal_gamma3", "median"),
            median_signal_gamma4=("signal_gamma4", "median"),
            median_residual_gamma3=("residual_gamma3", "median"),
            median_residual_gamma4=("residual_gamma4", "median"),
        )
    )
    coef_rows = []
    for scenario, sub in rows.groupby("scenario"):
        mmse_cols = [c for c in rows.columns if c.startswith("mmse_coef_")]
        pmm_cols = [c for c in rows.columns if c.startswith("pmm_coef_")]
        mmse_var = float(np.nanmean(np.var(sub[mmse_cols].to_numpy(dtype=float), axis=0)))
        pmm_var = float(np.nanmean(np.var(sub[pmm_cols].to_numpy(dtype=float), axis=0)))
        coef_rows.append(
            {
                "scenario": scenario,
                "kernel_variance_ratio_pmm_over_mmse": pmm_var / max(mmse_var, 1e-18),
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
            rows.append(one_run(cfg, SEED + 20_000 + idx * 100 + seed_idx))
    return pd.DataFrame(rows)


def gate_report(summary: pd.DataFrame, robustness: pd.DataFrame) -> dict:
    non_gaussian = summary.loc[summary["family"] == "non_gaussian_noise_like"].copy()
    payoff = non_gaussian[
        (non_gaussian["median_improvement_DeltaB_pp"] >= 5.0)
        | (non_gaussian["median_improvement_DeltaEta_pp"] >= 5.0)
    ].copy()
    payoff = payoff[
        (payoff["kernel_variance_ratio_pmm_over_mmse"] <= 0.90)
        & (payoff["share_pmm_worse"] <= 0.25)
    ]
    g3_status = "PASS" if payoff.shape[0] >= 2 else "FAIL"

    structured = summary.loc[summary["scenario"] == "ofdm_full"].iloc[0]
    g4_status = (
        "PASS"
        if structured["median_pmm_DeltaB"] <= structured["median_mmse_DeltaB"] + 1.0
        and structured["median_pmm_DeltaEta"] >= structured["median_mmse_DeltaEta"] - 1.0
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
        "method": D1_PMM_REGRESSION_STATUS,
        "G3_non_gaussian_payoff": {
            "status": g3_status,
            "passing_scenarios": payoff["scenario"].tolist(),
            "required_passing_scenarios": 2,
        },
        "G4_structured_non_regression": {
            "status": g4_status,
            "ofdm_median_mmse_DeltaB": float(structured["median_mmse_DeltaB"]),
            "ofdm_median_pmm_DeltaB": float(structured["median_pmm_DeltaB"]),
            "ofdm_median_mmse_DeltaEta": float(structured["median_mmse_DeltaEta"]),
            "ofdm_median_pmm_DeltaEta": float(structured["median_pmm_DeltaEta"]),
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

    runs.to_csv(RESULTS / "pmm_regression_benchmark_runs.csv", index=False)
    summary.to_csv(RESULTS / "pmm_regression_benchmark_summary.csv", index=False)
    robustness.to_csv(RESULTS / "pmm_regression_robustness_runs.csv", index=False)
    robustness_summary.to_csv(RESULTS / "pmm_regression_robustness_summary.csv", index=False)
    (RESULTS / "pmm_regression_gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
