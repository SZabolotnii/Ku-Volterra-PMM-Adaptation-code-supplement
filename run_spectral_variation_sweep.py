#!/usr/bin/env python3
"""Sweep spectral-criterion variants for Volterra-Kunchenko adaptation.

Runtime is reported as a comparison metric, not as an exclusion gate. The sweep compares:
- FFT-domain spectral weighting with several cutoff/weight choices;
- time-domain high-pass proxies with several difference orders, strengths, and penalty modes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pmm_volterra import fast_highpass_proxy_compensate, spectral_objective_compensate
from run_controlled_benchmark import BENCHMARKS, FS, ROBUSTNESS_GRID, SEED, make_clean_signal
from signal_generators import nonlinear_channel
from spectral_metrics import bandwidth_report
from volterra_models import mmse_compensate


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def variant_grid() -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for energy_fraction in (0.95, 0.99):
        for base_strength in (0.5, 1.0, 2.0):
            for weight_power in (1.0, 2.0):
                variants.append(
                    {
                        "variant": (
                            f"fft_ef{energy_fraction:.2f}_b{base_strength:g}"
                            f"_p{weight_power:g}"
                        ),
                        "variant_family": "fft_weighted",
                        "energy_fraction": energy_fraction,
                        "base_strength": base_strength,
                        "weight_power": weight_power,
                        "max_weight": 32.0,
                    }
                )
    for penalty_mode in ("residual_diff", "output_diff"):
        for diff_order in (1, 2, 3):
            for base_strength in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00):
                variants.append(
                    {
                        "variant": (
                            f"fast_{penalty_mode}_d{diff_order}_b{base_strength:g}"
                        ),
                        "variant_family": "fast_highpass",
                        "penalty_mode": penalty_mode,
                        "diff_order": diff_order,
                        "base_strength": base_strength,
                    }
                )
    return variants


def benchmark_cells(n_seeds: int) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for cfg_idx, cfg in enumerate(BENCHMARKS):
        for seed_idx in range(n_seeds):
            cells.append({"cfg": cfg, "seed": SEED + cfg_idx * 100 + seed_idx, "split": "main"})
    return cells


def robustness_cells(n_seeds: int) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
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
            cells.append({"cfg": cfg, "seed": SEED + 50_000 + idx * 100 + seed_idx, "split": "robustness"})
    return cells


def make_case(cell: dict[str, Any]) -> dict[str, Any]:
    cfg = cell["cfg"]
    rng = np.random.default_rng(int(cell["seed"]))
    clean = make_clean_signal(cfg, rng)
    observed = nonlinear_channel(clean, alpha3=float(cfg["alpha3"]))
    memory = int(cfg["memory"])

    t0 = time.perf_counter()
    mmse = mmse_compensate(clean=clean, observed=observed, memory=memory, ridge=1e-4)
    mmse_time = time.perf_counter() - t0
    before = observed[memory - 1 :]
    mmse_metrics = bandwidth_report(before, np.asarray(mmse["output"], dtype=float), FS)
    return {
        "cfg": cfg,
        "seed": int(cell["seed"]),
        "split": str(cell["split"]),
        "clean": clean,
        "observed": observed,
        "memory": memory,
        "before": before,
        "mmse": mmse,
        "mmse_time": mmse_time,
        "mmse_metrics": mmse_metrics,
    }


def fit_variant(case: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    kwargs = {k: v for k, v in variant.items() if k not in {"variant", "variant_family"}}
    t0 = time.perf_counter()
    if variant["variant_family"] == "fft_weighted":
        fit = spectral_objective_compensate(
            clean=case["clean"],
            observed=case["observed"],
            memory=case["memory"],
            fs=FS,
            ridge=1e-4,
            **kwargs,
        )
    elif variant["variant_family"] == "fast_highpass":
        fit = fast_highpass_proxy_compensate(
            clean=case["clean"],
            observed=case["observed"],
            memory=case["memory"],
            ridge=1e-4,
            **kwargs,
        )
    else:
        raise ValueError(f"unknown variant family: {variant['variant_family']}")
    fit_time = time.perf_counter() - t0
    metrics = bandwidth_report(case["before"], np.asarray(fit["output"], dtype=float), FS)
    coef_candidate = np.asarray(fit["coef"], dtype=float)
    coef_mmse = np.asarray(case["mmse"]["coef"], dtype=float)
    cfg = case["cfg"]
    return {
        "split": case["split"],
        "scenario": str(cfg["scenario"]),
        "family": str(cfg["family"]),
        "seed": case["seed"],
        "memory": int(cfg["memory"]),
        "n": int(cfg["n"]),
        "alpha3": float(cfg["alpha3"]),
        "variant": str(variant["variant"]),
        "variant_family": str(variant["variant_family"]),
        "mmse_DeltaB_pct": float(case["mmse_metrics"]["DeltaB_pct"]),
        "candidate_DeltaB_pct": float(metrics["DeltaB_pct"]),
        "mmse_DeltaEta_pct": float(case["mmse_metrics"]["DeltaEta_pct"]),
        "candidate_DeltaEta_pct": float(metrics["DeltaEta_pct"]),
        "improvement_DeltaB_pp": float(case["mmse_metrics"]["DeltaB_pct"] - metrics["DeltaB_pct"]),
        "improvement_DeltaEta_pp": float(metrics["DeltaEta_pct"] - case["mmse_metrics"]["DeltaEta_pct"]),
        "mmse_mse": float(case["mmse"]["mse"]),
        "candidate_mse": float(fit["mse"]),
        "mmse_time_s": float(case["mmse_time"]),
        "candidate_time_s": float(fit_time),
        "runtime_ratio": float(fit_time / max(case["mmse_time"], 1e-12)),
        "signal_gamma3": float(fit["gamma3"]),
        "signal_gamma4": float(fit["gamma4"]),
        "signal_gamma6": float(fit["gamma6"]),
        "leakage_strength": float(fit["leakage_strength"]),
        "coef_mmse": coef_mmse,
        "coef_candidate": coef_candidate,
        **{f"param_{k}": v for k, v in kwargs.items()},
    }


def summarize_runs(runs: pd.DataFrame, coef_rows: list[dict[str, Any]]) -> pd.DataFrame:
    summary = (
        runs.groupby(["split", "scenario", "family", "variant", "variant_family"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            median_mmse_DeltaB=("mmse_DeltaB_pct", "median"),
            median_candidate_DeltaB=("candidate_DeltaB_pct", "median"),
            median_improvement_DeltaB_pp=("improvement_DeltaB_pp", "median"),
            median_mmse_DeltaEta=("mmse_DeltaEta_pct", "median"),
            median_candidate_DeltaEta=("candidate_DeltaEta_pct", "median"),
            median_improvement_DeltaEta_pp=("improvement_DeltaEta_pp", "median"),
            share_candidate_worse=("improvement_DeltaB_pp", lambda s: float(np.mean(np.asarray(s) < 0))),
            median_runtime_ratio=("runtime_ratio", "median"),
            median_gamma3=("signal_gamma3", "median"),
            median_gamma4=("signal_gamma4", "median"),
            median_leakage_strength=("leakage_strength", "median"),
        )
    )
    variance_rows = []
    for (split, scenario, variant), rows in pd.DataFrame(coef_rows).groupby(["split", "scenario", "variant"]):
        mmse = np.vstack(rows["coef_mmse"].to_list())
        cand = np.vstack(rows["coef_candidate"].to_list())
        mmse_var = float(np.nanmean(np.var(mmse, axis=0)))
        cand_var = float(np.nanmean(np.var(cand, axis=0)))
        variance_rows.append(
            {
                "split": split,
                "scenario": scenario,
                "variant": variant,
                "kernel_variance_ratio_candidate_over_mmse": cand_var / max(mmse_var, 1e-18),
            }
        )
    return summary.merge(pd.DataFrame(variance_rows), on=["split", "scenario", "variant"], how="left")


def rank_variants(summary: pd.DataFrame) -> pd.DataFrame:
    main = summary.loc[summary["split"] == "main"].copy()
    robust = summary.loc[summary["split"] == "robustness"].copy()
    rows = []
    for variant, sub in main.groupby("variant"):
        non_gaussian = sub.loc[sub["family"] == "non_gaussian_noise_like"].copy()
        payoff = non_gaussian[
            (non_gaussian["median_improvement_DeltaB_pp"] >= 5.0)
            | (non_gaussian["median_improvement_DeltaEta_pp"] >= 5.0)
        ].copy()
        payoff = payoff[
            (payoff["kernel_variance_ratio_candidate_over_mmse"] <= 0.90)
            & (payoff["share_candidate_worse"] <= 0.25)
        ]
        structured = sub.loc[sub["scenario"] == "ofdm_full"].iloc[0]
        robust_sub = robust.loc[robust["variant"] == variant]
        robust_pass = robust_sub[
            (robust_sub["median_improvement_DeltaB_pp"] >= 0.0)
            | (robust_sub["median_improvement_DeltaEta_pp"] >= 0.0)
        ]
        rows.append(
            {
                "variant": variant,
                "variant_family": str(sub["variant_family"].iloc[0]),
                "g3_like_pass": bool(payoff.shape[0] >= 2),
                "g3_like_passing_scenarios": ",".join(payoff["scenario"].tolist()),
                "g4_like_pass": bool(
                    structured["median_candidate_DeltaB"] <= structured["median_mmse_DeltaB"] + 1.0
                    and structured["median_candidate_DeltaEta"] >= structured["median_mmse_DeltaEta"] - 1.0
                ),
                "g5_like_pass": bool(robust_pass.shape[0] == robust_sub.shape[0] and payoff.shape[0] >= 2),
                "robust_pass_cells": int(robust_pass.shape[0]),
                "robust_total_cells": int(robust_sub.shape[0]),
                "median_non_gaussian_improvement_DeltaB_pp": float(
                    non_gaussian["median_improvement_DeltaB_pp"].median()
                ),
                "median_non_gaussian_improvement_DeltaEta_pp": float(
                    non_gaussian["median_improvement_DeltaEta_pp"].median()
                ),
                "max_median_runtime_ratio": float(sub["median_runtime_ratio"].max()),
                "median_runtime_ratio": float(sub["median_runtime_ratio"].median()),
                "worst_share_candidate_worse": float(sub["share_candidate_worse"].max()),
            }
        )
    ranking = pd.DataFrame(rows)
    ranking["passes_scientific_gates"] = (
        ranking["g3_like_pass"] & ranking["g4_like_pass"] & ranking["g5_like_pass"]
    )
    ranking["comparison_score"] = (
        ranking["passes_scientific_gates"].astype(int) * 10_000
        + ranking["median_non_gaussian_improvement_DeltaB_pp"]
        + 0.25 * ranking["median_non_gaussian_improvement_DeltaEta_pp"]
        - 0.05 * ranking["max_median_runtime_ratio"]
    )
    return ranking.sort_values(
        ["passes_scientific_gates", "comparison_score", "max_median_runtime_ratio"],
        ascending=[False, False, True],
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    variants = variant_grid()
    cells = benchmark_cells(n_seeds=30) + robustness_cells(n_seeds=12)
    cases = [make_case(cell) for cell in cells]
    rows: list[dict[str, Any]] = []
    coef_rows: list[dict[str, Any]] = []
    for variant in variants:
        for case in cases:
            row = fit_variant(case, variant)
            coef_rows.append(
                {
                    "split": row["split"],
                    "scenario": row["scenario"],
                    "variant": row["variant"],
                    "coef_mmse": row.pop("coef_mmse"),
                    "coef_candidate": row.pop("coef_candidate"),
                }
            )
            rows.append(row)

    runs = pd.DataFrame(rows)
    summary = summarize_runs(runs, coef_rows)
    ranking = rank_variants(summary)

    runs.to_csv(RESULTS / "spectral_variation_sweep_runs.csv", index=False)
    summary.to_csv(RESULTS / "spectral_variation_sweep_summary.csv", index=False)
    ranking.to_csv(RESULTS / "spectral_variation_sweep_ranking.csv", index=False)

    report = {
        "seed": SEED,
        "runtime_policy": "runtime_ratio_reported_not_used_as_exclusion_gate",
        "n_variants": len(variants),
        "n_cases": len(cases),
        "outputs": [
            "results/spectral_variation_sweep_runs.csv",
            "results/spectral_variation_sweep_summary.csv",
            "results/spectral_variation_sweep_ranking.csv",
        ],
        "top_variants": ranking.head(10).to_dict(orient="records"),
    }
    (RESULTS / "spectral_variation_sweep_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
