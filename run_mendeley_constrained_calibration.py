#!/usr/bin/env python3
"""Constrained calibration for the real Mendeley AMR IQ benchmark.

The real-data benchmark is no-reference: the original IQ frame is the only fidelity
reference. This script therefore chooses variants by a constrained objective:

maximize median DeltaB improvement
subject to:
- median candidate EVM <= limit;
- share of spectrally worse seeds <= limit.

It produces:
- best safe variant per (mod_code, channel, snr) cell;
- label-aware dispatch candidates by mod_code and by mod_code/channel;
- a compact JSON report for manuscript/spec updates.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_SUMMARY = RESULTS / "mendeley_real_iq_summary.csv"
DEFAULT_RUNS = RESULTS / "mendeley_real_iq_runs.csv"


def parse_variant(variant: str) -> dict[str, Any]:
    if variant.startswith("fast_residual_diff"):
        m = re.match(r"fast_residual_diff_d(?P<d>\d+)_b(?P<b>[\d.]+)", variant)
        return {
            "penalty_mode": "residual_diff",
            "diff_order": int(m.group("d")) if m else np.nan,
            "base_strength": float(m.group("b")) if m else np.nan,
        }
    m = re.match(r"fast_output_diff_d(?P<d>\d+)_b(?P<b>[\d.]+)", variant)
    if m:
        return {
            "penalty_mode": "output_diff",
            "diff_order": int(m.group("d")),
            "base_strength": float(m.group("b")),
        }
    return {"penalty_mode": "unknown", "diff_order": np.nan, "base_strength": np.nan}


def choose_best_safe(
    summary: pd.DataFrame,
    evm_limit: float,
    max_worse_share: float,
    material_gain_pp: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_cols = ["mod_code", "channel", "snr"]
    for cell, sub in summary.groupby(group_cols):
        safe = sub[
            (sub["median_candidate_evm"] <= evm_limit)
            & (sub["share_spectral_worse"] <= max_worse_share)
        ].copy()
        if safe.empty:
            chosen = sub.sort_values(
                ["median_candidate_evm", "share_spectral_worse", "median_runtime_ratio"],
                ascending=[True, True, True],
            ).iloc[0]
            status = "NO_SAFE_VARIANT"
        else:
            chosen = safe.sort_values(
                [
                    "median_improvement_DeltaB_pp",
                    "median_improvement_DeltaEta_pp",
                    "median_candidate_evm",
                    "median_runtime_ratio",
                ],
                ascending=[False, False, True, True],
            ).iloc[0]
            status = "SAFE_MATERIAL_GAIN" if chosen["median_improvement_DeltaB_pp"] >= material_gain_pp else "SAFE_WEAK_GAIN"
        parsed = parse_variant(str(chosen["variant"]))
        rows.append(
            {
                "mod_code": int(cell[0]),
                "channel": int(cell[1]),
                "snr": int(cell[2]),
                "selected_variant": str(chosen["variant"]),
                "selection_status": status,
                "median_improvement_DeltaB_pp": float(chosen["median_improvement_DeltaB_pp"]),
                "median_improvement_DeltaEta_pp": float(chosen["median_improvement_DeltaEta_pp"]),
                "median_candidate_evm": float(chosen["median_candidate_evm"]),
                "share_spectral_worse": float(chosen["share_spectral_worse"]),
                "median_runtime_ratio": float(chosen["median_runtime_ratio"]),
                **parsed,
            }
        )
    return pd.DataFrame(rows).sort_values(group_cols)


def dispatch_table(best_cells: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, sub in best_cells.groupby(by):
        if not isinstance(key, tuple):
            key = (key,)
        counts = sub["selected_variant"].value_counts()
        majority_variant = str(counts.index[0])
        majority_share = float(counts.iloc[0] / sub.shape[0])
        majority_rows = sub[sub["selected_variant"] == majority_variant]
        parsed = parse_variant(majority_variant)
        row = {col: int(value) for col, value in zip(by, key)}
        row.update(
            {
                "dispatch_variant": majority_variant,
                "majority_share": majority_share,
                "cells": int(sub.shape[0]),
                "material_gain_cells": int((sub["selection_status"] == "SAFE_MATERIAL_GAIN").sum()),
                "median_best_cell_DeltaB_pp": float(sub["median_improvement_DeltaB_pp"].median()),
                "median_dispatch_cell_DeltaB_pp": float(majority_rows["median_improvement_DeltaB_pp"].median()),
                "max_best_cell_evm": float(sub["median_candidate_evm"].max()),
                "max_dispatch_cell_evm": float(majority_rows["median_candidate_evm"].max()),
                **parsed,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(by)


def run_stats(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["mod_code", "channel", "snr"], as_index=False)
        .agg(
            frames=("frame_index", "nunique"),
            median_gamma3_re=("gamma3_re", "median"),
            median_gamma4_re=("gamma4_re", "median"),
            median_gamma3_im=("gamma3_im", "median"),
            median_gamma4_im=("gamma4_im", "median"),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--evm-limit", type=float, default=0.20)
    parser.add_argument("--max-worse-share", type=float, default=0.25)
    parser.add_argument("--material-gain-pp", type=float, default=2.0)
    parser.add_argument("--output-stem", type=str, default="mendeley")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary)
    runs = pd.read_csv(args.runs)
    best = choose_best_safe(
        summary,
        evm_limit=args.evm_limit,
        max_worse_share=args.max_worse_share,
        material_gain_pp=args.material_gain_pp,
    )
    stats = run_stats(runs)
    best_with_stats = best.merge(stats, on=["mod_code", "channel", "snr"], how="left")
    by_mod = dispatch_table(best, ["mod_code"])
    by_mod_channel = dispatch_table(best, ["mod_code", "channel"])

    RESULTS.mkdir(exist_ok=True)
    best_path = RESULTS / f"{args.output_stem}_best_safe_variant_per_cell.csv"
    by_mod_path = RESULTS / f"{args.output_stem}_dispatch_by_mod_code.csv"
    by_mod_channel_path = RESULTS / f"{args.output_stem}_dispatch_by_mod_channel.csv"
    report_path = RESULTS / f"{args.output_stem}_constrained_calibration_report.json"
    best_with_stats.to_csv(best_path, index=False)
    by_mod.to_csv(by_mod_path, index=False)
    by_mod_channel.to_csv(by_mod_channel_path, index=False)

    report = {
        "summary_input": str(args.summary),
        "runs_input": str(args.runs),
        "constraint": {
            "evm_limit": float(args.evm_limit),
            "max_worse_share": float(args.max_worse_share),
            "material_gain_pp": float(args.material_gain_pp),
        },
        "cells": int(best.shape[0]),
        "safe_material_gain_cells": int((best["selection_status"] == "SAFE_MATERIAL_GAIN").sum()),
        "safe_weak_gain_cells": int((best["selection_status"] == "SAFE_WEAK_GAIN").sum()),
        "no_safe_variant_cells": int((best["selection_status"] == "NO_SAFE_VARIANT").sum()),
        "median_best_safe_DeltaB_pp": float(best["median_improvement_DeltaB_pp"].median()),
        "median_best_safe_DeltaEta_pp": float(best["median_improvement_DeltaEta_pp"].median()),
        "max_best_safe_evm": float(best["median_candidate_evm"].max()),
        "selected_variant_counts": best["selected_variant"].value_counts().to_dict(),
        "dispatch_by_mod_code": by_mod.to_dict(orient="records"),
        "outputs": {
            "best_safe_variant_per_cell": str(best_path),
            "dispatch_by_mod_code": str(by_mod_path),
            "dispatch_by_mod_channel": str(by_mod_channel_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
