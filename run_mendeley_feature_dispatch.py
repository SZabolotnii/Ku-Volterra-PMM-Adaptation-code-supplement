#!/usr/bin/env python3
"""Feature-aware dispatch for Mendeley constrained Volterra adaptation.

This script tests whether the label-aware constrained calibration can be replaced by a
rule that uses observable IQ statistics rather than oracle modulation labels.

Method:
- use the broad constrained calibration table as the oracle best-safe variant per cell;
- hold out one (mod_code, channel, snr) cell at a time;
- standardize observable features on the remaining cells;
- choose the variant from the nearest calibration cell;
- evaluate that chosen variant on the held-out cell using the full benchmark summary.

No `mod_code` is used by the feature dispatch. It is kept only for reporting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_BEST = RESULTS / "mendeley_broad_best_safe_variant_per_cell.csv"
DEFAULT_SUMMARY = RESULTS / "mendeley_real_iq_broad_summary.csv"


FEATURE_SETS = {
    "moments_only": [
        "median_gamma3_re",
        "median_gamma4_re",
        "median_gamma3_im",
        "median_gamma4_im",
        "abs_gamma3_mean",
        "gamma4_mean",
        "gamma4_abs_mean",
        "gamma4_min",
    ],
    "moments_channel": [
        "median_gamma3_re",
        "median_gamma4_re",
        "median_gamma3_im",
        "median_gamma4_im",
        "abs_gamma3_mean",
        "gamma4_mean",
        "gamma4_abs_mean",
        "gamma4_min",
        "channel",
    ],
    "moments_channel_snr": [
        "median_gamma3_re",
        "median_gamma4_re",
        "median_gamma3_im",
        "median_gamma4_im",
        "abs_gamma3_mean",
        "gamma4_mean",
        "gamma4_abs_mean",
        "gamma4_min",
        "channel",
        "snr_scaled",
    ],
}


def add_features(best: pd.DataFrame) -> pd.DataFrame:
    out = best.copy()
    out["abs_gamma3_mean"] = 0.5 * (
        out["median_gamma3_re"].abs() + out["median_gamma3_im"].abs()
    )
    out["gamma4_mean"] = 0.5 * (out["median_gamma4_re"] + out["median_gamma4_im"])
    out["gamma4_abs_mean"] = 0.5 * (
        out["median_gamma4_re"].abs() + out["median_gamma4_im"].abs()
    )
    out["gamma4_min"] = np.minimum(out["median_gamma4_re"], out["median_gamma4_im"])
    out["snr_scaled"] = (out["snr"] - out["snr"].mean()) / max(float(out["snr"].std()), 1e-12)
    return out


def summary_lookup(summary: pd.DataFrame) -> dict[tuple[int, int, int, str], dict[str, Any]]:
    rows = {}
    for row in summary.to_dict(orient="records"):
        key = (int(row["mod_code"]), int(row["channel"]), int(row["snr"]), str(row["variant"]))
        rows[key] = row
    return rows


def standardize(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x_train = train[features].to_numpy(dtype=float)
    x_test = test[features].to_numpy(dtype=float)
    mu = np.nanmean(x_train, axis=0)
    sd = np.nanstd(x_train, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (x_train - mu) / sd, (x_test - mu) / sd


def nearest_variant(
    train: pd.DataFrame,
    test_row: pd.DataFrame,
    features: list[str],
    k: int,
) -> tuple[str, float, str]:
    x_train, x_test = standardize(train, test_row, features)
    distances = np.sqrt(np.sum((x_train - x_test[0]) ** 2, axis=1))
    order = np.argsort(distances)
    neighbors = train.iloc[order[:k]].copy()
    if k == 1:
        chosen = str(neighbors.iloc[0]["selected_variant"])
    else:
        counts = neighbors["selected_variant"].value_counts()
        top_count = counts.iloc[0]
        tied = counts[counts == top_count].index.tolist()
        if len(tied) == 1:
            chosen = str(tied[0])
        else:
            tied_rows = neighbors[neighbors["selected_variant"].isin(tied)]
            chosen = str(
                tied_rows.sort_values(
                    ["median_improvement_DeltaB_pp", "median_candidate_evm"],
                    ascending=[False, True],
                ).iloc[0]["selected_variant"]
            )
    nearest_key = (
        f"mod{int(neighbors.iloc[0]['mod_code'])}_chan{int(neighbors.iloc[0]['channel'])}"
        f"_snr{int(neighbors.iloc[0]['snr'])}"
    )
    return chosen, float(distances[order[0]]), nearest_key


def evaluate_dispatch(
    best: pd.DataFrame,
    summary: pd.DataFrame,
    feature_set_name: str,
    features: list[str],
    k: int,
    evm_limit: float,
    max_worse_share: float,
    material_gain_pp: float,
) -> pd.DataFrame:
    lookup = summary_lookup(summary)
    rows: list[dict[str, Any]] = []
    key_cols = ["mod_code", "channel", "snr"]
    for idx, held in best.iterrows():
        train = best.drop(index=idx)
        test = best.loc[[idx]]
        variant, distance, nearest_key = nearest_variant(train, test, features, k=k)
        key = (int(held["mod_code"]), int(held["channel"]), int(held["snr"]), variant)
        actual = lookup[key]
        safe = (
            float(actual["median_candidate_evm"]) <= evm_limit
            and float(actual["share_spectral_worse"]) <= max_worse_share
        )
        rows.append(
            {
                "feature_set": feature_set_name,
                "k": int(k),
                "mod_code": int(held["mod_code"]),
                "channel": int(held["channel"]),
                "snr": int(held["snr"]),
                "oracle_variant": str(held["selected_variant"]),
                "predicted_variant": variant,
                "nearest_cell": nearest_key,
                "nearest_distance": distance,
                "exact_oracle_match": bool(variant == held["selected_variant"]),
                "oracle_DeltaB_pp": float(held["median_improvement_DeltaB_pp"]),
                "predicted_DeltaB_pp": float(actual["median_improvement_DeltaB_pp"]),
                "regret_DeltaB_pp": float(
                    held["median_improvement_DeltaB_pp"] - actual["median_improvement_DeltaB_pp"]
                ),
                "predicted_DeltaEta_pp": float(actual["median_improvement_DeltaEta_pp"]),
                "predicted_evm": float(actual["median_candidate_evm"]),
                "predicted_share_worse": float(actual["share_spectral_worse"]),
                "predicted_runtime_ratio": float(actual["median_runtime_ratio"]),
                "predicted_safe": bool(safe),
                "predicted_material_gain": bool(
                    safe and float(actual["median_improvement_DeltaB_pp"]) >= material_gain_pp
                ),
                "oracle_material_gain": bool(held["selection_status"] == "SAFE_MATERIAL_GAIN"),
            }
        )
    return pd.DataFrame(rows)


def evaluate_external_dispatch(
    train_best: pd.DataFrame,
    eval_best: pd.DataFrame,
    summary: pd.DataFrame,
    feature_set_name: str,
    features: list[str],
    k: int,
    evm_limit: float,
    max_worse_share: float,
    material_gain_pp: float,
) -> pd.DataFrame:
    lookup = summary_lookup(summary)
    rows: list[dict[str, Any]] = []
    for _, held in eval_best.iterrows():
        test = eval_best.loc[[held.name]]
        variant, distance, nearest_key = nearest_variant(train_best, test, features, k=k)
        key = (int(held["mod_code"]), int(held["channel"]), int(held["snr"]), variant)
        actual = lookup[key]
        safe = (
            float(actual["median_candidate_evm"]) <= evm_limit
            and float(actual["share_spectral_worse"]) <= max_worse_share
        )
        rows.append(
            {
                "feature_set": feature_set_name,
                "k": int(k),
                "mod_code": int(held["mod_code"]),
                "channel": int(held["channel"]),
                "snr": int(held["snr"]),
                "oracle_variant": str(held["selected_variant"]),
                "predicted_variant": variant,
                "nearest_cell": nearest_key,
                "nearest_distance": distance,
                "exact_oracle_match": bool(variant == held["selected_variant"]),
                "oracle_DeltaB_pp": float(held["median_improvement_DeltaB_pp"]),
                "predicted_DeltaB_pp": float(actual["median_improvement_DeltaB_pp"]),
                "regret_DeltaB_pp": float(
                    held["median_improvement_DeltaB_pp"] - actual["median_improvement_DeltaB_pp"]
                ),
                "predicted_DeltaEta_pp": float(actual["median_improvement_DeltaEta_pp"]),
                "predicted_evm": float(actual["median_candidate_evm"]),
                "predicted_share_worse": float(actual["share_spectral_worse"]),
                "predicted_runtime_ratio": float(actual["median_runtime_ratio"]),
                "predicted_safe": bool(safe),
                "predicted_material_gain": bool(
                    safe and float(actual["median_improvement_DeltaB_pp"]) >= material_gain_pp
                ),
                "oracle_material_gain": bool(held["selection_status"] == "SAFE_MATERIAL_GAIN"),
            }
        )
    return pd.DataFrame(rows)


def baseline_rows(
    best: pd.DataFrame,
    summary: pd.DataFrame,
    variants: list[str],
    evm_limit: float,
    max_worse_share: float,
    material_gain_pp: float,
) -> pd.DataFrame:
    lookup = summary_lookup(summary)
    rows: list[dict[str, Any]] = []
    for variant in variants:
        for _, held in best.iterrows():
            key = (int(held["mod_code"]), int(held["channel"]), int(held["snr"]), variant)
            actual = lookup[key]
            safe = (
                float(actual["median_candidate_evm"]) <= evm_limit
                and float(actual["share_spectral_worse"]) <= max_worse_share
            )
            rows.append(
                {
                    "feature_set": f"fixed:{variant}",
                    "k": 0,
                    "mod_code": int(held["mod_code"]),
                    "channel": int(held["channel"]),
                    "snr": int(held["snr"]),
                    "oracle_variant": str(held["selected_variant"]),
                    "predicted_variant": variant,
                    "nearest_cell": "fixed",
                    "nearest_distance": np.nan,
                    "exact_oracle_match": bool(variant == held["selected_variant"]),
                    "oracle_DeltaB_pp": float(held["median_improvement_DeltaB_pp"]),
                    "predicted_DeltaB_pp": float(actual["median_improvement_DeltaB_pp"]),
                    "regret_DeltaB_pp": float(
                        held["median_improvement_DeltaB_pp"] - actual["median_improvement_DeltaB_pp"]
                    ),
                    "predicted_DeltaEta_pp": float(actual["median_improvement_DeltaEta_pp"]),
                    "predicted_evm": float(actual["median_candidate_evm"]),
                    "predicted_share_worse": float(actual["share_spectral_worse"]),
                    "predicted_runtime_ratio": float(actual["median_runtime_ratio"]),
                    "predicted_safe": bool(safe),
                    "predicted_material_gain": bool(
                        safe and float(actual["median_improvement_DeltaB_pp"]) >= material_gain_pp
                    ),
                    "oracle_material_gain": bool(held["selection_status"] == "SAFE_MATERIAL_GAIN"),
                }
            )
    return pd.DataFrame(rows)


def guarded_fallback_rows(
    dispatch_rows: pd.DataFrame,
    summary: pd.DataFrame,
    fallback_variant: str,
    evm_limit: float,
    max_worse_share: float,
    material_gain_pp: float,
) -> pd.DataFrame:
    lookup = summary_lookup(summary)
    guarded = []
    for row in dispatch_rows.to_dict(orient="records"):
        use_fallback = not bool(row["predicted_safe"])
        variant = fallback_variant if use_fallback else str(row["predicted_variant"])
        key = (int(row["mod_code"]), int(row["channel"]), int(row["snr"]), variant)
        actual = lookup[key]
        safe = (
            float(actual["median_candidate_evm"]) <= evm_limit
            and float(actual["share_spectral_worse"]) <= max_worse_share
        )
        new_row = dict(row)
        new_row.update(
            {
                "feature_set": f"guarded:{row['feature_set']}|fallback:{fallback_variant}",
                "initial_variant": str(row["predicted_variant"]),
                "fallback_applied": bool(use_fallback),
                "predicted_variant": variant,
                "exact_oracle_match": bool(variant == row["oracle_variant"]),
                "predicted_DeltaB_pp": float(actual["median_improvement_DeltaB_pp"]),
                "regret_DeltaB_pp": float(row["oracle_DeltaB_pp"] - actual["median_improvement_DeltaB_pp"]),
                "predicted_DeltaEta_pp": float(actual["median_improvement_DeltaEta_pp"]),
                "predicted_evm": float(actual["median_candidate_evm"]),
                "predicted_share_worse": float(actual["share_spectral_worse"]),
                "predicted_runtime_ratio": float(actual["median_runtime_ratio"]),
                "predicted_safe": bool(safe),
                "predicted_material_gain": bool(
                    safe and float(actual["median_improvement_DeltaB_pp"]) >= material_gain_pp
                ),
            }
        )
        guarded.append(new_row)
    return pd.DataFrame(guarded)


def summarize(eval_rows: pd.DataFrame) -> pd.DataFrame:
    return (
        eval_rows.groupby(["feature_set", "k"], as_index=False)
        .agg(
            cells=("mod_code", "count"),
            exact_match_rate=("exact_oracle_match", "mean"),
            safe_cells=("predicted_safe", "sum"),
            material_gain_cells=("predicted_material_gain", "sum"),
            oracle_material_gain_cells=("oracle_material_gain", "sum"),
            median_predicted_DeltaB_pp=("predicted_DeltaB_pp", "median"),
            median_oracle_DeltaB_pp=("oracle_DeltaB_pp", "median"),
            median_regret_DeltaB_pp=("regret_DeltaB_pp", "median"),
            mean_regret_DeltaB_pp=("regret_DeltaB_pp", "mean"),
            max_predicted_evm=("predicted_evm", "max"),
            max_share_worse=("predicted_share_worse", "max"),
            median_runtime_ratio=("predicted_runtime_ratio", "median"),
        )
    ).sort_values(
        ["safe_cells", "material_gain_cells", "median_predicted_DeltaB_pp", "mean_regret_DeltaB_pp"],
        ascending=[False, False, False, True],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--best", type=Path, default=DEFAULT_BEST)
    parser.add_argument(
        "--train-best",
        type=Path,
        default=None,
        help="optional calibration best-safe table; when set, --best is treated as independent evaluation best-safe table",
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--evm-limit", type=float, default=0.20)
    parser.add_argument("--max-worse-share", type=float, default=0.25)
    parser.add_argument("--material-gain-pp", type=float, default=2.0)
    parser.add_argument("--output-stem", type=str, default="mendeley_feature_dispatch")
    args = parser.parse_args()

    best = add_features(pd.read_csv(args.best))
    train_best = add_features(pd.read_csv(args.train_best)) if args.train_best else None
    summary_df = pd.read_csv(args.summary)
    eval_frames = []
    for name, features in FEATURE_SETS.items():
        for k in (1, 3):
            if train_best is None:
                feature_rows = evaluate_dispatch(
                    best,
                    summary_df,
                    feature_set_name=name,
                    features=features,
                    k=k,
                    evm_limit=args.evm_limit,
                    max_worse_share=args.max_worse_share,
                    material_gain_pp=args.material_gain_pp,
                )
            else:
                feature_rows = evaluate_external_dispatch(
                    train_best,
                    best,
                    summary_df,
                    feature_set_name=f"external:{name}",
                    features=features,
                    k=k,
                    evm_limit=args.evm_limit,
                    max_worse_share=args.max_worse_share,
                    material_gain_pp=args.material_gain_pp,
                )
            eval_frames.append(feature_rows)
            eval_frames.append(
                guarded_fallback_rows(
                    feature_rows,
                    summary_df,
                    fallback_variant="fast_output_diff_d1_b0.05",
                    evm_limit=args.evm_limit,
                    max_worse_share=args.max_worse_share,
                    material_gain_pp=args.material_gain_pp,
                )
            )
    fixed_variants = [
        "fast_output_diff_d1_b1",
        "fast_output_diff_d3_b1",
        "fast_output_diff_d3_b0.005",
        "fast_output_diff_d1_b0.05",
        "fast_residual_diff_d2_b0.2",
    ]
    eval_frames.append(
        baseline_rows(
            best,
            summary_df,
            variants=fixed_variants,
            evm_limit=args.evm_limit,
            max_worse_share=args.max_worse_share,
            material_gain_pp=args.material_gain_pp,
        )
    )
    eval_rows = pd.concat(eval_frames, ignore_index=True)
    summary_out = summarize(eval_rows)

    eval_path = RESULTS / f"{args.output_stem}_loocv.csv"
    summary_path = RESULTS / f"{args.output_stem}_summary.csv"
    report_path = RESULTS / f"{args.output_stem}_report.json"
    eval_rows.to_csv(eval_path, index=False)
    summary_out.to_csv(summary_path, index=False)
    best_method = summary_out.iloc[0].to_dict()
    report = {
        "best_input": str(args.best),
        "train_best_input": str(args.train_best) if args.train_best else None,
        "summary_input": str(args.summary),
        "protocol": "external" if args.train_best else "leave_one_cell_out",
        "constraint": {
            "evm_limit": float(args.evm_limit),
            "max_worse_share": float(args.max_worse_share),
            "material_gain_pp": float(args.material_gain_pp),
        },
        "feature_sets": FEATURE_SETS,
        "best_method": best_method,
        "outputs": {
            "loocv": str(eval_path),
            "summary": str(summary_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
