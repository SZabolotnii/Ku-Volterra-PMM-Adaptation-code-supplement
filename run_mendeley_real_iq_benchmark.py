#!/usr/bin/env python3
"""Benchmark Volterra spectral penalties on the real Mendeley AMR IQ dataset.

The dataset provides real-world IQ frames with labels:
- X: (N, 1024, 2), float16;
- y_mod: modulation code 0..6;
- y_chan: 0 clean, 1 multipath;
- y_snr: SNR in dB.

There is no paired clean target for each multipath frame, so this benchmark uses a
conservative no-reference setup: each real IQ frame is treated as the target whose spectral
compactness may be improved only under a strict distortion guard to the original IQ frame.
This is intentionally different from the synthetic clean-reference pilot.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from run_open_iq_pilot import (
    bandwidth_report_complex,
    complex_fit,
    normalize_complex,
    variant_grid,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_H5 = (
    ROOT
    / "data"
    / "mendeley_amr"
    / "Real-World IQ Dataset for Automatic Radio Modulati"
    / "dataset"
    / "subset_test.h5"
)
SEED = 2026
MODULATION_SET = ["BPSK", "QPSK", "QAM", "GMSK", "OFDM", "NBFM", "WBFM"]


def load_frame(x_row: np.ndarray) -> np.ndarray:
    x = np.asarray(x_row, dtype=np.float64)
    return normalize_complex(x[:, 0] + 1j * x[:, 1])


def select_indices(
    h5_path: Path,
    frames_per_cell: int,
    snrs: list[int],
    mods: list[int] | None,
    channels: list[int],
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    with h5py.File(h5_path, "r") as f:
        y_mod = f["y_mod"][:]
        y_chan = f["y_chan"][:]
        y_snr = f["y_snr"][:]
    mod_values = np.unique(y_mod) if mods is None else np.asarray(mods, dtype=y_mod.dtype)
    for mod in mod_values:
        for chan in channels:
            for snr in snrs:
                idx = np.where((y_mod == mod) & (y_chan == chan) & (y_snr == snr))[0]
                if idx.size == 0:
                    continue
                take = min(frames_per_cell, idx.size)
                selected.extend(rng.choice(idx, size=take, replace=False).astype(int).tolist())
    return selected


def run_frame(
    frame: np.ndarray,
    meta: dict[str, Any],
    memory: int,
    fs: float,
    variants: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    target = frame
    observed = frame
    before = frame[memory - 1 :]
    t0 = time.perf_counter()
    mmse = complex_fit(target, observed, memory=memory, ridge=1e-4, variant="mmse")
    mmse_time = time.perf_counter() - t0
    mmse_metrics = bandwidth_report_complex(before, mmse["output"], fs=fs)
    rows: list[dict[str, Any]] = []
    for variant in variants:
        t0 = time.perf_counter()
        fit = complex_fit(
            target,
            observed,
            memory=memory,
            ridge=1e-4,
            variant="fast_highpass",
            base_strength=float(variant["base_strength"]),
            diff_order=int(variant["diff_order"]),
            penalty_mode=str(variant["penalty_mode"]),
        )
        fit_time = time.perf_counter() - t0
        metrics = bandwidth_report_complex(before, fit["output"], fs=fs)
        rows.append(
            {
                **meta,
                "variant": str(variant["variant"]),
                "memory": int(memory),
                "fs": float(fs),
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


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["mod_code", "channel", "snr", "variant"], as_index=False)
        .agg(
            frames=("frame_index", "count"),
            median_mmse_DeltaB=("mmse_DeltaB_pct", "median"),
            median_candidate_DeltaB=("candidate_DeltaB_pct", "median"),
            median_improvement_DeltaB_pp=("improvement_DeltaB_pp", "median"),
            median_improvement_DeltaEta_pp=("improvement_DeltaEta_pp", "median"),
            median_mse_ratio=("mse_ratio_candidate_over_mmse", "median"),
            max_mse_ratio=("mse_ratio_candidate_over_mmse", "max"),
            median_candidate_evm=("candidate_evm", "median"),
            median_runtime_ratio=("runtime_ratio", "median"),
            share_spectral_worse=("improvement_DeltaB_pp", lambda s: float(np.mean(np.asarray(s) < 0.0))),
        )
    )


def rank(summary: pd.DataFrame, evm_limit: float, mse_ratio_limit: float) -> pd.DataFrame:
    rows = []
    for variant, sub in summary.groupby("variant"):
        spectral = sub[
            (sub["median_improvement_DeltaB_pp"] >= 2.0)
            | (sub["median_improvement_DeltaEta_pp"] >= 2.0)
        ]
        # In the no-reference setup target=observed, so the MMSE identity MSE is often
        # near machine precision. Candidate/MMSE MSE ratios are therefore diagnostic only;
        # the actual distortion guard uses absolute EVM to the original IQ frame.
        distortion = sub[sub["median_candidate_evm"] <= evm_limit]
        rows.append(
            {
                "variant": variant,
                "spectral_pass_cells": int(spectral.shape[0]),
                "distortion_pass_cells": int(distortion.shape[0]),
                "total_cells": int(sub.shape[0]),
                "median_improvement_DeltaB_pp": float(sub["median_improvement_DeltaB_pp"].median()),
                "median_improvement_DeltaEta_pp": float(sub["median_improvement_DeltaEta_pp"].median()),
                "max_median_mse_ratio": float(sub["median_mse_ratio"].max()),
                "max_median_candidate_evm": float(sub["median_candidate_evm"].max()),
                "max_share_spectral_worse": float(sub["share_spectral_worse"].max()),
                "max_median_runtime_ratio": float(sub["median_runtime_ratio"].max()),
            }
        )
    ranking = pd.DataFrame(rows)
    spectral_cell_threshold = np.maximum(1, ranking["total_cells"] // 4)
    ranking["passes_real_iq_guarded"] = (
        (ranking["spectral_pass_cells"] >= spectral_cell_threshold)
        & (ranking["distortion_pass_cells"] == ranking["total_cells"])
        & (ranking["max_share_spectral_worse"] <= 0.25)
    )
    ranking["comparison_score"] = (
        ranking["passes_real_iq_guarded"].astype(int) * 10_000
        + ranking["median_improvement_DeltaB_pp"]
        + 0.20 * ranking["median_improvement_DeltaEta_pp"]
        - 5.0 * np.maximum(ranking["max_median_candidate_evm"] - evm_limit, 0.0)
        - 0.05 * ranking["max_median_runtime_ratio"]
    )
    return ranking.sort_values("comparison_score", ascending=False)


def parse_int_list(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=Path, default=DEFAULT_H5)
    parser.add_argument("--frames-per-cell", type=int, default=4)
    parser.add_argument("--snrs", type=str, default="20,30")
    parser.add_argument("--mods", type=str, default="0,1,2,3,4,5,6")
    parser.add_argument("--channels", type=str, default="0,1")
    parser.add_argument("--memory", type=int, default=4)
    parser.add_argument("--fs", type=float, default=2_400_000.0)
    parser.add_argument("--evm-limit", type=float, default=0.20)
    parser.add_argument(
        "--mse-ratio-limit",
        type=float,
        default=1.25,
        help=(
            "reported for compatibility; no-reference ranking uses absolute EVM because "
            "MMSE identity MSE is near zero"
        ),
    )
    parser.add_argument("--output-stem", type=str, default="mendeley_real_iq")
    args = parser.parse_args()

    h5_path = args.h5
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)
    snrs = parse_int_list(args.snrs)
    mods = parse_int_list(args.mods) if args.mods else None
    channels = parse_int_list(args.channels)
    selected = select_indices(
        h5_path,
        frames_per_cell=args.frames_per_cell,
        snrs=snrs,
        mods=mods,
        channels=channels,
        seed=SEED,
    )
    variants = variant_grid()
    rows: list[dict[str, Any]] = []
    with h5py.File(h5_path, "r") as f:
        for frame_index in selected:
            mod = int(f["y_mod"][frame_index])
            chan = int(f["y_chan"][frame_index])
            snr = int(f["y_snr"][frame_index])
            frame = load_frame(f["X"][frame_index])
            rows.extend(
                run_frame(
                    frame,
                    meta={
                        "frame_index": int(frame_index),
                        "mod_code": mod,
                        "mod_label": f"mod_{mod}",
                        "channel": chan,
                        "channel_label": "clean" if chan == 0 else "multipath",
                        "snr": snr,
                    },
                    memory=args.memory,
                    fs=args.fs,
                    variants=variants,
                )
            )
    RESULTS.mkdir(exist_ok=True)
    runs = pd.DataFrame(rows)
    summary = summarize(runs)
    ranking = rank(summary, evm_limit=args.evm_limit, mse_ratio_limit=args.mse_ratio_limit)
    runs_path = RESULTS / f"{args.output_stem}_runs.csv"
    summary_path = RESULTS / f"{args.output_stem}_summary.csv"
    ranking_path = RESULTS / f"{args.output_stem}_ranking.csv"
    report_path = RESULTS / f"{args.output_stem}_report.json"
    runs.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)
    ranking.to_csv(ranking_path, index=False)
    report = {
        "seed": SEED,
        "dataset": str(h5_path),
        "dataset_shape_note": "X=(N,1024,2), y_mod=0..6, y_chan={0 clean,1 multipath}, y_snr=dB",
        "modulation_set_from_dataset_doc": MODULATION_SET,
        "modulation_code_mapping": "not asserted by this script; results use mod_0..mod_6",
        "selected_frames": len(selected),
        "n_variants": len(variants),
        "n_runs": int(runs.shape[0]),
        "frames_per_cell": int(args.frames_per_cell),
        "snrs": snrs,
        "channels": channels,
        "mods": mods,
        "memory": int(args.memory),
        "fs": float(args.fs),
        "guard": {
            "mse_ratio_limit": float(args.mse_ratio_limit),
            "evm_limit": float(args.evm_limit),
        },
        "outputs": {
            "runs": str(runs_path),
            "summary": str(summary_path),
            "ranking": str(ranking_path),
        },
        "top_variants": ranking.head(5).to_dict(orient="records"),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
