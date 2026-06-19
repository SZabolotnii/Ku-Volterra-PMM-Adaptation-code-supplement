#!/usr/bin/env python3
"""Run the first Volterra-PMM verification milestone (G0-G2).

The script produces:
- results/vottp_replication.csv
- results/signal_stats.csv
- results/feature_dimension.csv
- results/gate_report.json

The Volterra/MMSE simulation is intentionally conservative and is not tuned to force the
VOTTP-2026 signs. If the synthetic baseline does not reproduce the source table, G0 is
reported as FAIL/PARTIAL rather than promoted to PASS.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pmm_volterra import D1_STATUS, dispatch_mode
from signal_generators import filtered_noise, harmonic_plus_noise, nonlinear_channel, ofdm_real
from spectral_metrics import bandwidth_report, correlation_length, standardized_moments
from volterra_models import feature_count, mmse_compensate, volterra_features


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FS = 960_000.0
SEED = 2026


SOURCE_TARGETS = {
    "ofdm_short": {"source_delta_b": -8.6, "source_delta_eta": 5.0, "expected_sign": -1},
    "ofdm_full": {"source_delta_b": -1.9, "source_delta_eta": 1.9, "expected_sign": -1},
    "harmonic_noise": {"source_delta_b": -8.5, "source_delta_eta": 6.0, "expected_sign": -1},
    "filtered_white_noise_long": {
        "source_delta_b": 15.0,
        "source_delta_eta": -13.0,
        "expected_sign": 1,
        "source_inconsistency": "table reports 180->207 kHz; text reports 232->266 kHz",
    },
}


def _scenario_signal(name: str, rng: np.random.Generator) -> tuple[np.ndarray, int, float]:
    if name == "ofdm_short":
        return ofdm_real(rng, n=4096), 4, 0.2
    if name == "ofdm_full":
        return ofdm_real(rng, n=65_536), 4, 0.2
    if name == "harmonic_noise":
        return harmonic_plus_noise(rng, n=2048, fs=FS), 3, 0.2
    if name == "filtered_white_noise_long":
        return filtered_noise(rng, n=65_536, cutoff_norm=0.4, distribution="gaussian"), 5, 0.2
    raise ValueError(name)


def run_mmse_scenarios() -> pd.DataFrame:
    rows = []
    for offset, name in enumerate(SOURCE_TARGETS):
        rng = np.random.default_rng(SEED + offset)
        clean, memory, alpha3 = _scenario_signal(name, rng)
        observed = nonlinear_channel(clean, alpha3=alpha3)
        fit = mmse_compensate(clean=clean, observed=observed, memory=memory, ridge=1e-4)
        before = observed[memory - 1 :]
        after = np.asarray(fit["output"], dtype=float)
        metrics = bandwidth_report(before=before, after=after, fs=FS)
        target = SOURCE_TARGETS[name]
        sign = int(np.sign(metrics["DeltaB_pct"]))
        expected = int(target["expected_sign"])
        sign_match = sign == expected
        abs_error = abs(metrics["DeltaB_pct"] - target["source_delta_b"])
        rows.append(
            {
                "scenario": name,
                "memory": memory,
                "source_DeltaB_pct": target["source_delta_b"],
                "source_DeltaEta_pct": target["source_delta_eta"],
                "reproduced_DeltaB_pct": metrics["DeltaB_pct"],
                "reproduced_DeltaEta_pct": metrics["DeltaEta_pct"],
                "B_before_hz": metrics["B_before_hz"],
                "B_after_hz": metrics["B_after_hz"],
                "sign_match": sign_match,
                "abs_DeltaB_error_pp": abs_error,
                "mse_to_clean": fit["mse"],
                "condition_number": fit["condition_number"],
                "note": target.get("source_inconsistency", ""),
            }
        )
    return pd.DataFrame(rows)


def run_signal_stats() -> pd.DataFrame:
    configs = [
        ("gaussian_filtered_noise", "gaussian"),
        ("laplace_filtered_noise", "laplace"),
        ("uniform_filtered_noise", "uniform"),
        ("bipolar_filtered_noise", "bipolar"),
        ("chisquare_filtered_noise", "chisquare"),
        ("lognormal_filtered_noise", "lognormal"),
    ]
    rows = []
    for offset, (name, dist) in enumerate(configs):
        rng = np.random.default_rng(SEED + 100 + offset)
        x = filtered_noise(rng, n=65_536, cutoff_norm=0.4, distribution=dist)
        stats = standardized_moments(x)
        rows.append(
            {
                "signal": name,
                **stats,
                "correlation_length": correlation_length(x),
                "dispatch_mode": dispatch_mode(**stats),
            }
        )
    rng = np.random.default_rng(SEED + 200)
    x = ofdm_real(rng, n=65_536)
    stats = standardized_moments(x)
    rows.append(
        {
            "signal": "ofdm_full",
            **stats,
            "correlation_length": correlation_length(x),
            "dispatch_mode": dispatch_mode(**stats),
        }
    )
    return pd.DataFrame(rows)


def run_feature_dimensions() -> pd.DataFrame:
    rows = []
    probe = np.linspace(-1.0, 1.0, 128)
    for memory in [1, 2, 3, 4, 5, 7]:
        Phi = volterra_features(probe, memory=memory, include_bias=True)
        expected_without_bias = feature_count(memory, include_bias=False)
        expected_with_bias = feature_count(memory, include_bias=True)
        rows.append(
            {
                "memory": memory,
                "expected_without_bias": expected_without_bias,
                "expected_with_bias": expected_with_bias,
                "observed_columns": Phi.shape[1],
                "rows": Phi.shape[0],
                "pass": Phi.shape[1] == expected_with_bias,
            }
        )
    return pd.DataFrame(rows)


def gate_report(replication: pd.DataFrame, stats: pd.DataFrame, dims: pd.DataFrame) -> dict:
    g0_sign_matches = int(replication["sign_match"].sum())
    g0_total = int(replication.shape[0])
    g0_close = bool(
        (replication["sign_match"]).all() and (replication["abs_DeltaB_error_pp"] <= 3.0).all()
    )
    if g0_close:
        g0_status = "PASS"
    elif g0_sign_matches >= 3:
        g0_status = "PARTIAL"
    else:
        g0_status = "FAIL"

    gaussian = stats.loc[stats["signal"] == "gaussian_filtered_noise"].iloc[0]
    g2_status = (
        "PASS"
        if gaussian["dispatch_mode"] == "MMSE_GAUSSIAN_FALLBACK"
        and abs(float(gaussian["gamma3"])) < 0.10
        and abs(float(gaussian["gamma4"])) < 0.20
        else "FAIL"
    )

    return {
        "seed": SEED,
        "G0_source_replication": {
            "status": g0_status,
            "sign_matches": g0_sign_matches,
            "total": g0_total,
            "strict_tolerance_pp": 3.0,
            "note": "Synthetic MMSE-compensation harness; not tuned to force VOTTP signs.",
        },
        "G1_feature_dimension": {
            "status": "PASS" if bool(dims["pass"].all()) else "FAIL",
            "checked_memories": dims["memory"].astype(int).tolist(),
        },
        "G2_gaussian_control": {
            "status": g2_status,
            "gamma3": float(gaussian["gamma3"]),
            "gamma4": float(gaussian["gamma4"]),
            "dispatch_mode": str(gaussian["dispatch_mode"]),
        },
        "D1": D1_STATUS,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    replication = run_mmse_scenarios()
    stats = run_signal_stats()
    dims = run_feature_dimensions()
    report = gate_report(replication, stats, dims)

    replication.to_csv(RESULTS / "vottp_replication.csv", index=False)
    stats.to_csv(RESULTS / "signal_stats.csv", index=False)
    dims.to_csv(RESULTS / "feature_dimension.csv", index=False)
    (RESULTS / "gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
