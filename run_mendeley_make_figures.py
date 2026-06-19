#!/usr/bin/env python3
"""Generate manuscript tables and figures from Mendeley IQ validation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


# Journal requires figure labels in the same (serif) font as the article and in Ukrainian.
plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["mathtext.fontset"] = "dejavuserif"

# Ukrainian labels for split/protocol identifiers used on journal figures.
UA_LABELS = {
    "test": "тест",
    "val": "валід.",
    "train-sampled": "навч. (підвиб.)",
    "test LOOCV": "тест LOOCV",
    "test -> val": "тест→валід.",
    "val -> test": "валід.→тест",
    "test -> train": "тест→навч.",
    "val -> train": "валід.→навч.",
}


def ua(label: str) -> str:
    return UA_LABELS.get(label, label)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figs"
JOURNAL_FIGS = ROOT / "figs_journal"


CALIBRATIONS = [
    {
        "label": "test",
        "frames_per_cell": 10,
        "report": RESULTS / "mendeley_broad_constrained_calibration_report.json",
        "best": RESULTS / "mendeley_broad_best_safe_variant_per_cell.csv",
    },
    {
        "label": "val",
        "frames_per_cell": 10,
        "report": RESULTS / "mendeley_val_broad_constrained_calibration_report.json",
        "best": RESULTS / "mendeley_val_broad_best_safe_variant_per_cell.csv",
    },
    {
        "label": "train-sampled",
        "frames_per_cell": 20,
        "report": RESULTS / "mendeley_train_sampled_constrained_calibration_report.json",
        "best": RESULTS / "mendeley_train_sampled_best_safe_variant_per_cell.csv",
    },
]

DISPATCHES = [
    {
        "label": "test LOOCV",
        "report": RESULTS / "mendeley_feature_dispatch_report.json",
        "loocv": RESULTS / "mendeley_feature_dispatch_loocv.csv",
    },
    {
        "label": "test -> val",
        "report": RESULTS / "mendeley_feature_dispatch_test_to_val_report.json",
        "loocv": RESULTS / "mendeley_feature_dispatch_test_to_val_loocv.csv",
    },
    {
        "label": "val -> test",
        "report": RESULTS / "mendeley_feature_dispatch_val_to_test_report.json",
        "loocv": RESULTS / "mendeley_feature_dispatch_val_to_test_loocv.csv",
    },
    {
        "label": "test -> train",
        "report": RESULTS / "mendeley_feature_dispatch_test_to_train_report.json",
        "loocv": RESULTS / "mendeley_feature_dispatch_test_to_train_loocv.csv",
    },
    {
        "label": "val -> train",
        "report": RESULTS / "mendeley_feature_dispatch_val_to_train_report.json",
        "loocv": RESULTS / "mendeley_feature_dispatch_val_to_train_loocv.csv",
    },
]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def fmt(value: float | int | str | None, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def top_counts(counts: dict[str, int], n: int = 3) -> str:
    items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
    return ", ".join(f"{name} ({count})" for name, count in items)


def build_calibration_table() -> pd.DataFrame:
    rows = []
    for spec in CALIBRATIONS:
        report = read_json(spec["report"])
        rows.append(
            {
                "split": spec["label"],
                "frames/cell": spec["frames_per_cell"],
                "cells": report["cells"],
                "safe material cells": report["safe_material_gain_cells"],
                "safe weak cells": report["safe_weak_gain_cells"],
                "median best-safe DeltaB pp": report["median_best_safe_DeltaB_pp"],
                "median best-safe DeltaEta pp": report["median_best_safe_DeltaEta_pp"],
                "max best-safe EVM": report["max_best_safe_evm"],
                "top selected variants": top_counts(report["selected_variant_counts"]),
            }
        )
    return pd.DataFrame(rows)


def build_dispatch_table() -> pd.DataFrame:
    rows = []
    for spec in DISPATCHES:
        report = read_json(spec["report"])
        method = report["best_method"]
        rows.append(
            {
                "protocol": spec["label"],
                "feature rule": method["feature_set"],
                "k": method["k"],
                "cells": method["cells"],
                "safe cells": method["safe_cells"],
                "material cells": method["material_gain_cells"],
                "oracle material cells": method["oracle_material_gain_cells"],
                "exact oracle match": method["exact_match_rate"],
                "median predicted DeltaB pp": method["median_predicted_DeltaB_pp"],
                "mean regret DeltaB pp": method["mean_regret_DeltaB_pp"],
                "max EVM": method["max_predicted_evm"],
                "max worse share": method["max_share_worse"],
                "median runtime ratio": method["median_runtime_ratio"],
            }
        )
    return pd.DataFrame(rows)


def write_markdown(calibration: pd.DataFrame, dispatch: pd.DataFrame, output: Path) -> None:
    cal = calibration.copy()
    disp = dispatch.copy()
    for col in cal.columns:
        if cal[col].dtype.kind in "fc":
            cal[col] = cal[col].map(lambda x: fmt(x, 3))
    for col in disp.columns:
        if disp[col].dtype.kind in "fc":
            disp[col] = disp[col].map(lambda x: fmt(x, 3))

    lines = [
        "# Mendeley AMR IQ Manuscript Tables",
        "",
        "Generated from verification CSV/JSON artifacts.",
        "",
        "## Constrained Oracle Calibration",
        "",
        dataframe_to_markdown(cal),
        "",
        "## Feature Dispatch Validation",
        "",
        dataframe_to_markdown(disp),
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a compact pipe table without requiring pandas' optional tabulate."""
    def cell(value: object) -> str:
        return str(value).replace("|", r"\|")

    rows = [[cell(col) for col in df.columns]]
    rows.extend([[cell(value) for value in row] for row in df.to_numpy(dtype=object)])
    widths = [max(len(row[col]) for row in rows) for col in range(len(rows[0]))]

    def render(row: list[str]) -> str:
        cells = [value.ljust(widths[idx]) for idx, value in enumerate(row)]
        return "| " + " | ".join(cells) + " |"

    header = render(rows[0])
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [render(row) for row in rows[1:]]
    return "\n".join([header, separator, *body])


def plot_material_gain(calibration: pd.DataFrame, dispatch: pd.DataFrame, output: Path) -> None:
    labels = list(calibration["split"]) + list(dispatch["protocol"])
    values = list(calibration["safe material cells"]) + list(dispatch["material cells"])
    oracle = list(calibration["safe material cells"]) + list(dispatch["oracle material cells"])
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11.5, 5.4), constrained_layout=True)
    width = 0.38
    ax.bar(x - width / 2, values, width, label="selected rule", color="#3b82f6")
    ax.bar(x + width / 2, oracle, width, label="oracle", color="#64748b")
    ax.axhline(84, color="#111827", linewidth=0.8, alpha=0.35)
    ax.set_ylabel("cells with material safe gain / 84")
    ax.set_ylim(0, 88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_delta_evm(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
    colors = {"test": "#2563eb", "val": "#16a34a", "train-sampled": "#d97706"}
    for spec in CALIBRATIONS:
        df = pd.read_csv(spec["best"])
        ax.scatter(
            df["median_candidate_evm"],
            df["median_improvement_DeltaB_pp"],
            s=32,
            alpha=0.78,
            label=spec["label"],
            color=colors[spec["label"]],
            edgecolors="white",
            linewidths=0.35,
        )
    ax.axvline(0.20, color="#dc2626", linestyle="--", linewidth=1.0, label="EVM guard")
    ax.axhline(2.0, color="#111827", linestyle=":", linewidth=1.0, label="material gain")
    ax.set_xlabel("median no-reference EVM")
    ax.set_ylabel("median DeltaB improvement, pp")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_heatmap(best_path: Path, output: Path) -> None:
    df = pd.read_csv(best_path)
    snrs = sorted(df["snr"].unique())
    mods = sorted(df["mod_code"].unique())
    channels = sorted(df["channel"].unique())

    fig, axes = plt.subplots(
        1, len(channels), figsize=(10.6, 4.8), sharey=True, constrained_layout=True
    )
    if len(channels) == 1:
        axes = [axes]

    vmax = max(20.0, float(df["median_improvement_DeltaB_pp"].max()))
    for ax, channel in zip(axes, channels):
        pivot = (
            df[df["channel"] == channel]
            .pivot(index="mod_code", columns="snr", values="median_improvement_DeltaB_pp")
            .reindex(index=mods, columns=snrs)
        )
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(f"channel {channel}")
        ax.set_xticks(np.arange(len(snrs)))
        ax.set_xticklabels(snrs)
        ax.set_yticks(np.arange(len(mods)))
        ax.set_yticklabels(mods)
        ax.set_xlabel("SNR, dB")
    axes[0].set_ylabel("mod_code")
    fig.colorbar(im, ax=axes, label="median DeltaB improvement, pp")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def short_variant(name: str) -> str:
    return (
        name.replace("fast_output_diff_", "out_")
        .replace("fast_residual_diff_", "res_")
        .replace("_b", "_")
    )


def plot_confusion(loocv_path: Path, report_path: Path, output: Path) -> None:
    report = read_json(report_path)
    method = report["best_method"]
    df = pd.read_csv(loocv_path)
    sub = df[(df["feature_set"] == method["feature_set"]) & (df["k"] == method["k"])].copy()
    variants = sorted(set(sub["oracle_variant"]) | set(sub["predicted_variant"]))
    matrix = pd.crosstab(
        sub["oracle_variant"], sub["predicted_variant"]
    ).reindex(index=variants, columns=variants, fill_value=0)

    fig, ax = plt.subplots(figsize=(9.6, 8.2), constrained_layout=True)
    im = ax.imshow(matrix.to_numpy(), cmap="Blues")
    ax.set_xlabel("predicted variant")
    ax.set_ylabel("oracle variant")
    ax.set_xticks(np.arange(len(variants)))
    ax.set_yticks(np.arange(len(variants)))
    ax.set_xticklabels([short_variant(v) for v in variants], rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels([short_variant(v) for v in variants], fontsize=7)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix.iat[i, j])
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="cells")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_grayscale_tiff(fig: plt.Figure, output: Path, dpi: int) -> None:
    tmp = output.with_name(output.stem + "_tmp_rgb.tiff")
    fig.savefig(tmp, dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    with Image.open(tmp) as image:
        image.convert("L").save(output, compression="tiff_lzw")
    tmp.unlink(missing_ok=True)


def plot_method_scheme_journal(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 2.9), constrained_layout=True)
    ax.set_axis_off()

    labels = [
        "Вектор лагів\n$x_n$",
        "Базис\nВольтера-\nКунченка $\\Phi$",
        "Штраф за\nвиходом",
        "Кероване\nправило\nвибору",
    ]
    xs = [0.08, 0.34, 0.61, 0.86]
    y = 0.55
    for x, label in zip(xs, labels):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "black",
                "linewidth": 0.8,
            },
            transform=ax.transAxes,
        )
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.annotate(
            "",
            xy=(x1 - 0.11, y),
            xytext=(x0 + 0.11, y),
            xycoords=ax.transAxes,
            arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "black"},
        )
    ax.text(
        0.61,
        0.18,
        "EVM ≤ 0.20; частка гірших ≤ 0.25",
        ha="center",
        va="center",
        fontsize=7,
        transform=ax.transAxes,
    )
    save_grayscale_tiff(fig, output, dpi=750)
    plt.close(fig)


def plot_material_gain_journal(
    calibration: pd.DataFrame, dispatch: pd.DataFrame, output: Path
) -> None:
    dispatch = dispatch[dispatch["protocol"] != "test LOOCV"].copy()
    labels = list(calibration["split"]) + list(dispatch["protocol"])
    selected = list(calibration["safe material cells"]) + list(dispatch["material cells"])
    oracle = list(calibration["safe material cells"]) + list(dispatch["oracle material cells"])
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(4.6, 4.4), constrained_layout=True)
    height = 0.36
    ax.barh(y + height / 2, selected, height, label="обране правило", color="0.30", edgecolor="black", linewidth=0.4)
    ax.barh(y - height / 2, oracle, height, label="оракул", color="0.82", edgecolor="black", linewidth=0.4, hatch="////")
    ax.set_xlim(0, 84)
    ax.set_xlabel("безпечні суттєві комірки")
    ax.set_yticks(y)
    ax.set_yticklabels([ua(label) for label in labels], fontsize=7)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_grayscale_tiff(fig, output, dpi=200)
    plt.close(fig)


def plot_delta_evm_journal(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.4), constrained_layout=True)
    styles = {
        "test": {"marker": "o", "facecolor": "0.20", "edgecolor": "black"},
        "val": {"marker": "s", "facecolor": "0.55", "edgecolor": "black"},
        "train-sampled": {"marker": "^", "facecolor": "white", "edgecolor": "black"},
    }
    for spec in CALIBRATIONS:
        df = pd.read_csv(spec["best"])
        style = styles[spec["label"]]
        ax.scatter(
            df["median_candidate_evm"],
            df["median_improvement_DeltaB_pp"],
            s=18,
            alpha=0.85,
            label=ua(spec["label"]),
            marker=style["marker"],
            facecolors=style["facecolor"],
            edgecolors=style["edgecolor"],
            linewidths=0.4,
        )
    ax.axvline(0.20, color="black", linestyle="--", linewidth=0.8, label="поріг EVM")
    ax.axhline(2.0, color="black", linestyle=":", linewidth=0.8, label="поріг сутт. виграшу")
    ax.set_xlabel("медіанна безреференсна EVM")
    ax.set_ylabel("поліпшення $\\Delta B$, в.п.")
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_grayscale_tiff(fig, output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--figs-dir", type=Path, default=FIGS)
    parser.add_argument(
        "--journal-mode",
        action="store_true",
        help="Export grayscale TIFF figures for the Kibernetika submission draft.",
    )
    args = parser.parse_args()

    if args.journal_mode and args.figs_dir == FIGS:
        args.figs_dir = JOURNAL_FIGS
    args.figs_dir.mkdir(parents=True, exist_ok=True)
    calibration = build_calibration_table()
    dispatch = build_dispatch_table()
    write_markdown(calibration, dispatch, args.results_dir / "mendeley_manuscript_tables.md")

    if args.journal_mode:
        plot_method_scheme_journal(args.figs_dir / "fig1_method_scheme.tiff")
        plot_material_gain_journal(
            calibration,
            dispatch,
            args.figs_dir / "fig2_mendeley_material_gain_cells.tiff",
        )
        plot_delta_evm_journal(args.figs_dir / "fig3_deltaB_vs_evm.tiff")
        print(
            json.dumps(
                {
                    "tables": str(args.results_dir / "mendeley_manuscript_tables.md"),
                    "figures": sorted(str(path) for path in args.figs_dir.glob("fig*.tiff")),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    plot_material_gain(calibration, dispatch, args.figs_dir / "mendeley_material_gain_cells.png")
    plot_delta_evm(args.figs_dir / "mendeley_deltaB_vs_evm.png")
    plot_heatmap(
        RESULTS / "mendeley_broad_best_safe_variant_per_cell.csv",
        args.figs_dir / "mendeley_best_safe_heatmap_test.png",
    )
    plot_confusion(
        RESULTS / "mendeley_feature_dispatch_test_to_val_loocv.csv",
        RESULTS / "mendeley_feature_dispatch_test_to_val_report.json",
        args.figs_dir / "mendeley_variant_confusion_test_to_val.png",
    )

    print(
        json.dumps(
            {
                "tables": str(args.results_dir / "mendeley_manuscript_tables.md"),
                "figures": sorted(str(path) for path in args.figs_dir.glob("mendeley_*.png")),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
