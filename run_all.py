#!/usr/bin/env python3
"""Run the full Volterra-PMM verification package and write a consolidated report."""

from __future__ import annotations

import json
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

SCRIPTS = [
    "run_vottp_replication.py",
    "run_controlled_benchmark.py",
    "run_pmm_regression_benchmark.py",
    "run_spectral_objective_benchmark.py",
    "run_fast_spectral_proxy_benchmark.py",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _compile_modules() -> list[str]:
    compiled = []
    for path in sorted(ROOT.glob("*.py")):
        py_compile.compile(str(path), doraise=True)
        compiled.append(path.name)
    return compiled


def _run_scripts() -> list[dict[str, Any]]:
    runs = []
    for script in SCRIPTS:
        proc = subprocess.run(
            [sys.executable, script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        runs.append(
            {
                "script": script,
                "returncode": proc.returncode,
                "status": "PASS" if proc.returncode == 0 else "FAIL",
                "stdout_tail": proc.stdout.strip().splitlines()[-12:],
                "stderr_tail": proc.stderr.strip().splitlines()[-12:],
            }
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{script} failed with return code {proc.returncode}")
    return runs


def _status(report: dict[str, Any], key: str) -> str:
    return str(report[key]["status"])


def _build_report(compiled: list[str], runs: list[dict[str, Any]]) -> dict[str, Any]:
    source = _load_json(RESULTS / "gate_report.json")
    mcw = _load_json(RESULTS / "controlled_gate_report.json")
    pmm = _load_json(RESULTS / "pmm_regression_gate_report.json")
    spectral = _load_json(RESULTS / "spectral_objective_gate_report.json")
    fast = _load_json(RESULTS / "fast_spectral_proxy_gate_report.json")

    mcw_g6_ratio = float(mcw["G6_complexity"]["max_median_runtime_ratio"])
    pmm_g6_ratio = float(pmm["G6_complexity"]["max_median_runtime_ratio"])
    spectral_g6_ratio = float(spectral["G6_complexity"]["max_median_runtime_ratio"])
    fast_g6_ratio = float(fast["G6_complexity"]["max_median_runtime_ratio"])

    return {
        "generated_by": "verification/run_all.py",
        "python": sys.executable,
        "seed": source["seed"],
        "compiled_modules": compiled,
        "script_runs": runs,
        "gate_summary": {
            "G0_source_replication": _status(source, "G0_source_replication"),
            "G1_feature_dimension": _status(source, "G1_feature_dimension"),
            "G2_gaussian_control": _status(source, "G2_gaussian_control"),
            "MCW": {
                "method": mcw["method"]["method_name"],
                "G3_non_gaussian_payoff": _status(mcw, "G3_non_gaussian_payoff"),
                "G4_structured_non_regression": _status(mcw, "G4_structured_non_regression"),
                "G5_robustness": _status(mcw, "G5_robustness"),
                "G6_complexity": _status(mcw, "G6_complexity"),
                "max_median_runtime_ratio": mcw_g6_ratio,
            },
            "PMM_regression_theta_h": {
                "method": pmm["method"]["method_name"],
                "theta": pmm["method"]["theta"],
                "estimating_equation": pmm["method"]["estimating_equation"],
                "G3_non_gaussian_payoff": _status(pmm, "G3_non_gaussian_payoff"),
                "G4_structured_non_regression": _status(pmm, "G4_structured_non_regression"),
                "G5_robustness": _status(pmm, "G5_robustness"),
                "G6_complexity": _status(pmm, "G6_complexity"),
                "max_median_runtime_ratio": pmm_g6_ratio,
            },
            "Spectral_objective_theta_h": {
                "method": spectral["method"]["method_name"],
                "theta": spectral["method"]["theta"],
                "objective": spectral["method"]["objective"],
                "G3_non_gaussian_payoff": _status(spectral, "G3_non_gaussian_payoff"),
                "G4_structured_non_regression": _status(spectral, "G4_structured_non_regression"),
                "G5_robustness": _status(spectral, "G5_robustness"),
                "G6_complexity": _status(spectral, "G6_complexity"),
                "max_median_runtime_ratio": spectral_g6_ratio,
            },
            "Fast_spectral_proxy_theta_h": {
                "method": fast["method"]["method_name"],
                "theta": fast["method"]["theta"],
                "objective": fast["method"]["objective"],
                "G3_non_gaussian_payoff": _status(fast, "G3_non_gaussian_payoff"),
                "G4_structured_non_regression": _status(fast, "G4_structured_non_regression"),
                "G5_robustness": _status(fast, "G5_robustness"),
                "G6_complexity": _status(fast, "G6_complexity"),
                "max_median_runtime_ratio": fast_g6_ratio,
            },
        },
        "interpretation": {
            "full_online_pmm_spectral_claim_supported": False,
            "offline_spectral_proxy_supported": True,
            "fast_highpass_proxy_supported": (
                _status(fast, "G3_non_gaussian_payoff") == "PASS"
                and _status(fast, "G4_structured_non_regression") == "PASS"
                and _status(fast, "G5_robustness") == "PASS"
                and _status(fast, "G6_complexity") == "PASS"
            ),
            "paper_status": "mixed_diagnostic_result",
            "reason": (
                "G3 non-Gaussian spectral payoff fails for MCW and residual-score PMM, "
                "but passes for the spectral-objective proxy. The FFT spectral proxy fails G6 "
                "complexity; the fast high-pass proxy tests whether a cheaper approximation "
                "can retain G3/G4/G5 while revisiting G6."
            ),
            "next_d1_requirement": (
                "If the fast high-pass proxy passes G6, treat it as the online candidate and "
                "keep the FFT spectral objective as an offline reference. If it fails, keep "
                "the method positioned as offline calibration."
            ),
        },
    }


def _write_markdown(report: dict[str, Any]) -> None:
    gate = report["gate_summary"]
    mcw = gate["MCW"]
    pmm = gate["PMM_regression_theta_h"]
    spectral = gate["Spectral_objective_theta_h"]
    fast = gate["Fast_spectral_proxy_theta_h"]
    lines = [
        "# Volterra-PMM Verification Report",
        "",
        f"- Generated by: `{report['generated_by']}`",
        f"- Python: `{report['python']}`",
        f"- Seed: `{report['seed']}`",
        "",
        "## Commands",
        "",
        "```bash",
        "cd volterra-pmm-adaptation/verification",
        f"{report['python']} run_all.py",
        "```",
        "",
        "## Gate Summary",
        "",
        "| Gate | Status | Evidence |",
        "|---|---|---|",
        f"| G0 source replication | {gate['G0_source_replication']} | `results/gate_report.json` |",
        f"| G1 feature dimension | {gate['G1_feature_dimension']} | `results/feature_dimension.csv` |",
        f"| G2 Gaussian control | {gate['G2_gaussian_control']} | `results/signal_stats.csv` |",
        f"| MCW G3 non-Gaussian payoff | {mcw['G3_non_gaussian_payoff']} | `results/controlled_gate_report.json` |",
        f"| MCW G4 structured non-regression | {mcw['G4_structured_non_regression']} | `results/controlled_gate_report.json` |",
        f"| MCW G5 robustness | {mcw['G5_robustness']} | `results/controlled_robustness_summary.csv` |",
        f"| MCW G6 complexity | {mcw['G6_complexity']} | max median runtime ratio `{mcw['max_median_runtime_ratio']:.2f}` |",
        f"| PMM-regression `theta=h` G3 non-Gaussian payoff | {pmm['G3_non_gaussian_payoff']} | `results/pmm_regression_gate_report.json` |",
        f"| PMM-regression `theta=h` G4 structured non-regression | {pmm['G4_structured_non_regression']} | `results/pmm_regression_gate_report.json` |",
        f"| PMM-regression `theta=h` G5 robustness | {pmm['G5_robustness']} | `results/pmm_regression_robustness_summary.csv` |",
        f"| PMM-regression `theta=h` G6 complexity | {pmm['G6_complexity']} | max median runtime ratio `{pmm['max_median_runtime_ratio']:.2f}` |",
        f"| Spectral-objective `theta=h` G3 non-Gaussian payoff | {spectral['G3_non_gaussian_payoff']} | `results/spectral_objective_gate_report.json` |",
        f"| Spectral-objective `theta=h` G4 structured non-regression | {spectral['G4_structured_non_regression']} | `results/spectral_objective_gate_report.json` |",
        f"| Spectral-objective `theta=h` G5 robustness | {spectral['G5_robustness']} | `results/spectral_objective_robustness_summary.csv` |",
        f"| Spectral-objective `theta=h` G6 complexity | {spectral['G6_complexity']} | max median runtime ratio `{spectral['max_median_runtime_ratio']:.2f}` |",
        f"| Fast high-pass spectral proxy `theta=h` G3 non-Gaussian payoff | {fast['G3_non_gaussian_payoff']} | `results/fast_spectral_proxy_gate_report.json` |",
        f"| Fast high-pass spectral proxy `theta=h` G4 structured non-regression | {fast['G4_structured_non_regression']} | `results/fast_spectral_proxy_gate_report.json` |",
        f"| Fast high-pass spectral proxy `theta=h` G5 robustness | {fast['G5_robustness']} | `results/fast_spectral_proxy_robustness_summary.csv` |",
        f"| Fast high-pass spectral proxy `theta=h` G6 complexity | {fast['G6_complexity']} | max median runtime ratio `{fast['max_median_runtime_ratio']:.2f}` |",
        "",
        "## Interpretation",
        "",
        "The current package supports a mixed conclusion. G3 fails for MCW and direct",
        "residual-score PMM, but passes for the spectral-objective proxy. The FFT spectral",
        "proxy also passes G4/G5 and fails G6, so it remains an offline-calibration",
        "reference. The fast high-pass proxy is the current test of whether the same",
        "scientific target can become an online candidate.",
        "",
    ]
    (RESULTS / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    compiled = _compile_modules()
    runs = _run_scripts()
    report = _build_report(compiled, runs)
    (RESULTS / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_markdown(report)
    shutil.rmtree(ROOT / "__pycache__", ignore_errors=True)
    print(json.dumps(report["gate_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
