# Ku-Volterra-PMM-Adaptation-code-supplement

Reproduction package for the paper

> **Spectral-Structural Criterion for Adaptation of Nonlinear Systems with
> Memory in the Basis of Kunchenko Stochastic Polynomials** —
> S. V. Zabolotnii, H. M. Haponenko, A. V. Chepynoha, 2026
> (*Cybernetics and Systems Analysis*, manuscript under review).

## What the paper shows

A symmetric second-order Volterra model with memory `M` is a Kunchenko
stochastic polynomial on the lag vector, with `S = M + M(M+1)/2` non-bias
features (Proposition 1). The central, systems-analysis claim is that **the
decisive factor is not the description basis but the match between the
optimization criterion and the controlled output property**:

- **MMSE** kernel adaptation is an `L2` projection and, by Parseval's identity,
  is invariant to unitary (DFT) reweighting — so it *structurally cannot*
  control the effective bandwidth `B_eff` (Proposition 2).
- Scalar **moment weighting** and **residual-score PMM** (`theta = h`) fail the
  non-Gaussian spectral-payoff gate *as optimization criteria*. The
  moment-cumulant description of PMM instead turns out to be the right
  **feature space for regime selection** — it carries the selector, not the
  criterion.
- A **spectral criterion** and a **fast high-pass penalty on the generated
  output** pass the gates; the strongest sweep variant penalizes the
  high-frequency structure of the output `Phi h`, not of the residual.
- On real IQ data the method becomes a **constrained, feature-aware selection
  rule** (kNN over I/Q moment features, channel, SNR, under an EVM guard) that
  keeps `84/84` safe cells and yields material gain in `42/84`–`51/84` cells.

## Naming: paper ↔ code

| Paper term | Code label | Meaning |
|---|---|---|
| MMSE / `L2` projection | `mmse` | regularized normal-equations baseline, eq. (6)–(7) |
| Moment weighting (MCW) | `run_controlled_benchmark` | weak moment-cumulant weighted-ridge surrogate |
| Residual-score PMM, `theta=h` | `run_pmm_regression_benchmark` | estimating equation `Phi^T psi((y-Phi h)/sigma)=0`, eq. (9) |
| FFT spectral criterion | `run_spectral_objective_benchmark` | `J_FFT`, eq. (10) (offline reference) |
| Fast high-pass output penalty | `run_fast_spectral_proxy_benchmark` | `J_fast`, eq. (11) (online candidate) |
| Sweep leader | `fast_output_diff_d3_b1` | output penalty, `d=3`, `rho=1` (Table 2 lead) |
| Universal-safe fallback | `fast_output_diff_d1_b0.05` | EVM-safe default in the selection rule |
| Gates | `G0`–`G6` | G0 replication, G1 dimension, G2 Gaussian degeneracy, G3 non-Gaussian payoff, G4 structured non-regression, G5 robustness, G6 complexity |

## Layout

```
*.py             flat module set — libraries + run_* drivers (run from repo root)
results/         pinned CSV/JSON artifacts the manuscript tables are built from
figs/            generated PNG figures
figs_journal/    journal-mode grayscale TIFF figures (Figs. 1–3)
data/            datasets — NOT committed; see data/README.md
```

Libraries: `volterra_models.py` (basis + feature count `S`), `spectral_metrics.py`
(`B_eff_99`, `DeltaB`, `eta`, `DeltaEta`; eq. (8)), `signal_generators.py`
(controlled OFDM / filtered-noise / non-Gaussian sources), `pmm_volterra.py`
(adaptation candidates).

## Key entry points

| Script | Produces (`results/…`) | Paper artifact |
|---|---|---|
| `run_vottp_replication.py` | `vottp_replication.csv`, `gate_report.json` | G0 (FAIL), §5 |
| `run_controlled_benchmark.py` | `controlled_*` | Table 1 — MCW (G3✗/G4✓/G5✗/G6✓) |
| `run_pmm_regression_benchmark.py` | `pmm_regression_*` | Table 1 — residual PMM (G3✗/G4✓/G5✗/G6✗) |
| `run_spectral_objective_benchmark.py` | `spectral_objective_*` | Table 1 — FFT criterion (G3✓/G4✓/G5✓/G6✗) |
| `run_fast_spectral_proxy_benchmark.py` | `fast_spectral_proxy_*` | Table 1 — fast HF (G3✓/G4✓/G5✓/G6✓) |
| `run_spectral_variation_sweep.py` | `spectral_variation_sweep_*` | Table 2 — 54-variant sweep (lead `fast_output_diff_d3_b1`: ΔB +24.75 pp, Δη +53.73 pp, ratio 1.55) |
| `run_open_iq_pilot.py` | `open_iq_pilot_*` | complex-IQ pilot + distortion guard |
| `run_mendeley_real_iq_benchmark.py` | `mendeley_real_iq[_broad/_val/_train]_*` | §5–§6.3 real-IQ benchmark |
| `run_mendeley_constrained_calibration.py` | `mendeley_*_constrained_calibration_report`, `*_best_safe_variant_per_cell.csv` | Table 3 — oracle calibration, eq. (12) |
| `run_mendeley_feature_dispatch.py` | `mendeley_feature_dispatch_*` | Table 4 — feature-aware rule, eq. (13) |
| `run_mendeley_make_figures.py` | `figs/*.png`, `figs_journal/*.tiff`, `mendeley_manuscript_tables.md` | Figs. 1–3 |
| `run_all.py` | `verification_report.{json,md}` | orchestrates the full suite |

## Quick start

```bash
pip install -r requirements.txt

# Inspect the pinned numbers behind the tables (no datasets needed):
cat results/mendeley_manuscript_tables.md
cat results/spectral_variation_sweep_report.json

# Regenerate the journal figures from pinned artifacts:
python run_mendeley_make_figures.py --journal-mode
```

The synthetic gates and the spectral-penalty sweep run without any external
data. The real-IQ parts require the Mendeley dataset — see
[`data/README.md`](data/README.md).

## Full reproduction sequence

```bash
python run_vottp_replication.py
python run_controlled_benchmark.py
python run_pmm_regression_benchmark.py
python run_spectral_objective_benchmark.py
python run_fast_spectral_proxy_benchmark.py
python run_spectral_variation_sweep.py
python run_open_iq_pilot.py --seeds 12

# Real IQ (needs Mendeley subset_*.h5 under data/, see data/README.md):
python run_mendeley_real_iq_benchmark.py --frames-per-cell 10 --snrs 20,22,24,26,28,30 \
    --channels 0,1 --mods 0,1,2,3,4,5,6 --memory 4 --evm-limit 0.20 --output-stem mendeley_real_iq_broad
python run_mendeley_constrained_calibration.py --summary results/mendeley_real_iq_broad_summary.csv \
    --runs results/mendeley_real_iq_broad_runs.csv --evm-limit 0.20 --max-worse-share 0.25 \
    --material-gain-pp 2.0 --output-stem mendeley_broad
python run_mendeley_feature_dispatch.py --best results/mendeley_broad_best_safe_variant_per_cell.csv \
    --summary results/mendeley_real_iq_broad_summary.csv --evm-limit 0.20 --max-worse-share 0.25 \
    --material-gain-pp 2.0 --output-stem mendeley_feature_dispatch

python run_mendeley_make_figures.py --journal-mode
```

The validation / sampled-train splits (`subset_val.h5`, `subset_train.h5`) and
the external transfer protocols (`test→val`, `val→test`, `*→train`) follow the
same pattern with `--output-stem` / `--train-best` variants. `run_all.py` chains
the synthetic part end to end.

Global seed: `2026`.

## What is included vs. regenerable

Pinned in `results/` are all the **compact** artifacts the manuscript tables and
figures are computed from (gate reports, per-cell summaries, rankings,
constrained-calibration and feature-dispatch reports, `mendeley_manuscript_tables.md`).

The bulky raw **per-run dumps** (`results/*_runs.csv`, ~41 MB; up to ~49k rows
per file) are **not committed** — they are deterministically regenerable from the
commands above and are git-ignored. The dataset HDF5 files are likewise not
redistributed (see `data/README.md`).

## Citation

See `CITATION.cff`. Please cite the paper, not only the repository.

## License

MIT — see `LICENSE`.
