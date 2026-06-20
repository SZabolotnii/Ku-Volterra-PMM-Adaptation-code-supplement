# Implementation notes — spectral-structural penalty

Exact operator/spectral conventions used in the manuscript (referenced from the
"Data and code availability" section). These are fixed in the code; this file
states them explicitly for reviewers.

## Finite-difference operator Δ^d (fast high-pass surrogate)

- **Stencil:** binomial (the `numpy.diff(·, n=d)` kernel), i.e.
  - `d = 1`: `[1, -1]`
  - `d = 2`: `[1, -2, 1]`
  - `d = 3`: `[1, -3, 3, -1]`
- **Boundary handling:** *valid* mode (no padding). `np.diff` drops the leading
  `d` samples; no zero-padding, circular wrap, or reflection is applied.
- **Normalization:** the operator is **unnormalized** — there is no `1/Δt^d`
  factor. Penalty scale is carried entirely by the weight `ρ` (in the real-IQ
  path additionally modulated by `leakage_strength = base_strength·(1 + min(6, |γ₃| + 0.25|γ₄|))`).
- **Penalty target:** `J_fast^out` penalizes `Δ^d(Φh)` (the formed output, the
  proposed method); `J_fast^res` penalizes `Δ^d(Φh − y)` (the residual, the
  ablation/control).

## Spectra (B_eff, J_FFT, ΔB)

- **Window:** none — **rectangular (boxcar)**, with the DC/mean component
  removed before the transform.
- **Transform:** real path `numpy.fft.rfft(center(x))` (one-sided);
  complex-IQ path `numpy.fft.fft(normalize_complex(x))`.
- **B_eff,99:** minimal one-sided bandwidth containing 99 % of spectral energy
  (`searchsorted` on the cumulative power spectrum).
- **ΔB** = `100·(B_after/B_before − 1)`; ΔB_gain ≔ −ΔB (positive for narrowing).

## Solver

- `J_FFT` and `J_fast` are convex quadratics in `h` for fixed `Φ`; solved by the
  regularized normal equations (ridge), conjugate-gradient fallback to relative
  residual norm `1e-8`. Conditioning worsens with larger `d` / `ρ`.

## Data lengths

- **Synthetic:** `f_s = 960 kHz`; `n = 16384` samples (gaussian / laplace /
  uniform / chi-square / OFDM), `n = 4096` (harmonic scenario); G5 robustness
  sweeps `n ∈ {4096, 16384}` and nonlinearity `α₃ ∈ {0.1, 0.2, 0.4}` at fixed
  memory `M = 5`.
- **Real (Mendeley AMR IQ):** frame = `1024` IQ samples, `f_s = 2.4 MHz`,
  memory `M = 4`; 84 cells = 7 modulations × 2 channels × 6 SNR; frames per cell
  4 (test) / 10 (broad, val) / 20 (train-sampled). Global seed `2026`.

> Note: a systematic memory-`M` sweep (`M ∈ {2,3,4,5,6,8}`) and per-run
> distributions with confidence intervals are produced by the same harness and
> are reported in the reviewer response; the public repo ships pinned median
> summaries (the bulky per-run CSVs are regenerable from the drivers).
