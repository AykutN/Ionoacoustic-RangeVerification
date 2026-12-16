# Lung attenuation check

Two parts.

1. **In-solver lung absorption: not possible.** Setting lung absorption inside k-Wave to 40 or 400 dB/cm at 100 kHz gives no stable run. Following the instruction ("if not, say so and stop"), no patient was rerun that way. The evidence is in the stability sections below; every number there comes from `docs/sos_beamangle/lung_attenuation/stability.json`, written by `experiments/lung_attenuation_check.py`.
2. **Lung attenuation applied after the forward run: done** (the option chosen after part 1). The stored v3 traces are filtered per detector. The unchanged v3 analysis and the single-detector grid search are then rerun on them. No new k-Wave or TOPAS run is involved, and the original v3 results are not touched. The method is described below; the results are in the last section.

## Post-forward lung filter: method

`experiments/lung_attenuation_filter.py` works per detector:

- **Lung length L:** the straight-path length through `LUNG_PARENCHYMA` voxels of the v3 fixed map, from the E0 Bragg point on the 0° beam line to the detector.
- **Filter:** every stored trace of that detector is multiplied in frequency by H(f) = 10^(−A·(f/100 kHz)^1.45·L/20). This covers all 9 nominal templates and all 33 true maps, and the traces are already pulsed.
  - A = 40 dB/cm for a) and 400 dB/cm for b).
  - y = 1.45 is the map's own exponent.
  - The filter is applied on top of the lung absorption already in the forward run.
- **Why zero phase:** H is real. This keeps the lung sound speed unchanged, as asked. The price is a non-causal spread of each arrival; the results table reports how much trace energy ends up before the straight-ray direct time.
- **One L per detector:** the same L is used for every template and true map of a detector, so the filter itself has no range dependence.
- **Analysis:** v3 analyse (`stage_analyse`, writing to `<patient>/lung_filter_<level>/`), then the grid search (`sos_gridsearch_v3.run`, single detectors, writing to `scratchpad/gridsearch_v3_lung_<level>/`).

What the filter cannot represent:
- signal that detours around the lung;
- lung met by reflections;
- the spatial extent of the source (the lung length is taken from the Bragg point only).

**RIDER-8509201188:** none of its 301 detectors has lung on its straight path (L = 0 for all), so H = 1. Its filtered traces equal the originals to 8.5e-16 relative, which makes this patient a control for the pipeline.

## Post-forward lung filter: summary

The numbers here are taken from the generated results section at the end of this file. RIDER-1344011628 is the lung-enclosed patient; RIDER-8509201188 is the wide-window control.

- **Signal amplitude, 1344011628.** The table gives each level relative to the original:

  | level | median peak | best-10 % peak | per-detector peak ratio (median) |
  |---|---|---|---|
  | a) 40 dB/cm | 0.44× | 0.092× | 0.17 |
  | b) 400 dB/cm | 0.14× | 0.018× | 0.043 |

  Even b) loses far less than the 1200+ dB that 30+ mm of lung costs at 100 kHz. The reason is that y = 1.45 lets the low-frequency content (≲ 10–20 kHz) pass, so the filtered signal is a strongly low-passed version of the original. The figure shows the drop following the straight-path lung length, deepest at 650–850 mm along the contour.
- **Non-causal leakage limits trust in b).** Nothing physical arrives before the bent-ray first arrival.
  - Original 1344011628 traces: 1.3 % of trace energy (median) lies before it.
  - a): 23 %.
  - b): 65 %.

  So the b) traces are mostly the smear of the zero-phase filter, and its CRB/RMSE numbers should not be trusted. a) is affected, though less. For 8509201188 this fraction is already 32 % in the original. The extended p0 along the beam path arrives before the Bragg-point arrival, so the measure is only meaningful as a change within one patient.
- **CRB and RMSE, 1344011628, single detector, over the 12 cells (3 windows × 4 scenarios):**

  | | CRB of the CRB-best detector (mm) | RMSE of the RMSE-best detector (mm) |
  |---|---|---|
  | original | 0.12–0.16 | 0.13–1.5 |
  | a) | 0.69–0.97 | 0.85–1.6 |
  | b) | 2.2–3.3 | 2.3–4.0 |

  - Under a), the near-zero bias of S1–S3 is gone: RMSE-best for S1–S3 is now 0.85–1.5 mm instead of 0.13–0.24. R1 barely changes, 1.1–1.6 mm against the original 0.92–1.5.
- **CRB-best vs RMSE-best, 1344011628.** They coincide in 0 of 12 cells originally, 0 of 12 under a) and 6 of 12 under b).
  - b) is CRB-dominated, so its RMSE ≈ CRB.
  - Both best detectors change in all 12 cells under a) and under b).
  - Saturated detectors drop sharply after filtering; for example R1/full goes from 695 to 163 (a) and 118 (b) of 883. This was not investigated. A likely cause is that the low-passed waveforms give a smoother misfit J(R) with fewer edge minima.
- **RIDER-8509201188, level a): identical to the original.** All 12 cells match: same CRB-best and RMSE-best detectors, same saturation counts, floats equal to 3.6e-16 relative. This is expected, since no detector has lung on its straight path (L = 0, H = 1). The straight-path filter cannot show whether lung absorption matters for this patient through reflected or detouring paths; that would need a solver that can carry the absorption.
- **Gap in the figure.** The gap at about 270–310 mm along the contour is the beam-entry exclusion: there are no detectors there.

# Part 1: in-solver lung absorption (stability check)

## What was changed

Only the absorption of lung voxels (label `LUNG_PARENCHYMA` in the v3 fixed map) was changed, set to one value per level. The model is a power law in frequency, alpha = alpha0 · f^y with f in MHz. The exponent y = 1.45 is global, since k-Wave allows only one exponent per run. Each alpha0 is chosen so the attenuation at 100 kHz hits the target: alpha0 = A / 0.1^y.

| level | target at 100 kHz | lung alpha0 (dB/(MHz^y cm)) |
|---|---|---|
| original map | 0.49–1.48 dB/cm (density-dependent) | 13.9–41.7 |
| a) | 40 dB/cm | 1127.4 |
| b) | 400 dB/cm | 11273.5 |

Lung voxels: 31166 in RIDER-1344011628 and 24858 in RIDER-8509201188. Sound speed, density, the other tissues and the TOPAS doses are unchanged.

## Stability evidence

### 1. k-Wave's own stability estimate

This is `kwave.utils.checks.check_stability` applied to the full patient map. It is the maximum stable time step.

| patient | production dt (s) | limit, original (s) | limit, a) (s) | limit, b) (s) |
|---|---|---|---|---|
| RIDER-1344011628 | 3.757e-08 | 1.899e-07 | 2.338e-08 | 2.505e-09 |
| RIDER-8509201188 | 3.800e-08 | 1.448e-07 | 1.713e-08 | — |

The production time step is above the limit for both a) and b). The original map has a margin of about 4–5×.

### 2. E0 nominal forward for RIDER-1344011628 at the production time step

- **b):** the output contains non-finite values.
- **a):** the output stays finite, but the peak amplitude (pulsed trace) relative to the stored v3 forward is not what added absorption can produce:

| | min | 5th pct | 25th pct | median | 75th pct | 95th pct | max |
|---|---|---|---|---|---|---|---|
| a) peak / original peak | 0.103 | 0.165 | 0.671 | 1.000 | 1.220 | 3.956 | 6.272 |

Peaks rise by more than 1 % at 360 of 883 detectors and fall by more than 1 % at 349. Sound speed and density are unchanged, so more lung absorption should not raise peaks by up to 6×. These rises are consistent with an unstable mode that grows inside the lung but has not yet reached infinity within t_end. This run is therefore not usable as a result.

### 3. Homogeneous lung block, production solver path

Setup: c = 593.5 m/s, ρ = 222 kg/m³, production dx, k-Wave reference speed 3400 m/s as in the patient maps, sensors 10.2 mm apart. Attenuation and phase speed are measured at 100 kHz between the two sensors, with spreading removed using the lossless run.

| backend | case | CFL | finite | measured attenuation at 100 kHz (dB/cm) | measured phase speed at 100 kHz (m/s) |
|---|---|---|---|---|---|
| C++ (production) | original lung max | 0.15 | yes | 1.387 | 604.6 |
| C++ (production) | a) | 0.15 | **no** | — | — |
| C++ (production) | a) | 0.08 (below a)'s estimated limit) | **no** | — | — |
| C++ (production) | b) | 0.15 | **no** | — | — |
| C++ (production) | b) | 0.008 (below b)'s estimated limit) | **no** | — | — |
| python, dispersion on | original lung max | 0.15 | yes | 1.387 | 604.6 |
| python, `alpha_mode = no_dispersion` | a) | 0.15 | **no** | — | — |
| python, `alpha_mode = no_dispersion` | b) | 0.15 | **no** | — | — |

The original-lung row recovers the expected 1.48 dB/cm to 1.39 dB/cm, so the measurement works. The two backends agree on it.

- **Smaller time step:** both levels still blow up when the time step is below k-Wave's own estimated limit. CFL 0.08 gives dt ≈ 2.0e-08 s, against 2.338e-08 s for a); CFL 0.008 gives dt ≈ 2.0e-09 s, against 2.505e-09 s for b).
- **Turning dispersion off:** this is not an available fix. The production C++ path passes only `alpha_coeff` and `alpha_power` to the binary, so dispersion is always on there. The python backend does honour `no_dispersion`, but it also blows up for both levels.

## Why: the power-law model leaves its range of validity

The power-law absorption in k-Wave carries a dispersion term (2·alpha0·c^y·tan(πy/2)). To first order, it changes the lung phase speed at 100 kHz to 1/c(ω) = 1/c0 + α(ω)·tan(πy/2)/ω, with tan(πy/2) = −1.171 at y = 1.45. This gives:

| | first-order lung phase speed at 100 kHz (m/s) |
|---|---|
| original lung max | 604.9 (measured: 604.6) |
| a) | 1209.5 |
| b) | −145.0 (no physical solution) |

- **a):** even if it were stable, the model would double the lung phase speed at 100 kHz. That conflicts with "lung sound speed unchanged".
- **b):** the model cannot represent this attenuation at all.

The underlying reason is that the attenuation per wavelength is far beyond the weak-absorption regime the model is built for. At 594 m/s and 100 kHz the lung wavelength is 5.9 mm. 40 dB/cm is about 24 dB per wavelength, and 400 dB/cm is about 236.

## What this means and what would be needed

- **Consequence for 1344011628:** at the measured 400 dB/cm, a 30–36 mm straight path through lung would cost about 1200–1440 dB at 100 kHz, which in practice blocks it. This is the straight-path lung length of that patient's RMSE-best detectors, from `LUNG_ENCLOSED_CHECK.md`. In `lung_enclosed/check.json`, all 883 of its detectors have a straight path through lung (`n_crosses_lung` = 883). The low CRB/RMSE reported for this patient in `LUNG_ENCLOSED_CHECK.md` therefore depends on a lung attenuation that is 27–270× too low (the 1.48 dB/cm map value against 40 and 400 dB/cm).
- **Caveat on frequency:** with y = 1.45 the attenuation falls quickly toward low frequencies. Whether some low-frequency or around-the-lung signal survives could not be evaluated here.
- **RIDER-8509201188:** its detectors pass the lung-path rule, so their straight paths are lung-free by construction. Lung absorption would only act on reflected or detouring contributions. This was not measured.
- **What would let the check run** (each one is a modelling decision; option 1 was chosen and is done, see the results section):
  1. A per-detector lung filter applied after the forward run. Take the frequency-domain attenuation e^(−α(f)·L) over the straight-path lung length L and apply it to the existing traces. This is cheap and needs no new k-Wave run, but it ignores detours around the lung.
  2. Treat lung as opaque: use the existing lung-path rule. For the lung-enclosed group, that leaves no straight-path detectors.
  3. A solver whose absorption model is stable at this strength. This is a different forward model from the rest of the project.

## Files

- `experiments/lung_attenuation_check.py`: the stability stages (`cpp`, `python`, default `all`).
- `docs/sos_beamangle/lung_attenuation/stability.json`: all numbers above.
- Logs: `scratchpad/lung_attenuation_v1/stability.log` and `python_backend.log`.
- `experiments/lung_attenuation_filter.py`: the post-forward filter and the reruns of analyse and grid search.
- `experiments/lung_attenuation_report.py`: the results section, `lung_attenuation/filter_summary.json` and `LUNG_ATTENUATION_FILTER.png` (no CT in it).
- Chain logs: `scratchpad/lung_attenuation_v1/chain.log` and `logs/`.

<!-- filter results: generated by experiments/lung_attenuation_report.py, do not edit below -->

## Post-forward lung filter: results

Generated by `experiments/lung_attenuation_report.py` from `docs/sos_beamangle/lung_attenuation/filter_summary.json`. Numbers are rounded to two significant digits.

### Peak signal amplitude at the detectors (nominal E0 trace, pulsed)

Best 10 % = median peak of the 10 % of detectors with the largest peak in that run.

| patient | run | median peak (Pa) | median vs original | best 10 % peak (Pa) | best 10 % vs original | per-detector ratio, median | energy before bent-ray first arrival, median |
|---|---|---|---|---|---|---|---|
| RIDER-1344011628 | original | 0.075 | 1.0 | 1.5 | 1.0 | 1 | 1.3 % |
| RIDER-1344011628 | a | 0.033 | 0.44 | 0.14 | 0.092 | 0.17 | 23 % |
| RIDER-1344011628 | b | 0.011 | 0.14 | 0.028 | 0.018 | 0.043 | 65 % |
| RIDER-8509201188 | original | 1.3 | 1.0 | 2.6 | 1.0 | 1 | 32 % |
| RIDER-8509201188 | a | 1.3 | 1.00 | 2.6 | 1.0 | 1.0 | 32 % |

![amplitude](LUNG_ATTENUATION_FILTER.png)

### RIDER-1344011628: CRB-best vs RMSE-best detector

Grid estimator, single detector; RMSE = sqrt(bias² + CRB²), R1 bias = RMS over 30 draws; RMSE-best among unsaturated detectors; a saturated RMSE is a lower bound (marked ≥).

| window | scenario | run | saturated / detectors | CRB-best: det | CRB (mm) | RMSE (mm) | RMSE-best: det | CRB (mm) | RMSE (mm) | same detector |
|---|---|---|---|---|---|---|---|---|---|---|
| direct+10us | R1 | original | 693 / 883 | 339 | 0.16 | ≥ 8.9 | 132 | 0.22 | 1.5 | no |
| direct+10us | R1 | a | 102 / 883 | 192 | 0.97 | 2.8 | 45 | 1.4 | 1.6 | no |
| direct+10us | R1 | b | 92 / 883 | 144 | 3.3 | 4.0 | 144 | 3.3 | 4.0 | yes |
| direct+10us | S1_fat_1445 | original | 110 / 883 | 339 | 0.16 | ≥ 13 | 133 | 0.21 | 0.22 | no |
| direct+10us | S1_fat_1445 | a | 11 / 883 | 192 | 0.97 | 1.7 | 50 | 1.4 | 1.4 | no |
| direct+10us | S1_fat_1445 | b | 37 / 883 | 144 | 3.3 | 3.6 | 144 | 3.3 | 3.6 | yes |
| direct+10us | S2_bone_minus19 | original | 0 / 883 | 339 | 0.16 | 0.92 | 226 | 0.24 | 0.24 | no |
| direct+10us | S2_bone_minus19 | a | 0 / 883 | 192 | 0.97 | 1.6 | 160 | 1.0 | 1.3 | no |
| direct+10us | S2_bone_minus19 | b | 0 / 883 | 144 | 3.3 | 3.6 | 144 | 3.3 | 3.6 | yes |
| direct+10us | S3_bone_minus28 | original | 69 / 883 | 339 | 0.16 | 1.2 | 167 | 0.24 | 0.24 | no |
| direct+10us | S3_bone_minus28 | a | 7 / 883 | 192 | 0.97 | 1.8 | 170 | 1.0 | 1.5 | no |
| direct+10us | S3_bone_minus28 | b | 17 / 883 | 144 | 3.3 | 4.1 | 192 | 3.5 | 4.0 | no |
| direct+30us | R1 | original | 674 / 883 | 94 | 0.14 | 1.6 | 132 | 0.18 | 1.1 | no |
| direct+30us | R1 | a | 132 / 883 | 62 | 0.81 | 2.1 | 45 | 0.99 | 1.1 | no |
| direct+30us | R1 | b | 112 / 883 | 88 | 3.0 | 3.9 | 92 | 3.1 | 3.8 | no |
| direct+30us | S1_fat_1445 | original | 100 / 883 | 94 | 0.14 | 3.0 | 132 | 0.18 | 0.18 | no |
| direct+30us | S1_fat_1445 | a | 23 / 883 | 62 | 0.81 | 1.4 | 55 | 0.84 | 0.85 | no |
| direct+30us | S1_fat_1445 | b | 45 / 883 | 88 | 3.0 | 3.2 | 88 | 3.0 | 3.2 | yes |
| direct+30us | S2_bone_minus19 | original | 0 / 883 | 94 | 0.14 | 0.31 | 95 | 0.14 | 0.19 | no |
| direct+30us | S2_bone_minus19 | a | 0 / 883 | 62 | 0.81 | 1.4 | 46 | 0.98 | 1.1 | no |
| direct+30us | S2_bone_minus19 | b | 0 / 883 | 88 | 3.0 | 3.3 | 92 | 3.1 | 3.2 | no |
| direct+30us | S3_bone_minus28 | original | 44 / 883 | 94 | 0.14 | 1.1 | 99 | 0.15 | 0.15 | no |
| direct+30us | S3_bone_minus28 | a | 7 / 883 | 62 | 0.81 | 2.4 | 166 | 0.96 | 1.4 | no |
| direct+30us | S3_bone_minus28 | b | 18 / 883 | 88 | 3.0 | 3.6 | 88 | 3.0 | 3.6 | yes |
| full | R1 | original | 695 / 883 | 67 | 0.12 | 2.3 | 132 | 0.16 | 0.92 | no |
| full | R1 | a | 163 / 883 | 63 | 0.69 | 1.4 | 53 | 0.71 | 1.2 | no |
| full | R1 | b | 118 / 883 | 88 | 2.2 | 3.2 | 18 | 2.5 | 2.7 | no |
| full | S1_fat_1445 | original | 59 / 883 | 67 | 0.12 | 0.27 | 70 | 0.13 | 0.13 | no |
| full | S1_fat_1445 | a | 44 / 883 | 63 | 0.69 | 1.1 | 58 | 0.71 | 1.00 | no |
| full | S1_fat_1445 | b | 47 / 883 | 88 | 2.2 | 2.4 | 88 | 2.2 | 2.4 | yes |
| full | S2_bone_minus19 | original | 0 / 883 | 67 | 0.12 | 6.2 | 201 | 0.18 | 0.18 | no |
| full | S2_bone_minus19 | a | 0 / 883 | 63 | 0.69 | 1.7 | 160 | 0.90 | 1.2 | no |
| full | S2_bone_minus19 | b | 0 / 883 | 88 | 2.2 | 2.4 | 90 | 2.2 | 2.3 | no |
| full | S3_bone_minus28 | original | 0 / 883 | 67 | 0.12 | 10 | 100 | 0.13 | 0.18 | no |
| full | S3_bone_minus28 | a | 7 / 883 | 63 | 0.69 | 3.0 | 172 | 0.92 | 1.4 | no |
| full | S3_bone_minus28 | b | 18 / 883 | 88 | 2.2 | 2.7 | 84 | 2.2 | 2.7 | no |

- Level a: CRB-best = RMSE-best in 0 of 12 cells (original: 0). Cells where the CRB-best or RMSE-best detector differs from the original: 12. Kept templates m8 m4 m2 m1 e0 p1 p2 p4 p8 (original m8 m4 m2 m1 e0 p1 p2 p4 p8), span -12.5 … 12.7 mm.

- Level b: CRB-best = RMSE-best in 6 of 12 cells (original: 0). Cells where the CRB-best or RMSE-best detector differs from the original: 12. Kept templates m8 m4 m2 m1 e0 p1 p2 p4 p8 (original m8 m4 m2 m1 e0 p1 p2 p4 p8), span -12.5 … 12.7 mm.

### RIDER-8509201188: CRB-best vs RMSE-best detector

Grid estimator, single detector; RMSE = sqrt(bias² + CRB²), R1 bias = RMS over 30 draws; RMSE-best among unsaturated detectors; a saturated RMSE is a lower bound (marked ≥).

| window | scenario | run | saturated / detectors | CRB-best: det | CRB (mm) | RMSE (mm) | RMSE-best: det | CRB (mm) | RMSE (mm) | same detector |
|---|---|---|---|---|---|---|---|---|---|---|
| direct+10us | R1 | original | 134 / 301 | 9 | 0.019 | 3.4 | 170 | 0.065 | 1.2 | no |
| direct+10us | R1 | a | 134 / 301 | 9 | 0.019 | 3.4 | 170 | 0.065 | 1.2 | no |
| direct+10us | S1_fat_1445 | original | 4 / 301 | 9 | 0.019 | 2.1 | 141 | 0.047 | 0.048 | no |
| direct+10us | S1_fat_1445 | a | 4 / 301 | 9 | 0.019 | 2.1 | 141 | 0.047 | 0.048 | no |
| direct+10us | S2_bone_minus19 | original | 0 / 301 | 9 | 0.019 | 0.42 | 16 | 0.020 | 0.027 | no |
| direct+10us | S2_bone_minus19 | a | 0 / 301 | 9 | 0.019 | 0.42 | 16 | 0.020 | 0.027 | no |
| direct+10us | S3_bone_minus28 | original | 1 / 301 | 9 | 0.019 | 0.42 | 13 | 0.019 | 0.019 | no |
| direct+10us | S3_bone_minus28 | a | 1 / 301 | 9 | 0.019 | 0.42 | 13 | 0.019 | 0.019 | no |
| direct+30us | R1 | original | 124 / 301 | 9 | 0.019 | 3.2 | 118 | 0.029 | 1.7 | no |
| direct+30us | R1 | a | 124 / 301 | 9 | 0.019 | 3.2 | 118 | 0.029 | 1.7 | no |
| direct+30us | S1_fat_1445 | original | 0 / 301 | 9 | 0.019 | 2.1 | 132 | 0.035 | 0.047 | no |
| direct+30us | S1_fat_1445 | a | 0 / 301 | 9 | 0.019 | 2.1 | 132 | 0.035 | 0.047 | no |
| direct+30us | S2_bone_minus19 | original | 0 / 301 | 9 | 0.019 | 0.47 | 21 | 0.022 | 0.022 | no |
| direct+30us | S2_bone_minus19 | a | 0 / 301 | 9 | 0.019 | 0.47 | 21 | 0.022 | 0.022 | no |
| direct+30us | S3_bone_minus28 | original | 0 / 301 | 9 | 0.019 | 0.48 | 19 | 0.022 | 0.022 | no |
| direct+30us | S3_bone_minus28 | a | 0 / 301 | 9 | 0.019 | 0.48 | 19 | 0.022 | 0.022 | no |
| full | R1 | original | 119 / 301 | 7 | 0.017 | 2.9 | 119 | 0.026 | 1.1 | no |
| full | R1 | a | 119 / 301 | 7 | 0.017 | 2.9 | 119 | 0.026 | 1.1 | no |
| full | S1_fat_1445 | original | 0 / 301 | 7 | 0.017 | 1.7 | 141 | 0.036 | 0.046 | no |
| full | S1_fat_1445 | a | 0 / 301 | 7 | 0.017 | 1.7 | 141 | 0.036 | 0.046 | no |
| full | S2_bone_minus19 | original | 0 / 301 | 7 | 0.017 | 0.48 | 29 | 0.022 | 0.022 | no |
| full | S2_bone_minus19 | a | 0 / 301 | 7 | 0.017 | 0.48 | 29 | 0.022 | 0.022 | no |
| full | S3_bone_minus28 | original | 0 / 301 | 7 | 0.017 | 0.67 | 112 | 0.025 | 0.033 | no |
| full | S3_bone_minus28 | a | 0 / 301 | 7 | 0.017 | 0.67 | 112 | 0.025 | 0.033 | no |

- Level a: CRB-best = RMSE-best in 0 of 12 cells (original: 0). Cells where the CRB-best or RMSE-best detector differs from the original: 0. Kept templates m8 m4 m2 m1 e0 p1 p2 p4 p8 (original m8 m4 m2 m1 e0 p1 p2 p4 p8), span -12.6 … 13.3 mm.

