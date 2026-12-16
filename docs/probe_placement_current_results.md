# Probe placement: current results (for Codex / next reader)

Status as of 2026-07-28. This consolidates Phase A, Phase B (now n=4, not the n=3
that `docs/placement_nuisance_phase_b.md` was written against), and the feasibility-
constrained optimisation demo into one place. Each section names its source file so
every number here is traceable.

This document does not repeat full methodology — see
`docs/multi_patient_placement_results.md` (Phase A) and
`docs/placement_nuisance_phase_b.md` (Phase B methodology, written at n=3; the
*numbers* below supersede it at n=4) for that. This is the current-state summary.

---

## 1. Precondition test — does probe placement matter?

**Source:** `experiments/multi_patient_placement_foundation.py`,
`scratchpad/multi_patient_placement_v1/*.json`, 6 RIDER-LungCT patients (150° arc,
90 candidates, position-only Jacobian).

p95/p5 spread of range CRB at N=4 sensors, robust metric:

| Patient | p95/p5 |
|---|---|
| P1 (RIDER-1225316081) | 2.5× |
| P2 (RIDER-1332496276) | 4.3× |
| P3 (RIDER-1532432635) | 4.4× |
| P4 (RIDER-2541949645) | 3.2× |

Answer: yes, on every patient. Two additional patients (old JSON schema, total-3D
metric not range-projected) show the same direction: p95/p5 = 2.1× and 3.9×.

Two of our own working hypotheses were tested here and rejected:
- Simple geometric heuristics (`clustered`, `spread`, `diverse`) do not reliably find
  good placements and are *unstable* across patients (same rule ranges from 11th to
  97th percentile depending on patient).
- **`clustered` specifically is not a real strategy.** Its "narrowest angular window"
  search degenerates to picking ~4 near-duplicate candidate voxels (<1° angular span)
  on every patient tested — a candidate-pool density artifact, not clustering. Verify
  with: `theta[clustered_ids]` for any patient in the Phase A cache; span is always
  <1°. Whether it "wins" on a given patient is coincidence, not signal.

## 2. Does the conclusion survive not knowing the tissue?

**Source:** `experiments/placement_nuisance_foundation.py`,
`scratchpad/placement_nuisance_v1/*.json`. Full 360° recording (900 candidates,
rib-shadow stored as a flag, not deleted), 6-column Jacobian (3 position + 3
per-tissue-class sound-speed nuisance), Schur-marginalised. **4 patients** (B4 =
RIDER-1225316081 added 2026-07-28, 294.1 min — this is the update the phase_b.md
doc doesn't have yet).

| Patient | σ_range/σ_transverse | nuisance penalty (oracle) | nuisance penalty (median, N=2–4) |
|---|---|---|---|
| B1 (RIDER-2541949645) | 0.47 | 1.05× | 1.16–1.17× |
| B2 (RIDER-1532432635) | 0.70 | 1.05× | 1.05–1.08× |
| B3 (RIDER-1332496276) | 0.70 | 1.00× | 1.04–1.09× |
| B4 (RIDER-1225316081) | 0.55 | 1.07× | 1.15–1.28× |

Range is 1.4–2.1× better determined than transverse on every patient (rejects the
"one-sided arc is bad at depth" hypothesis). Not knowing tissue sound speed costs
1.00–1.07× at full aperture, 1.04–1.28× for sparse layouts — small, because the
array self-calibrates sound speed to 0.01–1.5% (computed directly from the Fisher
matrix's nuisance block, not assumed).

Arc-width sweep (150°→360°, free post-processing on the 360° recording):

| Patient | 150°→360° gain |
|---|---|
| B1 | 7% |
| B2 | 2% |
| B3 | 27% |
| B4 | 6% |

Gains saturate by 270° on every patient. **Action item:** `docs/placement_nuisance_phase_b.md`
§2–4 tables should be regenerated with B4 included; the qualitative conclusions do
not change but every number in that doc is currently n=3.

## 3. Feasibility-constrained placement optimisation (N = 2 probes)

**Source:** `scratchpad/final_slide_probe_placement.py` (per-patient demo + figure;
`N_PROBES = 2` as of 2026-07-28, was 4),
`scratchpad/optimisation_all_patients.py` (all 4 Phase B patients),
`scratchpad/placement_report/optimisation_all_patients.json`. Pure arithmetic on the
Phase B caches — no new k-Wave. 10⁵ random 2-probe layouts per patient, feasibility
applied before scoring: ≥15° subtended at the source (**true 3D**, not axial
projection), ≥30 mm centre distance (**true 3D**), rib-shadowed sensors excluded.

| Patient | accessible pool | feasible / 10⁵ | median ÷ best | p95 ÷ best |
|---|---|---|---|---|
| B1 | 477 | 92,773 | 21.0× | 649× |
| B2 | 286 | 95,112 | 18.9× | 701× |
| B3 | 415 | 94,493 | 14.6× | 589× |
| B4 | 253 | 95,659 | 6.8× | 52× |

**Headline: at N = 2, a typical feasible layout carries 6.8–21.0× the predicted range
uncertainty of the best layout found, and a poor-but-feasible one 52–701×.** This is
substantially worse than N = 4 (4.0–8.2× median; see git history of this file /
`scratchpad/placement_report/optimisation_all_patients.json` for the superseded N=4
numbers) — with fewer probes there is less averaging to absorb a bad angle, so
placement matters *more* at low N, which is the clinically relevant regime (hardware
cost scales with probe count). Only ~5–7% of draws are rejected by the 15° constraint
at N=2 (vs ~25–35% at N=4 — fewer probes means fewer pairs to check).

**mm values, calibrated and independently validated.** `scratchpad/monte_carlo_rmse.py`
re-derives these ratios from raw simulated noise (3000 trials/layout, real
least-squares estimator, no shortcut through the analytic covariance) rather than the
closed-form CRB. Empirical RMSE matched the analytic CRB to 1.6% on all 12 layouts
tested (mean ratio 1.005) — an independent check that the Fisher/Schur pipeline has
no bug:

| Patient | best (mm) | typical (mm) | poor, p95 (mm) |
|---|---|---|---|
| B1 | 0.0086 | 0.184 | 5.60 |
| B2 | 0.0528 | 1.000 | 37.1 |
| B3 | 0.0636 | 0.921 | 37.7 |
| B4 | 0.0252 | 0.176 | 1.35 |

**Calibration corrected 2026-07-28** (earlier iterations of this doc wrongly called
these "synthetic/uncalibrated" — that claim was never checked against source and was
wrong): `SOURCE_PEAK_PA=27.0` and `ABSOLUTE_NOISE_PA=0.027` in
`experiments/placement_nuisance_foundation.py` are not arbitrary. They match,
respectively, the TOPAS-derived clinical p0 peak (26.96 Pa at a 2 pC pulse) and the
measured 27 mPa treatment-room noise floor (DOI 10.1118/1.4961120), both established
independently in `docs/rider_honest_physics_run_record.md`. The remaining source-model
approximation is *shape* (isotropic Gaussian vs true Bragg profile), not amplitude.

**Bigger caveat, not a calibration issue: this is precision, not accuracy.** σ_R is
variance-only. `docs/rider_honest_physics_run_record.md` §D1/D3 found the real
(nonlinear, TOPAS-driven) waveform-matching estimator to be **bias-limited**, with
absolute-bias/STD ratios of 27.5–57.2. If that transfers here, bias — not the
geometry this study optimises — dominates real total error, and the mm table above
describes a small piece of it. Whether placement affects bias at all is untested.
This is the most important open item in the whole placement thread, not a footnote.

Results: `scratchpad/placement_report/monte_carlo_rmse.json`,
`scratchpad/placement_report/optimisation_all_patients.json`.

### Bug history worth knowing about this specific number
The angle constraint was originally computed from `theta_deg` in the cache, which is
the **axial-plane-projected** angle, not the true 3D angle subtended at the source.
Verified disagreement up to ~41° on real data; using the projection wrongly rejected
~7% of pairs that were fine in true 3D. Fixed in `build_3d_geometry()` /
`check_feasible()` in `final_slide_probe_placement.py` (unit look-vectors from
source to sensor, dot product against `cos(min_angle)`, never the projected theta).
**Any other code that filters/scores probe pairs by angle should be checked for the
same bug** — grep for `theta_deg` usage outside of plotting/display code.

## 4. Methodology notes that generalise beyond this dataset

- **Recording extra sensors costs ~nothing** in k-Wave (wavefield is computed over
  the whole domain regardless of the sensor mask). Measured 90 vs 3000 sensors:
  0.2% runtime difference. `scratchpad/b0_sensor_count_cost.py`.
- **Grid dx cannot be relaxed below ~1.25 mm** for this anatomy: coarsening to 2.0 mm
  drops sensor-waveform cross-correlation to 0.49 against the 1.25 mm reference,
  because the ~3–5 mm cortical rib layer stops being resolved. The binding
  constraint is rib thickness, not the ~27 mm acoustic wavelength (naive
  "points-per-wavelength" sizing would have suggested dx up to ~9 mm is safe — it is
  not). `scratchpad/dx_convergence_test.py`.
- **Padding grid dimensions to smooth prime factors (2,3,5,7) is free and
  non-negligible**: 1.8–2.2× wall-clock speedup for 1–7% extra voxels, waveform
  cross-correlation 0.992–0.9998 against the unpadded run (i.e. genuinely free, not
  an approximation). `_next_smooth_size()` in `multi_patient_placement_foundation.py`.
- **Fisher-matrix additivity makes large-scale re-scoring free once the per-probe
  Jacobian is cached.** The Fisher matrix of any sensor subset is exactly the sum of
  precomputed per-sensor 6×6 Gram matrices (design-matrix rows partition by sensor).
  This is why 10⁵ candidate layouts score in seconds (§3) despite each patient's
  underlying simulation costing hours.

## 5. What is NOT yet done (honest gaps)

1. `docs/placement_nuisance_phase_b.md` prose/tables are stale at n=3; this doc has
   the current n=4 numbers but the phase_b doc itself needs a pass.
2. Nuisance model is 3 global per-tissue-class sound-speed scalars, not a spatially
   varying field — flagged in every relevant doc as the one thing that could still
   overturn the "range is the stronger axis" conclusion.
3. No estimator-level validation: σ_R is a Cramér–Rao bound (a floor), not a
   measured error from an actual waveform-matching estimator. Ranking placements by
   σ_R has not been checked against ranking them by realised estimator error.
4. The N=4 feasibility-optimisation demo uses random search, which establishes the
   *size* of the achievable gain but is not an efficient optimiser itself.
5. Synthetic isotropic Gaussian source throughout (not a TOPAS Bragg dose) — by
   design, to isolate the geometry question, but means no absolute mm number in any
   of this is a clinical range accuracy. Every reported quantity is a ratio.

## 6. Where everything lives

| What | Path |
|---|---|
| Phase A results doc | `docs/multi_patient_placement_results.md` |
| Phase B results doc (stale, n=3) | `docs/placement_nuisance_phase_b.md` |
| Results-paper draft for the advisor (current, n=4) | `docs/results_paper_draft.md` |
| This doc | `docs/probe_placement_current_results.md` |
| Phase A experiment | `experiments/multi_patient_placement_foundation.py` |
| Phase B experiment | `experiments/placement_nuisance_foundation.py` |
| Phase A caches | `scratchpad/multi_patient_placement_v1/*.npz` (gitignored, local only) |
| Phase B caches | `scratchpad/placement_nuisance_v1/*.npz` (gitignored, local only) |
| Optimisation demo (1 patient + figure) | `scratchpad/final_slide_probe_placement.py` |
| Optimisation across all 4 patients | `scratchpad/optimisation_all_patients.py` |
| Optimisation results JSON | `scratchpad/placement_report/optimisation_all_patients.json` |
| Monte Carlo RMSE validation (mm) | `scratchpad/monte_carlo_rmse.py` → `scratchpad/placement_report/monte_carlo_rmse.json` |
| Project-level guide for resuming this thread | `CLAUDE.md` (repo root) |
