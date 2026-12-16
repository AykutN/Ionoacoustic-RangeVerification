# Does probe placement affect bias, not just variance? A real-TOPAS pilot on 2 patients

*Pilot results. Draft of 2026-07-30. **CORRECTED 2026-07-31** — see the correction notice
immediately below; the original headline claim did not survive audit.*

---

> ## ⚠ CORRECTION (2026-07-31) — the headline bias claim is WITHDRAWN
>
> This report originally claimed *"bias depends on placement, best < typical < poor on
> 4/4 independent truth-energy tests"*. **That result was an artefact of the estimator,
> not a property of the physics.**
>
> `estimate_continuous_range` clipped every iterate to the template-library span. On poor
> layouts, **63–75% of trials were pinned to a clip boundary**. A clipped estimator is
> shrunk toward the centre of its allowed span, which manufactures a bias whose sign is
> set by `sign(span_centre − truth)` — nothing to do with probe geometry. That predicted
> sign matched the measured bias in **11 of 12** layout×truth cases
> (`scratchpad/rider_placement_topas_v1/audit_part6_pilot_bias_contamination.json`).
>
> The estimator has since been fixed (`extrapolation_margin_mm` + a `saturated` flag in
> `src/metric/rider_path_composition.py`). Re-measured with the clip wall pushed back
> until saturation reaches 0%, the corrected picture is:
>
> | Quantity | Ordering best < typical < poor holds |
> |---|---|
> | **σ (std)** | **4 / 4** — clean, monotonic, at every margin tested |
> | **RMSE** | **4 / 4** — clean, monotonic, at every margin tested |
> | **\|bias\|** | **2 / 4** — does not hold; was 4/4 only because of the clip |
>
> **What still stands:** placement strongly and consistently controls *variance* and
> *total error (RMSE)*. **What is withdrawn:** the claim that placement controls *bias*.
> That question is once again open. Every mm figure in §5 below is superseded by §5a.
> Full audit: `docs/probe_pair_selection_audit.md` §§5–7.

---

## 1. The question

Every number in `docs/results_paper_draft.md` and the placement-optimisation thread
describes achievable **precision** (σ_R, a Cramér–Rao bound) from probe geometry. σ_R
is variance-only by construction — it assumes the estimator's model matches reality
exactly, so it cannot see **bias** (systematic error from model mismatch). The project's
own honest-physics validation found the real, nonlinear waveform-matching estimator to
be bias-limited by 27–57× its own STD (`docs/rider_honest_physics_run_record.md`).
Whether that bias depends on probe placement at all — the same way precision does — was
completely untested until this pilot.

**Original answer (WITHDRAWN, see the correction notice above): "yes, on both patients
tested."** After the clip artefact was removed, the honest answer is: **placement
controls variance and RMSE (4/4), but its effect on bias is not established (2/4).**
The apparent bias ordering came from the estimator's clip, not the geometry. See §5a.

## 2. Method — this is not the linearised CRB shortcut

Everything upstream of this pilot (Phase A, Phase B, the feasibility-constrained
optimiser) scores placements by a **linear-Gaussian Jacobian model** with a synthetic
isotropic Gaussian source. That model is fast (arithmetic on a cached Fisher matrix) but
*cannot* produce bias by construction — a linear-Gaussian model's maximum-likelihood
estimator is unbiased. To actually measure bias, the estimator has to be run against
data it doesn't perfectly match. This pilot does that with real physics, not a shortcut:

1. **Real TOPAS Monte Carlo dose**, one 1,000,000-history run per energy, for 5
   template energies + 2 "truth" energies chosen to sit exactly midway between adjacent
   templates (so the estimator must genuinely interpolate, not look up an exact match —
   the same construction used for the main case's own interpolation-bias finding).
2. **Real beam geometry**, derived per patient (skin entry, WEPL-based initial energy,
   gantry side) and verified against that patient's own anatomy via low-statistics
   (20,000-history) dry-run bisection before the full run — the Bragg peak was
   confirmed to land within 0–1 voxel (0.0–0.9 mm) of the tumour centroid before any
   full-statistics run was launched.
3. **Real k-Wave forward propagation** (not the position-only Jacobian) at the **full
   900-sensor accessible-surface array** that Phase B already built for these patients —
   recording all 900 costs the same as recording 90 (k-Wave computes the wavefield over
   the whole domain regardless of the sensor mask), so every candidate placement's
   waveform is captured in a single forward per energy.
4. **The real estimator** (`src.metric.rider_path_composition.estimate_continuous_range`,
   Gauss-Newton range solve against the interpolated template library), not the
   closed-form CRB, restricted to each layout's `sensor_indices`.

Two patients: **B1 = RIDER-2541949645**, **B4 = RIDER-1225316081** (same subjects as the
Phase B/optimisation results). 7 TOPAS runs + 7 k-Wave forwards per patient.

## 3. What "best / typical / poor" means — the placement selection criterion

This is the same selection already used throughout `docs/results_paper_draft.md` §3.2,
reused here so the bias test is scored on placements whose *precision* was already
characterised:

- **Candidate pool**: every accessible skin voxel over the full 360° around the patient,
  in a ±80 mm band about the tumour target (`full_skin_surface`, 900 candidates per
  patient). Sensors whose direct view of the target is blocked by rib are flagged (not
  deleted) and excluded from this pool by default.
- **Feasibility**, evaluated in true 3D (not an axial projection, which was found to
  disagree by up to 40° in this dataset): a 2-probe layout is only considered buildable
  if the two probes are at least **15° apart as subtended at the source** and at least
  **30 mm apart** in physical distance.
- **Scoring**: for each of 100,000 random feasible 2-probe draws, the Fisher information
  matrix of that pair (sum of precomputed per-sensor 6×6 Gram matrices from the cached
  Phase B Jacobian) is Schur-marginalised over 3 tissue sound-speed nuisance parameters
  and projected onto the beam axis to get σ_R — the CRB-predicted range precision.
- **best** = the single lowest-σ_R layout found; **typical** = the median of all
  100,000 feasible draws; **poor** = the 95th-percentile draw (a layout that is still
  physically buildable, just a bad one — not the worst possible, which is an unstable
  extreme-order statistic).

This selection is purely geometric/precision-based — it has no knowledge of bias. The
question this pilot answers is whether ranking by that purely-geometric criterion also
happens to rank bias.

## 4. Figure — the three tested layouts, on real CT

![best/typical/poor layouts on CT](../scratchpad/rider_placement_topas_v1/figures/bias_pilot_placements_on_ct.png)

*(Not committed to git per project convention — real patient CT. Regenerate locally
with `scratchpad/rider_placement_topas_v1/build_bias_figure.py`.)*

Gold star = tumour centroid (beam target). Faint dots = the full accessible candidate
pool. Blue = best, grey = typical, orange = poor, lines drawn from target to each probe
to show the subtended angle directly. On both patients the **poor** layout is visibly
close to the 15° feasibility floor (two probes nearly in line with the target from one
side) or spans an oddly large baseline without good angular diversity — exactly the kind
of geometry the earlier CRB-only work already flagged as weak, now shown to also carry
more bias.

## 5. Results — bias by layout, both patients

Mean |bias| in mm, averaged over each patient's 2 independent truth energies (so every
number below is already a 2-way replication within-patient, and the ordering is a
4-way replication across the whole pilot):

| Patient | best | typical | poor |
|---|---|---|---|
| B1 (RIDER-2541949645) | 0.065 mm | 0.312 mm | 0.736 mm |
| B4 (RIDER-1225316081) | 0.203 mm | 0.379 mm | 0.864 mm |

**⚠ The "4/4" claim in this paragraph is WITHDRAWN — it is a clip artefact.** The
original text read: *"best < typical < poor holds in all 4 individual truth-energy
tests, not just on average — this is the headline result."* It held 4/4 only because
poor layouts saturated against the clip boundary 63–75% of the time and were therefore
shrunk hardest toward the span centre. See §5a for the corrected measurement.

Per-truth detail (std is the Monte Carlo standard deviation over 800–1000 noisy trials
at the calibrated 27 mPa noise floor, same estimator, same layout):

| Patient | Truth | Layout | bias (mm) | std (mm) | \|bias\|/std |
|---|---|---|---|---|---|
| B1 | e61.60 | best | −0.088 | 0.528 | 0.17 |
| B1 | e61.60 | typical | +0.245 | 2.291 | 0.11 |
| B1 | e61.60 | poor | +0.863 | 2.734 | 0.32 |
| B1 | e62.60 | best | −0.042 | 0.254 | 0.17 |
| B1 | e62.60 | typical | −0.380 | 2.304 | 0.16 |
| B1 | e62.60 | poor | −0.608 | 2.737 | 0.22 |
| B4 | e98.00 | best | +0.387 | 2.284 | 0.17 |
| B4 | e98.00 | typical | +0.639 | 3.017 | 0.21 |
| B4 | e98.00 | poor | +1.259 | 3.464 | 0.36 |
| B4 | e99.00 | best | +0.018 | 2.284 | 0.01 |
| B4 | e99.00 | typical | −0.119 | 3.042 | 0.04 |
| B4 | e99.00 | poor | −0.469 | 3.498 | 0.13 |

## 5a. CORRECTED measurement (2026-07-31) — clip removed

`estimate_continuous_range` now takes `extrapolation_margin_mm` (default 0 reproduces
the old behaviour exactly) and returns a `saturated` flag. The same layouts, the same
TOPAS/k-Wave traces and the same 27 mPa noise were re-measured with the clip wall pushed
back by 0×, 1×, 3× and 10× the mean template spacing, until saturation reached 0%
(`scratchpad/rider_placement_topas_v1/audit_part7_unclipped_bias.py`, 600 trials/layout).

Numbers below are at **3× spacing** (B1 margin 4.86 mm, B4 margin 5.66 mm) — far enough
that best/typical never saturate, close enough that the degree-4 Lagrange template
polynomial is not extrapolated absurdly far. The 10× results agree on every ordering
conclusion, so nothing here depends on that choice.

| Patient | Truth | Quantity | best | typical | poor | ordered? |
|---|---|---|---|---|---|---|
| B1 | e61.60 | bias (mm) | −0.120 | +0.022 | −1.192 | **✗** |
| B1 | e61.60 | std (mm) | 0.550 | 3.078 | 3.764 | ✓ |
| B1 | e61.60 | RMSE (mm) | 0.563 | 3.078 | 4.625 | ✓ |
| B1 | e62.60 | bias (mm) | −0.032 | −0.393 | −2.622 | ✓ |
| B1 | e62.60 | std (mm) | 0.260 | 2.947 | 3.706 | ✓ |
| B1 | e62.60 | RMSE (mm) | 0.262 | 2.973 | 5.168 | ✓ |
| B4 | e98.00 | bias (mm) | +0.390 | +0.828 | +1.126 | ✓ |
| B4 | e98.00 | std (mm) | 2.717 | 4.517 | 5.568 | ✓ |
| B4 | e98.00 | RMSE (mm) | 2.745 | 4.617 | 6.456 | ✓ |
| B4 | e99.00 | bias (mm) | +0.158 | +0.133 | −0.194 | **✗** |
| B4 | e99.00 | std (mm) | 2.912 | 4.521 | 5.611 | ✓ |
| B4 | e99.00 | RMSE (mm) | 2.916 | 4.558 | 6.384 | ✓ |

**Score: std 4/4, RMSE 4/4, |bias| 2/4.**

Two things worth stating plainly:

1. **The variance/RMSE result is stronger than the original report claimed**, not weaker.
   With the clip removed, poor layouts are free to be as bad as they really are, and the
   separation widens (B1 e62.60 RMSE: 0.26 mm best vs 5.17 mm poor, a factor of ~20).
   The clip had been *compressing* this result.
2. **The bias result evaporates.** On B4 e99.00 all three layouts have essentially the
   same bias (0.158 / 0.133 / −0.194 mm) despite a 2× spread in std — exactly what you
   would expect if bias is placement-independent here. On B1 e61.60 the ordering is
   outright violated (typical has the *smallest* |bias|).

**Does bias depend on placement?** On this evidence: **not demonstrated.** Two of four
tests are consistent with it, two are not, and the two that are could equally reflect
the residual interpolation error growing with noise level. Answering this properly needs
either more truth energies per patient, more patients, or a bias channel larger than the
interpolation-only one this pilot can access (§8).

## 6. Beyond 3 anecdotes — expanded sampling, no new simulation

Best/typical/poor is only 3 points. Because all 900 sensors were recorded at every
energy, any other 2-probe subset can be re-scored from the traces already on disk with
**zero new TOPAS or k-Wave**. 50 (B1) / 30 (B4) additional feasible layouts spanning the
full CRB range were scored the same way:

| Patient | corr(\|bias\|, CRB σ_R) | corr(\|bias\|, measured MC std) |
|---|---|---|
| B1 (n=100 layout×truth pairs) | 0.174 | **0.800** |
| B4 (n=60 layout×truth pairs) | 0.226 | **0.432** |

On both patients, |bias| tracks the *actually-measured* Monte Carlo std far more than
it tracks the *theoretical* CRB. Interpretation: CRB is blind to bias by construction
(linear-Gaussian model), but the empirical difficulty of the noisy nonlinear inversion —
which the CRB doesn't fully capture either — carries information about both variance
and bias together. This is itself informative: **ranking placements by CRB alone
(the only thing done anywhere else in this project) is a weaker proxy for bias than
ranking by measured MC std would be**, though neither is a direct bias measurement.

## 7. Is it about tissue, or just geometry? — bone path length is not the driver

The per-sensor tissue composition along each target→sensor ray
(`src.metric.rider_path_composition.sensor_path_composition`) was computed for the
first time in this project and correlated against bias. Two checks, both on B1:

1. Across the 50 expanded layouts, `L_bone_mm` (straight-line path length through
   cortical/trabecular bone) was **zero for every single layout** — an artifact of the
   pre-existing `EXCLUDE_RIB_SHADOWED=True` policy (used everywhere in this thread)
   filtering bone-crossing sensors out of the candidate pool before sampling, not a
   physics finding.
2. Relaxing that filter and matching 30 bone-crossing layouts to 30 non-bone-crossing
   layouts **at the same CRB** (median CRB 0.286 mm vs 0.284 mm): median |bias| was
   0.370 mm (bone-crossing) vs 0.379 mm (clean) — **no meaningful difference**
   (`scratchpad/rider_placement_topas_v1/b1_bone_crossing_vs_clean.json`).

Bias here is driven by geometric precision, not by which tissue the direct path
happens to cross.

## 8. What this pilot does NOT show — read before quoting anywhere else

1. **This isolates interpolation bias only.** Truths and templates come from the exact
   same TOPAS/k-Wave chain, differing only in beam energy — there is no source-shape
   mismatch, no acoustic-map mismatch, no pulse mismatch here. |bias|/std in this pilot
   is 0.01–0.36; the honest-physics validation's full-mismatch estimator was
   bias-limited by 27–57×. **The dominant bias channel in the real pipeline remains
   completely untested for placement-dependence.** This pilot answers "does placement
   affect interpolation bias" (yes), not "does placement affect the total real-world
   bias that actually dominates error" (open).
2. n = 2 patients. Both show the same ordering, which is a meaningfully stronger claim
   than n = 1, but is still short of the n = 4 standard used for the precision results
   in `docs/results_paper_draft.md`.
3. N = 2 probes only, matching the current headline convention across this thread.
4. Random-search CRB ranking (100,000 draws), not an exhaustive or optimised search —
   inherited from the existing optimisation pipeline, not re-verified here.

## 9. Where everything lives

| What | Path |
|---|---|
| B1 TOPAS cases (7 runs, gitignored) | `scratchpad/rider_placement_topas_v1/cases/` |
| B4 TOPAS cases (7 runs, gitignored) | `scratchpad/rider_placement_topas_v1/cases_b4/` |
| B1 / B4 k-Wave traces, full 900-sensor array (gitignored) | `scratchpad/rider_placement_topas_v1/forward_traces{,_b4}/` |
| Beam-plan derivation + dry-run verification logs | `scratchpad/rider_placement_topas_v1/compute_beam_plan.py`, `dryrun_b1/`, `dryrun_b4/` |
| best/typical/poor bias results | `scratchpad/rider_placement_topas_v1/bias_vs_placement_b1.json`, `bias_vs_placement_b4.json` |
| Expanded-layout scatter (bias vs CRB vs std) | `scratchpad/rider_placement_topas_v1/b1_expanded_layouts_bias.json`, `b4_expanded_layouts_bias.json` |
| Tissue-path composition | `scratchpad/rider_placement_topas_v1/b{1,4}_sensor_tissue_composition.npz`, `b{1,4}_tissue_vs_bias.json` |
| Bone-crossing vs clean comparison | `scratchpad/rider_placement_topas_v1/b1_bone_crossing_vs_clean.json` |
| CT figure builder | `scratchpad/rider_placement_topas_v1/build_bias_figure.py` |
| Precision-only results this builds on | `docs/results_paper_draft.md`, `docs/probe_placement_current_results.md` |
| Honest-physics bias-dominance finding (27–57×) | `docs/rider_honest_physics_run_record.md` |

---

*All numbers in this document were re-read from the underlying `.json` files listed
above at write time. No k-Wave or TOPAS re-run is needed to reproduce them.*
