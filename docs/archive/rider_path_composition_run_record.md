# RIDER path-composition sensitivity slice — blocking run record

## Scope and stop rule

This slice uses the preserved RIDER-1346917136 baseline at commit `527944e`. It does not
change the patient CT, tumor segmentation, TOPAS dose, proton ground truth, crop, grid,
PML, or the 90-sensor characterization array. It does not optimize sensors.

The specification requires a hard stop after Task 3 if spectrum-derived filtering does
not make full-source TOF localization approach the Bragg-only result. That gate failed.
Tasks 5–9, including the revised N=3/4/6/8 subset study, were therefore not run.

Patient-derived traces and figures remain gitignored under
`results/rider_path_composition/`.

## Trace integrity

The trace array preserved by the older baseline was found to have been rescaled in place
by the historical time-reversal call. Its norm was about one million times smaller than a
fresh forward result. It was rejected for spectral analysis. Full-source, Bragg-only, and
known-shift traces were regenerated from the preserved p0, sound-speed, density, sensor,
and grid inputs before any FFT or TOF calculation.

## Task 1 — sub-voxel localization (PASS)

The beam-axis estimator now performs a local parabolic fit. Unrestricted three-dimensional
peaks use independent quadratic fits along k, j, and i.

| scenario | chest wall matched | chest wall nominal-map TR | ideal shell matched |
|---|---:|---:|---:|
| nominal | 0.830 mm | 0.830 mm | 0.995 mm |
| bone 3000 | 0.781 mm | 1.085 mm | 0.985 mm |
| bone 3170 | 0.761 mm | 1.061 mm | 0.994 mm |
| lung low | 0.837 mm | 0.725 mm | 1.007 mm |
| lung high | 0.900 mm | 1.044 mm | 0.968 mm |

The 15 reported values contain 14 distinct errors. They no longer collapse onto the old
0.645/0.912/1.267 mm alphabet.

## Task 2 — differential TOF localization (PASS)

Absolute strongest/latest pulse picking was rejected because reflections and the finite
Bragg source caused different sensors to select different physical features. The implemented
estimator tracks the same Bragg waveform feature relative to a nominal reference using
sub-sample cross-correlation, then solves a two-dimensional least-squares position change
in the beam-axis/transverse plane.

This is differential range verification around the planned Bragg position, not an absolute
point-source TOF claim.

| validation | beam-axis error |
|---|---:|
| nominal Bragg-only TOF | 0.510 mm |
| Bragg-only TR secondary check | 0.717 mm |
| known +2-voxel source shift | 0.887 mm |

For the known shift, the estimator recovered 1.290 of the imposed 2.000 range voxels;
median waveform correlation was 0.863 and residual timing RMS was 0.558 us. This satisfies
the declared 1.25 mm comparability tolerance but shows measurable under-recovery.

## Task 3 — entrance-dose filtering (FAIL; blocking)

The full-source trace was decomposed by linearity into the Bragg-only response and the
remaining entrance component. The high-pass cutoff was selected from their actual median
spectra, not assigned manually: maximize retained Bragg-to-entrance spectral energy while
retaining at least 15% of Bragg energy.

- selected cutoff: 215.385 kHz;
- Bragg spectral energy retained: 17.37%;
- entrance spectral energy retained: 6.26%;
- retained-energy separation ratio: 2.78.

| estimator after filtering the full source | beam-axis error |
|---|---:|
| primary differential TOF | **9.245 mm** |
| TR secondary visual/localization check | 0.325 mm |

The primary acceptance limit was 2.010 mm: the 0.510 mm Bragg-only TOF value plus a
1.5 mm tolerance. The 9.245 mm result fails. Median full-versus-Bragg waveform correlation
after filtering was only 0.341 and timing residual RMS was 9.223 us. Filtering makes the TR
image refocus well, but it does not make the per-sensor Bragg feature sufficiently unambiguous
for the current TOF multilateration estimator.

No alternative cutoff was tuned after observing this failure.

## Task 4 — explicit bone 2400 control

`bone_c_2400` was added with its own scenario hash. It is intentionally numerically identical
to the frozen nominal map because nominal already uses the 2400 m/s reference. It is a named
control for reporting symmetry, not a new perturbation.

## Required stop

Tasks 5–9 were not run:

- no per-sensor path-composition CSV;
- no per-sensor scenario-shift product;
- no path-length regression;
- no N=3/4/6/8 or N=90 subset localization;
- no ideal-shell conclusion beyond the Task 1 sub-voxel measurements.

The revised Task 8 remains the correct descriptive study if the TOF feature-tracking gate is
later resolved: low-bone, high-bone, and mixed-bone groups at N=3, 4, 6, and 8, with N=90 only
as an oracle. In particular, N=3 is exactly determined for two-dimensional position plus one
bone-speed nuisance parameter, while N=4 is the first count with redundancy. These expectations
were not tested in this stopped run.

The subsequent model-based run that unblocked and completed these tasks is recorded in
`docs/rider_path_composition_unblocked_run_record.md`.
