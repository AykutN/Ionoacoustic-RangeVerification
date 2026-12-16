# RIDER path composition and full-source model estimation

## Scope

This slice continues from the preserved RIDER-1346917136 baseline at commit
`527944e`. It does not change the CT, tumor segmentation, TOPAS dose, source
amplitude, crop, grid, or 90-sensor characterization array. Spectral filtering
is closed and was not revisited. No sensor placement optimization was performed.

Patient-derived traces, arrays, CSV data, and figures remain gitignored under
`results/rider_path_composition_unblocked/`.

## Superseding range-template correction

The range results in Parts B and C below used a spatially translated copy of the
fixed 89.25 MeV p0 for both the template library and the known-shift truth. They
are software self-consistency checks and not validation against proton
range-dependent dose physics. The reported 100% recovery is an inverse crime and
is superseded by `docs/rider_physical_range_run_record.md`.

## Part A — path composition and timing shifts

Straight lines were sampled from the TOPAS Bragg-peak coordinate to all 90
chest-wall sensors through the existing anatomical material-label volume.

| path | minimum | median | maximum | nonzero sensors |
|---|---:|---:|---:|---:|
| bone | 0.00 mm | 0.00 mm | 1.25 mm | 7/90 |
| lung | 0.00 mm | 8.58 mm | 23.40 mm | 84/90 |
| internal air/gas | 0.00 mm | 0.78 mm | 4.68 mm | 65/90 |
| soft tissue | 51.23 mm | 57.92 mm | 80.14 mm | 90/90 |

The small bone exposure is a real limitation of this characterization array:
the baseline sensor generator rejects rib-shadowed sites. Consequently, the
high-bone groups span at most 1.25 mm of straight-line bone, and the low-bone
groups have no direct bone intersection.

Whole Bragg-only traces were aligned to nominal by sub-sample cross-correlation.
No individual Bragg feature was selected. The full 90-element timing vectors,
waveform correlations, path lengths, and analytic straight-ray predictions are
stored in `per_sensor_path_and_tof.csv` and `part_a_results.json`.

| scenario | measured slope | analytic slope | regression R2 | residual RMS | angle from position subspace |
|---|---:|---:|---:|---:|---:|
| bone 3000 | -0.021 us/mm | -0.083 us/mm | 0.001 | 0.150 us | 61.4 deg |
| bone 3170 | -0.031 us/mm | -0.101 us/mm | 0.001 | 0.185 us | 67.4 deg |
| lung low | +0.005 us/mm | +0.030 us/mm | 0.057 | 0.092 us | 37.1 deg |
| lung high | -0.005 us/mm | -0.029 us/mm | 0.063 | 0.091 us | 36.4 deg |

The bone regression is not a valid test of straight-ray theory in this array.
Its predictor is almost constant: only 7/90 sensors have a nonzero bone path and
the maximum is one 1.25 mm voxel. In addition, median waveform correlations are
0.915 for bone 3000 and 0.902 for bone 3170, below the 0.95 timing-integrity gate.
The fitted lags therefore contain waveform-shape changes and must not be treated
as pure time-of-flight observations. The approximately -0.58 to +0.29 us range
is retained as a waveform-shift measurement, not a bone delay law.

The lung comparison is informative. Lung path length spans 0-23.40 mm over
84/90 sensors, and median correlations are approximately 0.968. Even with this
real predictor variance and acceptable trace similarity, straight-ray fits give
R2 values of only 0.057-0.063 and slopes about six times smaller than the
analytic prediction. The straight-ray lung model was therefore tested and did
fail for these full-wave simulations.

The position-subspace projection gives the complementary whole-wave result.
For bone 3000, 47.8% of the shift-vector norm lies inside the two-dimensional
position subspace and the angle is 61.4 degrees. For bone 3170, 38.5% lies
inside and the angle is 67.4 degrees. These describe waveform-change vectors,
not verified pure delays. The lung signatures pass the timing-integrity gate
and are more confounded with position: approximately 80% lies inside the
position subspace and the angles are near 36-37 degrees.

## Part B — historical translated-source estimator (superseded)

The primary estimator jointly matches all unfiltered sensor waveforms to a
nominal-map library generated from the complete TOPAS p0 source, including both
the entrance track and Bragg region. The entrance signal is part of the model;
it is not removed.

| hard gate | result | status |
|---|---:|---:|
| known +2-voxel full-source shift | 2.000 voxels recovered (100%) | INVERSE CRIME |
| nominal full source versus TOPAS Bragg coordinate | 0.510 mm | HISTORICAL |

The acceptance thresholds were at least 95% recovery and at most 1.5 mm nominal
beam-axis error. Although neither result was tuned after inspection, truth and
templates shared the same translation operator. The recovery therefore cannot
support a claim about physical proton range estimation. Time reversal remains a
secondary spatial check.

## Part C — clinically realistic sensor counts

For N=3, 4, 6, and 8, three descriptive subsets were formed from the same array:
lowest bone path, highest bone path, and a mixed group spanning the full bone-path
rank range. N=90 is an oracle upper bound. Forward traces use the perturbed bone
map; the template library remains frozen to nominal.

The primary quantity below is mismatch-induced range bias. Total error versus the
TOPAS voxel is also retained in the JSON, but it contains a fixed 0.510 mm
target-to-grid offset and can hide bias through cancellation.

| bone map | N | low-bone | high-bone | mixed-bone |
|---|---:|---:|---:|---:|
| 3000 | 3 | 0.262 mm | 0.406 mm | 0.412 mm |
| 3000 | 4 | 0.249 mm | 0.409 mm | 0.105 mm |
| 3000 | 6 | 0.315 mm | 0.410 mm | 0.481 mm |
| 3000 | 8 | 0.302 mm | 0.366 mm | 0.354 mm |
| 3000 | 90 | 0.369 mm | 0.369 mm | 0.369 mm |
| 3170 | 3 | 0.299 mm | 0.414 mm | 0.398 mm |
| 3170 | 4 | 0.284 mm | 0.416 mm | 0.119 mm |
| 3170 | 6 | 0.365 mm | 0.429 mm | 0.489 mm |
| 3170 | 8 | 0.342 mm | 0.375 mm | 0.364 mm |
| 3170 | 90 | 0.376 mm | 0.376 mm | 0.376 mm |

Findings:

- Path avoidance is supported: low-bone bias is smaller than high-bone bias at
  every clinical count tested.
- The mixed group has the largest bone-signature separability angle at every
  clinical count (approximately 52-67 degrees, versus 18-31 degrees for the
  high-bone group). Its localization bias is not consistently smallest because
  this estimator freezes bone speed rather than jointly estimating it.
- The strict prediction that group separation grows monotonically as N shrinks
  is refuted. Bias spread is zero at N=90 and larger for every sparse count, but
  it peaks at N=4 rather than N=3.
- N=3 is exactly determined for the high and mixed groups: the design rank is
  three with zero residual degrees of freedom. N=4 is their first redundant
  case, with one residual degree of freedom.
- The low-bone group has rank two at every sparse count because all selected
  bone paths are zero. Bone speed is unobservable there, but it also has no
  direct straight-ray leverage on those sensors.

These are descriptive groups, not an optimized placement result. The limited
number and length of rib-crossing paths prevent a strong general claim about
clinical rib-shadow geometries.

## Ideal-shell anomaly resolved

The earlier 0.80-versus-0.99 mm comparison mixed source definitions and reference
coordinates. The new control uses the same Bragg-only source, nominal map, and
distal three-dimensional quadratic estimator for both apertures.

| aperture/reference | beam-axis error |
|---|---:|
| chest wall versus TOPAS | 1.358 mm |
| ideal shell versus TOPAS | 0.995 mm |
| chest wall versus sampled p0 peak | 2.220 mm |
| ideal shell versus sampled p0 peak | 0.133 mm |

The shell is better in the like-for-like comparison. Most of its apparent
0.995 mm TOPAS error is the 0.862 mm offset between the continuous TOPAS Bragg
coordinate and the sampled Bragg-only p0 peak, not a shell reconstruction
failure.

## Bone nominal-model consequence

`bone_c_2400` is exactly identical to the frozen nominal map. The nominal bone
branch already sits at the low extreme used by this project, so the 3000 and
3170 m/s perturbations are one-sided upward tests. This design cannot show
two-sided sensitivity or reveal whether the nominal choice is centrally biased.

A later map-family revision should freeze a defensible centered nominal (for
example, a declared midpoint branch) and add explicit lower and upper branches.
That change is proposed only; it is not implemented in this slice.

## Outputs

- implementation: `src/metric/rider_path_composition.py`;
- orchestrator: `experiments/rider_path_composition_unblocked.py`;
- unit tests: `tests/test_rider_path_composition.py`;
- ignored per-sensor CSV, JSON results, traces, template library, and figures:
  `results/rider_path_composition_unblocked/`.

No new literature evidence, attenuation/noise study, resolution arm, or sensor
optimization was added. Nothing was committed.
