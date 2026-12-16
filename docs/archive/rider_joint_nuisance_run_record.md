# RIDER joint nuisance estimation and wave-zone path model

## Scope

This slice continues from the preserved RIDER-1346917136 baseline at commit
`527944e`. The CT, target segmentation, TOPAS dose, acoustic source, crop, grid,
and clinical 90-sensor characterization array are unchanged. Spectral filtering
remains closed. No sensor placement optimization was performed.

Patient-derived traces, arrays, CSV data, and figures remain gitignored under
`results/rider_joint_nuisance/`.

## Superseding range-template correction

The range axis described below was constructed by spatially translating one
fixed 89.25 MeV p0. Its on-grid truths used the same operator, so exact range
recovery and the associated range CRB were inverse-crime self-consistency tests.
The independently simulated sound-speed maps remain valid. The corrected
physical TOPAS-energy range axis and its recoupling to those sound-speed maps are
reported in `docs/rider_physical_range_run_record.md`.

## Superseding dimensionality correction

The RIDER patient calculations in this record used the full 3D k-Wave solver
and a three-dimensional chest-wall sensor surface throughout. There was no
dimensionality transition in the later attenuation work. Statements below that
the combined bone-plus-lung model had not yet been run describe this earlier
slice only and are superseded by
`docs/rider_attenuation_full_3d_run_record.md`.

## Scenario-map support correction

The scenario maps were previously linearly resampled independently of the
nearest-neighbour material-label map. This allowed tissue perturbations to leak
outside their intended anatomical labels.

| scenario family | original changed voxels | originally outside intended label | corrected outside intended label |
|---|---:|---:|---:|
| bone | 26,120 | 8,655 | 0 |
| lung | 600,553 | 13,365 | 0 |

The new calculations preserve the nominal map everywhere except the intended
bone or lung label. Existing maps and results were not overwritten; the new
traces and templates are explicitly named `support_corrected`.

## Task 1 — waveform integrity gate

Per-sensor lags were accepted as timing observations only when the median
waveform correlation at the optimal lag was at least 0.95.

| sensor set | scenario | median correlation | timing interpretation |
|---|---|---:|---|
| clinical | bone 3000 | 0.937 | FAIL: shape change contributes |
| clinical | bone 3170 | 0.920 | FAIL: shape change contributes |
| clinical | lung low | 0.971 | PASS |
| clinical | lung high | 0.971 | PASS |
| rib-shadowed contrast | bone 3000 | 0.940 | FAIL: shape change contributes |
| rib-shadowed contrast | bone 3170 | 0.924 | FAIL: shape change contributes |
| rib-shadowed contrast | lung low | 0.968 | PASS |
| rib-shadowed contrast | lung high | 0.970 | PASS |

Bone lag regressions are therefore not interpreted as pure time-of-flight laws.
The lung comparisons pass the integrity gate and remain valid timing tests.

## Tasks 2–3 — Fresnel-zone path model

The dominant frequency was measured from each nominal simulated trace set. A
Gaussian first-Fresnel corridor was then evaluated around each source-to-sensor
line. Its width varies along the path according to the first Fresnel radius.
Effective material lengths are normalized to the physical source-sensor path
length.

| sensor set | dominant frequency | soft-tissue wavelength | median maximum Fresnel radius |
|---|---:|---:|---:|
| clinical | 144.1 kHz | 10.69 mm | 13.46 mm |
| rib-shadowed contrast | 28.8 kHz | 53.44 mm | 30.65 mm |

### Clinical array

| scenario | straight-ray R2 | Fresnel-weighted R2 |
|---|---:|---:|
| bone 3000 | 0.004 | 0.090 |
| bone 3170 | 0.006 | 0.078 |
| lung low | 0.051 | 0.063 |
| lung high | 0.054 | 0.067 |

The Fresnel predictor improves the clinical R2 values, but all remain below
0.10. It is therefore not an adequate explanatory timing model. The bone result
cannot be promoted to a TOF conclusion because the waveform-integrity gate
failed.

Straight-line clinical bone exposure is 0/0/1.25 mm (minimum/median/maximum),
whereas lung exposure is 0/8.58/23.40 mm. Of 90 sensors, 83 have zero direct
bone intersection; all 83 nevertheless contain bone inside the Fresnel
corridor, with a median 488 bone voxels. This explains why a zero straight-ray
bone length does not mean zero full-wave sensitivity. It does not, however,
make the simple Fresnel-weighted length quantitatively predictive.

The earlier record is corrected accordingly: bone ray theory was not validly
tested because the direct path predictor had almost no variance and the
waveforms changed shape. The lung ray model had real path variance, passed the
waveform gate, and genuinely failed.

### Non-clinical rib-shadowed contrast array

This deliberate contrast arm contains 90 surface sites whose target paths cross
ribs. It is not a clinical placement proposal.

| scenario | straight-ray R2 | Fresnel-weighted R2 |
|---|---:|---:|
| bone 3000 | 0.044 | 0.036 |
| bone 3170 | 0.026 | 0.023 |
| lung low | 0.081 | 0.087 |
| lung high | 0.054 | 0.060 |

Direct bone path now spans 0–8.11 mm with a 3.59 mm median. The Fresnel model
does not beat the ray model for bone and gives only a small lung improvement.
This negative result was retained without tuning.

## Task 4 — joint range and tissue-speed estimation

The full-source waveform library was extended from range-only templates to two
separate two-parameter libraries:

- `(range shift, bone reference speed)` at 2400, 3000, and 3170 m/s;
- `(range shift, median lung speed)` at 583.0, 593.5, and 604.0 m/s.

Each library uses range shifts of -2, -1, 0, +1, and +2 voxels. For every
perturbed forward observation, the frozen-nominal range estimate is retained as
a comparison and the nuisance value is then estimated jointly. Studies use
N=3, 4, 6, and 8 sensors, with N=90 only as an oracle upper bound, in low-path,
high-path, and mixed-path descriptive groups.

In the noiseless on-grid study, every group, count, sensor set, and scenario
recovered the exact zero range shift and exact nuisance branch. This verifies
library closure and the joint search implementation. It does not prove practical
identifiability because each observation is itself one of the templates.

The prediction that low-bone groups must be unobservable is refuted for this
full-wave on-grid library: even groups with zero straight-ray bone path recover
the bone branch exactly. The Fresnel audit shows off-ray bone in every relevant
wave zone, and scattering/shape signatures provide information not represented
by the straight-ray count.

For a timing-only model with two position coordinates and one nuisance, N=3 is
exactly determined and N=4 is the first redundant count. The implemented
full-wave estimator has many samples per sensor, so this equation count is a
useful clinical-count interpretation rather than its algebraic rank.

A combined `(range, bone speed, lung speed)` library was not run. A 3×3×5 grid
would require 45 additional full 3D forwards per sensor set and there is no
independently validated combined-map scenario. Pairwise effects are therefore
kept separate.

## Task 5 — waveform Fisher bound and Monte Carlo validation

Waveform derivatives with respect to range and the selected tissue speed were
formed from the template libraries. The fixed-speed range bound and the
Schur-complement range bound after marginalizing tissue speed were evaluated at
30 dB.

Marginalization costs are very small:

- bone: variance ratios 1.0000–1.0019 over all groups and counts;
- lung: variance ratios 1.0000–1.0124, with the largest cost at N=4 high-lung.

Thus, at the local derivative level, the full waveforms distinguish range and
tissue-speed changes much better than the previous timing-vector projection
suggested.

The Monte Carlo validation fails. At 20, 30, and 40 dB, empirical-to-CRB
variance ratios are approximately 0.13–0.32 and never fall within the declared
factor-of-two agreement interval. The range estimates also have nearly
SNR-independent deterministic offsets. At 30 dB for N=4:

| nuisance | group | mean range shift | recovered nuisance mean |
|---|---|---:|---:|
| bone, true 3000 m/s | low | 0.270 mm | 2933 m/s |
| bone, true 3000 m/s | high | 0.428 mm | 2975 m/s |
| bone, true 3000 m/s | mixed | 0.126 mm | 2953 m/s |
| lung, true 593.5 m/s | low | 0.302 mm | 591.0 m/s |
| lung, true 593.5 m/s | high | 0.276 mm | 589.9 m/s |
| lung, true 593.5 m/s | mixed | 0.363 mm | 593.3 m/s |

The estimator is biased under noise because it interpolates a coarse nuisance
grid and uses global amplitude-scaled waveform residuals. A basic unbiased CRB
cannot describe that estimator. The failure is reported without changing the
grid, interpolation, or estimator after seeing the result.

For bone at N=4, mixed paths improve range bias relative to the high-path group
but recover bone speed less accurately. For lung, the mixed group recovers speed
best but has the largest range bias. The prediction that mixed paths should win
both quantities is therefore refuted under the tested noisy estimator.

## Task 6 — aperture conditioning

Every group includes angular spread, position-Jacobian rank, and condition
number. In the clinical bone grouping, the high-path subset is worse
conditioned than the low-path subset at N=3, 6, and 8, but not N=4. In the
rib-shadowed contrast arm it is worse at every clinical count. Consequently,
previous high-bone range bias cannot be attributed solely to bone exposure;
angular clustering and aperture conditioning are confounded.

## Main interpretation

For this patient and clinical array, lung is the dominant direct-path
heterogeneity: median lung path is 8.58 mm and 84/90 sensors cross lung, while
median bone path is zero and only 7/90 sensors cross bone. In the preceding
whole-wave timing-subspace analysis, lung changes were also more position-like
(36–37 degrees, about 80% inside the position subspace) than bone changes
(61–67 degrees, about 40–48% inside). The bone vectors did not pass the present
waveform-integrity gate and must be understood as shape-change vectors rather
than verified delays.

Joint full-wave estimation is promising as a machinery result: exact on-grid
observations are separated perfectly and local range/tissue derivatives are
nearly orthogonal. The current coarse-grid estimator is not yet a validated
statistical estimator because its noise-induced bias invalidates the basic CRB
comparison. No optimization conclusion is made.

## Outputs

- implementation: `src/metric/rider_path_composition.py`;
- non-clinical contrast generator: `src/pipeline/rider_baseline.py`;
- orchestrator: `experiments/rider_joint_nuisance.py`;
- unit tests: `tests/test_rider_path_composition.py` and
  `tests/test_rider_baseline.py`;
- ignored JSON, CSV, trace, template, and figure artifacts:
  `results/rider_joint_nuisance/`.

No new literature evidence, attenuation/noise model study, resolution arm,
sensor optimization, or combined nuisance sweep was added. Nothing was
committed.

## Validation

- focused helper and pipeline tests: 22 passed;
- full project suite: 154 passed, 1 skipped;
- all forward traces and template arrays used in this slice were finite;
- generated figures were visually inspected.
