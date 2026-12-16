# RIDER honest-physics pass

## Scope

This pass keeps the independent TOPAS-energy range sources and adds a finite
proton pulse, mapping-uncertainty derivatives, absolute detector noise, and an
explicit respiratory-gated scope. It does not optimize sensors or claim an
ungated lung result.

## M1 — finite proton pulse

A Gaussian temporal energy-deposition pulse is applied to each independently
generated physical range waveform. The frozen nominal is 3.7 us FWHM from a
clinical synchrocyclotron measurement (DOI `10.1088/1361-6560/aa81f8`). The
1–10 us sensitivity range is supported by Assmann et al. (DOI
`10.1118/1.4905047`) and the clinical measurement.

| FWHM | dominant frequency | 88.75 MeV error | 89.75 MeV error | 30 dB STD range |
|---:|---:|---:|---:|---:|
| 1.0 us | 57.6 kHz | -0.0092 mm | +0.0266 mm | 0.0007–0.0007 mm |
| 3.7 us | 57.6 kHz | +0.0026 mm | +0.0070 mm | 0.0022–0.0025 mm |
| 5.0 us | 48.0 kHz | +0.0023 mm | +0.0079 mm | 0.0029–0.0031 mm |
| 10.0 us | 28.8 kHz | +0.0063 mm | +0.0295 mm | 0.0048–0.0050 mm |

The finite pulse lowers the dominant frequency from the prior impulse-source
value of about 144 kHz, but it does not push noiseless error toward millimetres.
The cause is identifiable: the estimator is given the exact known pulse and the
relative-SNR test still scales noise to the signal. This is not evidence that a
real detector can achieve the same precision.

At the 3.7 us nominal bandwidth, attenuation changes median sensor RMS by
-0.138 dB and the worst sensor by -0.367 dB. Loss remains weak for this
patient/beam at the resulting low frequency.

## M2 — mapping uncertainty and identifiability

The local physical waveform model uses

`theta = [dR, c_bone, c_lung, bone_density_scale, bone_gamma_scale, attenuation_alpha_scale]`.

Bone density is varied in both acoustic propagation and `p0 = Gamma*rho*D`.
Bone Gamma changes p0. Attenuation scale changes propagation. Values and
provenance are frozen in `config/rider_honest_physics.yaml`; measured phantom
or bulk chest-wall evidence is not relabeled as patient-specific truth.

After profiling one global waveform amplitude, the six-column Jacobian remains
full rank for all tested geometries. The normalized condition number is 1.88
for all 90 sensors, 2.76 for clustered N=3 (worst), and 1.93 for diverse-path
N=3. Gamma is not removed by the global-amplitude profile because only the bone
source contribution changes.

The attenuation-power `y=1` branch is excluded. The production C++ 3D backend
cannot apply that branch without an invalid dispersion term and cannot honor
`alpha_mode=no_dispersion`. No uncited replacement exponent was introduced.

This is a finite-pulse local rank audit, not a solved six-parameter Monte Carlo
sweep. The historical 300-cell translated-range sweep is demoted rather than
repeated or presented as physical range evidence.

## D1/D3 — estimator integrity

Bias and variance are now separate in the physical validation and the
representative joint cell. At 30 dB, the two physical-range truths have
absolute-bias/STD ratios of 27.5 and 57.2. Across the representative joint
cells the ratio is 5.6–27.1. The estimator is bias-limited; the CRB describes
noise variance only and no near-optimality claim is made.

The historical translated-range CRB helper now refuses libraries without
measured TOPAS range coordinates and points callers to the physical library.

## M3 — absolute noise and averaging

The absolute reference is the 27 mPa treatment-room noise and 5.2 mPa per
`1e7` protons measured in water (DOI `10.1118/1.4961120`), with the independent
12–28 mPa calculated transducer thermal-noise range (DOI
`10.1118/1.4929939`). These are not a calibrated patient-contact detector model.

Scaling the one-million-proton RIDER simulation linearly to the cited 2 pC
clinical pulse gives 12.48 million protons, an expected p0 peak of 26.96 Pa,
sensor peaks of 0.063–0.734 Pa, and trace RMS of 0.024–0.241 Pa. These are model
predictions, not measurements.

At 27 mPa noise, the single-pulse all-sensor median is 17.6 dB by peak amplitude
but only 9.5 dB by full-trace RMS. Based on coherent `sqrt(N)` improvement, the
median sensor needs about 12, 112, and 1,118 pulses for 20, 30, and 40 dB trace
RMS SNR. The weakest sensor needs 123, 1,222, and 12,216 pulses. Therefore
30–40 dB is not a credible single-shot assumption for most sensors.

## M4 — respiratory scope

RIDER is a static CT and provides no patient-specific respiratory deformation
field. Rather than invent a motion amplitude, the claim is restricted to a
static respiratory phase with coherent averaging only over pulses delivered
inside one respiratory gate. Ungated or motion-robust range verification is not
claimed.

## Outputs

- configuration: `config/rider_honest_physics.yaml`;
- implementation: `src/source/temporal_pulse.py` and
  `experiments/rider_honest_physics.py`;
- ignored artifacts:
  `scratchpad/rider_physical_range_v1/honest_physics_v1/`;
- committed hash inventory: `docs/rider_honest_physics_artifact_manifest.json`.

Patient-derived volumes, traces, and figures remain gitignored.
