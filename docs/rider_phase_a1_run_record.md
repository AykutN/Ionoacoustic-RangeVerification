# RIDER Phase A1 run record

## Frozen scope

- Subject: `RIDER-1346917136`
- Physical range templates: five independent TOPAS energies from 87.25 to 91.25 MeV
- Development truths: independent 88.75 and 89.75 MeV TOPAS runs
- Primary absolute noise: 27 mPa; sensitivity endpoints retained at 12 and 28 mPa
- Averaging counts: 1, 2, 4, 8, 16, 32, 64, 128, 256
- Clinical gate: `P(|range error| <= 1.5 mm) >= 0.95`
- Stability gate: non-convergence and bound-sticking each at most 5%
- Coverage gate: 95% interval empirical coverage between 90% and 98%

The held-out 87.75/90.75 MeV lockbox was not opened.

## A1.1 — evidence and measurement-model freeze: PASS

The frozen pulse estimator is the 3.7 us Gaussian-like clinical pulse from DOI
`10.1088/1361-6560/aa81f8`. Pulse-mismatch truths are 3.1 us from DOI
`10.1088/1361-6560/acd834` and 17 us from DOI `10.1118/1.4961120`.

The one runnable detector scenario is explicitly limited to the idealized large
submerged PZT receiver in DOI `10.1118/1.4929939`: 5 cm circular aperture,
first-order 35–105 kHz Butterworth bandpass, and 2.7e-5 Pa/sqrt(Hz) white input
thermal-noise density. The output is colored by the detector/electronics transfer
function. Sampling and the 5–240 kHz electronics filters come from DOI
`10.1088/1361-6560/acd834`.

This scenario is not described as a calibrated RIDER patient-contact detector.
The C305X patient-contact branch is evidence-blocked because its measured total
impulse response is published only as a figure, not as a reproducible numeric
response/directivity dataset. Shot-to-shot trigger jitter is also evidence-blocked.

The previously recorded Ahmad DOI `10.1118/1.4926000` was corrected to the
publisher-verified `10.1118/1.4929939`.

## A1.2 — bounded multistart estimator infrastructure: PASS

Implemented bounded multistart waveform estimation with analytically profiled
global amplitude, an analytic profiled Jacobian, covariance intervals, and
separate bias/STD/RMSE/coverage reporting. Unit tests cover bounds, amplitude
profiling, analytic-versus-finite-difference Jacobians, sensor-by-time arrays,
and summary mathematics.

Final single-process suite result before scientific execution: **185 passed,
1 skipped**. An earlier duplicate invocation caused three timestamp-file
collisions in k-Wave; all three tests passed serially and in the final full suite.

## A1.3 — range and amplitude under absolute noise: PASS at A=1

The two physical TOPAS truths were scaled to the sourced 2 pC pulse and tested at
27 mPa/sqrt(A). At A=1, each truth individually had 95.0% interval coverage,
100% clinical pass, zero non-convergence, and zero bound-sticking.

| A | bias (mm) | STD (mm) | RMSE (mm) | coverage | all gates |
|---:|---:|---:|---:|---:|:---:|
| 1 | 0.0027 | 0.0212 | 0.0214 | 95.0% | PASS |
| 2 | 0.0032 | 0.0150 | 0.0153 | 94.3% | PASS |
| 4 | 0.0031 | 0.0111 | 0.0115 | 92.0% | PASS |
| 8 | 0.0025 | 0.0077 | 0.0081 | 91.6% combined | FAIL for one truth (89.0%) |
| 16 | 0.0028 | 0.0063 | 0.0069 | 87.5% | FAIL |
| 256 | 0.0028 | 0.0036 | 0.0045 | 47.1% | FAIL |

More averaging reduces variance but exposes the small physical-template
interpolation bias, causing interval under-coverage. A=1 is the declared first
count passing every frozen gate.

## A1.4 — pulse mismatch: pulse-nuisance estimator adopted

All conditions below use A=1, 400 repetitions, 27 mPa absolute noise, both
independent physical TOPAS truths, and five frozen initializations.

| estimator | truth pulse | RMSE range (mm) | clinical pass range | coverage range | stability |
|---|---:|---:|---:|---:|---|
| fixed 3.7 us | 3.1 us | 0.046–0.056 | 100% | 21.3–37.5% | stable, coverage FAIL |
| fixed 3.7 us | 17 us | 1.846–3.042 | 0% | 0% | 99.5–100% bound-sticking, FAIL |
| pulse width/timing nuisance | 3.1 us | 0.016–0.019 | 100% | 91.0–94.5% | PASS |
| pulse width/timing nuisance | 17 us | 0.275–0.277 | 100% | 93.5–95.0% | PASS |
| envelope robust | 3.1 us | 0.033–0.035 | 100% | 69.0–69.8% | coverage FAIL |
| envelope robust | 17 us | 1.534–2.582 | 12.3–37.3% | 0–2.8% | unstable, FAIL |

The fixed-pulse estimator failed, while the preregistered pulse-width/timing
nuisance estimator passed the clinical, stability, and coverage gates for every
pulse/truth case. The pulse-width/timing nuisance estimator is therefore adopted
permanently for later Phase B inversion; the fixed-pulse estimator is rejected.

## Blocking interpolation-bias pass: STOP-AND-REPORT

A fresh independent TOPAS truth was run at 89.00 MeV with seed `890541`. It was
not a translated or interpolated dose. Its measured Bragg coordinate was
`-71.0404 mm`, its shift relative to 89.25 MeV was `-0.2827 mm`, and its
longitudinal FWHM was `10.2539 mm`. The dose and 3D acoustic forward were newly
generated; the 87.75/90.75 MeV lockbox remained sealed.

The interpolated 3.7 us waveform was compared directly with the fresh physical
waveform at its measured range coordinate:

| interpolation | noiseless range bias (mm) | relative waveform residual | correlation |
|---|---:|---:|---:|
| global five-node Lagrange | -0.0181 | 0.001649 | 0.99999864 |
| nearest-three-node local quadratic | -0.0323 | 0.001890 | 0.99999821 |

The local quadratic attempt did not reduce bias; it increased it. Coverage was
therefore tested at the lowest/noisiest allowed averaging count, A=1, using the
adopted pulse-width/timing nuisance estimator, 400 repetitions, five starts,
27 mPa noise, three physical range truths, and both pulse-mismatch truths.

| interpolation | pulse | coverage across range truths | maximum non-convergence | all gates |
|---|---:|---:|---:|:---:|
| global five-node | 3.1 us | 94.8%, 82.5%, 91.5% | 0% | FAIL |
| global five-node | 17 us | 94.8%, 94.5%, 94.5% | 0% | PASS |
| local quadratic | 3.1 us | 86.5%, 46.3%, 85.8% | 14.25% | FAIL |
| local quadratic | 17 us | 95.5%, 95.5%, 96.0% | 0% | PASS |

For the fresh 89.00 MeV truth under the global method and 3.1 us pulse, bias was
`-0.0157 mm`, STD was `0.0159 mm`, RMSE was `0.0224 mm`, and empirical 95%
coverage was `82.5%`. The bias-to-STD ratio was `0.986`: the estimator is already
bias-limited at A=1.

The complete coverage-versus-A curve for this blocking condition confirms that
the bias remains fixed while STD shrinks:

| A | global bias (mm) | global STD (mm) | global coverage | quadratic bias (mm) | quadratic STD (mm) | quadratic coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0157 | 0.0159 | 82.5% | -0.0342 | 0.0167 | 46.3% |
| 2 | -0.0169 | 0.0113 | 66.2% | -0.0355 | 0.0118 | 15.5% |
| 4 | -0.0163 | 0.0078 | 45.0% | -0.0348 | 0.0082 | 1.8% |
| 8 | -0.0163 | 0.0052 | 14.5% | -0.0348 | 0.0055 | 0.0% |
| 16 | -0.0164 | 0.0043 | 2.3% | -0.0349 | 0.0045 | 0.0% |
| 32 | -0.0164 | 0.0028 | 0.0% | -0.0349 | 0.0029 | 0.0% |
| 64 | -0.0164 | 0.0019 | 0.0% | -0.0349 | 0.0020 | 0.0% |
| 128 | -0.0161 | 0.0014 | 0.0% | -0.0346 | 0.0015 | 0.0% |
| 256 | -0.0164 | 0.0010 | 0.0% | -0.0349 | 0.0011 | 0.0% |

No interpolation method has a coverage-valid averaging count. Therefore
`A* = none`. Clinical pass remained 100%, but that does not rescue invalid
interval coverage. A1.5 and A1.6 are blocked and were not run.

## Not run

A1.5 bone/lung inversion, A1.6 six-parameter inversion, A1.7 acquisition ranking,
A1.8 lockbox, and A1.9 metric freeze/reproducibility were not run. No commit was
created.

## Artifact hashes

- Current frozen config: `1b0d91320778bcda301a9660f723ee6e9792a6ad933226eb4fa2318d1367c265`
- A1.3 JSON: `861985608f8c17463fd919f55b91f89081a26bb8178b25a80a7cee44f4123bed`
- A1.4 JSON: `617e662e18317c2585a1ece40c1f5bd4eb26afa9357f391bf705da6c8c906ea9`
- Interpolation result JSON: `3d32abc714480c0fc6d538a10d1eab941b0274763273d7da6794bc619e0225ca`
- Fresh 89.00 MeV dose: `03f3eac1ea4da73a4d2ba7cd39cd760aa9286d04e90009cc8e22806980bda64a`
- Fresh 89.00 MeV source: `77e253bae72a0b49adc09606f99862be5e366509ea8a097c97a29277cfceef81`
- Fresh 89.00 MeV trace: `f1b74a2852036e71164246df8efb704b33ca1067234dca9b9d4483939eac5a9d`

Patient-derived JSON artifacts remain under the gitignored directory
`scratchpad/rider_physical_range_v1/phase_a1/`.

Final repository verification after the interpolation stop: **188 passed,
1 skipped** in 10m41s.
