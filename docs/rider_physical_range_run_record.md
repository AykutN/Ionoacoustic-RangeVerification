# RIDER physical TOPAS-energy range templates

## Scope and supersession

This slice replaces only the synthetic range dimension. The earlier library
spatially translated one 89.25 MeV p0 and used the same translation operator for
truth, making the reported 100% recovery an inverse crime. That result and its
range CRB are superseded here.

The existing support-corrected bone/lung sound-speed maps remain unchanged.
There was no sensor optimization and no full speed-plane rerun. Patient-derived
doses, sources, traces, and figures remain gitignored under
`scratchpad/rider_physical_range_v1/`.

The tables below used an impulsive acoustic source. They establish physical
TOPAS range dependence but are superseded for acquisition realism by the
finite-pulse and absolute-noise results in
`docs/rider_honest_physics_run_record.md`.

## Independent TOPAS sources

Each case used the verified RIDER geometry, one million histories,
DoseToMedium, a 0.4 cm flat beam cutoff, 0.7 energy spread, and its own random
seed. Every dose was produced by a fresh TOPAS run.

| role | energy | seed | measured range shift | FWHM | entrance/peak |
|---|---:|---:|---:|---:|---:|
| template | 87.25 MeV | 872501 | -2.363 mm | 9.570 mm | 0.3083 |
| template | 88.25 MeV | 882502 | -1.172 mm | 9.570 mm | 0.3084 |
| template | 89.25 MeV | 892503 | 0.000 mm | 9.570 mm | 0.3061 |
| template | 90.25 MeV | 902504 | +1.209 mm | 9.570 mm | 0.3060 |
| template | 91.25 MeV | 912505 | +2.450 mm | 10.254 mm | 0.3068 |
| independent truth | 88.75 MeV | 887511 | -0.593 mm | 9.570 mm | 0.3069 |
| independent truth | 89.75 MeV | 897512 | +0.604 mm | 9.570 mm | 0.3056 |

The fitted TOPAS range slope is 1.201 mm/MeV; it was measured from these runs,
not assumed from the planning estimate. The seven TOPAS runs took 33.4 minutes
in total.

Each dose was independently converted through the same production source path:

`DoseToMedium -> crop -> p0 = Gamma * density * dose -> 1.25 mm isotropic grid`

Gamma was fixed at 0.20 and density came from the frozen nominal anatomy-aware
map. No shifted or interpolated dose was used for either templates or truth.

## Dose-shape sanity check

After alignment by measured Bragg position, cross-energy integrated depth-dose
profiles differ from the nominal profile by 1.39-2.27% in relative norm. Their
correlations remain at least 0.99969, so the changes are subtle but nonzero.

An independent same-energy 89.25 MeV replication differs by only 0.151% with a
0.0049 mm Bragg-position difference. The smallest cross-energy residual is
9.20 times that Monte Carlo replication floor. The 91.25 MeV profile also
widens from 9.570 to 10.254 mm. The source family therefore contains measurable
energy-dependent shape changes and is not a pure translation.

## Independent physical-range validation

All sources were propagated with the nominal support-corrected map in the full
3D k-Wave solver with attenuation enabled. The estimator interpolated the five
physical template waveforms. Neither truth energy is a template node.

| truth | true shift | estimate | signed error |
|---|---:|---:|---:|
| 88.75 MeV | -0.593 mm | -0.608 mm | -0.015 mm |
| 89.75 MeV | +0.604 mm | +0.640 mm | +0.036 mm |

The physical range derivative was calculated from the five measured TOPAS range
coordinates and their waveforms. It no longer uses the translated-source
derivative.

| truth | SNR | empirical/CRB variance | bootstrap 95% CI |
|---|---:|---:|---:|
| 88.75 MeV | 20 dB | 0.910 | 0.770-1.057 |
| 88.75 MeV | 30 dB | 0.905 | 0.788-1.021 |
| 88.75 MeV | 40 dB | 0.912 | 0.775-1.055 |
| 89.75 MeV | 20 dB | 0.978 | 0.842-1.109 |
| 89.75 MeV | 30 dB | 1.069 | 0.911-1.211 |
| 89.75 MeV | 40 dB | 1.001 | 0.867-1.159 |

Each Monte Carlo row uses 400 realizations and each confidence interval uses
2,000 bootstrap resamples. Every interval contains one. The physical CRB tracks
the empirical variance for these independent truths, but not their systematic
interpolation bias. At 30 dB, absolute bias is 27.5 and 57.2 times the STD for
the two truths. The estimator is therefore bias-limited; no optimality claim is
made.

## Joint sound-speed recoupling: one representative cell

The physical range dimension was crossed with the existing genuine sound-speed
maps at five ranges, three bone speeds, and three lung speeds. This produced a
5x3x3 library. The independent truth was a fresh 89.75 MeV source propagated at
bone 3085 m/s and lung 588 m/s. Attenuation and the support correction remained
enabled.

| placement | N | bias | STD | p95 absolute error | empirical/CRB | pass |
|---|---:|---:|---:|---:|---:|---:|
| clustered | 3 | 0.074 mm | 0.0119 mm | 0.096 mm | 0.832 | yes |
| clustered | 4 | 0.060 mm | 0.0108 mm | 0.077 mm | 0.899 | yes |
| spread | 3 | 0.085 mm | 0.0066 mm | 0.095 mm | 1.294 | yes |
| spread | 4 | 0.084 mm | 0.0057 mm | 0.094 mm | 0.973 | yes |
| diverse-path | 3 | 0.072 mm | 0.0030 mm | 0.076 mm | 0.872 | yes |
| diverse-path | 4 | 0.075 mm | 0.0032 mm | 0.080 mm | 1.255 | yes |
| out-of-plane-diverse | 3 | 0.071 mm | 0.0029 mm | 0.076 mm | 0.854 | yes |
| out-of-plane-diverse | 4 | 0.071 mm | 0.0026 mm | 0.075 mm | 0.690 | yes |

All eight historical impulse-source cells passed the 1.5 mm gate in every one
of 80 noise realizations.
Clustered variance is 16.03 times diverse-path variance at N=3 and 11.23 times
at N=4. The prior qualitative conclusion survives this representative physical
test: placement changes precision strongly, but not the clinical pass outcome
for this patient/beam at this truth point.

This one cell does not validate the earlier full 300-cell speed-plane sweep. It
does not establish a physical pass band. The old 300-cell statements are now
explicitly demoted to sound-speed-only characterization; no full physical
range rerun was performed.

## Reproducibility

The versioned configuration fixes all energies, seeds, histories, sound-speed
nodes, truth point, placements, Monte Carlo counts, and tolerances. The ignored
artifact tree is 4.0 GB. Its complete SHA-256 inventory is recorded in
`docs/rider_physical_range_artifact_manifest.json`.

The representative analysis can be rerun from the cached, hashed physical trace
library without requiring patient data in the clean checkout. The expensive
TOPAS and k-Wave stages remain reproducible when the separately held RIDER DICOM
data and TOPAS installation are available.
