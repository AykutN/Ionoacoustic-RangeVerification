# RIDER attenuation and joint-speed sweep — historical translated-range result

## Scope and dimensionality correction

The RIDER patient pipeline used the full 3D k-Wave solver throughout. The
attenuation study ran on the verified 110×97×116 voxel volume
(137.5×121.25×145.0 mm) with a three-dimensional chest-wall sensor surface.
There was no dimensionality transition. The attenuation null result is a
property of this patient geometry, frequency content, and path-length
distribution.

The label `out-of-plane-diverse` denotes a named recombination of sensors already
present on that 3D surface. It is not a new solver capability and was not selected
by optimization.

Patient-derived traces, arrays, CSV data, and figures remain gitignored under
`results/rider_joint_competing_nuisances_attenuation/` and
`results/rider_3d_attenuation_geometry_probe/`.

## Superseding range-template correction

This sweep used genuine three-dimensional sound-speed perturbation forwards, but
its range templates were spatial translations of a fixed 89.25 MeV p0 rather
than independent TOPAS-energy sources. The speed-sensitivity results remain
diagnostic, while the range-recovery and range-CRB claims are superseded by
`docs/rider_physical_range_run_record.md` and the finite-pulse analysis in
`docs/rider_honest_physics_run_record.md`. This record is not current
range-physics evidence.

## Fixed inputs and experiment matrix

The TOPAS dose, full p0 source, density, support-corrected acoustic maps, 3D grid,
sensor surface, pulse, recording duration, attenuation model, and absolute noise
floor were fixed. Only the forward truth for bone and lung sound speed varied.

- true bone speed: 2400, 2600, 2800, 3000, 3200 m/s;
- true lung speed: 450, 525, 600, 675, 750 m/s;
- named placements: clustered, spread, diverse-path, out-of-plane-diverse;
- sensor counts: N=2, 3, 4;
- noise realizations: 80 per speed cell and placement;
- clinical cell gate: at least 95% of realizations with absolute range error
  below 1.5 mm.

The 25 truth forwards and 27 template forwards were reused from the existing
full-3D cache. No new k-Wave forward was required for this historical sweep. The
statistical analysis took 685.7 seconds. The independent off-grid 3085/588 m/s
3D forward used for the preceding gate took 69.2 seconds.

## Attenuation and signal availability

Relative to the same lossless 3D geometry, attenuation changed per-sensor SNR by
a median -0.44 dB and a worst -1.33 dB. The weakest sensor remained at 17.05 dB.
No placement became signal-unavailable. These numbers already include spherical
spreading because the propagation was fully three-dimensional.

## Make-or-break table

Historically, all 300 attenuated placement/count/speed cells passed under the
translated-source range model. This is retained only as sound-speed/placement
characterization. The `passing cells` column is not evidence that physical
proton-range changes pass. Bias and variance remain separate; the
marginalization cost is compared with variance only.

| N | placement | nominal joint cost | max |bias| (mm) | max STD (mm) | worst p95 | passing cells |
|---:|---|---:|---:|---:|---:|---:|
| 2 | clustered | 1.024 | 0.176 | 0.0114 | 0.192 | 25/25 |
| 2 | spread | 1.010 | 0.067 | 0.0130 | 0.076 | 25/25 |
| 2 | diverse-path | 1.012 | 0.029 | 0.0036 | 0.034 | 25/25 |
| 2 | out-of-plane-diverse | 1.060 | 0.073 | 0.0109 | 0.083 | 25/25 |
| 3 | clustered | 1.050 | 0.080 | 0.0080 | 0.090 | 25/25 |
| 3 | spread | 1.052 | 0.241 | 0.0064 | 0.249 | 25/25 |
| 3 | diverse-path | 1.008 | 0.031 | 0.0194 | 0.050 | 25/25 |
| 3 | out-of-plane-diverse | 1.016 | 0.045 | 0.0216 | 0.050 | 25/25 |
| 4 | clustered | 1.047 | 0.087 | 0.0067 | 0.096 | 25/25 |
| 4 | spread | 1.045 | 0.218 | 0.0059 | 0.226 | 25/25 |
| 4 | diverse-path | 1.010 | 0.044 | 0.0013 | 0.045 | 25/25 |
| 4 | out-of-plane-diverse | 1.012 | 0.045 | 0.0209 | 0.049 | 25/25 |

The worst cell was N=3 spread at bone 3200 m/s and lung 525 m/s:
bias 0.241 mm, STD 0.0050 mm, and p95 absolute error 0.249 mm. Its noiseless
error was 0.242 mm, confirming a systematic template-surface approximation
offset rather than noise-driven clinical failure.

## Quantified precision effect

For each matching bone/lung truth cell, clustered variance was divided by
diverse-path variance:

| N | median clustered/diverse variance ratio | range | cells favoring diverse-path |
|---:|---:|---:|---:|
| 2 | 7.50× | 4.91–12.77× | 25/25 |
| 3 | 4.00× | 0.17–6.81× | 24/25 |
| 4 | 23.06× | 16.40–35.89× | 25/25 |

Thus, diverse-path strongly improves precision relative to clustered at every
count in the median, but it is not literally the lowest-variance geometry in
every cell. At N=3, out-of-plane-diverse has the lowest STD in 14/25 cells and
diverse-path in 11/25. This exception is retained rather than hidden.

## Historical finding before the physical-range correction

Under two competing tissue-speed unknowns, with attenuation, in full 3D,
geometry changed statistical precision in this historical translated-source
diagnostic. The physical clinical pass band was not tested. The only defensible
conclusion is that all 25 sound-speed combinations remained numerically
estimable within that superseded source family.

No sensor optimization was performed. No coefficient was tuned after observing
the result.

## Subsequent honest-physics work

The subsequent honest-physics pass introduced the following local parameter
vector before any new Monte Carlo sweep:

`theta = [dR, c_bone, c_lung, density_scale, Gamma_scale, attenuation_scale]`.

Density affects propagation and p0; bone Gamma affects p0; attenuation scale
affects propagation. The finite-pulse Jacobian was full rank after profiling a
global amplitude. No new 300-cell claim was made. See
`docs/rider_honest_physics_run_record.md`.

The alternative lever is a harder patient or beam for which all accessible
sensor paths traverse longer and more heterogeneous tissue columns.

## Outputs and validation

- implementation: `experiments/rider_joint_competing_nuisances_attenuation.py`;
- dimensionality audit and named elevation placement:
  `experiments/rider_3d_attenuation_geometry_probe.py`;
- ignored per-cell table:
  `results/rider_joint_competing_nuisances_attenuation/bias_variance_cells.csv`;
- ignored make-or-break table:
  `results/rider_joint_competing_nuisances_attenuation/make_or_break_bias_variance.csv`;
- ignored figures: `attenuated_bias_heatmaps.png` and
  `attenuated_std_heatmaps.png`;
- ignored decision record: `attenuation_decision.json`.

Patient-derived outputs remain gitignored.
