# RIDER depth diagnosis and whole-CT acoustic variations

## Scope

This run preserves the original end-to-end baseline at commit `527944e` and uses the same
RIDER-1346917136 STANDARD 1.25 mm CT, tumor segmentation, verified crop, and fixed TOPAS dose.
It does not optimize sensors and does not change the proton ground truth.

Patient-derived outputs remain gitignored under `results/rider_uncertainty/`. The original
TOPAS dose, arrays, metrics, and figures are preserved with SHA-256 hashes under
`scratchpad/rider_maincase/baseline_527944e/`.

## Depth-error diagnosis

The existing 150-degree chest-wall aperture and 90 sensors were held fixed. The selected
estimator is the strongest local peak on the planned beam axis within the declared distal
search region.

| source / aperture | beam-axis error |
|---|---:|
| full proton-track source, 150-degree chest-wall aperture | 23.64 mm |
| Bragg-only diagnostic source, same sensors | 0.65 mm |
| full source, narrower 90-degree aperture | 23.64 mm |
| full source, requested 210/270-degree accessible apertures | 23.64 mm |

The Bragg-only result isolates the dominant cause: entrance-dose contamination, not a broken
forward or reconstruction solver. The anatomically valid surface saturates at 150 degrees;
the wider requests return the same 90 non-rib-shadowed sites. The Bragg-only source is a
diagnostic construct, not a treatment model.

## Corrected anatomical classes

One label volume is generated over the complete native CT using anatomical masks before HU:

1. outside body: simulated water/gel coupling medium;
2. inside the lung mask: lung parenchyma, including voxels below -900 HU;
3. inside-body low-HU voxels outside the lung mask: free air/gas;
4. rib/bone voxels: trabecular/partial-volume or cortical branch;
5. remaining body voxels: soft tissue.

The complete CT contains 8,512,264 lung-parenchyma voxels and 760,574 internal free-air/gas
voxels. A lung voxel is therefore never classified as free air solely because of HU. Physical
density remains CT-derived. The 100 kg/m3 density minimum is applied only to a solver copy and
is recorded separately; it is not presented as a measured lung property.

## Evidence and scenarios

Pichardo 2011 was already present. Its 270 kHz density-to-speed table is now used as a
density-dependent bone proxy; it is explicitly fresh human skull evidence transferred to ribs,
not direct rib ground truth.

The lung branches use density-dependent values from Dunn 1986 and the Pedersen/Ozcan data
summarized by Oelze 2008. These are cross-species proxies, not patient-specific human truth.
Webb supports treating CT-to-bone velocity as uncertain rather than exact. Patterson/Miller
provides human chest-wall attenuation evidence, but its 1.6-5 MHz range is outside this first
lossless sound-speed study. Attenuation is therefore deferred.

Five versioned whole-CT scenarios were generated:

- frozen nominal map;
- bone reference speed 3000 m/s;
- bone reference speed 3170 m/s;
- low lung-speed branch;
- high lung-speed branch.

Only sound speed changes. TOPAS dose, p0, density, source support, crop, grid, sensors, pulse,
PML, and noise remain fixed. Each scenario has a configuration hash in
`results/rider_uncertainty/map_manifest.json`.

## Sound-speed uncertainty results

Each forward map was evaluated twice: a matched reconstruction using the same map and an
uncertainty reconstruction using the frozen nominal map. All runs used one common 3170 m/s CFL
reference and 104.07 microsecond recording window.

| scenario | chest-wall matched | chest-wall nominal-map TR | TOF shift, 95th percentile | ideal-shell matched |
|---|---:|---:|---:|---:|
| nominal | 0.65 mm | 0.65 mm | 0.00 us | 0.91 mm |
| bone 3000 | 0.65 mm | 1.27 mm | 5.13 us | 0.91 mm |
| bone 3170 | 0.65 mm | 1.27 mm | 5.93 us | 0.91 mm |
| lung low | 0.65 mm | 0.65 mm | 4.68 us | 0.91 mm |
| lung high | 0.65 mm | 1.27 mm | 3.58 us | 0.91 mm |

All forward and reconstruction outputs are finite. Every matched ideal-shell control is
0.912 mm, within the 1.5 mm acceptance gate. The local ideal shell uses the same fixed Bragg-only
diagnostic source for every scenario because it does not enclose the complete entrance track.

The small coordinate changes do not mean acoustic uncertainty is absent. The scenarios change
sensor arrival times by several microseconds and change focus strength; a discrete 1.25 mm grid
can leave the selected voxel unchanged while the measurement signature changes substantially.

## Intended next research stage

The variation maps are an uncertainty model, not an attempt to eliminate unknown tissue
properties. A later sensor-design stage should make location changes distinguishable from
bone/lung sound-speed changes. That requires including acoustic properties as nuisance
parameters in the information model and evaluating the marginalized localization uncertainty.
Sensor optimization is deliberately not implemented in this run.

Density, attenuation, Grueneisen, noise, and 2.5/5 mm resolution variations remain deferred.

Subsequent blocking diagnostics and the required stop before sensor subsets are recorded in
`docs/rider_path_composition_run_record.md`.
