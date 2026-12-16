# 3D check of the SoS-mismatch result — analysis plan (not run yet)

Main case RIDER-1346917136 only, fixed acoustic map (v3, `experiments/rider_acoustic_fixed.py`).
Question: do the two 2D results hold in 3D?

- (a) the reference bias is much larger than the noise-only CRB;
- (b) the CRB-best detector is not the RMSE-best detector.

## 1. What was prepared

| item | where | built by |
|---|---|---|
| 9 TOPAS doses (E0, ±1, ±2, ±4, ±8 MeV), full 3D, cropped to the domain | `scratchpad/sos_3d_check_v1/dose_<tag>.npz` | `experiments/sos_3d_check.py topas` |
| slab reproduction and drop-rule check | `scratchpad/sos_3d_check_v1/topas_check.json` | `sos_3d_check.py check` |
| Colab package (grid, maps, doses on the k-Wave grid, sensors, notebook) | `scratchpad/colab_3d_package/`, uploaded to Drive `My Drive/ionoacoustic_3d_check/` | `experiments/sos_3d_package.py` |

- **TOPAS reruns:** same seeds as the 2D runs. The working slice of every 3D dose equals the 2D slab bit for bit, so the 3D doses are the same Monte Carlo realisations as v2/v3.
- **Drop rule:** keeps all 9 templates on the working slice (as v3) and on a 3D cylinder (radius 10 mm) around the beam axis.
- **Grid:** dx = 1.25 mm, Phase B complete domain (both lungs + thoracic cage + 56.5 mm margin), padded to 378 × 270 × 320.
  - The maps are built on this isotropic grid from resampled HU / body / lung. Phase B built them natively and resampled the maps.
- **Sensors:** 20,071 skin voxels within ±80 mm in z of the tumour centroid and inside the Phase B 150° arc (arc centre 179°).
  - 11,760 are flagged as rib-shadowed, using the straight line to the tumour centroid as in Phase B.
- **Forwards:** 16 = 9 nominal templates + 7 true maps.
  - True maps: S1 (fat 1445 m/s), S3 (bone × 0.72) and R1 draws 0–4 (seed 20261011, the same draws as v3).
  - k-Wave settings: PML 10 cells, CFL 0.15, c_ref 3400 m/s, attenuation on (y = 1.45), t_end = 106 µs by the 2D rule.

## 2. Getting the traces back from Drive

1. **Run the notebook.** Open `colab/kwave_3d_check.ipynb` from the Drive folder in Colab with a GPU runtime and run all cells.
   - Each forward writes `traces/<name>.npz` to Drive, via a `.partial` file and an atomic rename.
   - If the session stops, run all cells again; finished forwards are skipped.
2. **Wait for the sync.** Google Drive for desktop syncs `My Drive/ionoacoustic_3d_check/traces/` back to this Mac. Check that it has 16 files:
   - `nominal_{m8,m4,m2,m1,e0,p1,p2,p4,p8}`
   - `true_{S1_fat_1445,S3_bone_minus28,R1_d00..R1_d04}`
3. **Check each file before analysis.**
   - `sensors_kji` must equal the package `grid.npz` sensors.
   - `dt` and `nt` must be the same in all 16 files.
   - Traces must be finite.
   - Record `runtime_s` and `peak_gpu_mib` for the report.
4. **Copy the traces** to `scratchpad/sos_3d_check_v1/traces/` (gitignored), so the analysis does not read the live Drive folder.

The traces are raw sensor pressure (no pulse). The analysis applies the 3.7 µs pulse (`apply_temporal_pulse`, `crb.pulse_fwhm_s`), as the 2D forward stage did before saving.

## 3. Local analysis (new script `experiments/sos_3d_check_analyse.py`, same definitions as v2/v3)

1. **Coordinates.**
   - Range coordinates: the 3D cylinder Bragg positions from `topas_check.json` (`drop_rule.cylinder_3d.coord_mm`).
   - R_true: the E0 Bragg position.
   - The 3D coordinates differ from the slice ones by up to 0.26 mm (E0 + 1 MeV: +1.33 vs +1.08 mm), so the 2D values are not reused.
2. **Admissible detectors (3D version of the 2D rule).** A sensor is admissible if:
   - its straight path from the 3D Bragg point (on the beam axis at R_true) contains no voxel with HU ≤ −250, after skipping the first 1.5 mm from the sensor;
   - and it is ≥ 20 mm from the 3D beam entry point.
   - The rib-shadow flag is kept as a separate column. It is not an exclusion, which matches the 2D experiment.
3. **CRB.**
   - g = (nominal_p1 − nominal_m1) / Δcoord.
   - Fisher = Σ g² · dt / dt_ref / σ², with σ = 0.027 Pa and dt_ref = 55.15 ns (config `crb`).
   - Windows: direct + 10 µs, direct + 30 µs and full. The direct time is the straight-ray time from the Bragg point on the nominal map.
   - This is `sos_mismatch_2d_v3.crb_and_derivative` applied to 3D sensors.
4. **Reference bias.**
   - One noise-free `estimate_continuous_range` solve per admissible sensor, true map and window, with the 9 nominal templates (local quadratic).
   - Settings: initial range 0, `max_iterations = 400`; solves at the limit are re-solved with 2000.
   - Saturated solves keep |bias| = span edge, as a lower bound, as in v2 (ASSUMPTIONS.md H-4).
   - This is `sos_mismatch_2d_v2.analyse` logic; the per-detector loop is unchanged, only the sensor set and the coordinates come from 3D.
5. **Result (a).**
   - Per true map and window: |bias| / CRB at every admissible sensor (median, min, max), and specifically at the CRB-best sensor.
   - For R1, use the RMS over the 5 draws, with saturated draws at the edge (a lower bound) and the saturated count reported.
6. **Result (b).**
   - CRB-best = argmin CRB over admissible sensors.
   - RMSE-best = argmin sqrt(bias² + CRB²) over unsaturated sensors.
   - Per true map and window, report: same / not same, the regret (a lower bound and flagged if the CRB-best sensor saturated), and the number of excluded saturated sensors.
   - For R1, report both the RMS-bias choice and the per-draw choice.
7. **2D comparison.** Next to each 3D number, give the v3 2D value from `mismatch_v3/mismatch_v3.json` for the same scenario and window. For R1, use only draws 0–4, recomputed from the v3 json, so both sides use the same draws.
8. **Output.** `docs/sos_beamangle/MISMATCH_RESULTS_3D.md` with tables generated from a json. Figures show no CT pixels. Every number is read back from the json.

## 4. Known differences from 2D that the report must state

- **Grid:** 1.25 mm isotropic, against 0.68 mm in-plane in 2D. Maps are built after resampling HU to 1.25 mm.
- **Sensors and windows:**
  - Sensors are 3D skin voxels. In 2D, candidates were on the working-slice contour.
  - The admissible rule, entrance exclusion and direct-time windows are the 3D analogues, not the same sensors.
- **Detectors compared:** the 150° Phase B arc is centred on the tumour side. The 2D candidates covered the whole slice contour before admissibility. So the set of detectors compared differs.
- **Draws:** only 5 R1 draws, against 30 in 2D.
- **Map construction:** the skin-edge rule of the fixed map uses an isotropic 3D distance on the 1.25 mm grid; in 2D it was an in-plane distance at 0.68 mm.
