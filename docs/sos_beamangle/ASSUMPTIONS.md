# Assumptions and choices not specified in the task

Every entry gives the choice, the reason and, for physical values, the source. Values
without a source are marked **unsourced**. Where the task said to sweep instead of
picking one value, the sweep is noted.

## A. Scope and interpretation

**A-0. Truncated task text.** The pasted brief ends at "4. Plot verifiability vs". I
assume the missing text is "beam angle", with the two dose-side proxies shown next to it.
No other steps were invented.

**A-1. Detector model = one detector, range-only CRB.** The task defines the displacement
|p_k − p_0| along the skin contour, which only makes sense for a single position. The newest
optimiser in the repo scores N=2 pairs in 3D (INVENTORY.md). In 2D, with a scalar range
parameter, Fisher information adds across detectors. An array optimum is then mostly set by
the single-detector map plus spacing rules, so the single-detector map is the basic object.
The CRB is

  σ_R(p) = σ_n / sqrt( Σ_t (∂s_p/∂R)² · dt/dt_ref )

where all other parameters are known: sound speed (the draw's true map), amplitude or
Grüneisen, trigger time and pulse shape. This is an **oracle** bound. Phase B showed that
marginalising SoS as a nuisance costs 1.00–1.28× in 3D; that is not repeated here.

**A-2. Range derivative from physical TOPAS energy pairs.** ∂s/∂R = forward(p0(E+) − p0(E−))
/ (R+ − R−), with E± = E0 ± 1 MeV and R± the Bragg-peak positions measured from those doses
along the beam axis in the slice. This follows the project's standing rule
`synthetic_range_shift_forbidden` (`config/rider_complete_domain.yaml`): a translated dose was
shown to be an inverse crime (`docs/rider_physical_range_run_record.md`). k-Wave is linear in
p0, so one forward per SoS map is exact. The Monte Carlo noise in the difference is measured
(QA replicate, see RESULTS) and not assumed to be negligible.

**A-3. Target and slice.** The annotated lesion is used. On the SEG-centroid slice (k=140)
no detector is admissible (≥6 mm of aerated lung in every straight path). Pre-committed
rule: among the lesion's slices, take the one whose **in-slice lesion centroid** has the
most admissible skin detectors, and put the target at that centroid. Result: k=130, 48
admissible detectors (full scan in `scratchpad/sos_beamangle_v1/target_search.json`).
Admissible slices were 126–137 only. The target is 12.7 mm inferior to the 3D lesion
centroid, is solid (HU 14), and lies inside the lesion. This differs from the project's
main-case aim point (3D SEG centroid, k=140).

**A-4. 2D approximation.** The 2D k-Wave slice treats the dose slice as a source that is
infinite along z (cylindrical, not spherical, spreading). Absolute σ_R values are therefore
**not** comparable with the 3D Phase A/B numbers. Only the relative quantities (argmin
position, regret, spread across angles) are the intended outputs, and even those carry the
2D caveat.

**A-5. Dose slice.** TOPAS was run in 3D (the full CT is needed). The dose in the single CT
slice k is used as the 2D source (not a slab average). A 5-slice slab is kept on disk and the
full 600 MB dose file is deleted.

**A-6. Dose scaling.** Dose per history × 1.248×10⁷ protons (2 pC clinical pulse / e),
Γ = 0.20 and ρ from the nominal map. Same values as `config/rider_honest_physics.yaml`
(2 pC: doi 10.1088/1361-6560/aa81f8; Γ=0.20 is the project's provisional nominal). It only
scales σ_R and does not move argmins or regrets.

## B. Geometry and masks

**B-1. Body mask.** `rider_loader.body_mask` merges a thin positioning pad into the body on
this slice. It is detached with a 5-pixel (3.4 mm) disk opening, keeping the largest
component, filling holes and never adding voxels (`detach_thin_structures`). Without this,
about 100 "skin" candidates sat on the pad. The pad is then treated as patient-support
(couch) material.

**B-2. Candidate detectors.** The outermost body pixel along the body contour, sampled every
1.0 mm of arc length and de-duplicated: 862 candidates. The outside medium is the pipeline's
ideal lossless water or gel coupling (c = 1500 m/s, simulation construct).

**B-3. Blocking threshold.** A path is blocked if any sample has **HU ≤ −250**. This is the
pipeline's lung/air boundary (`LUNG_HU_MAX` in `src/maps/hu_to_acoustic.py`), which is a
modelling boundary, **unsourced** as a physical threshold. The first 1.5 mm at the skin end
is ignored (skin/air partial volume). Sampling is nearest-neighbour every 0.25 px along the
straight segment from the detector pixel to the Bragg peak. (At slice 140 the best path
reaches −652 HU, so a −500 threshold would not have changed the target decision.)

**B-4. Entrance exclusion.** Detectors within **20 mm** (Euclidean) of the beam's skin entry
point are excluded. **Unsourced**, so it is swept over {10, 20, 40} mm in Experiment B as
post-processing.

**B-5. Couch.** Couch = connected components outside the (pad-detached) body with
HU > −500 and ≥ 50 px. An angle is skipped if the ray from the target back toward the source
crosses the couch anywhere in the slice. Result: **45°–150° skipped** (8 of 24 angles, all
posterior or posterolateral). 45° is skipped only because it crosses the pad.

**B-6. Tissue classes for Experiment A** (perturbation groups):

| class | definition |
|---|---|
| air/lung | pipeline labels FREE_AIR ∪ LUNG_PARENCHYMA (inside body, HU ≤ −250) |
| fat | pipeline label SOFT_TISSUE with −190 ≤ HU ≤ −30 |
| soft tissue | the rest of SOFT_TISSUE |
| bone | BONE_TRABECULAR ∪ BONE_CORTICAL (HU > 200) |

The fat window −190 to −30 HU is the conventional CT adipose window. It is quoted from
memory and **not re-verified here** because web fetches failed with a certificate error.
Note that the existing nominal map assigns fat the **same** SoS as soft tissue (1540 m/s).
The nominal map was left unchanged, as required ("Nominal SoS map from the existing HU
conversion"). Fat only differs from soft tissue by getting its own perturbation factor. The
coupling medium is not perturbed. Density and attenuation are not perturbed (SoS only,
matching `rider_acoustic_scenarios.yaml`).

## C. Beam and energy

**C-1. Range–energy relation.** Bragg–Kleeman R[cm] = 0.0022 · E[MeV]^1.77. These constants
were used by the project's beam-plan seed, which states that they reproduce the main case's
own WEPL→energy numbers to <1%. They are not independently re-sourced here: the α, p values
are the common water fit (Bortfeld 1997, Med Phys 24:2024), **quoted from memory**.

**C-2. WEPL.** Straight ray from the skin entry to the target in the slice, with the
project's two-segment RSP proxy (HU<0: 1+HU/1000, HU≥0: 1+0.0006·HU; **not clinically
calibrated**, as its docstring says).

**C-3. Energy correction.** The proxy is known to be biased (main case: WEPL→88 MeV, TOPAS
bisection→89.25 MeV). Each angle therefore gets one 30k-history TOPAS dry run at the WEPL
energy. The measured Bragg miss is converted to WEPL with the RSP at the target, and E0 is
corrected once. Both energies and the final miss are reported.

**C-4. TOPAS settings.** Same as the project's physical-range runs: DoseToMedium, flat
elliptical beam cutoff 0.4 cm, energy spread 0.7 (TOPAS relative-spread units), 10⁶
histories per production case, Schneider HU→material table, 10 threads.

**C-5. Bragg position.** Parabolic-interpolated peak of the laterally integrated (±10 mm)
depth dose along the beam axis through the target, in the slice. R80 is also recorded.

## D. Acoustics and CRB

**D-1. Grid.** Native CT in-plane spacing (0.684 mm), with no resampling. The crop is the body
bounding box + 22 mm. PML 20 cells inside the grid.

**D-2. Solver settings.** CFL 0.15 and c_ref = 3400 m/s (as in `config/rider_complete_domain.yaml`).
Fixing c_ref keeps dt identical across all perturbed maps. Attenuation is on, using the
pipeline's attenuation map (power 1.45). Density floor 100 kg/m³ (pipeline).

**D-3. Recording window.** t_end = 1.1 × (farthest candidate distance) / 1300 m/s.
1300 m/s is below the slowest non-lung tissue speed under a 5% × 3σ perturbation of
1540 m/s. It is an **unsourced** margin choice.

**D-4. Noise and sampling.** White noise σ_n = 27 mPa per sample (treatment-room noise,
doi 10.1118/1.4961120, as in `config/rider_honest_physics.yaml`). It is defined at the
project's 3D sampling interval dt_ref = 55.1 ns (CFL 0.15 · 1.25 mm / 3400 m/s). The 2D
dt (30.2 ns) is normalised with dt/dt_ref so that σ_R does not depend on the solver time
step. Only absolute σ_R depends on this.

**D-5. Pulse.** Gaussian energy deposition with 3.7 µs FWHM (doi 10.1088/1361-6560/aa81f8), as
in the pipeline.

## E. Experiment A

**E-1. Literature value for the HU→SoS conversion error.** I tried to find a quantitative
value. The search found relevant work: Webb et al. 2018 IEEE TUFFC,
doi 10.1109/tuffc.2018.2827899, on the HU–velocity relation in skull; Mast 2000 ARLO on
soft-tissue parameter correlations. Every full-text fetch failed (self-signed-certificate
error), so no number could be verified. Following the brief, **only σ ∈ {1, 2, 5}% is
run**, and no literature σ was added.

**E-2. Draws.** e_class ~ N(0, σ) independently per class and per draw. 30 draws per σ. NumPy
`default_rng(20260924)` with one stream for all σ in order 1%, 2%, 5%.

**E-3. Admissible set is fixed across draws.** It depends on HU only, and a SoS perturbation
does not change HU. p_k = argmin over the same admissible set.

**E-4. Distance along the contour.** Circular arc length between the two candidates' contour
positions, in mm.

## F. Added during the run

**F-1. Time window of the Fisher sum. Swept, not chosen.** The first nominal forward showed
that most of the full-window Fisher information comes from late reverberation. At the best
detector, cumulative derivative energy was still rising at t_end (~190 µs), while the
direct arrival is at ~36 µs. This fits waves trapped between near-total-reflecting lung
interfaces, a trap that 2D (no out-of-plane leakage) makes stronger. A full-window CRB
therefore depends on the arbitrary recording length. All results are reported for three
windows:
- `direct+10us`: [0, T_direct + 10 µs]
- `direct+30us`: [0, T_direct + 30 µs]
- `full`: [0, t_end]

T_direct is the straight-ray travel time from the Bragg peak to each detector through the
**nominal** map. The same window is used for every perturbed draw; a 5% speed change moves
arrivals by ~2 µs, which is inside the gate. The gate lengths are **unsourced**.

**F-2. Grid padding.** The crop width is grown to a 7-smooth size (e.g. 487 → 490 columns)
with coupling medium, following the project's measured FFT speedup (CLAUDE.md §4). Runtime
dropped from 110 s to ~19 s per forward. The first nominal run on the unpadded grid was
discarded before any analysis.

**F-3. Extra patients (Experiment A only).** The main case finished Experiment A with time
left, so up to 2 more patients were added. Pre-committed rule: in the Phase A candidate
order (`experiments/multi_patient_placement_foundation.py`), take the first subjects whose
best lesion slice has ≥20 admissible detectors from the in-slice lesion centroid.
- **Amendment before any acoustic run:** skip subjects whose body touches the CT
  field-of-view border on the working slice, because the acoustic domain would be
  truncated with no coupling margin and PML inside tissue. This excluded
  **RIDER-1500037140**, whose arms are cut at both lateral image edges.
- Selected: **RIDER-1332496276** (slice 92, 214 admissible) and **RIDER-1532432635**
  (slice 101, 281 admissible).
- Beam: lateral entry on the tumor's side (the Phase B beam-plan rule), which gave 0° for
  both. Same TOPAS dry-run energy correction as the main case.
- Experiment B (16 angles × 3 TOPAS runs, ~4 h per patient) and the repeat-scan step were
  not run for them.

**F-4. Repeat scan (A6).** Scan 2 = series 8 (16:27:41), rigidly registered to scan 1
(series 4) with a SimpleITK Euler3D transform:
- Mattes MI, fixed-image mask = HU>200 bone inside the body, dilated 3 voxels.
- Multi-resolution 4/2/1, regular-step gradient descent.
- **Why bone-driven:** breathing moves lung, not the rib cage or spine.

Two truth variants:
- `sos_only`: scan-2 SoS inside the overlap of the two body masks, scan-1 SoS elsewhere;
  density and attenuation from scan 1.
- `full_maps`: SoS, density and attenuation all from scan 2.

The source (dose) is the scan-1 TOPAS derivative in both variants. Scan-2 lung mask uses
`lung_mask` on a 3-slice slab with `min_component=2000`, because the default 20000-voxel
threshold is meant for full volumes.

## G. SoS-mismatch bias experiment (`experiments/sos_mismatch_2d.py`, added 2026-10-11)

Run on the main case and the 2 extra patients, beam 0°, with Experiment A's slices,
targets, candidates, primary admissible set (lung-free path + 20 mm entrance exclusion)
and gates. The estimator always uses the nominal map; the signal comes from a true map.

**G-1. Only SoS changes in the true map.** Density and attenuation stay nominal in every
true-map scenario. p0 is also unchanged: it uses nominal density, as in Experiment A.

**G-2. Scenarios.**
- **R1:** 30 draws, seed 20261011. Each draw has independent factors (1 + e) with
  e ~ N(0, σ) per class:
  - soft tissue: σ = 3.6 % (SOS_UNCERTAINTY_SOURCES.md, type c)
  - fat: σ = 3.6 %, set equal to soft tissue. **Unsourced:** no fat spread was found.
  - cortical bone: σ = 6 %
  - trabecular bone: σ = 6 %, independent of cortical (classes split by pipeline label)
- **S1:** every fat voxel set to 1445 m/s (nominal map value 1540).
- **S2:** all bone (cortical + trabecular, one shared offset) × 0.81.
- **S3:** all bone × 0.72.

**G-3. Lung stays nominal in R1 (limitation).** There is no sourced lung σ
(SOS_UNCERTAINTY_SOURCES.md). The primary admissible paths contain no lung by
construction, but lung can still affect the full window through reverberation and
multipath. Air and coupling medium also stay nominal.

**G-4. p0(E0) comes from a new TOPAS run.** One run at E0 (Experiment A's corrected
energy). It is not the mean of the E0 ± 1 MeV doses. The same E0 dose is both the truth
source and the E0 template, so this experiment isolates the SoS-mismatch bias. It
contains no source-shape or Monte Carlo bias between truth and template. R_true is
the Bragg position of that dose, measured with the Experiment A axis-profile method.

**G-5. Nonlinear estimator.** `src/metric/rider_path_composition.estimate_continuous_range`
is used unchanged:
- 5 nominal-map templates at E0 − 2, E0 − 1, E0, E0 + 1, E0 + 2 MeV. E0 ± 1 are the
  cached Experiment A doses; the other three are new 1M-history runs with new seeds.
- Template range coordinates = measured Bragg positions relative to R_true.
- Default `extrapolation_margin_mm = 0`, initial range 0, `max_iterations = 20`.
  20 iterations rather than the default 8, so large biases can converge.
- Saturated trials are counted and excluded (CLAUDE.md §6).
- Noise: 400 trials per (scenario, detector, window). This is the project's usual
  Monte Carlo count (`config/rider_physical_range.yaml`). The user did not specify it.
- Noise level: white, σ_n · sqrt(dt_ref/dt) per k-Wave sample. That makes the trial
  std directly comparable with the Experiment A CRB normalisation (D-4).
- Each window is applied by truncating the traces at the window end.

**G-6. Detectors for the nonlinear check.** For each window, the best, median and worst
admissible detector by nominal CRB, de-duplicated. The rest is filled with random
admissible detectors (seed 20261012) up to 10.

**G-7. Path index.** The index is computed as a sum along the straight Bragg→detector
path, using per-voxel nominal speed (sum of dc/c² · ds). This equals Σ dc_class ·
L_class / c_class² wherever c is constant within a class: soft tissue and fat are 1540
everywhere. Bone speed varies per voxel (Pichardo density model), so per-voxel values
are used there instead of a class mean.
- R1 main test: RMS of the linear bias over the 30 draws vs I_R1 = sqrt(Σ (σ_class ·
  T_class)²), with T_class = Σ_class ds/c.
- R1 secondary test: per draw, signed bias vs I_draw = Σ e_class · T_class.
- S1–S3: the plain-sum index. Every offset in a scenario has the same sign, so Spearman
  uses |I| vs |bias|.

**G-8. Linear-estimator std.** The std is the noise-only CRB for the same window from
Experiment A (`expA/nominal.npz`), and RMSE = sqrt(bias² + CRB²). For R1, the bias in
the RMSE is the RMS over draws; per-draw regrets are also reported.

**G-9. Linear vs nonlinear disagreement.** A pair disagrees if |b_nl − b_lin| > 0.2·|b_lin|.
The nonlinear bias is the mean over unsaturated trials. Its standard error,
std/sqrt(n), is reported alongside, because a relative difference can exceed 20 %
from noise alone when |b_lin| is small.

## H. SoS-mismatch v2 (`experiments/sos_mismatch_2d_v2.py`, added 2026-10-11)

Same patients, scenarios (G-2), windows, admissible detectors and lung limitation (G-3)
as section G. src/ is unchanged.

**H-1. Wider templates.** Four new 1M-history TOPAS runs per patient at E0 − 8, E0 − 4,
E0 + 4, E0 + 8 MeV (seeds 500000 + 10·patient index + k), forwarded on the nominal map.
With the existing E0, E0 ± 1, E0 ± 2 that gives 9 templates. Range coordinates are the
measured Bragg positions relative to R_true, as in G-5.

**H-2. The interpolant changes with the template count (user decision: run as is).** With
5 templates `_local_range_indices` uses one 4th-degree polynomial through all of them;
with 9 it uses the 3 templates nearest the current estimate (local quadratic). v2 bias
therefore differs from v1 in both span and interpolant. Two checks separate them:
- Interpolant check: for pairs whose v1 linear bias is inside the v1 span, the noise-free
  estimate is also run with the v1 5-template set and compared.
- Leave-one-out: E0 ± 1, ± 2, ± 4 MeV templates are dropped in turn, used as the truth
  signal on the nominal map, and estimated from the remaining 8.

**H-3. Reference bias.** One noise-free solve per (detector, scenario, window), initial
range 0 (= truth), `max_iterations = 400` (v1: 20). A first run with 40 left some solves
creeping slowly across segments of the piecewise interpolant: re-solved with 400, 25 of
them moved by > 0.1 mm and 7 by > 1 mm, some onto a span edge; 400 and 2000 iterations
agreed for the 7. Solves that still stop at 400 are counted and re-solved with 2000, and
the largest change is reported. The misfit along range can have several local minima
(the iterate starts at 0 and the estimator is local); the reference bias is the value
the estimator returns, not the global minimum. Std = noise-only CRB (G-8), supported by the v1 nominal-control std/CRB of
0.85–1.06 at unsaturated detectors.

**H-4. Saturation (user decisions).**
- A saturated solve keeps |bias| = the span edge it hit. That value is a lower bound.
- R1 RMS uses all 30 draws, saturated draws at the edge; the RMS is then a lower bound,
  and the saturated-draw count per detector is reported.
- CRB-best is chosen over all admissible detectors. If it saturated, its RMSE and the
  regret are reported as lower bounds and flagged.
- RMSE-best is chosen over unsaturated detectors only. For R1 RMS, "unsaturated" means
  no saturated draw. The number of excluded detectors whose lower-bound RMSE is below
  the chosen best is reported, because their true rank is unknown.

**H-5. Spearman with saturated detectors.** Not set by the task. Reported both ways:
- S1–S3 and the R1 per-draw test: main value excludes saturated solves; a second value
  for S1–S3 includes them at the span edge.
- R1 main: all detectors (RMS as in H-4), plus the subset with no saturated draw.
Per patient only; nothing is pooled.

**H-6. Bent-ray index.** scikit-fmm `travel_time` (order 2) on the 2D slice grid, from a
zero contour of radius 1 px around the Bragg point (R_true), on the nominal map and on each
true map. dT(p) = T_true − T_nom at the detector pixel. The grid includes the coupling
medium (1500 m/s) outside the body, so a first arrival may run partly outside the body.
Lung, air and density do not enter dT except through their nominal speed.
- R1 main: RMS bias vs RMS dT over the 30 draws.
- R1 secondary: per draw, signed bias vs signed dT.
- S1–S3: |bias| vs |dT|.
The straight-ray indices of G-7 are recomputed against the same reference bias.

**H-7. Template validity rule (added after the first v2 run; user decision: drop bad templates).**
The range coordinate of a template is its dose Bragg-peak position, but the estimator sees
p0 ∝ dose × density. Where the Bragg peak falls in lung, the dose peak moves while p0 does
not. Found on RIDER-1532432635 E0 + 8 MeV: lung starts about 9 mm past R_true on the beam
axis, so the dose peak is at +12.60 mm and p0 peaks at +4.61 mm, at the same place as
E0 + 4 MeV. RIDER-1332496276 E0 − 8 MeV is the same case: Bragg peak at a lung boundary,
coordinate −9.50 mm, p0 peak −4.36 mm (E0 − 4 MeV: −4.35 mm).
- Rule: walking outward from E0 on each side, a template is dropped if
  |p0 axis peak − range coordinate| > 2 mm, together with every template further out on
  that side. p0 peak uses the same axis-profile method as the Bragg coordinate.
- Threshold: the two cases above miss by 5.1 and 8.0 mm. Every other template is within
  1.04 mm; the largest, RIDER-1332496276 E0 + 8 MeV, has its Bragg region in fat
  (860–920 kg/m³), not lung, and its p0 peak still moves outward. A 1 mm threshold
  would have dropped it as well.
- Result: RIDER-1532432635 keeps 8 templates (span −10.46 to +5.42 mm); RIDER-1332496276
  keeps 8 (span −4.90 to +9.71 mm); the main case keeps all 9.
- Leave-one-out is run only for interior kept templates.

## I. SoS-mismatch v3: fixed lung / FREE_AIR map (`experiments/sos_mismatch_2d_v3.py`, added 2026-10-13)

**I-1. The mismatch.** `src/data/rider_loader.lung_mask` keeps body voxels with HU < −400 in
connected components > 20 000 voxels. `src/maps/rider_acoustic.rider_material_labels` then
labels every other body voxel with HU ≤ −250 as FREE_AIR (1.14 kg/m³, 353 m/s). Voxels with
−400 ≤ HU ≤ −250, and HU < −400 in small components, therefore became internal gas.
src/ is not changed; the fix lives in `experiments/rider_acoustic_fixed.py`.

**I-2. Fixed rule (user decisions).** For body voxels that are not bone, not in the lung mask,
and have HU ≤ −250:
- HU ≤ −900 (`AIR_HU_MAX`): FREE_AIR, unchanged (real internal gas).
- Within 1.5 mm of the body boundary (Euclidean distance transform of the body mask): skin/air
  partial volume → SOFT_TISSUE with the nominal soft-tissue speed and density from
  `config/physical_constants.yaml` (1540 m/s, 1050 kg/m³), not HU-derived density. 1.5 mm is
  the same skin partial-volume width that the admissibility check skips.
- Otherwise: LUNG_PARENCHYMA (density from HU, src lung speed model, lung attenuation).
Classes for R1/S1–S3 follow the Experiment A rule on the new labels: the skin-edge voxels fall
in the soft-tissue class (HU below the fat band) and are perturbed in R1; the new lung voxels
are in the air/lung class and stay nominal in R1 (G-3).

**I-3. What is recomputed.** TOPAS doses are reused. p0 is rebuilt with the fixed density, so
all 9 nominal template forwards and all 33 true-map forwards are rerun per patient. The
derivative g is the finite difference of the new E0 ± 1 MeV forwards, and the CRB is
accumulated from g as in `sos_beamangle_2d.crb_mm`, gated at the straight-ray direct time from
the Experiment A Bragg midpoint on the fixed map. On the v2 map this function reproduces the
cached Experiment A CRB to ≤ 3·10⁻⁵ relative. The linear bias (used to select the interpolant-
check pairs), the straight-ray indices and the eikonal indices are recomputed on the fixed map.
The template drop rule (H-7) is re-applied with the new p0. Admissible sets depend only on HU
and are unchanged.

**I-4. Extra negative template for RIDER-1332496276 (added 2026-10-13, user request).** With E0 − 8
MeV dropped (H-7), the negative edge was E0 − 4 MeV (−4.90 mm). Procedure, in the order run:
- 30k-history TOPAS pre-checks (seeds 600000, 600001) at E0 − 5 and E0 − 6 MeV on the fixed map:
  both passed the 2 mm rule (|p0 peak − coord| 0.29 and 1.07 mm).
- User rule: production run (1M histories) at the lowest passing energy, falling back if it fails.
  E0 − 6 MeV (75.32 MeV, seed 600010) failed at 1M histories: coordinate −7.42 mm, p0 peak
  −5.16 mm (2.26 mm). The pre-check was too noisy to decide this. It stays in the template list
  and is reported as dropped.
- E0 − 5 MeV (76.32 MeV, seed 600011), 1M histories: coordinate −5.88 mm, p0 peak −5.01 mm
  (0.87 mm), kept. New negative edge −5.88 mm.
- Along the beam axis the tissue below R_true is soft tissue to about −6 mm, then fat/lung-band
  voxels. Over E0 − 4 … E0 − 8 MeV the p0 axis peak stays between −4.35 and −5.16 mm.
Implemented as `EXTRA_TEMPLATES` in `experiments/sos_mismatch_2d_v3.py` (inserted into the v2 template
order for this patient only); the analysis for this patient was rerun in full.
