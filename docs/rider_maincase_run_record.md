# RIDER-1346917136 — first end-to-end matched baseline (run record)

**Scope.** First patient-specific TOPAS→p0→k-Wave→matched-TR baseline on real
RIDER-1346917136 anatomy. **This is NOT a clinical treatment plan and NOT clinical
validation.** The CT and the neoplasm/tumor **target** segmentation are real patient data;
the proton pencil beam is a **simulated field**; **TOPAS is the simulation ground truth**.
The SEG is a neoplasm/tumor target segmentation, never a clinical GTV.

## Provenance (recorded before any run)

| item | value |
|---|---|
| git commit (prep complete) | `26599f6` (branch `claude/bold-haibt-4eb426`) |
| config | `config/rider_case.yaml` |
| subject | RIDER-1346917136 (real anatomy) |
| study | 09-20-2006-NA-NA-29998 (acq 162029) |
| primary CT series UID | `1.3.6.1.4.1.14519.5.2.1.226788822725792010003548618364668026499` |
| CT kernel / thickness | STANDARD / native 1.25 mm; 285×512×512; px 0.68359 mm; FoR `…950675` |
| tumor SEG series UID | `1.3.6.1.4.1.14519.5.2.1.194364462279724325750342387014479045656` |
| SEG references CT UID | `…026499` (ReferencedSeriesSequence); 46 frames; SegmentedPropertyType=neoplasm |
| SEG FrameOfReferenceUID | `…293861` — **differs** from CT FoR; SEG mapped by referenced-UID + per-frame IPP |
| array order | `[z, y, x]` (slice, row, col); coord tuples `(i=x/col, j=y/row, k=z/slice)` |
| affine (axial FFS) | `x = -169.3 + i·0.68359 ; y = -168.8 + j·0.68359 ; z = zs[k]` (LPS mm) |
| CT origin (LPS) | (-169.3, -168.8, -335.0) mm |
| resolved crop (LPS mm) | x[-161.8,-16.9] y[-51.2,69.8] z[-231.2,-95.0]; extent 145×121×136 mm; shape [z,y,x]=(110,178,213) |
| tumor centroid (LPS) | (-70.9, 7.6, -160.0) mm; full-CT voxel (i,j,k)=(143.9, 258.0, 140.0) |
| TOPAS translation | TransX/Y/Z = (76.3, -1.7, 2.5) mm (tumor→isocentre; `voxel_to_topas_iec_mm`) |
| p0 convention | p0 = Γ·ρ·D, Γ_tissue = 0.20 (DEFAULT_GAMMA_TISSUE) |

TOPAS transform sign check: patient-100's validated `TransZ = -55.5 mm` equals
`-(k-cz)·sz` exactly for its tumor slice, confirming the translation formula's signs; the
beam side (gantry 90 vs 270) is confirmed empirically in Phase A.

## External medium vs internal anatomical air (explicit)

The acoustic domain contains THREE distinct low-to-high-impedance media that must never be
conflated:

1. **External acoustic coupling medium — SIMULATION CONSTRUCT, NOT anatomy.**
   Everything OUTSIDE the body mask is set to **water/gel coupling: c = 1500 m/s, ρ = 1000
   kg/m³, α = 0**. A contact ultrasound probe couples through gel/water, not air; the CT's
   exterior air (HU ≈ −1000) would be non-physical for acoustic coupling and is deliberately
   REPLACED. This medium is labelled `simulation_coupling_medium` — it is **not** real
   patient anatomy and is never reported as such. Sensors sit on the skin within this layer.

2. **Internal anatomical air/gas — REAL ANATOMY.**
   Air INSIDE the body mask (tracheal/bronchial lumen, gas pockets; CT HU ≤ −900) is real
   anatomy, mapped to free-air acoustic values (c = 343 m/s, ρ = 1.2 kg/m³ in the production
   map; 20 °C). p0 = 0 there (negligible dose). Distinct from the coupling medium above and
   from lung parenchyma below.

3. **Aerated lung parenchyma — REAL ANATOMY, proxy/heuristic acoustics.**
   Lung (CT −900 < HU ≤ −250) is an air+tissue foam, NOT free air: c ≈ 650 m/s placeholder
   (proxy/heuristic; primaries unavailable). Real anatomy, uncertain acoustic value.

The body mask (per-slice 2D largest-CC + hole-fill) is the boundary: outside → coupling
(construct); inside → CT-derived anatomy (soft tissue / lung / bone / internal air).

## Phase results

### Phase A — TOPAS coordinate dry run (PASS)
Low-stats (40k histories, 88 MeV, gantry 90, ~64 s). Dose binary [Z,Y,X], DoseToMedium in
Gy; header confirms X(512×0.684mm)/Y(512×0.684mm)/Z(285×1.25mm); 3 steps / 1.7e-10 MeV
unscored (Geant4 parallel-world edge case, negligible). Verified:
- **beam enters from the RIGHT** chest wall (dose entry at x=-169.3 mm, travels +x) ✓
- **passes through the target** (transverse-integrated depth-dose peak at x=-72.2 mm; tumor x=-70.9 mm) ✓
- **z-order ascending** — TOPAS matches the loader, no flip ✓
- scorer axis order [Z,Y,X] confirmed; DICOM↔IEC translation signs (76.3,-1.7,2.5) correct ✓
- dose max LPS (-72.2, 6.9, -158.8) is **2.0 mm** from the SEG centroid at 88 MeV (pre-search).
Figure: results/rider_phaseA_dryrun.png.

### Phase B — energy search (PASS)
40k-history runs, transverse-integrated depth-dose along the beam axis (x), ±15-voxel
window about the tumor centroid; coarse 84–94 MeV → refine 0.5 → refine 0.25 MeV. Clean
monotonic energy→Bragg-depth: 88→-72.28, 89→-71.04, 89.25→-70.81, 90→-69.83 mm.
**Selected 89.25 MeV** — Bragg x=-70.81 mm vs centroid -70.86 mm → **beam-axis error 0.05 mm
(0.07 native voxel)**. 3D dose max and beam-axis depth-dose max both reported per energy
(phase_b_result.json). Single validation pencil; no coverage optimization.

### Phase C — final TOPAS dose (PASS)
89.25 MeV, **1,000,000 histories**, 12 threads, ~5.2 min; DoseToMedium in Gy; native voxel
spacing (0.6836, 0.6836, 1.25) mm.
- 3D dose max LPS (-70.2, 8.3, -160.0); max = 1.097e-2 Gy.
- beam-axis Bragg x = -70.86 mm; target centroid x = -70.86 mm → **beam-axis range error 0.00 mm**.
- distal 80% falloff x = -68.81 mm; longitudinal FWHM **9.6 mm**; transverse FWHM **7.5 × 7.5 mm**.
- **Bragg within one native voxel of target: True** ✓

### Phase D — p0 = Γ·ρ·D (PASS)
Crop [z,y,x]=(110,178,213); Γ=0.20. **Units verified**: D[max]=1.097e-2 Gy × ρ=1024 kg/m³ ×
0.20 = **2.246 Pa** (Gy·kg/m³ = J/m³ = Pa). p0 forced to 0 outside body. p0 argmax LPS
(-70.2, 8.3, -160.0). Voxelwise provenance (real/literature/proxy/heuristic) per branch in
config/acoustic_evidence.yaml + the external-medium section above. Figure:
results/rider_phaseD_p0.png.

### Phase E — first 3D k-Wave forward (matched, impulsive p0, no noise, attenuation OFF)
Crop resampled to **1.25 mm isotropic** → grid [z,y,x]=(110,97,116) = 1.24 Mvox; CFL 0.3,
PML 10; Nt=624, sim 97.5 µs; runtime ~30 s, peak RSS ~140 MB. Fixed, NON-optimized baseline
sensors on the accessible right chest-wall **arc** (150°, ±45 mm z-band): **90 sensors, 3237
rib-shadowed sites dropped**. All sensor signals arrive; traces are clean bipolar pulses (no NaN).
- **Numerical-stability construct (documented):** well-aerated lung voxels below −900 HU are
  classified FREE AIR (ρ=1.2 kg/m³) by the production map; scattered through the lung they give
  a ~20000× impedance contrast that diverges the pseudospectral forward (verified NaN/2e27). A
  **100 kg/m³ density floor** (260,789 voxels) bounds it — stable, and more physical for aerated
  foam than 1.2. Forward and TR use the SAME floored maps → matched. True free-air realism
  (ρ=1.2, sharp interfaces, CFL≤0.05) is deferred ("do not combine all realism factors at once").

### Phase F — matched Time Reversal recovery (result: machinery validated; range aperture-limited)
Ground truth = TOPAS Bragg (iso-voxel (57,47,72.7)). Distal beam-axis ROI [0.55,1.15] of the
PLANNED entry→centroid axis (a design prior, no GT used) isolates the Bragg refocus from the
near-aperture entrance-dose refocus.

| aperture | beam-axis range err | 3D err | note |
|---|---|---|---|
| realistic chest-wall arc (90 sensors) — raw global argmax | 65.9 mm | — | latches on entrance dose (near aperture) |
| realistic chest-wall arc — distal-ROI | **24.7 mm** | 24.8 mm | transverse (k,j) ~2.5 mm good; **range poor** |
| idealized surrounding shell (300 sensors, non-physical) | **0.92 mm** | 0.92 mm | **machinery VALIDATED** ≤ 1 native voxel |

**Interpretation.** The full pipeline (TOPAS→p0→k-Wave forward→matched TR) is **correct**: with
adequate angular coverage the matched TR recovers the TOPAS Bragg peak to **0.92 mm** beam-axis
(within one native voxel — gate met). With the **realistic one-sided, rib-shadowed chest-wall
aperture**, transverse localization stays excellent (~2.5 mm) but **beam-axis RANGE localization
is poor (~24.7 mm)** — a genuine physics limitation, not a bug: (1) the proton **entrance dose is
co-located with the chest-wall sensors** and, being extended and near the aperture, dominates the
TR reconstruction; (2) a one-sided aperture cannot resolve depth. The Bragg refocus exists but is
~30× weaker than the entrance refocus.

**Gate.** Machinery gate (adequate aperture) **PASS (0.92 mm)**. The realistic-accessible-aperture
range gate is **not met (24.7 mm)** by raw matched amplitude-TR — this is the quantified motivation
for the project's next (deferred) steps: probe-placement optimization, wider/multi-view accessible
apertures, and TOF / dose-gradient range estimators rather than raw amplitude argmax. No
sub-millimetre claims are made on a 1.25 mm grid. Figures: results/rider_phaseEF_tr.png.
Metrics: results/rider_baseline_metrics.json.

## Summary
The first end-to-end patient-specific matched baseline is COMPLETE and the pipeline is validated:
real RIDER-1346917136 anatomy + real neoplasm target SEG (not a GTV) + a transparent simulated
89.25 MeV right-lateral pencil beam; TOPAS Bragg placed at the SEG centroid to 0.00 mm; p0=Γ·ρ·D
(units verified); matched 3D k-Wave forward + Time Reversal recover the Bragg ground truth to
0.92 mm beam-axis with adequate coverage. The realistic one-sided chest-wall aperture limits range
recovery to ~24.7 mm — the honest, quantified motivation for probe optimization and range-estimator
work (not started here). Not a clinical plan or clinical validation.
