# Inventory (Step 0) — SoS-robustness / beam-angle experiments

Written 2026-09-24 before any experiment ran. Worktree branch
`claude/ionoacoustic-range-verification-146b7c`, fast-forwarded to
`feat/multi-patient-placement-foundation` (22043e4) so that the newest placement
work is available. No commits were created by that step.

## Existing pipeline components (reused, not rewritten)

| Component | Where | Used here? |
|---|---|---|
| RIDER loader (CT, SEG→CT mapping, body/lung masks) | `src/data/rider_loader.py` | yes |
| HU → density / SoS / attenuation (legacy branch map) | `src/maps/hu_to_acoustic.py` | HU boundaries only |
| Anatomy-aware RIDER acoustic maps + attenuation map (current nominal) | `src/maps/rider_acoustic.py`, `config/rider_acoustic_scenarios.yaml` | **yes (nominal SoS map)** |
| Solver density floor (100 kg/m³) | `src/maps/rider_acoustic.regularize_density_for_solver` | yes |
| p0 = Γ·ρ·D | `src/pipeline/rider_baseline.build_p0` | yes |
| TOPAS control template (TsDicomPatient, DoseToMedium) | `experiments/rider_physical_range_templates.py` | yes (extended with an axial gantry group) |
| TOPAS beam-plan seed (RSP proxy, Bragg–Kleeman energy) | `scratchpad/rider_placement_topas_v1/compute_beam_plan.py` | yes (same formulas) |
| k-Wave 3D forward wrapper | `src/pipeline/rider_uncertainty.run_kwave_forward_3d` | 2D sibling added: `run_kwave_forward_2d` |
| Finite proton pulse (Gaussian 3.7 µs) | `src/source/temporal_pulse.py` | yes |
| Absolute noise floor 27 mPa | `config/rider_honest_physics.yaml` | yes |
| Waveform Fisher / CRB | Phase A/B: `experiments/multi_patient_placement_foundation.py`, `experiments/placement_nuisance_foundation.py` (Jacobian → Fisher → beam-axis projection); physical-range CRB in `experiments/rider_physical_range_templates.py` | same construction (Fisher = Σ J²/σ²), with J = ∂s/∂R from TOPAS energy pairs |
| Old TOF-only CRB (`src/metric/fisher_crb.py`) | deleted in bfe570f | not used (superseded by the waveform CRB) |

Existing placement model: the newest optimiser (Phase B + `scratchpad/final_slide_probe_placement.py`)
scores **N = 2 probe pairs** in 3D with a position Jacobian from a Gaussian test source.
This task asks for positions along a 2D skin contour and a distance |p_k − p_0| along it,
which is defined for a **single detector**, so the single-detector range CRB is used
(see ASSUMPTIONS.md A-1).

## Data: RIDER Lung CT

`Dataset/RIDER-LungCT/manifest-1719341001457/` (from `metadata.csv`):

- **32 subjects**; 561 CT series, 375 SEG series; **0 RTSTRUCT, 0 REG**.
- **Repeat scans: yes.** RIDER is a same-day “coffee-break” test–retest set. For the main
  subject RIDER-1346917136, study 09-20-2006 contains two acquisitions:
  16:20:29 (series 4, STANDARD 1.25 mm, FoR …89950675) and 16:27:41 (series 8, STANDARD
  1.25 mm, FoR …32166802). The FoRs differ, so the two scans need registration. Each
  acquisition also has 2.5 mm and 5 mm reconstructions and LUNG-kernel versions.
- **Voxel size (main CT):** 0.684 × 0.684 mm in-plane, 1.25 mm slices, 285 × 512 × 512.
- **Annotations:** tumor SEG series with `SegmentedPropertyType = neoplasm` (363 of 375
  SEGs; label text is generically “lung”). They are nodule contours, **not clinical GTVs**.
  Main subject: `4.000000-Tumor Segmentation-45656`, 46 frames, ≈57 mm lesion, right lung
  near the lateral chest wall.

## Smoke tests (2026-09-24)

| Tool | Result |
|---|---|
| TOPAS (OpenTOPAS 4.2.p3 via `/Users/y.aykut/shellScripts/topas`) | **runs.** 30k histories on the RIDER CT: 62 s (incl. DICOM load). |
| k-Wave C++ (k-wave-python 0.6.2, `kspaceFirstOrder-OMP`) | **failed first:** Homebrew `hdf5` is no longer installed (`libhdf5.320.dylib` missing). **Fixed without touching the system:** symlinked h5py’s bundled `libhdf5.320` into `scratchpad/sos_beamangle_v1/hdf5_shim/` and pointed `DYLD_LIBRARY_PATH` at it. 2D run then OK (0.8 s, 128² grid); `tests/test_kwave_forward_2d.py` passes. Note: `DYLD_*` is stripped by `/bin/sh` shebangs, so use `python -m pytest`, not the `pytest` script. The previous 3D k-Wave runs need the same shim until `brew install hdf5@1.14` (or equivalent) is restored. |
| Axial-plane beam convention | The repo had only verified gantry 90/270 (`RotY`, which sweeps the coronal plane). Added an `AxialG` group with `RotZ = φ` above `IEC_G` (`RotY = 90`). Dry runs: φ=0 → beam travels +column (patient R→L), peak at column 144 vs target 143.9 (reproduces the verified right-lateral beam); φ=90 → enters posteriorly and travels −row. So in (row, col) the travel direction is (−sin φ, cos φ). |

TOPAS worked, so **no analytic depth-dose fallback was needed**.

## Target (found during setup, see ASSUMPTIONS.md A-3)

On the SEG-centroid slice (k=140) every straight path from the centroid to the skin
crosses ≥6 mm of aerated lung (−650 to −840 HU). No detector was admissible there.
The lesion touches the chest wall only on slices 126–137. Target = in-slice lesion
centroid on **slice k=130** (LPS −73.7, 2.3, −172.5 mm; HU 14), which has the most
admissible detectors (48). The TOPAS patient translation was rederived for this target
(79.06, 3.55, 15.00 mm; the formula reproduces the verified main-case translation to
0.3 mm), and a dry run confirmed that the beam passes 0.05 mm from the target.
