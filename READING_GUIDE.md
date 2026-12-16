# Reading guide — where to start in this codebase

**One-line project.** Find where a proton beam stops (its *range* / Bragg peak) inside a
real lung CT by listening to the faint thermoacoustic "thump" with a few probes on the
chest, while the tissue's acoustic properties are uncertain — and (a later phase) decide
where to place those probes.

Read top to bottom. Each step builds on the previous one.

---

## 1. The goal (5 minutes)
- `ionoacoustic_project_plan.md` — original plan and vocabulary.

## 2. The forward pipeline — how one proton run becomes probe signals
Follow the data:
1. `src/data/rider_loader.py` — load the RIDER patient CT + tumor segmentation.
2. `src/dose/topas_patient.py` — take the TOPAS proton dose, clean it, turn it into the
   acoustic source `p0 = Γ·ρ·D`.
3. `src/maps/hu_to_acoustic.py` + `src/maps/rider_acoustic.py` — turn CT numbers (HU) into
   (density, sound speed, attenuation) maps. `rider_acoustic.py` also holds the tissue
   "scenarios" (the uncertainty variations).
4. `src/pipeline/rider_baseline.py` — glue: dose → p0 → maps → sensor array.
5. `src/pipeline/rider_uncertainty.py` — runs the 3D k-Wave forward simulation and the
   time-reversal reconstruction.

## 3. The estimator — how we infer range from the recorded signals
- `src/source/temporal_pulse.py` — the finite proton pulse (blurs the signal like a real
  accelerator does).
- `src/metric/rider_range_estimators.py` — waveform / time-of-flight range estimators.
- `src/metric/rider_phase_a1.py` — the current bounded-multistart estimator with proper
  confidence intervals.
- `src/metric/rider_path_composition.py` — which tissues each probe's signal crosses.

## 4. The experiments — one script = one result. Read newest first.
| Script | Run record (docs/) | What it shows |
|---|---|---|
| `experiments/rider_phase_a1.py` | `rider_phase_a1_run_record.md` | **CURRENT.** Estimator under a real noise floor; hits the bias/coverage wall |
| `experiments/rider_honest_physics.py` | `rider_honest_physics_run_record.md` | finite pulse + 6-parameter uncertainty + absolute noise |
| `experiments/rider_physical_range_templates.py` | `rider_physical_range_run_record.md` | the "real physics" range templates (fixed the inverse crime) |
| `experiments/rider_maincase_baseline.py` | `rider_maincase_run_record.md` | first end-to-end baseline (the only committed one) |

## 5. The knobs and cited numbers
- `config/rider_phase_a1.yaml`, `config/rider_honest_physics.yaml` — current frozen settings.
- `config/rider_acoustic_scenarios.yaml`, `config/acoustic_evidence.yaml` — tissue values and
  their literature sources.

---

## Current status in one paragraph
The pipeline is honest end-to-end: physical TOPAS-energy range templates, a finite proton
pulse, a calibrated absolute noise floor, and a 6-parameter tissue-uncertainty model. The
range estimator is clinically accurate (well inside 1.5 mm) but **bias-limited by physical-
template interpolation** (~0.02 mm). That bias is clinically negligible; it only breaks the
statistical *interval coverage* once you average many pulses, which is why the joint
bone/lung inversion (A1.5) and the full 6-parameter inversion (A1.6) were paused. Probe-
placement **optimization** (Phase B) has not started — so far we compare 4 hand-designed
placements (clustered / spread / diverse-path / out-of-plane), not an optimized layout.

---

## CURRENT vs LEGACY (so you know what to skip)

**CURRENT — the RIDER 3D case.** Everything in sections 2–5 above.

**REMOVED (2026-07-17) — the old 2D water-phantom scaffold** (Stages 1–3, built before the
RIDER case). Deleted from the working tree to keep the codebase readable; recover from git
history if ever needed:
- experiments: `slice_before_after.py`, `slice1d_mapping_uncertainty.py`,
  `slice2_bone_degradation.py`, `slice3_crb_vs_noise.py`, `slice3_time_reversal.py`,
  `bone_mapping_sensitivity.py`
- src: `optimize/`, `metric/localization_metric.py`, `metric/tof_localization.py`,
  `metric/fisher_crb.py`, `metric/heterogeneous_degradation.py`, `recon/mapping_uncertainty.py`

**SHARED — do not delete.** Used *transitively* by the RIDER baseline's time-reversal path,
even though they started as 2D-analytical helpers:
- `src/recon/time_reversal.py`, `src/forward/jwave_forward.py`,
  `src/source/p0_thermoacoustic.py`, `src/dose/bragg_analytical.py`

**LEGACY figures.** `report_figures/` is the old patient-100 (100_HM10395) demo, not RIDER.

**SUPERSEDED run records** — moved to `docs/archive/` (valid as history, not the current story):
`rider_joint_nuisance_run_record.md`, `rider_attenuation_full_3d_run_record.md`,
`rider_path_composition_run_record.md`, `rider_path_composition_unblocked_run_record.md`,
`rider_acoustic_uncertainty_run_record.md`.
