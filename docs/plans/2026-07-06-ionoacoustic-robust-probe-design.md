# Ionoacoustic Robust Probe-Placement — Expanded Design & Sequencing

**Owner:** Yusuf Aykut · **Context:** ~3–4 week simulation project, Özyeğin (Prof. Burçin Ünlü)
**Date:** 2026-07-06
**Relationship to prior doc:** This refines the *sequencing and decomposition* of
`ionoacoustic_project_plan.md`. The physics, tech stack, repo structure, pitfalls, and validation
anchors in that file still hold. This document supersedes only its stage *ordering* and its
placement of the robustness work.

---

## 1. The four decisions that shape this plan

1. **Robustness belongs to Section 1.** Robustness to CT→acoustic *mapping uncertainty* is a
   property of the localization pipeline, established *before* probe optimization — not fused into
   the optimizer as in the original Stage 5.
2. **Hybrid vertical slice.** Validate the engine once (hard gate), build a minimal end-to-end loop
   fast to prove the machine, then deepen one layer at a time. Depth only after the loop is proven.
3. **j-wave primary + one k-Wave cross-check.** Build the pipeline on j-wave (differentiable,
   PINN-ready, no later port), but cross-validate the homogeneous forward against k-Wave once at the
   sub-mm gate, then drop k-Wave.
4. **Phantom-first.** Build and validate on a numerical phantom; real CT + segmentation +
   matRad/TOPAS enter together as a realism upgrade once the method works.

---

## 2. Re-mapped structure (two sections)

**Section 1 — Robust localization pipeline** *(validated reproduction + robustness contribution)*
- **1a** Acoustic engine + homogeneous validation *(old Stage 1)* — the trust anchor.
- **1b** Two-map conversion + heterogeneous forward *(old Stage 2)* — reproduce Jones degradation.
- **1c** Reconstruction + localization metric + CRB *(old Stage 3)*.
- **1d** Uncertainty model + robustness **characterization** *(uncertainty half of old Stage 5,
  pulled forward)* — degradation vs mapping uncertainty for a **fixed** probe config.

**Section 2 — Robust probe-placement optimization** *(the design contribution)*
- **2a** Parameterize probe positions on the accessible surface *(old Stage 4)*.
- **2b** Optimize the robust metric over positions *(old Stage 4 + optimization half of old Stage 5)*.
- **2c** Headline plot: robust-optimized vs naive under perturbation.

**Why the two sections don't overlap:** a robust *estimator* still has a Cramér–Rao floor set by
measurement *geometry*. Section 1 makes you reach the floor and quantify it; Section 2 lowers the
floor by moving probes.

---

## 3. Data flow (what actually enters the solver)

The CT is **never fed directly to k-Wave/j-wave**. It is the shared input to two separate solvers:

```
                    ┌─ HU→(ρ, stopping power) ─→ DOSE engine ──→ D(x)  ┐
   CT (HU) ─────────┤                                                   ├─→ p0 = Γ·ρ·D ─→ ACOUSTIC solver
                    └─ HU→(ρ, c, α) voxel-wise ─→ acoustic property grids ┘
```

- Dose and acoustics share only the CT-derived density ρ.
- The acoustic forward needs **no segmentation** — a continuous voxel-wise `HU→(ρ,c,α)` map is the
  translation (as in Yu 2019 / Kim 2023).
- Segmentation is needed only for: target/tumor location, the accessible probe surface, and cleanly
  labeling bone/air for the uncertainty axis.
- `TotalSegmentator` segments *anatomy*, not tumors. Real-anatomy phase = pre-segmented-tumor
  dataset (RTSTRUCT/GTV) **+** TotalSegmentator for surrounding bone/air/organs.
- Dose engine progression: analytical Bortfeld (method dev) → `matRad` pencil-beam on real CT
  (light, native CT+RTSTRUCT import) → TOPAS Monte Carlo only if a claim needs MC-grade accuracy.

---

## 4. The first vertical slice (start here)

**Goal:** an end-to-end script — *2D phantom + probe positions → one scalar localization error* —
plus a crude search proving that **moving probes changes that scalar**. Toy phantom. No TOPAS, no
3D, no j-wave gradients, no map-mismatch.

| # | Step | Module (plan §3) | Done when |
|---|------|------------------|-----------|
| 1 | Env + scaffold. j-wave primary; keep k-Wave for one cross-check. `physical_constants.yaml` with citation placeholders. | `config/`, `tests/` | `pytest` green; trivial 2D j-wave sim runs |
| 2 | Analytical Bragg dose (Bortfeld) in 2D water box → `p0 = Γ·ρ·D` | `bragg_analytical.py`, `p0_thermoacoustic.py` | p0 field is a Bragg peak |
| 3 | j-wave forward, few sensors, record pressure | `jwave_forward.py` | sensor traces produced |
| 4 | TOF → range estimate → homogeneous range error; **cross-check vs one k-Wave run** | `tof_localization.py`, `kwave_forward.py` | **HARD GATE: sub-mm (~0.1%); j-wave matches k-Wave to tolerance** |
| 5 | Wrap 2–4 as one scalar metric `f(phantom, beam, probe_cfg)` | `tof_localization.py` | returns a single number |
| 6 | **Gradient-free** search (grid / Bayesian-opt) over a small probe parameterization | `probe_geometry.py` + thin `design_optimize.py` | optimized beats naive; **one before/after figure** |

**Slice deliverable:** the before/after figure + a passing homogeneous-validation test. This proves
the whole machine skeletally before investing in heterogeneity, CRB, uncertainty, or JAX gradients.

**Scope discipline (YAGNI):** assumed-map == true-map; δ-pulse; 2D; probe DOF tiny (1–2 positions on
an arc). Do the first optimization loop gradient-free even though j-wave *can* differentiate — it
isolates "is my metric correct?" from "are my gradients correct?".

---

## 5. Deepening roadmap (after the slice)

Deepen one layer at a time, each with a checkpoint:

- **1b Heterogeneous forward** — `hu_to_acoustic.py` (ρ,c,α); phantom gets bone slab + air gap.
  *Checkpoint:* reproduce Jones degradation (amplitude drop, TOF error at interfaces).
- **1c Recon + CRB metric** — time-reversal in heterogeneous medium; upgrade crude TOF to a
  Fisher/CRB score with noise model. *Checkpoint:* CRB tracks empirical error as noise varies.
- **1d Uncertainty model + robustness characterization** — θ over HU→acoustic (bone-c band, α
  perturbation, density-ramp jitter); keep **assumed-map ≠ true-map** as two distinct objects.
  *Deliverable (Section-1 contribution):* localization error vs mapping uncertainty for a fixed
  probe config.
- **2a Parameterize** probe positions along the accessible surface.
- **2b Optimize** the robust metric — j-wave gradients (`optax`) now earn their keep; BO fallback
  for the non-smooth CRB. Escalate gradient-free → gradient only after the loop is proven.
- **2c Headline plot** — robust-optimized vs naive under perturbation (the paper's core claim).

**Deferred until a claim needs it:** real CT ingestion + segmentation, matRad/TOPAS dose, 3D,
accelerator pulse-convolution, surrogate acceleration. Each is added *just before* the result that
requires it.

---

## 6. The four gates (must hold, in order)

1. Homogeneous sub-mm range accuracy + j-wave↔k-Wave agreement — **1a**.
2. Reproduce Jones heterogeneity degradation — **1b**.
3. CRB tracks empirical error as noise varies — **1c**.
4. Robust design degrades measurably less than naive under perturbation — **2c**.

---

## 7. Definition of done

A phantom-specific (later patient-specific) pipeline that, given anatomy + a beam plan, outputs a
probe placement optimized for robust Bragg-peak localization, with a figure showing the robust
design holds under CT→acoustic mapping uncertainty where a naive design fails. Section 1 alone is a
validated reproduction + a robustness-characterization result; Section 2 is the original
probe-design contribution.
