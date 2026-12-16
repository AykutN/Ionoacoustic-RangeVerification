# Phase B — does the placement result survive not knowing the tissue?

**Run:** 2026-07-25 22:57 → 2026-07-26 08:28 (9.5 h) · **Patients:** 3 · **Forwards:** 7
per patient (1 centre + 3 position + 3 sound-speed) · dx = 1.25 mm, k-Wave OMP, M3 Max

Companion to [multi_patient_placement_results.md](multi_patient_placement_results.md)
(Phase A). Read that first.

---

## 0. What Phase B had to settle

Phase A concluded that **range is the stronger axis** — a one-sided arc measures depth
about twice as well as it measures sideways position. That conclusion was computed with
a **position-only** Jacobian, i.e. assuming the tissue sound speed is known exactly.

That assumption is doing real work. "The source is 2 mm deeper" and "the average sound
speed along this ray is slightly different" predict *nearly the same arrival time*. If
you marginalise over an unknown sound speed, a genuine degeneracy opens up **along the
line of sight** — exactly the direction Phase A called strong. Only angular diversity
breaks it. This is what the project's GPS/fourth-satellite argument is about, and Phase
A never entered that regime.

So Phase B asks: **does the Phase A conclusion survive marginalising over unknown
tissue sound speed?**

Secondary: Phase A hard-coded one 150° arc and *deleted* rib-shadowed sites, so arc
width could never be varied without a 3–5 h re-run per patient.

---

## 1. What changed in the measurement

**Full 360° recording.** Every valid skin voxel over a ±80 mm z band is now recorded —
900 sensors per patient — with the rib-shadow decision stored as a **per-sensor flag
instead of a deletion**. Arc width and accessibility policy became post-processing.

This was free. Measured directly before committing to it:

| Sensors recorded | Runtime | vs 90 sensors |
|---|---|---|
| 90 | 230.3 s | 1.000× |
| 900 | 248.6 s | 1.080× |
| **3000** | **230.7 s** | **1.002×** |

3000 sensors cost the same as 90 (and *less* than 900, so the 900 reading is noise).
k-Wave computes the wavefield over the whole domain every timestep regardless; the
sensor mask is only a per-timestep extraction. Cost is dominated by the FFTs.

**Three nuisance columns.** The Jacobian gained ∂(trace)/∂ε for a fractional sound-speed
scaling of each tissue class (bone, lung, soft tissue), ε parametrised **dimensionlessly**
(c → c·(1+ε)) because that is how the uncertainty actually enters — we know these speeds
to a few percent, not to a fixed m/s.

σ_range is then reported two ways: **nuisance known** (Phase A's assumption) and
**nuisance marginalised** via the Schur complement F_pp − F_pn F_nn⁻¹ F_np.

---

## 2. The answer: Phase A survives

| Patient | range/transverse, c known | range/transverse, c marginalised | verdict |
|---|---|---|---|
| B1 (2541949645) | 0.47 | 0.47 | range still stronger |
| B2 (1532432635) | 0.70 | 0.73 | range still stronger |
| B3 (1332496276) | 0.70 | 0.70 | range still stronger |

**The expected degeneracy did not materialise.** The cost of not knowing the tissue —
the ratio σ_range(marginalised) / σ_range(known) — is essentially 1:

| Patient | N=2 median | N=2 p95 | N=2 max | N=4 median | oracle (all sensors) |
|---|---|---|---|---|---|
| B1 | 1.20× | 1.97× | 4.97× | 1.11× | 1.05× |
| B2 | 1.13× | 1.88× | 2.76× | 1.08× | 1.05× |
| B3 | 1.06× | 1.42× | 3.34× | 1.04× | 1.00× |

This is a **negative result for my own stated hypothesis**, so §3 checks whether it is
real or an artefact before it is believed.

---

## 3. Is the null result real, or did the nuisance simply carry no information?

The obvious failure mode: if a realistic sound-speed error produces a waveform change
below the noise floor, then the nuisance columns are meaningless, marginalising over
them costs nothing, and the "no penalty" result is vacuous.

**Per-sample, this looks alarming.** A realistic 3 % sound-speed error changes each
waveform sample by only 0.1–0.3× the 27 mPa noise level — individually invisible.

**But that check is the wrong one.** Fisher information aggregates over every sensor
*and* every time sample — 1.1–1.8 million samples here. The √N gain is ~10³. The
correct question is how well the data determines the parameter, i.e. the CRB on ε
itself:

| Patient | σ(bone) | σ(lung) | σ(soft) | vs 3 % prior |
|---|---|---|---|---|
| B1 | 0.73 % | 0.01 % | 0.02 % | data wins by 4–300× |
| B2 | 0.43 % | 0.11 % | 0.01 % | data wins by 7–300× |
| B3 | 1.49 % | 0.07 % | 0.01 % | data wins by 2–300× |

**The array self-calibrates the tissue.** The recorded waveforms determine sound speed
far better than any prior we would have brought to it, so treating it as unknown costs
almost nothing. And this holds even for sparse arrays — median σ(soft tissue) with only
**2 sensors** is 0.26–0.65 %, still well inside the 3 % prior:

| Patient | N=2 | N=3 | N=4 | all sensors |
|---|---|---|---|---|
| B1 | 0.65 % | 0.36 % | 0.30 % | 0.02 % |
| B2 | 0.26 % | 0.17 % | 0.13 % | 0.01 % |
| B3 | 0.28 % | 0.15 % | 0.12 % | 0.01 % |

So the null result is **real, and explained**: the degeneracy is broken by the waveform
shape, not just arrival time. A sound-speed change alters dispersion and shape across
the whole trace, which is a different signature from a rigid time shift.

### The limit of this claim

This tests a **3-parameter, globally-uniform-per-class** sound-speed model. That model
is much more constrained than reality: it cannot represent *local* speed variation, and
a genuine per-ray slowness uncertainty has far more freedom. **The degeneracy is shown
not to bite at this level of model complexity — it is not shown to be absent.** A
spatially-varying slowness field is the next test, and it is the one that could still
overturn §2.

Also note **bone is nearly invisible** (per-class detectability ≈ 0.0× for all three
patients). That is not a bug: accessible sensors are by definition those whose ray to
the source does *not* cross bone, so bone sound speed cannot affect them. Bone would
matter only if rib-shadowed sensors were used.

---

## 4. Arc width — now a free sweep

| Patient | 150° | 210° | 270° | 360° |
|---|---|---|---|---|
| B1 | 97 sensors, 1.08× | 167, 1.03× | 253, 1.00× | 477, 1.00× |
| B2 | 66 sensors, 1.02× | 123, 1.01× | 195, 1.00× | 286, 1.00× |
| B3 | 96 sensors, **1.38×** | 171, 1.07× | 286, 1.00× | 415, 1.00× |

(σ_range relative to the 360° result; lower is better.)

**Widening the arc helps less than expected, and saturates by 270°.** Going 150° → 360°
buys 0–38 % depending on patient — real but modest, and B1/B2 gain almost nothing. The
Phase A hypothesis that *arc width is the main lever* is therefore **also not supported**;
going from 150° to 270° captures essentially all of the available gain.

---

## 5. A finding that was not asked for: more freedom, more ways to fail

Placement spread (p95/p5) with the full 360° accessible pool is **far larger** than
Phase A measured on its 150° pool:

| | Phase A (150° arc, 90 candidates) | Phase B (360°, 286–477 candidates) |
|---|---|---|
| N=2 | 4.2–8.8× | **175–295×** |
| N=4 | 2.5–4.4× | **21–66×** |

These are **not directly comparable** — different candidate pools, different patients,
and Phase B draws from a much larger and more heterogeneous set. But the direction is
clear and it matters: **giving yourself more places to put a probe increases the penalty
for choosing badly.** A wider accessible surface is not automatically better; it raises
the ceiling and lowers the floor at the same time. That strengthens, not weakens, the
case for an optimiser.

---

## 6. Caveats

1. All the §8 caveats of Phase A still apply — synthetic Gaussian source, CRB not
   measured error, assumed beam axis, **absolute values are not physical precisions**
   (only ratios are quoted here).
2. The nuisance model is 3 global per-class scalars (§3, "limit of this claim").
3. Pulse width and timing derivatives were deliberately **not** simulated. They are
   linear post-processing on the cached waveforms and can be added with no new forwards.
4. Marginalisation is flat/improper — no prior on ε. Since the data constrains ε far
   better than a 3 % prior would (§3), adding a prior would only shrink the penalty
   further, so this is the conservative choice.
5. 3 patients, chosen as the fastest from Phase A. Breadth was explicitly not the goal.

---

## 7. Data

| Item | Path |
|---|---|
| Results | `scratchpad/placement_nuisance_v1/RIDER-*.json` |
| **Caches** (6 Jacobian columns + centre traces + flags) | `scratchpad/placement_nuisance_v1/RIDER-*_jacobian.npz` |
| Analysis | `scratchpad/phase_b_analysis.py` → `scratchpad/placement_report/phase_b.json` |
| Sensor-cost measurement | `scratchpad/b0_sensor_count_cost.py` |
| Experiment | `experiments/placement_nuisance_foundation.py` |

The caches now hold everything needed to add pulse nuisances, re-project onto a
different beam axis, re-run the arc sweep, or test a different rib-shadow policy —
all without a k-Wave run.

---

## 8. Summary

| Question | Answer |
|---|---|
| Does marginalising over sound speed reverse "range is stronger"? | **No — 0.47/0.70/0.70 before and after** |
| What does not knowing the tissue cost? | **~1.05× at full aperture; median 1.04–1.20× at N=2–4; up to 5× for bad placements** |
| Why so little? | **The array self-calibrates — data pins sound speed to 0.01–1.5 %, beating a 3 % prior even with 2 sensors** |
| Is that conclusion safe? | **Only for a 3-parameter per-class model. A spatially-varying slowness field is untested and could still overturn it** |
| Is arc width the main lever? | **No — gains saturate by 270°, and are 0–38 % overall** |
| Does placement still matter? | **Yes, more than Phase A suggested: 21–66× spread at N=4 over the full accessible surface** |
