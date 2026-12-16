# Does sensor placement matter? — multi-patient results

**Run date:** 2026-07-24 → 2026-07-25 · **Patients:** 6 processed (4 with the full
range/transverse metric) · **Solver:** k-Wave `kspaceFirstOrder-OMP`, 3D, attenuation on,
dx = 1.25 mm · **Total compute:** ~17.5 h wall clock on an M3 Max (14 threads)

---

## 1. The question this run had to answer

The second phase of this project is *"where should we put 2/3/4 acoustic probes?"*
That phase only makes sense if placement actually changes how precisely we can
locate the Bragg peak. If every placement gave the same answer, there would be
nothing to optimise and the phase should be dropped.

So this run asks one thing:

> **Take the same patient, the same number of sensors, and only move them.
> Does the achievable range precision change?**

And crucially: **does it change consistently, across different patients** — not just
on the one patient we happened to develop on.

---

## 2. Where the sensors are

This is not a ring of sensors around the patient. It is a **single accessible patch
on the chest wall**, which is what a real treatment room allows:

- a **150° arc** in the axial plane, centred on the tumour's side of the body
- a **±45 mm band** in the head–foot (z) direction
- sites whose line-of-sight to the tumour crosses **bone are dropped** (rib shadow) —
  between 3,657 and 8,004 candidate sites removed per patient
- 90 candidate positions survive per patient; we then pick 2, 3 or 4 of them

![Sensors on CT](../scratchpad/placement_report/figures/fig1_sensors_on_ct.png)

The orange arrow is the **beam axis** — the direction "range" is measured along.
Everything in this report that says *range* means *error along that arrow*, which is
the direction that matters clinically: being 2 mm off sideways still puts the dose in
the tumour, being 2 mm off in depth does not.

> **Honest limitation.** These patients have no per-patient proton simulation, so the
> beam axis is *assumed* to be the in-plane direction from body centre to tumour
> (the same laterality that defines the accessible arc). It is recorded in every
> result file as `beam_axis_assumption`. A real treatment plan could differ.

---

## 3. The headline result

![Placement spread](../scratchpad/placement_report/figures/fig2_placement_spread.png)

For each patient we drew **300 random placements** of N sensors and computed the
best achievable range precision (Cramér–Rao bound) for each.

**Spread of achievable range precision, measured as p95 ÷ p5** (robust: ignores the
tails, so it does not rest on a single degenerate draw):

| Patient | N = 2 | N = 3 | N = 4 |
|---|---|---|---|
| P1 (1225316081) | 4.2× | 3.0× | **2.5×** |
| P2 (1332496276) | 8.3× | 6.1× | **4.3×** |
| P3 (1532432635) | 8.8× | 5.5× | **4.4×** |
| P4 (2541949645) | 6.3× | 4.4× | **3.2×** |

**Every patient, every sensor count, shows a large spread.** Even excluding the
best and worst 5 % of placements entirely, choosing badly costs a factor of
**2.5–8.8** in precision. This is the answer the phase needed: placement is not a
detail, it is the dominant free variable.

> **Footnote — full observed range.** The same data measured as `worst ÷ best`
> over all 300 draws gives much larger numbers (N=4: 8.5×, 14.1×, 10.1×, 8.3×;
> N=2 up to 30×). Those are *not* used as the headline: `worst/best` is an extreme
> order statistic that can hinge on one near-degenerate placement, and it inflates
> the robust p95/p5 figure by roughly 2–4× on this data. It is reported here only
> as the full observed range.
>
> The two old-schema patients (§8.5) give p95/p5 = 2.1× (P5) and 3.9× (P6) at N=4
> on the combined-3D metric — same direction, different quantity.

### Intuition — why this happens

Think of locating a sound source with microphones. Each sensor tells you
*"the source is somewhere on a sphere this far from me."* Where those spheres
**intersect at a sharp angle**, the position is pinned down tightly. Where they
**graze each other at a shallow angle**, the intersection is a long smear — the
same measurement is consistent with a wide range of positions.

Two sensors sitting next to each other give you two nearly-identical spheres →
shallow intersection → smeared estimate. Two sensors at opposite ends of the arc
give crossing spheres → tight estimate. That is the whole effect, and it is why
a several-fold spread is geometrically possible without any change in noise or physics.

---

## 4. Adding sensors vs. choosing positions

![Two good vs four typical](../scratchpad/placement_report/figures/fig5_two_good_vs_four_typical.png)

Both bars are divided by the same reference — that patient's **best 4-sensor
placement** — so 1.0 is the best 4 sensors can do.

| Patient | best placement of **2** sensors | median placement of **4** sensors |
|---|---|---|
| P1 | 1.30 | 1.74 |
| P2 | 1.29 | 2.03 |
| P3 | 1.14 | 2.09 |
| P4 | 1.16 | 2.01 |

**On all four patients, two well-placed probes beat four typically-placed ones.**
For a clinical system where every probe costs money and table space, that is the
practical headline: *where* the probes go buys more than *how many* there are.

---

## 5. Do simple rules find the good placements?

We tested three generic geometric heuristics — `clustered` (sensors packed together),
`spread` (evenly spaced along the arc), `diverse` (greedy maximum mutual distance).

![Heuristics vs random](../scratchpad/placement_report/figures/fig3_heuristics_vs_random.png)

The right question is not *"how many mm does the rule give"* but ***where in the
distribution of possible placements does it land"*** — i.e. if you follow this rule,
are you in the good part of the distribution or the bad part?

**Percentile of the 300 random placements each rule achieves (0 % = best, 100 % = worst),
N = 4:**

| Rule | P1 | P2 | P3 | P4 | swing |
|---|---|---|---|---|---|
| `clustered` | 46 % | **11 %** | 39 % | 53 % | 11 → 53 |
| `spread` | 40 % | 64 % | **97 %** | 31 % | 31 → **97** |
| `diverse` | 57 % | 27 % | 87 % | 45 % | 27 → 87 |

![Heuristic instability](../scratchpad/placement_report/figures/fig3b_heuristic_instability.png)

**This corrects an earlier draft of this report, which claimed the heuristics sit
"between the 5th percentile and the median". They do not.** The true picture is worse
and more interesting:

1. **No rule is stable.** `spread` is a decent 31st percentile on P4 and a
   near-worst-possible **97th percentile on P3**. `diverse` ranges 27 % → 87 %.
   The rule that serves you well on one patient actively harms you on the next.
2. **The failures are not small.** On P3 at N=4, `spread` gives a placement **6.0×
   worse** than the best found. At N=2 on P2, `clustered` lands at the **100th
   percentile — literally the worst of all 300 random draws**, 39× worse than the
   best. A clinician following that rule would have done better throwing darts.
3. **Averaged over patients the rules look mediocre; per-patient they are erratic.**
   The mean hides the variance, and the variance is the finding.

**This is the direct justification for a patient-specific optimiser.** If a fixed
geometric rule were reliably good, the deliverable would be a one-line design
guideline and there would be no research problem. Instead, the best rule changes
per patient and no rule is safe — which is exactly the situation where you need to
solve the placement problem *for the patient in front of you*, using that patient's
own anatomy.

---

## 6. A hypothesis we tested and rejected

Before this run, the working assumption was: *"a one-sided 150° arc must be bad at
measuring depth, and fine sideways."* It sounds right — you are looking at the tumour
from one side only.

**It is wrong.** On all four patients:

![Range vs transverse](../scratchpad/placement_report/figures/fig4_range_vs_transverse.png)

| Patient | σ_range ÷ σ_transverse |
|---|---|
| P1 | **0.51** |
| P2 | **0.71** |
| P3 | **0.49** |
| P4 | **0.50** |

Range is the **stronger** axis — roughly twice as well-determined as the transverse
directions. (Reported as a ratio only; see §8.2 on why the absolute values are not
meaningful numbers.)

**Why:** time-of-arrival is most sensitive to source motion *along the line of sight*
to a sensor, and least sensitive to motion *across* it. Because the sensors sit on the
tumour's side and the beam runs roughly along that viewing direction, depth motion is
exactly what the sensors are best at detecting. Spreading sensors over ±75° gives
several different viewing angles onto that depth direction, which triangulates it well.
The poorly-constrained direction is the one no sensor looks along: sideways within the
axial plane.

This matters because it redirects phase 2. The lever is not "get more depth
coverage" — it is **arc width and angular diversity**, which is a different and more
answerable design question.

---

## 7. What changed during the run (methods notes)

Two engineering findings worth recording, because both were tested rather than assumed.

### 7.1 Grid resolution cannot be relaxed

A natural cost-saving idea: the dominant acoustic frequency is ~57.6 kHz, so the
wavelength is ~27 mm, so a 1.25 mm grid looks 20× finer than the usual
"≥3 points per wavelength" rule requires. Coarsening to 2.5 mm would have been ~12×
cheaper.

Tested directly on real patient anatomy with real k-Wave forwards:

| dx | runtime | waveform correlation vs dx=1.25 | arrival shift |
|---|---|---|---|
| 1.25 mm | 210 s | 1.00 (reference) | 0 |
| 2.00 mm | 49 s | **0.49** | **17 µs** |
| 2.50 mm | 17 s | **0.43** | **27 µs** |

17–27 µs is a 25–40 mm apparent range error — the waveforms are destroyed, not
slightly degraded. The wavelength rule does not bind here; the **cortical rib layer
(~3–5 mm)** does. At dx = 2.5 mm that layer is 1–2 voxels and its acoustic effect is
erased. **dx = 1.25 mm was kept.**

*(Caveat: the 1.25 → 2.0 mm step is large; an intermediate 1.5 mm was not tested.)*

### 7.2 FFT-friendly grid padding — free 1.8–2.2× speedup

k-Wave FFTs every dimension every timestep, and FFT speed depends strongly on the
**prime factors** of each dimension. One patient's domain was 373 × 300 × 438 — and
373 is prime, forcing a slow FFT path.

Padding each dimension up to the next number whose factors are only {2,3,5,7}
(373 → 375, a **+1.2% voxel cost**) gave:

- **2.17× faster per voxel** (126.4 → 58.3 s per million voxels)
- verified harmless: waveform cross-correlation **0.992–0.9998** with **zero timing
  shift** against the unpadded run

This cut the projected remaining compute from ~15–23 h to ~9 h.

---

## 8. Caveats — read before quoting any number

1. **Synthetic source.** The acoustic source is an isotropic Gaussian at the tumour
   centroid, *not* a TOPAS Bragg dose. This isolates the geometry question on purpose,
   but it means no absolute value here is a clinical range-verification error.
2. **The absolute "mm" numbers are meaningless — only ratios are valid.** The raw CRB
   values come out around 0.003–0.02 mm, i.e. **3–20 µm at a ~27 mm acoustic
   wavelength**. No acoustic system localises to a thousandth of a wavelength; the
   number is an artefact of the synthetic source amplitude combined with an arbitrary
   noise normalisation (a fixed 27 mPa), and it scales inversely with whatever noise
   level is assumed. **Every figure in this report is therefore plotted as a ratio**
   (normalised so each patient's best placement = 1.0), and every conclusion is a
   comparison, never an absolute precision claim.
3. **CRB, not measured error.** These are Cramér–Rao *bounds* — the best any unbiased
   estimator could do. A real estimator will be worse. The bound is the right tool for
   comparing geometries, but it is a floor, not a prediction.
4. **Assumed beam axis** (see §2).
5. **Mixed schemas.** Two earlier patients (P5 = 1500037140, P6 = 2539508879) were
   processed before the range/transverse split existed and only have the old combined
   3D number (p95/p5 = 2.1× and 3.9× at N=4). They point the same direction but are
   not directly comparable and are excluded from the range-only tables above.
6. **One patient was skipped.** `RIDER-1129164940` produced zero accessible sensors
   after the 150° arc and rib-shadow filter — its geometry admits no valid probe
   positions under these constraints. The run logged it and substituted a spare.
   This is itself a mildly interesting finding: the accessibility constraint is not
   always satisfiable.
7. **No nuisance parameters.** The Jacobian covers source position only. Marginalising
   over unknown tissue sound speed would create a genuine range/sound-speed degeneracy
   and could change the §6 conclusion. This is the single most important next step.

---

## 9. Where the data is

| Item | Path |
|---|---|
| Per-patient results | `scratchpad/multi_patient_placement_v1/RIDER-*.json` |
| **Cached Jacobians** | `scratchpad/multi_patient_placement_v1/RIDER-*_jacobian.npz` (~4 MB each) |
| Run log | `scratchpad/multi_patient_placement_v1/progress.log` |
| Figures | `scratchpad/placement_report/figures/` |
| Experiment code | `experiments/multi_patient_placement_foundation.py` |
| Phase-A re-analysis | `scratchpad/phase_a_analysis.py` -> `scratchpad/placement_report/phase_a.json` |
| Figure builder | `scratchpad/build_report_figures.py` |

> **Note on the figures.** They live under `scratchpad/`, which `.gitignore` excludes on
> purpose — Figure 1 renders real patient CT anatomy, and the project policy is that
> patient-derived renders never enter version control. The image links below therefore
> resolve **locally only**; a fresh clone of the repo will show this document without
> them. Regenerate with `scratchpad/build_report_figures.py`.

The **cached Jacobians are the valuable artefact.** Any new placement question —
different heuristics, different N, a different assumed beam axis, arc-width sweeps,
cross-patient transfer matrices — is now cheap linear algebra via
`rescore_from_cache()`, with **no k-Wave re-run**. That is why the 17.5 h only has to
be spent once.

---

## 10. Summary

| Question | Answer |
|---|---|
| Does placement change precision? | **Yes — 2.5–8.8× (p95/p5), on every patient tested** |
| Is it consistent across patients? | **Yes, in magnitude and direction** |
| Do more sensors beat better placement? | **No — 2 well-placed beat 4 typically-placed on 4/4 patients** |
| Do simple geometric rules find the optimum? | **No — and worse, they are *unstable*: the same rule swings from the 11th to the 97th percentile across patients** |
| Is a one-sided arc bad at depth? | **No — range is ~2× *better* determined than transverse** |
| Is the placement-optimisation phase justified? | **Yes — rule instability is what makes it patient-specific** |

### What would change these conclusions

The single most likely thing to overturn §6 (and therefore part of §5) is adding
**nuisance parameters**. Right now the Jacobian is position-only. Marginalising over
an unknown tissue sound speed creates a genuine degeneracy along the line of sight —
"source 2 mm deeper" and "average sound speed slightly different" predict nearly the
same arrival times, and only angular diversity separates them. That is the regime the
project's own GPS/fourth-satellite argument is about, and it is not yet tested.
Until it is, §6's "range is the strong axis" holds only for the position-only case.
