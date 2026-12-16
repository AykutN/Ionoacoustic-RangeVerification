# Probe-pair selection audit: was "best" actually the best?

*Audit report. Draft of 2026-07-30. Does not overwrite
`docs/bias_vs_placement_topas_pilot.md` or `docs/results_paper_draft.md` — those stand
until this audit's results are reviewed and any correction is made deliberately.*

---

## Plain-language summary (read this first)

**What did "best" previously mean?** Throughout this project's placement work, "best"
meant: draw 100,000 random 2-sensor pairs that satisfy two rules (at least 15° apart as
seen from the source, at least 30 mm apart in physical distance), score each with a
closed-form formula called the Cramér–Rao Bound (CRB, written σ_R — a theoretical floor
on how precisely range could be estimated *if the model matched reality exactly*), and
keep whichever of those 100,000 pairs got the lowest score.

**Was it global?** No — by construction, a 100,000-draw random search only ever
*guarantees* finding the single true best pair if you happen to draw it. This audit
checked every pair that could possibly satisfy the two rules (105,437 pairs for one
patient, 30,508 for the other — both numbers small enough to check by brute force in
about a second) rather than a random sample of them.

**Was it best according to CRB, or according to actual error?** According to CRB only.
CRB is a formula, not a measurement — it assumes the estimator's internal model of the
physics is exactly correct, so it has no way to represent *bias* (a systematic error
that persists even with zero noise). This audit also measured the *actual* error of the
real, nonlinear range estimator (`estimate_continuous_range`) on real TOPAS/k-Wave data
with realistic noise, summarized as RMSE (root-mean-square error — the standard way to
report "how far off was the estimate, typically" that includes both the systematic
part and the random part).

**Did exhaustive search change it?** No. For both patients tested, the pair the old
100,000-draw random search happened to find *was* the true global CRB optimum, exactly.
This was not guaranteed by the method and did not have to be true — it happened to be
true here. See §2.

**Did the actual RMSE ranking agree with CRB?** Mostly yes, at the end of the
distribution that matters (the low-σ_R end). Ranked across 399 layouts covering the
whole range from best to worst, CRB's ranking and the real estimator's RMSE ranking
agreed with a Spearman correlation of **0.94 (B1)** and **0.87 (B4)** — strong. The
single global-CRB-best layout was RMSE-rank **7th of 399 (B1)** and **3rd of 399 (B4)**
— not literally the empirical optimum, but close enough that switching to it from the
true empirical best costs only **0.028 mm (B1)** / **0.044 mm (B4)** of extra RMSE, a
practically negligible difference. What CRB does **not** predict well is *bias*
specifically: correlation with |bias| was only 0.42 (B1) / 0.19 (B4) Spearman, much
weaker than with RMSE or STD. See §3.

---

## 1. What "best/typical/poor" actually is in the existing code — audited, not assumed

Two different scripts implement two subtly different things, and this project's TOPAS
bias pilot (`docs/bias_vs_placement_topas_pilot.md`) used the second one without that
distinction being stated:

- **`scratchpad/optimisation_all_patients.py`** reports `median`/`p95` as
  **`np.percentile(relative, 50)` / `np.percentile(relative, 95)`** — an
  *interpolated value* with no sensor pair attached to it. This is what feeds the
  headline ratio numbers in `docs/results_paper_draft.md` §3.2.
- **`scratchpad/monte_carlo_rmse.py`**'s `find_layouts()` instead sorts the same
  100,000-draw score array and returns the **actual layout sitting at rank
  `int(0.50*(n-1))` / `int(0.95*(n-1))`** — a real, specific sensor pair. This is what
  produced the exact sensor IDs (`[57,897]`/`[87,657]`/`[441,516]` for B1,
  `[586,698]`/`[556,558]`/`[297,489]` for B4) used throughout the TOPAS bias pilot.

Both scripts use the identical sampling loop and the identical seed
(`SEED = 20260726`, a module constant in `scratchpad/final_slide_probe_placement.py`,
imported by both), so for a given patient they draw from the *exact same* underlying
100,000-candidate sequence — only the selection rule on top of it differs. Re-running
that exact loop and cross-checking against the already-committed
`scratchpad/placement_report/monte_carlo_rmse.json` confirms this is fully
deterministic (script:
`scratchpad/rider_placement_topas_v1/audit_part1_existing_selection.py`):

| | B1 best | B1 typical | B1 poor | B4 best | B4 typical | B4 poor |
|---|---|---|---|---|---|---|
| committed sensor IDs | [57,897] | [87,657] | [441,516] | [586,698] | [556,558] | [297,489] |
| re-run sensor IDs | [57,897] | [87,657] | [441,516] | [586,698] | [556,558] | [297,489] |
| match | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### Answers to the seven audit questions

1. **Sampling with or without replacement?** Within one draw: **without** replacement
   (`rng.choice(pool, size=2, replace=False)` — the two sensors in a pair are always
   distinct). Across the 100,000 draws: **with** replacement — nothing prevents the
   same pair from being drawn again on a later iteration; the loop has no memory.
2. **Can duplicate unordered pairs appear (e.g. (57,897) and (897,57))?** The code
   sorts each pair before storing it (`configs.append(np.sort(ids))`), so order never
   creates a duplicate. But the same *sorted* pair genuinely recurs across iterations —
   see Q5.
3. **Random seed?** `SEED = 20260726`, one fixed module-level constant, reused
   identically for every patient in every script that runs this search.
4. **How many unique feasible pairs actually exist?** Computed exhaustively in §2:
   **105,437** for B1, **30,508** for B4.
5. **What fraction of the complete feasible pair space did 100,000 random draws
   cover?** B1: 61,634 unique pairs were found out of 105,437 that exist —
   **58.5% coverage**, with **33.6%** of the 92,773 accepted draws being a re-draw of a
   pair already seen earlier in the same run (the most-repeated pair, sensors 533/595,
   was drawn 7 times). B4: 29,144 of 30,508 — **95.5% coverage** (B4's accessible pool
   is much smaller — 253 vs 477 sensors — so 100,000 draws saturate it almost
   completely), with **69.5%** of accepted draws being redraws (most-repeated pair,
   sensors 327/642, drawn 12 times).
6. **Were "typical"/"poor" the actual nearest-p50/p95 layouts, or a value computed
   another way?** Both, depending which script — see the table above. The rank-selected
   real-layout ratio and the `np.percentile` interpolated-value ratio agree to 4 decimal
   places for both patients (B1: 21.0161 vs 21.0161 at median, 649.0062 vs 649.0062 at
   p95; B4: 6.8189 vs 6.8189, 52.0285 vs 52.0285) — with n≈93,000–96,000 scored draws
   the two methods are numerically indistinguishable, but they answer different
   questions: one names a specific buildable pair, the other does not.
7. **Exact current sensor indices, coordinates, σ_R, and where they actually sit in the
   full (not sampled) distribution?** See §2 — this requires the exhaustive
   distribution, not the random sample, to answer honestly.

## 2. Exhaustive search — every feasible pair, not a sample

Terminology used consistently from here on, exactly as required: `old_random_search_best`
(the pair described in §1), `global_CRB_best_under_current_constraints` (the true
minimum σ_R found by checking every feasible pair), `CRB_median_layout` /
`CRB_p95_layout` (the actual pairs nearest those ranks in the *exhaustive* distribution
— not the random sample).

Script: `scratchpad/rider_placement_topas_v1/audit_part2_exhaustive_crb.py`. Runtime:
1.4 s (B1), 0.4 s (B4) — small enough that every pair could simply be checked, so no
sampling was needed at the CRB-scoring stage at all.

| | B1 | B4 |
|---|---|---|
| accessible pool | 477 | 253 |
| C(pool,2) upper bound | 113,526 | 31,878 |
| rejected, angle < 15° | 7,852 | 1,336 |
| rejected, distance < 30 mm | 237 | 34 |
| **feasible pairs (exhaustive)** | **105,437** | **30,508** |

Percentiles of σ_R (mm) over the full exhaustive population:

| Patient | p1 | p5 | p25 | p50 | p75 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| B1 | 0.01748 | 0.02513 | 0.07948 | 0.18161 | 1.01533 | 5.56377 | 18.30738 |
| B4 | 0.05101 | 0.07187 | 0.11632 | 0.17385 | 0.27804 | 1.33732 | 3.00435 |

**Old random-search best vs the true global optimum:**

| | B1 | B4 |
|---|---|---|
| `old_random_search_best` sensors | [57, 897] | [586, 698] |
| `old_random_search_best` σ_R | 0.008604 mm | 0.025520 mm |
| `global_CRB_best_under_current_constraints` sensors | [57, 897] | [586, 698] |
| `global_CRB_best_under_current_constraints` σ_R | 0.008604 mm | 0.025520 mm |
| absolute difference | **0.000000 mm** | **0.000000 mm** |
| percentage difference | **0.00%** | **0.00%** |
| exhaustive rank of old-best | 0 / 105,437 | 0 / 30,508 |
| exhaustive percentile of old-best | 0.0000 | 0.0000 |

**The old random-search best turns out to be the exact global optimum on both patients
tested.** This was not guaranteed — B1's random search only covered 58.5% of the true
feasible space — it happened to land on the optimum anyway. This is reported as a
verified fact about these two patients, not a property of the method: a 58.5%-coverage
random search finding the exact global optimum is not something the *method* can
promise in general, and should not be assumed to hold on a patient not yet checked this
way.

`CRB_median_layout` / `CRB_p95_layout` (exhaustive, nearest-rank real pairs — note these
are *different specific sensor pairs* from the old rank-selected typical/poor, though
very close in σ_R value, because many pairs cluster near the same score around the
middle of the distribution):

| | B1 median | B1 p95 | B4 median | B4 p95 |
|---|---|---|---|---|
| sensors | [479, 835] | [547, 720] | [557, 719] | [328, 375] |
| σ_R (mm) | 0.181610 | 5.563678 | 0.173856 | 1.337426 |
| old rank-selected equivalent | [87, 657] @ 0.180813 | [441, 516] @ 5.583747 | [556, 558] @ 0.174016 | [297, 489] @ 1.327754 |
| σ_R relative difference | +0.44% | −0.36% | −0.09% | +0.73% |

Assertions verified in code (`audit_part2_exhaustive_crb.py`): every stored pair has
`i<j` and appears exactly once; the exhaustive optimum is never worse than the old
random-search optimum (`assert global_best <= old_best`); `np.argmin` and the sort-based
rank-0 index agree (determinism). All passed on both patients.

## 3. CRB-best vs empirical-RMSE-best

**Runtime benchmark first** (`audit_part3_benchmark.py`): a single
`estimate_continuous_range` call costs 107–129 ms depending on patient (trace length).
Exhaustive empirical RMSE over every feasible pair — even at a thin 30–50
trials/layout — was extrapolated at **91–227 hours** per patient. Not tractable.
**Option B (stratified sampling) was used**, exactly as specified: `old_random_search_best`,
`global_CRB_best_under_current_constraints`, the top 50 CRB pairs, 50 pairs in a window
around each of p05/p25/p50/p75/p95/p99 (a window of 50 consecutive exhaustive ranks
centred on that percentile's rank index), and 50 pairs drawn uniformly at random from
the full feasible space — **399 unique layouts** after de-duplication, per patient
(script: `scratchpad/rider_placement_topas_v1/audit_part3_rmse_sweep.py`).

Two-stage trial design to avoid selecting a layout for having drawn lucky noise:
- **Selection stage**: 40 trials/truth energy (80 total per layout, 2 truth energies) =
  **31,920 estimator calls per patient**, seed base 20260730, used only to rank/screen
  the 399-layout stratified set. Wall time: 5,508 s (B1) / 6,535 s (B4).
- **Validation stage**: 300 trials/truth energy (600 total) = **3,000 calls per
  patient**, **independent** seed base 20260731, run only on the 4–5 named layouts
  (`old_random_search_best` and `global_CRB_best_under_current_constraints` coincide on
  both patients, so 4 distinct pairs were actually validated per patient). Every RMSE,
  bias, and std number reported below and in Figure 4 is from this validation stage,
  never from the selection stage.

### Metrics, explained physically (for the CS-background reader)

Each layout was tested against noisy simulated measurements many times (a Monte Carlo
trial = one simulated noisy recording, run through the actual range estimator). For each
trial, `estimated_range - true_range` gives one signed error in mm. Across all trials:
- **bias** = the average signed error. Positive means the estimator systematically reads
  too deep; negative, too shallow. Zero bias does not mean zero error — it means the
  errors cancel out on average.
- **std** = how spread out the errors are around their own average — pure noise
  sensitivity, blind to any systematic offset.
- **RMSE** = `sqrt(mean(error²))`, equivalently `sqrt(bias² + std²)`. This is the number
  that answers "how far off is a single real measurement typically going to be" — it is
  the only one of the three that cannot be fooled by a systematic offset cancelling
  against low noise, which is why the audit treats it as primary.
- **MAE** = average of `|error|`, a robustness check against RMSE being dominated by rare
  large errors.
- **fraction within 1/2 mm** = how often the estimate actually lands within a clinically
  meaningful tolerance — the number a clinician would actually ask for.

### Correlation between CRB and the empirical metrics (selection-stage trials, n=399)

| | B1 Pearson | B1 Spearman | B4 Pearson | B4 Spearman |
|---|---|---|---|---|
| CRB vs RMSE | 0.554 | **0.942** | 0.599 | **0.865** |
| CRB vs STD | 0.555 | 0.942 | 0.600 | 0.863 |
| CRB vs MAE | 0.587 | 0.940 | 0.628 | 0.877 |
| CRB vs \|bias\| | 0.221 | **0.424** | 0.134 | **0.186** |

Spearman (rank) correlation is the more meaningful number here because CRB spans nearly
5 orders of magnitude (Figure 1) and the relationship is monotonic but not linear
(Figure 2 — note the "floor": below a certain CRB value, RMSE stops improving further,
because measurement noise and interpolation error set a hard limit CRB alone cannot see).
**CRB tracks RMSE and STD strongly. CRB tracks bias weakly on both patients** — the same
qualitative conclusion `docs/bias_vs_placement_topas_pilot.md` reached with only 3
layouts is confirmed here with 399.

### Named layouts — validation-stage results (independent seed, 600 trials/layout)

| Patient | Layout | Sensors | CRB σ_R (mm) | bias (mm) | std (mm) | **RMSE (mm)** | MAE (mm) | frac ≤1mm | frac ≤2mm |
|---|---|---|---|---|---|---|---|---|---|
| B1 | old_random_search_best / global_CRB_best | [57, 897] | 0.00860 | −0.046 | 0.433 | **0.436** | 0.314 | 0.960 | 1.000 |
| B1 | CRB_median_layout | [479, 835] | 0.18161 | −0.128 | 2.358 | **2.361** | 2.050 | 0.227 | 0.462 |
| B1 | CRB_p95_layout | [547, 720] | 5.56368 | +0.033 | 2.795 | **2.795** | 2.505 | 0.208 | 0.293 |
| B1 | lowest_RMSE_layout_within_empirically_evaluated_set | [57, 896] | 0.00983 | −0.030 | 0.407 | **0.408** | 0.302 | 0.972 | 1.000 |
| B4 | old_random_search_best / global_CRB_best | [586, 698] | 0.02552 | +0.151 | 2.271 | **2.276** | 1.903 | 0.283 | 0.542 |
| B4 | CRB_median_layout | [341, 637] | 0.17384 | +0.478 | 3.198 | **3.234** | 2.898 | 0.127 | 0.243 |
| B4 | CRB_p95_layout | [328, 375] | 1.33743 | +0.277 | 3.509 | **3.520** | 3.267 | 0.067 | 0.137 |
| B4 | lowest_RMSE_layout_within_empirically_evaluated_set | [586, 591] | 0.03073 | +0.138 | 2.227 | **2.232** | 1.842 | 0.297 | 0.587 |

**The lowest-RMSE-evaluated layout is a one-sensor neighbour of the CRB optimum on both
patients** (B1: sensor 897→896; B4: sensor 698→591 — see Figure 3, where the two
markers sit on or immediately next to each other on the CT). This was not assumed or
engineered — it is what the stratified search happened to find.

### Explicit answers

1. **Does exhaustive CRB search find a meaningfully better layout than the old
   100,000-random-draw search?** No — §2 already showed they are identical (0.00%
   difference) on both patients.
2. **Is the CRB-global-best also among the best empirical-RMSE layouts?** Yes, though
   not literally rank 1: rank **7/399 (B1)**, rank **3/399 (B4)** by validated RMSE. The
   practical cost of using CRB instead of the true empirical optimum
   (`lowest_RMSE_layout_within_empirically_evaluated_set`) is **0.028 mm (B1)** /
   **0.044 mm (B4)** of extra RMSE — this is the `RMSE_regret` figure, and it is small
   relative to the ~0.4–2.3 mm scale of the estimates themselves.
3. **Does CRB mainly predict measured variance while failing to predict bias?** Yes,
   confirmed quantitatively: Spearman(CRB, STD) ≈ 0.86–0.94 vs Spearman(CRB, \|bias\|)
   ≈ 0.19–0.42. This matches and quantifies the qualitative finding already reported in
   `docs/bias_vs_placement_topas_pilot.md`.
4. **Is the previous best < typical < poor result representative of the whole layout
   population, or mainly a three-layout illustration?** Representative of the *trend*,
   not the *magnitude* of any single triplet. Figure 1 and Figure 2 show the 3 old
   points sit inside a much larger, smoothly increasing distribution — best/median/p95
   is a fair coarse summary of a real monotonic relationship, not a cherry-picked
   illustration. But because "median"/"p95" are single representative layouts, not the
   full distribution, quoting only those 3 numbers (as the TOPAS bias pilot did)
   understates how much within-band variability exists (visible as vertical scatter at
   fixed CRB in Figure 2).
5. **Would selecting by measured Monte Carlo STD or RMSE produce a different pair from
   selecting by CRB?** At the optimum, barely — a 1-sensor swap, 0.03–0.04 mm of RMSE.
   Away from the optimum (median/p95 region), CRB and RMSE agree on *which band* a
   layout falls in but not on the *exact* pair within that band, because many pairs
   cluster at nearly the same CRB value while their bias (which CRB can't see) still
   varies band-to-band.

## 4. What "feasible" actually means — audited, not assumed

**Verified by grep across `src/`, `experiments/`, and every `scratchpad/*.py` script:
none of the following are modeled anywhere in this codebase:** probe physical
footprint/size, probe-skin contact angle or coupling geometry, probe housing/orientation,
gantry or treatment-nozzle mechanical collision, immobilisation devices (masks,
vac-bags — standard in proton therapy), cable routing/clearance between two probes, or
whether the patient's position on a treatment couch blocks physical access to part of
the body surface.

**What the candidate pool actually is** (`src/pipeline/rider_baseline.py::full_skin_surface`):
every voxel on the outermost layer of the CT-derived body mask (skin), over the full
360° azimuth around the target, in a ±80 mm z-band, outside the simulation's PML margin,
subsampled to 900 sensors *evenly in angle* (not randomly) so the recorded set stays
uniformly spread around the whole circumference — plus a `rib_shadowed` flag (does the
straight line from sensor to target cross any bone voxel). That is the entire
feasibility model prior to the 15°/30 mm pairwise constraints.

**Anatomical distribution of the 900-sensor candidate pool**, bucketed by axial angle
from the target (0°=Left-lateral, 90°=Posterior, 180°=Right-lateral, 270°=Anterior, in
the DICOM LPS frame):

| Quadrant | B1 total | B1 non-rib-shadowed | B4 total | B4 non-rib-shadowed |
|---|---|---|---|---|
| Anterior | 269 (29.9%) | 215 (79.9%) | 154 (17.1%) | 108 (70.1%) |
| Right-lateral | 404 (44.9%) | 133 (32.9%) | 182 (20.2%) | 70 (38.5%) |
| Posterior | 125 (13.9%) | 73 (58.4%) | 237 (26.3%) | 50 (21.1%) |
| Left-lateral | 102 (11.3%) | 56 (54.9%) | 327 (36.3%) | 25 (7.6%) |

**A real patient lying supine on a treatment couch cannot have a probe on the posterior
(back) surface — it is pressed against the table.** The candidate pool as currently
built does not know this; it treats all 360° as equally accessible. This is not a
hypothetical concern for this specific result: **B1's `old_random_search_best` /
`global_CRB_best_under_current_constraints` layout — the single most-quoted "best"
placement in this entire project, reused in the TOPAS bias pilot — places one of its two
sensors at 58.5°, inside the Posterior quadrant** (sensor 57; the other, sensor 897, is
Left-lateral at 357.3°). Every other named layout for both patients was also checked:

| Patient | Layout | Sensor quadrants | Angles (deg) |
|---|---|---|---|
| B1 | best | Posterior, Left-lateral | 58.5, 357.3 |
| B1 | typical | Posterior, Anterior | 86.4, 246.4 |
| B1 | poor | Right-lateral, Right-lateral | 191.5, 210.4 |
| B4 | best | Right-lateral, Anterior | 207.2, 285.2 |
| B4 | typical | Right-lateral, Right-lateral | 187.7, 188.9 |
| B4 | poor | Posterior, Right-lateral | 79.5, 158.7 |

**Conclusion: "physically buildable" is not justified by the constraints actually
implemented.** From here on this project should say **"geometrically admissible under
the current simplified constraints"** instead of "feasible" or "physically buildable"
until probe footprint, couch/patient positioning, and collision are actually modeled.
This audit does not redesign the constraints — that is explicitly a later task — it only
documents what the existing ones do and do not cover.

## 5. Figures

1. `scratchpad/rider_placement_topas_v1/figures/audit_fig1_exhaustive_crb_distribution.png`
   — full exhaustive σ_R distribution, both patients, with
   `old_random_search_best`/`global_CRB_best_under_current_constraints` (identical
   point), median, and p95 marked.
2. `scratchpad/rider_placement_topas_v1/figures/audit_fig2_crb_vs_rmse_scatter.png` —
   CRB σ_R vs empirical RMSE, all 399 stratified layouts per patient, named layouts
   labelled. Shows the strong monotonic trend (§3) and the low-CRB "floor" where RMSE
   stops improving.
3. `scratchpad/rider_placement_topas_v1/figures/audit_fig3_ct_comparison.png` —
   `old_random_search_best` vs `lowest_RMSE_layout_within_empirically_evaluated_set` on
   real CT. The two layouts differ by one sensor on each patient and sit almost on top
   of each other.
4. `scratchpad/rider_placement_topas_v1/figures/audit_fig4_rmse_decomposition.png` —
   RMSE² = bias² + variance for the 4 named layouts per patient (validation-stage,
   independent seed). The bias² slice is visually negligible next to variance for every
   layout tested — consistent with §3's correlation finding that CRB (variance-only)
   still tracks RMSE well here, because bias, while present and placement-dependent
   (`docs/bias_vs_placement_topas_pilot.md`), is small relative to variance for this
   particular (interpolation-only) bias channel.

*(Not committed to git — real patient CT, per existing project policy.)*

## 6. Recommendation

**Use a two-stage method: CRB to screen, empirical RMSE to validate — and treat
"feasible" as geometric-only until §4's gaps are closed.**

- CRB alone is cheap (the entire exhaustive search for a patient runs in ~1 second) and,
  per §3, its ranking agrees with real RMSE ranking strongly (Spearman 0.86–0.94) and
  its optimum costs only 0.03–0.04 mm of RMSE regret versus the true empirical optimum
  on both patients tested. It is a good, fast *screen*.
- CRB alone is **not sufficient as a final answer**, for two separate reasons, one
  statistical and one clinical:
  1. It is a poor predictor of bias specifically (Spearman 0.19–0.42), so a layout
     picked by CRB alone could still carry more bias than a nearby alternative — the
     only way to know is to run the real estimator, as §3's validation stage did.
  2. Independent of accuracy, §4 showed the CRB ranking currently has **no concept of
     clinical buildability** — B1's own top-ranked layout places a sensor in a
     couch-blocked Posterior position. CRB cannot fix this; it was never asked to.
- **Recommended workflow going forward**: (1) exhaustive or near-exhaustive CRB screen
  over the candidate pool (fast, as demonstrated here — no need to fall back to random
  sampling given exhaustive search is tractable at this problem size); (2) restrict the
  candidate pool to positions that are *actually* clinically reachable (requires the
  work flagged in §4 — probe footprint, couch contact, immobilisation — none of which
  exists yet); (3) validate the top handful of CRB-ranked survivors with the real
  estimator (as done here) before calling any one of them "best", using the
  two-independent-seed selection/validation split to avoid winner's-curse.
- STD alone is not recommended as the primary objective: it is numerically
  indistinguishable from RMSE for the layouts tested here (bias is small relative to
  variance in this channel), but that will not remain true if a bias channel with a
  larger placement-dependence than the interpolation-only one tested here turns out to
  matter (`docs/bias_vs_placement_topas_pilot.md` §8) — RMSE is the metric that stays
  correct even if that changes, STD is not.

## 5b. The apparent CRB violation — diagnosed (added 2026-07-31)

A reviewer noticed that B1's `CRB_p95_layout` has CRB σ_R = 5.564 mm but empirical RMSE
= 2.795 mm. A Cramér–Rao bound lower-bounds the variance of an **unbiased** estimator of
the **same parameter** under the **same statistical model** — so measured error landing
below it means one of those three qualifiers was broken. All three were tested
(`scratchpad/rider_placement_topas_v1/audit_part5_crb_violation_diagnosis.py`).

**Not a bug and not a unit error.** The noise floor is identical on both sides
(0.027 Pa exactly, verified). Three real mismatches, in order of size:

**(a) The estimator is bounded, therefore biased.** `estimate_continuous_range` clipped
every iterate to the template span (6.48 mm wide on B1, 7.54 mm on B4). Saturation
fractions:

| Layout | B1 pinned at a bound | B4 pinned at a bound |
|---|---|---|
| global_CRB_best | 0.0–0.3% | 19.7–23.3% |
| CRB_median | 31–33% | 60–61% |
| CRB_p95 | 61–62% | 78% |

The signature is exact: the observed 95th-percentile absolute error equals the
truth-to-boundary distance to six decimal places (B1 e62.60: 4.116544 mm predicted vs
4.116544 mm observed; B4 e98.00: 5.118345 vs 5.118345; B4 e99.00: 4.355052 vs 4.355052).
A "null estimator" that ignores the data entirely and draws uniformly on the span scores
RMSE 1.97–2.57 mm — **better than the p95 layout's measured 2.80–2.88 mm**. So the CRB
was right that this layout carries almost no information; the empirical RMSE simply
could not express how bad it is, because the error was hard-capped by the wall.

**(b) Different parameter space (the largest single factor).** The Phase B CRB is a
6-parameter Fisher matrix (3 position + 3 sound speed) Schur-marginalised and projected
on the beam axis. `estimate_continuous_range` solves **one** parameter. A matched
1-parameter CRB, built by finite-differencing the *real* template library:

| Layout | Phase B CRB | matched 1-param CRB | empirical RMSE | verdict |
|---|---|---|---|---|
| B1 global_CRB_best | 0.0086 mm | **0.366 mm** | 0.436 mm | **bound holds** (0.3% saturated) |
| B1 CRB_median | 0.182 mm | 3.359 mm | 2.361 mm | 31% saturated |
| B1 CRB_p95 | 5.564 mm | 43.38 mm | 2.795 mm | 62% saturated |
| B4 global_CRB_best | 0.0255 mm | 2.655 mm | 2.276 mm | 20% saturated |

**On the one layout that is not saturated, the bound holds** (0.366 ≤ 0.436). The
"violation" only appears where clipping truncates the error distribution — which is the
legitimate biased-estimator exemption, not a broken bound.

**(c) Signal-amplitude mismatch.** The Phase B CRB was built from a synthetic isotropic
Gaussian source; the empirical RMSE uses real TOPAS p0. Trace RMS ratio synthetic/real:
7.48× (B1), 3.52× (B4). Fisher information scales with amplitude², so the Phase B CRB is
optimistic by roughly that factor before any of the above is considered.

**Consequence for §3 of this report.** The Phase B σ_R and the empirical RMSE were never
bounds on the same problem (ratio Phase B / matched = 0.01–0.13, i.e. 8–100× optimistic).
The **rank** correlations in §3 remain meaningful — and are in fact *degraded* by
saturation compressing the bad end — but the absolute CRB values must not be read as
predicting absolute RMSE, and Figures 2 and 4 inherit the clip artefact at the high-σ_R
end.

## 5c. Knock-on: the bias pilot's headline was a clip artefact (added 2026-07-31)

Clipping shrinks estimates toward the span centre, so it *manufactures* a bias whose
sign is `sign(span_centre − truth)` — independent of probe geometry. Tested against
`docs/bias_vs_placement_topas_pilot.md`'s exact layouts
(`audit_part6_pilot_bias_contamination.py`): the predicted sign matched the measured
bias in **11 of 12** layout×truth cases. The one mismatch was B1's best layout at 0.0%
saturation — i.e. the only case where the clip never engaged, so the prediction did not
apply.

`estimate_continuous_range` was then fixed (`extrapolation_margin_mm`, default 0 =
historical behaviour, plus a `saturated` flag in the returned dict; full test suite
passes, 182 passed / 1 skipped). Re-measuring with the wall pushed back until saturation
hits 0% (`audit_part7_unclipped_bias.py`, margins swept at 0×, 1×, 3×, 10× the mean
template spacing, 600 trials/layout):

| Quantity | best < typical < poor holds |
|---|---|
| std | **4 / 4** |
| RMSE | **4 / 4** |
| \|bias\| | **2 / 4** |

Stable from 3× margin onward, so the conclusion does not depend on how far the wall is
moved. **The variance/RMSE finding is stronger than originally reported** (the clip had
been compressing it — B1 e62.60 now separates 0.26 mm best vs 5.17 mm poor, ~20×).
**The bias finding is withdrawn.** `docs/bias_vs_placement_topas_pilot.md` has been
corrected accordingly.

## 7. Where everything lives

| What | Path |
|---|---|
| Part 1 audit (existing-selection re-verification) | `scratchpad/rider_placement_topas_v1/audit_part1_existing_selection.py` → `audit_part1_existing_selection_verified.json` |
| Part 2 audit (exhaustive CRB) | `scratchpad/rider_placement_topas_v1/audit_part2_exhaustive_crb.py` → `audit_part2_exhaustive_crb.json` |
| Part 3 benchmark | `scratchpad/rider_placement_topas_v1/audit_part3_benchmark.py` |
| Part 3 sweep | `scratchpad/rider_placement_topas_v1/audit_part3_rmse_sweep.py` → `probe_pair_selection_audit_part3_b{1,4}.json` |
| Part 5 CRB-violation diagnosis | `scratchpad/rider_placement_topas_v1/audit_part5_crb_violation_diagnosis.py` → `audit_part5_crb_violation_diagnosis.json` |
| Part 6 pilot-bias contamination test | `scratchpad/rider_placement_topas_v1/audit_part6_pilot_bias_contamination.py` → `audit_part6_pilot_bias_contamination.json` |
| Part 7 unclipped re-measurement | `scratchpad/rider_placement_topas_v1/audit_part7_unclipped_bias.py` → `audit_part7_unclipped_bias.json` |
| Estimator fix (bounded-estimator flag + margin) | `src/metric/rider_path_composition.py::estimate_continuous_range` |
| Required-name JSON outputs | `scratchpad/rider_placement_topas_v1/probe_pair_selection_audit_b{1,4}.json` |
| Figures | `scratchpad/rider_placement_topas_v1/audit_figure1_crb_distribution.py`, `audit_figures_2_3_4.py` |
| Existing selection code being audited | `scratchpad/final_slide_probe_placement.py`, `scratchpad/monte_carlo_rmse.py`, `scratchpad/optimisation_all_patients.py` |
| Prior (un-audited) pilot report | `docs/bias_vs_placement_topas_pilot.md` |

*No new TOPAS or k-Wave runs were used anywhere in this audit. No existing result JSON
was overwritten.*
