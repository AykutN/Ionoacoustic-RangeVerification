# Probe placement determines achievable range precision in proton ionoacoustic verification

*Results summary. Yusuf Aykut, supervised by Prof. M. Burçin Ünlü. Draft of 2026-07-28.*

---

## 1. What we set out to test

Proton ionoacoustic range verification places a small number of acoustic probes on the
patient and infers the Bragg-peak depth from the recorded pressure waveforms. A probe
placement optimiser only has a reason to exist if placement actually changes achievable
precision. We tested that precondition on real patient anatomy before building any
optimiser, and we report the answer here together with the two follow-up questions it
raised.

## 2. Methods

**Anatomy.** Four subjects from the RIDER-LungCT collection (TCIA), each with a
tumour segmentation. For every subject we build the full acoustic domain (both lungs,
the complete thoracic bone cage, plus an absorbing margin) rather than a small crop
around the target, at an isotropic 1.25 mm grid.

**Acoustic model.** Heterogeneous sound speed, density and attenuation mapped from CT
Hounsfield units per tissue class, with literature-sourced values and provenance
recorded per material. Forward propagation uses k-Wave's 3D pseudospectral solver with
attenuation enabled, and a 3.7 µs Gaussian energy-deposition pulse.

**Source model.** The acoustic source is an isotropic Gaussian at the tumour centroid
(σ = 2 mm), not the true anisotropic Bragg-dose profile — this isolates the *geometry*
question, which is what this study is about. Its peak amplitude (27 Pa) and the
assumed detector noise (27 mPa) are not free parameters: they match, respectively, the
TOPAS Monte-Carlo-derived clinical p0 peak for this patient population (26.96 Pa at a
2 pC clinical pulse charge) and the measured treatment-room noise floor (DOI
10.1118/1.4961120) established in the project's separate honest-physics validation
(`docs/rider_honest_physics_run_record.md`). The remaining source-model approximation
is *shape*, not amplitude.

**Scoring.** For each subject we run seven independent 3D forward simulations: one at
the source position, three with the source displaced by one voxel along each axis, and
three with the sound speed of one tissue class (bone, lung, soft tissue) perturbed by
1%. Finite differences give a six-column waveform Jacobian. From it we form the Fisher
information matrix, marginalise over the three sound-speed nuisance parameters using
the Schur complement, and project the resulting covariance onto the beam axis to obtain
the predicted range uncertainty σ_R. Because the design-matrix rows partition by probe,
the Fisher matrix of any probe subset is the sum of precomputed per-probe 6×6 matrices;
scoring an arbitrary layout is therefore arithmetic, and 10⁵ layouts take seconds once
the seven simulations are cached.

**Feasibility.** Candidate probe sites are all accessible skin voxels over the full
360°, in a ±80 mm band about the target, with bone-occluded sites flagged. A layout is
feasible only if every probe pair is at least 15° apart as subtended at the source and
at least 30 mm apart in centre distance, both evaluated in true 3D.

## 3. Results

### 3.1 Placement changes achievable precision on every subject

With four probes drawn at random from the accessible surface, the spread of achievable
σ_R between a good and a poor draw is large on all four subjects:

| Subject | p95 / p5 of σ_R, N = 4 |
|---|---|
| P1 | 2.5× |
| P2 | 4.3× |
| P3 | 4.4× |
| P4 | 3.2× |

These use the robust p95/p5 ratio rather than worst/best, which is an extreme order
statistic. The precondition for an optimiser is therefore satisfied.

### 3.2 Optimising over feasible layouts (N = 2 probes)

Restricting to physically buildable layouts and scoring 10⁵ random 2-probe candidates
per subject (the clinically relevant minimum-hardware case):

| Subject | feasible layouts | median ÷ best | 95th pct ÷ best |
|---|---|---|---|
| B1 | 92,773 | 21.0× | 649× |
| B2 | 95,112 | 18.9× | 701× |
| B3 | 94,493 | 14.6× | 589× |
| B4 | 95,659 | 6.8× | 52× |

**With only two probes, a typical feasible layout carries 6.8–21.0× the predicted
range uncertainty of the best layout found, and a poor-but-feasible one 52–701×.**
The spread is far larger than at N = 4 (4.0–8.2× median, §3.1 used N = 4 for the
precondition test) — fewer probes leaves far less room to average out a bad angle,
so placement matters *more*, not less, as probe count drops. Only ~5–7% of random
draws are rejected by the 15° separation constraint at N = 2 (compare ~25–35% at
N = 4, since there are only two probes to keep apart instead of six pairs).

**Independent Monte Carlo validation, with calibrated mm values.** The CRB above is a
bound derived in closed form. As an independent check we simulated raw noisy waveform
realisations (3000 trials per layout, per-sample i.i.d. Gaussian noise added to the
linearised model, at the calibrated 27 mPa noise level) and inverted each with a real
least-squares estimator, rather than reading the bound off the Fisher matrix.
Empirical RMSE agreed with the analytic CRB to within 1.6% on every one of the 12
layouts tested (best/typical/poor × 4 subjects; mean ratio 1.005), confirming the
analytic pipeline has no implementation error:

| Subject | best (mm) | typical (mm) | poor, 95th pct (mm) |
|---|---|---|---|
| B1 | 0.0086 | 0.184 | 5.60 |
| B2 | 0.0528 | 1.000 | 37.1 |
| B3 | 0.0636 | 0.921 | 37.7 |
| B4 | 0.0252 | 0.176 | 1.35 |

Because the source amplitude and noise floor are calibrated to real TOPAS/measured
values (§2), these mm numbers are genuine predicted-precision estimates, not merely a
relative score — **with one large caveat, §3.3.**

### 3.3 The large caveat: this is a precision number, not a total-error number

σ_R is a variance-only quantity — it says how precisely range could be recovered *if
the forward model were exact*. It has no term for bias (systematic error from model
mismatch: interpolation, source-shape approximation, calibration drift). This
matters here specifically because it is not a hypothetical concern: the project's
separate honest-physics validation, run on the same patient population with a real
TOPAS Bragg dose and a full waveform-matching estimator (not the linearised one used
for placement scoring), found the **estimator to be bias-limited**, with
absolute-bias/STD ratios of 27.5–57.2 (`docs/rider_honest_physics_run_record.md`,
§D1/D3). If that finding transfers to the placement setting, bias — not the geometry
this study optimises — is the dominant contributor to total range error, and the mm
numbers in §3.2 describe a small fraction of it. This is stated plainly rather than
folded into a footnote: **placement optimisation reduces achievable precision, and
precision is not the same thing as accuracy when bias dominates.** Whether placement
also affects bias (e.g. by changing which tissue paths dominate the fit) is untested
and is the most important open question this report raises, not a settled one.

### 3.4 Two working assumptions that the data rejected

Both of these were our own hypotheses, tested and not supported:

**A one-sided arc is not the weak case for depth.** We expected a limited 150° aperture
to measure depth poorly and lateral position well. The opposite holds: σ_range/σ_transverse
is 0.47, 0.55, 0.70 and 0.70 on the four subjects tested, i.e. range is roughly
1.4–2.1× better determined than the transverse directions. Time of arrival is most
sensitive to source motion *along* the line of sight, and probes on the tumour's side
view the beam axis nearly end-on.

**Unknown tissue sound speed does not open the expected degeneracy.** Marginalising
over three per-class sound-speed parameters costs only 1.00–1.07× in σ_R at full
aperture (median 1.04–1.28× for sparse 2–4 probe layouts, worst case on the subject
with the least favourable geometry). The reason, verified rather than assumed: the
recorded waveforms determine the tissue sound speed to 0.01–1.5%, better than any
prior we would have imposed, because Fisher information aggregates over ~10⁶ samples.
A 3% sound-speed error is invisible in any single sample (0.1–0.3× the noise) yet
strongly constrained in aggregate. This holds for a three-parameter per-class model; a
spatially varying slowness field remains untested and could still change it.

**Aperture width saturates early.** Widening the accessible arc from 150° to 360°
improves σ_R by 2–27% depending on subject, with essentially all of the gain realised
by 270°.

### 3.5 Methodological result worth reporting

Grid dimensions with large prime factors force k-Wave onto a slow FFT path. Padding
each dimension to the next 2/3/5/7-smooth size costs 1.2–7% extra voxels and gave a
measured 1.8–2.2× wall-clock speedup, with sensor waveforms agreeing to a
cross-correlation of 0.992–0.9998 and zero timing shift. Conversely, coarsening the
grid is *not* available: at 2.0 mm the waveform cross-correlation against the 1.25 mm
reference falls to 0.49 with a 17 µs arrival shift, because the ~3–5 mm cortical rib
layer is no longer resolved. The relevant length scale is the rib thickness, not the
27 mm acoustic wavelength.

## 4. Limitations

1. **Precision, not accuracy (the largest limitation, §3.3).** σ_R is a variance-only
   bound. The project's own honest-physics validation found the real estimator to be
   bias-limited by more than an order of magnitude. Every mm and every ratio in this
   report describes achievable precision from geometry; none of it describes bias.
2. Source *shape* is an isotropic Gaussian, not the true anisotropic Bragg dose,
   though amplitude is calibrated (§2). Shape affects the position-Jacobian and could
   shift the range/transverse ratio in §3.4.
3. σ_R is additionally a Cramér–Rao bound in the variance sense, i.e. a floor on the
   variance of any unbiased estimator — the linear/Gaussian Monte Carlo in §3.2
   confirms it is achieved by a least-squares estimator on the linearised model, not
   that the full nonlinear waveform-matching estimator achieves it.
4. The beam axis is assumed to be the in-plane direction from body centre to tumour;
   these subjects have no treatment plan.
5. Nuisance model is three global per-tissue-class scalars (§3.4).
6. The optimiser is random search over feasible layouts, which establishes the size of
   the available gain but is not itself an efficient optimiser.

## 5. Next steps

1. **Check whether placement affects bias, not just variance** — the single most
   important open question this report raises (§3.3). Requires running the full
   nonlinear waveform-matching estimator (not the linearised scoring model) across
   placements, using the honest-physics TOPAS source.
2. Validate that σ_R ranks layouts in the same order as measured error from that
   estimator on held-out simulations.
3. Replace random search with a submodular or gradient-based selection over the cached
   per-probe Fisher matrices.
4. Extend the nuisance model to a spatially varying slowness field, the one case that
   could still overturn 3.4.

---

*Data and code: per-subject Jacobian caches under `scratchpad/placement_nuisance_v1/`,
analysis in `scratchpad/optimisation_all_patients.py` and
`scratchpad/monte_carlo_rmse.py` (both currently configured for N = 2 probes),
experiments in `experiments/placement_nuisance_foundation.py`. Source/noise
calibration provenance: `docs/rider_honest_physics_run_record.md`. All numbers in
this draft are reproducible from the caches without re-running k-Wave.*
