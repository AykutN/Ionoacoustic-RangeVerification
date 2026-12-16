# Ionoacoustic Bragg-Peak Localization — Robust Probe-Placement Design

**Owner:** Yusuf Aykut · **Context:** ~3–4 week simulation project, Özyeğin (Prof. Burçin Ünlü)
**Audience of this file:** a coding agent (Claude Code) executing the build stage by stage.

---

## 1. One-paragraph goal (read this first)

Proton dose deposits a sharp Bragg peak inside tissue; the sudden local heating emits a
thermoacoustic pressure wave whose time-of-flight to acoustic sensors reveals *where* the peak
sits. In homogeneous water this works to sub-millimetre accuracy. In real patients, bone and
air/gas create large acoustic-impedance jumps that reflect and distort the wave, and — critically —
the map from CT to acoustic properties is itself uncertain (CT explains only ~half of skull
sound-speed variability; there is no consensus HU→attenuation relationship). **Prior work
characterizes this degradation (Jones 2018) or sweeps sensor-array parameters in homogeneous media
(2015, 2021). This project inverts the question: given a specific patient's heterogeneous CT and
beam plan, solve for the probe placement that maximizes Bragg-peak localization AND is maximally
robust to the CT→acoustic mapping uncertainty.** The novelty is the *robust experimental-design*
framing; AI (differentiable simulation + a learned surrogate) is the enabling machinery, not the
headline.

**What this project is NOT:** it is not a new reconstruction neural network (that space is crowded:
RNNs, DL denoisers, dictionary methods all exist), and it does not involve spiking neural networks
(separate track — keep it out of this repo).

---

## 2. Tech stack (with rationale)

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11 | one language across dose, acoustics, optimization, ML |
| Dose (bootstrap) | Analytical Bragg curve (Bortfeld 1997 depth–dose) | unblocks Stages 1–3 without installing TOPAS |
| Dose (validated) | TOPAS (Geant4 MC) via DICOM CT import + Schneider HU schema | publishable, matches Ünlü's world; plug in at Stage 2+ |
| Acoustic forward (validation) | `k-wave-python` (kwave) | gold-standard pseudospectral solver; literature baseline |
| Acoustic forward (optimization) | `jwave` (JAX) | differentiable → gradients of localization metric w.r.t. probe position |
| Optimization | `optax` (gradient) + `botorch`/Bayesian opt as fallback for non-differentiable metrics | two routes depending on metric smoothness |
| CT / DICOM | `pydicom`; numerical phantoms first | phantom removes data-access dependency early |
| Surrogate (Stage 6) | `flax`/PyTorch | only if the j-Wave sweep is too slow |

**Golden rule for the agent:** never hardcode physical constants from memory. Every mapping
constant (density ramps, sound-speed slopes, attenuation α₀/y, Grüneisen Γ) must be pulled from a
cited source and written into `config/physical_constants.yaml` with the citation in a comment.

---

## 3. Repository structure

```
ionoacoustic-probe-design/
├── README.md
├── config/
│   ├── physical_constants.yaml     # all constants + citations, single source of truth
│   ├── phantom.yaml                # numerical phantom geometry
│   └── sim.yaml                    # grid, dt, PML, frequency band
├── src/
│   ├── dose/
│   │   ├── bragg_analytical.py     # Bortfeld model (Stage 1 bootstrap)
│   │   └── topas_io.py             # write TOPAS params, read dose (Stage 2+)
│   ├── maps/
│   │   ├── hu_to_stopping.py       # Schneider HU→material/density (dose side)
│   │   └── hu_to_acoustic.py       # HU→(rho, c, alpha) (acoustic side)
│   ├── source/
│   │   └── p0_thermoacoustic.py    # p0 = Gamma * rho * dose (+ optional pulse convolution)
│   ├── forward/
│   │   ├── kwave_forward.py        # validation engine
│   │   └── jwave_forward.py        # differentiable engine
│   ├── recon/
│   │   └── time_reversal.py        # time-reversal in (possibly perturbed) medium
│   ├── metric/
│   │   ├── tof_localization.py     # baseline TOF error
│   │   └── fisher_crb.py           # Fisher information / Cramér–Rao bound objective
│   ├── optimize/
│   │   ├── probe_geometry.py       # parameterize probe positions on accessible surface
│   │   ├── design_optimize.py      # optimal experimental design loop
│   │   └── robust_objective.py     # uncertainty model + robust reformulation
│   └── surrogate/                  # Stage 6, optional
├── experiments/                    # one script per figure/result
├── tests/
└── results/
```

---

## 4. Physics the agent must implement correctly

**The two maps (from one CT).**
- *Stopping-power side (dose):* Schneider stoichiometric calibration converts HU → tissue
  composition + mass density ρ; the Monte Carlo (or Bortfeld analytical proxy) then produces the
  dose and Bragg-peak depth. Do not confuse the per-voxel *relative stopping power* map with
  *water-equivalent thickness* (WET = path integral of RSP); WET is a verification output, not an
  input map.
- *Acoustic side:* HU → (ρ, c, α) per voxel.
  - density ρ: piecewise-linear in HU (soft-tissue branch near water; bone branch with a steeper
    ramp). Pull exact breakpoints from a cited source.
  - sound speed c: linear function of apparent density; c_min ≈ 1500 m/s (water/soft tissue),
    c_max up to ~3000–4000 m/s in cortical bone.
  - attenuation α: power law `α = α₀ · f^y` (dB/cm), α₀ and y tissue-dependent; bone strongly
    attenuating; no consensus mapping — this is deliberately an uncertainty axis later.
  - Note ρ is shared by both maps: one calibrated density map anchors both physics domains.

**Thermoacoustic source.** Under stress/thermal confinement, initial pressure
`p0 = Γ · ρ · D`, where D is dose in Gy (= J/kg) and Γ is the Grüneisen parameter. Start with the
instantaneous (δ-pulse) assumption; add realistic accelerator pulse duration via temporal
convolution as a later refinement (it broadens the signal and shifts apparent TOF).

**Forward propagation.** Solve the acoustic wave equation on the heterogeneous (ρ, c, α) grid with
PML boundaries; record pressure at sensor positions.

**Time-reversal reconstruction.** Re-emit the recorded sensor signals backward through the medium;
the wave refocuses at the source. Crucially, reconstruction uses the *assumed* acoustic map, which
in the robust experiments will differ from the *true* map — that mismatch is the whole point.

---

## 5. Staged plan (each stage ships a checkpoint)

### Stage 0 — Scaffolding (½ day)
- Create repo, env (`k-wave-python`, `jwave`/JAX, `pydicom`, `optax`).
- Write `physical_constants.yaml` skeleton with citation placeholders.
- **Done when:** `pytest` runs an empty suite; both kwave and jwave import and run a trivial 2D sim.

### Stage 1 — Acoustic engine + homogeneous validation (2–3 days)
- Bortfeld analytical Bragg dose in a 2D water box → `p0 = Γ·ρ·D`.
- Propagate in k-Wave; place a single sensor; estimate range from TOF.
- Repeat in j-Wave; confirm the two engines agree.
- **Done when:** homogeneous range error is sub-millimetre (matches the ~0.1% literature figure),
  and k-Wave vs j-Wave signals agree to a small tolerance. *This validates the engine before any
  heterogeneity.*

### Stage 2 — Two-map conversion + heterogeneous forward (3–4 days)
- Implement `hu_to_acoustic.py` (ρ, c, α) and a numerical phantom with a bone slab and an air gap.
- Optionally swap the analytical dose for real TOPAS dose here (only if TOPAS install is ready;
  otherwise stay analytical and note it).
- Run heterogeneous forward; compare against a homogenized variant.
- **Done when:** you reproduce the known degradation — reduced amplitude and TOF error growth at
  bone/air interfaces (qualitatively matching Jones 2018). *Reproducing the problem is the trust
  checkpoint.*

### Stage 3 — Reconstruction + localization metric (2–3 days)
- Time-reversal reconstruction in the heterogeneous medium.
- Implement two metrics: (a) TOF/localization error; (b) Fisher information → Cramér–Rao bound on
  the estimated Bragg-peak position given sensor signals + noise model.
- **Done when:** for any (phantom, beam, probe-config) you get a single scalar localization-quality
  score, and CRB tracks empirical error as noise varies.

### Stage 4 — Differentiable probe optimization (3–4 days)
- Parameterize probe positions on the anatomically accessible surface (continuous coordinate along
  the skin/probe surface).
- Optimize the localization metric over probe positions using j-Wave gradients (`optax`);
  keep the Bayesian-opt fallback for the non-smooth CRB objective.
- **Done when:** the optimized probe configuration beats a naive/default placement on the same
  phantom, with a clear before/after figure.

### Stage 5 — Robustness to acoustic-map uncertainty (THE result, 4–5 days)
- Define an uncertainty model θ over the HU→acoustic mapping: e.g. scale bone c within a plausible
  band, perturb α (α₀, y) given the no-consensus reality, jitter the density ramp. Bound
  magnitudes from cited uncertainty figures.
- Reformulate the objective as robust: minimize worst-case (or expected) localization error over θ
  — i.e. reconstruct with a *perturbed/assumed* map while the *true* forward map differs.
- Compare a robustly-optimized config against an amplitude-only-optimized config under the same
  perturbations.
- **Done when:** the robust design degrades measurably less than the naive design as the mapping is
  perturbed. *This single plot is the paper's core claim.*

### Stage 6 — Surrogate acceleration (optional, only if needed)
- If the per-config j-Wave forward is too slow to sweep across patients/beams, train an emulator
  (probe-config + local anatomy → localization metric) and run the optimization on the surrogate,
  validating top candidates back in j-Wave.
- **Done when:** surrogate-driven optimization reaches configs within tolerance of the full-sim
  optimum at a fraction of the cost.

---

## 6. Known pitfalls (tell the agent to watch these)

- **Grid resolution vs frequency:** enforce ≥3 points per wavelength at the highest frequency of
  interest and a CFL number ≈0.3; bone (high c) and sharp interfaces need care. Validate stability
  before trusting results.
- **PML:** use a perfectly matched layer to suppress boundary reflections; verify no wrap-around
  artefacts contaminate sensor traces.
- **Dose is computed once per beam, acoustics many times.** Never recompute dose inside the probe
  optimization loop.
- **Start in 2D.** Develop and debug the whole pipeline in 2D; move to 3D only for final results —
  3D forward sims are orders of magnitude heavier.
- **δ-pulse vs realistic pulse:** the instantaneous assumption overstates achievable accuracy;
  flag it and add pulse convolution before any clinical-sounding claim.
- **Reconstruction map ≠ true map (Stage 5):** keep the "assumed" and "true" acoustic maps as two
  distinct objects in code so the mismatch is explicit and can't be accidentally removed.
- **Constants provenance:** any physical constant without a citation in `physical_constants.yaml`
  is a bug.

---

## 7. Validation anchors (reproduce before you innovate)

- Homogeneous sub-mm range accuracy → Stage 1.
- Heterogeneity-driven amplitude drop and TOF error at bone/air (Jones et al. 2018, *Phys. Med.
  Biol.*) → Stage 2.
- Time-reversal reconstruction behaviour for range/dose verification (Yu et al. 2019, *Med. Phys.*)
  → Stage 3.

Full bibliographic details to be filled into `README.md` references section by the owner.

---

## 8. Definition of done for the whole project

A patient/phantom-specific pipeline that, given a CT and a beam plan, outputs a probe placement
optimized for robust Bragg-peak localization, together with a figure showing that the robust design
holds up under CT→acoustic mapping uncertainty where a naive design fails. Stages 1–3 alone
constitute a validated reproduction; Stages 4–5 constitute the original contribution.
