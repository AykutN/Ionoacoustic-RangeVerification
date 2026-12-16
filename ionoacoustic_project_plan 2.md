# Ionoacoustic Bragg-Peak Localization — Robust Probe Placement in **4D Lung** (Revised Plan)

**Owner:** Yusuf Aykut · **Context:** simulation project, Özyeğin (Prof. Burçin Ünlü)
**Audience of this file:** a coding agent (Claude Code) executing the build stage by stage.
**Status:** supersedes the bone/skull-phantom plan. Slice-1 (water) and the Slice-3 machinery
(time-reversal + TOF-CRB) are retained; the bone-slab phantom and bone constants are retired.

---

## 0. Why this revision exists (read this first)

The previous plan validated the acoustic engine in homogeneous water (good) and then introduced
heterogeneity as a **bone slab in a water tank** (a toy). That geometry cannot carry the project's
thesis: the contribution is *patient-specific, robustness-optimized probe placement*, but "patient-
specific" and "accessible probe surface" are meaningless on a slab — there is no anatomy to be
specific to and no realistic skin surface to place probes on.

This revision moves the working medium to a **real 4D lung CT** (respiratory-resolved) with **TOPAS
Monte-Carlo dose**. Lung is deliberately chosen even though — in fact *because* — it is the worst
acoustic medium for this technique. That choice is defended in §2, and it changes the whole
robustness story: the uncertainty is no longer a hypothetical mapping perturbation, it is a **real,
measured respiratory cycle** on top of the mapping uncertainty.

**One sentence:** given a patient's 4D lung CT and beam plan, solve for the chest-wall probe
placement that maximizes Bragg-peak localization *and* holds up across (a) the breathing cycle and
(b) the uncertain CT→acoustic map.

**Site is a switch, not a hard-coding.** Lung is the first and hardest target, but the pipeline is
parameterized by anatomical site (§12): switching to liver, prostate, or head is a config change, not
a re-plan. Try lung; if it proves infeasible, pivot the site and keep the machinery.

---

## 1. One-paragraph goal

Proton dose deposits a sharp Bragg peak; the sudden local heating emits a thermoacoustic pressure
wave whose time-of-flight (TOF) to acoustic sensors reveals *where* the peak sits. In homogeneous
water this works to sub-millimetre accuracy. In lung it is far harder: **aerated parenchyma is an
air/tissue foam that is nearly acoustically opaque at protoacoustic frequencies** — very low and
dispersive sound speed, very high attenuation, and a large impedance mismatch that drops the signal
20–30 dB before it reaches the chest wall. On top of that, breathing continuously changes both the
acoustic map (inflation ⇒ aeration ⇒ sound speed/attenuation) and the Bragg-peak location (organ
motion shifts range). **Prior work characterizes heterogeneity degradation in liver/prostate (Jones
2018) or sweeps arrays in homogeneous media; lung is largely avoided precisely because of the air
problem, and no one has posed the 4D, patient-specific, robust probe-placement question here.** This
project poses exactly that: find the placement that best exploits the limited acoustic *windows*
(through the solid tumour, the mediastinum, the intercostal spaces — avoiding aerated lung and ribs)
and stays good across the respiratory cycle.

**What this project is NOT:** not a new reconstruction neural network (that space is crowded), and
no spiking-neural-network track (separate work — keep it out of this repo).

---

## 2. The honest feasibility position (do not skip — it defines the deliverable)

Reviewers will immediately object that "ionoacoustics through aerated lung is basically impossible."
They are largely right, and the plan is built around that fact rather than against it.

1. **Aerated lung is near-opaque.** Below ~10 kHz, lung sound speed is only ~25–70 m/s (foam of air
   + tissue), density ~0.35–0.7 g/cm³, attenuation extremely high and strongly frequency-dependent;
   through-lung transmission to the chest wall loses ~20–30 dB. Across the protoacoustic band (tens
   to a few hundred kHz) lung remains strongly attenuating with a large impedance mismatch. **Expect
   direct through-lung detection to mostly fail.**

2. **The source sits in a favourable spot; egress is the problem.** Lung proton targets are usually
   *solid tumours* (denser, more water-like than aerated lung). The thermoacoustic source
   `p0 = Γ·ρ·D` is therefore strongest inside the tumour. The challenge is getting that signal *out*
   to a probe without crossing too much aerated lung or hitting a rib.

3. **This is what makes probe placement decisive, not marginal.** In water/liver/prostate, signal
   reaches probes almost anywhere, so placement is a minor optimization. In lung, signal escapes only
   through narrow, patient-specific **acoustic windows**, and those windows *move with breathing*.
   Placement becomes make-or-break — which is exactly the regime where a formal, robust,
   patient-specific optimizer earns its keep.

4. **Define the deliverable accordingly.** The project's job is to *characterize and exploit the
   windows*, not to claim localization "through lung." The honest success criterion for the core
   result (Stage 5) is: a robustly-placed probe set localizes the peak within tolerance across the
   breathing cycle where a naive placement fails. If even the windows don't support localization,
   that is a valid, publishable **negative/limits result** — quantifying where and when protoacoustic
   lung verification is and isn't possible.

5. **Cost of the pivot — state it plainly.** The bone track was anchored to **Chen et al. 2024**
   (*Med Phys*), first-party experimental data (proton-acoustic through a real bone plate, with
   k-Wave agreement to sub-2 mm) that Ünlü co-authored. **Lung has no equivalent in-house
   experimental anchor.** Validation now leans on Jones 2018 (liver/prostate, qualitative), the
   Bioengineering 2025 lung numbers (range error up to ~3.72 mm), and the homogeneous-water
   regression test. See §11 for the recommended way to buy back a validation anchor (a liver or
   prostate intermediate case before lung).

---

## 3. What carries over vs. what is replaced

| Component | Prior (bone) plan | This (4D lung) plan |
|---|---|---|
| Homogeneous-water validation (Slice 1) | engine unit test | **KEEP unchanged** — the only analytic ground truth; regression test, not a deliverable |
| Time-reversal reconstruction (Slice 3) | in perturbed medium | **REUSE** — medium-agnostic; assumed-vs-true map hook already exists |
| TOF-CRB metric (Slice 3) | validated, Pearson≈0.98 | **REUSE** — medium-agnostic scalar localization-quality score |
| Optimizer scaffolding (Stages 4–5) | designed, not built | **REUSE + EXTEND** — robust objective now spans two axes |
| Constants-provenance golden rule | in force | **KEEP** — every constant cited in YAML |
| Heterogeneous geometry | bone slab in water tank | **REPLACE** → real 4D lung CT (DIR-Lab / TCIA 4D-Lung) |
| Acoustic constants | bone (Chen 2024: c=2400, ρ=1800, Γ=3.28) | **REPLACE** → lung-foam + air + rib branches (§7) |
| Dose | analytical Bortfeld | **REPLACE** → TOPAS MC on the CT (analytical retained only for the §5 water unit test) |
| Robustness axis | CT→acoustic mapping only | **EXPAND** → respiratory phase (real, from 4D CT) **+** mapping uncertainty |
| Primary experimental anchor | Chen 2024 (first-party) | **LOST** — see §2.5 and §11 |

**Rule for the agent:** do not delete the water case or the Slice-3 modules. They are the parts you
trust. Everything bone-specific (`config` bone branch, bone-slab phantom builder, thin-slab
transmission sanity band) is retired but kept in git history.

---

## 4. Tech stack (with rationale)

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11 | one language across dose, acoustics, optimization |
| Dose (primary) | **TOPAS (Geant4 MC)** via DICOM-RT Ion import + Schneider HU schema | now first-class; matches Ünlü's world; publishable |
| Dose (unit test only) | Analytical Bragg (Bortfeld 1997) in a water box | validates the acoustic engine where a closed-form answer exists |
| CT / motion | `pydicom` (read 4D phases); a deformable-registration tool (e.g. `SimpleITK`/plastimatch) to relate phases and propagate the target/landmarks | needed to move dose + labels between respiratory phases |
| Acoustic forward (validation) | `k-wave-python` | gold-standard pseudospectral solver |
| Acoustic forward (optimization) | `jwave` (JAX, differentiable) | gradients of the localization metric w.r.t. probe position |
| Optimization | `optax` (gradient) + `botorch`/Bayesian-opt fallback | route depends on metric smoothness / geometry constraints |
| Surrogate (Stage 6, optional) | `flax`/PyTorch | only if the 4D × multi-phase × TOPAS sweep is too slow |

**Golden rule (unchanged):** never hardcode a physical constant from memory. Every mapping constant
(density ramps, HU→sound-speed relations, attenuation α₀/y, Grüneisen Γ, lung-inflation dependence)
is pulled from a cited source and written into `config/physical_constants.yaml` with the citation in
a comment. A constant without a citation is a bug.

---

## 5. Repository structure (extends the existing repo)

```
ionoacoustic-probe-design/
├── config/
│   ├── physical_constants.yaml     # + lung/air/rib acoustic branches (cited)
│   ├── acoustic_uncertainty.yaml   # + lung SOS/attenuation/inflation band
│   ├── ct4d.yaml                   # NEW: 4D dataset path, phase list, HU windows, target/beam
│   └── sim.yaml                    # grid, dt, PML, frequency band (lung-driven, see §9)
├── src/
│   ├── dose/
│   │   ├── bragg_analytical.py     # retained for the water unit test
│   │   └── topas_io.py             # PRIMARY: write TOPAS params, read per-phase dose
│   ├── ct/                         # NEW
│   │   ├── load_4dct.py            # read phases, HU, geometry, spacing
│   │   ├── register_phases.py      # DIR between phases; propagate target + landmarks
│   │   └── beam_plan.py            # beam geometry per phase; Bragg-peak ground-truth position
│   ├── maps/
│   │   ├── hu_to_stopping.py       # Schneider HU→material/density (dose side)
│   │   └── hu_to_acoustic.py       # HU→(ρ,c,α): soft-tissue / lung-foam / air / rib-bone branches
│   ├── source/
│   │   └── p0_thermoacoustic.py    # p0 = Γ·ρ·D (+ optional accelerator pulse convolution)
│   ├── forward/
│   │   ├── kwave_forward.py        # validation engine
│   │   └── jwave_forward.py        # differentiable engine
│   ├── recon/
│   │   └── time_reversal.py        # REUSE (assumed vs true map; per-medium CFL resampling)
│   ├── metric/
│   │   ├── tof_localization.py     # baseline TOF error
│   │   └── fisher_crb.py           # REUSE — TOF Cramér–Rao bound objective
│   ├── windows/                    # NEW (lung-specific)
│   │   └── acoustic_windows.py     # map chest-wall positions → signal-survival / CRB field
│   ├── optimize/
│   │   ├── probe_geometry.py       # positions on accessible chest wall; rib/intercostal mask
│   │   ├── design_optimize.py      # optimal-design loop
│   │   └── robust_objective.py     # joint (respiratory-phase, mapping) robust reformulation
│   └── surrogate/                  # Stage 6, optional
├── experiments/                    # one script per figure/result
├── tests/                          # water regression + CRB lower-bound checks stay green
└── results/
```

---

## 6. The 4D lung dataset (what to expect)

Written dataset-agnostic; confirm which one is on disk and set `config/ct4d.yaml` accordingly.

- **DIR-Lab 4DCT** (common choice): 10 cases, each with **10 respiratory phases** (0%→90% in 10%
  steps). **Phase 0% = end-inhalation (maximum inflation ⇒ most air ⇒ worst acoustics); phase 50% =
  end-exhalation (least air).** 300 manually-identified landmark points exist for the two extreme
  phases (0% and 50%), in-plane resolution 256–512. Those landmarks are a gift: they give you a
  registered inhale↔exhale bracket for free, so the respiratory robustness axis has ground-truth
  correspondence at its two extremes.
- **TCIA "4D-Lung"** (alternative): NSCLC patients, phase-binned 4DCT (+ often CBCT). Use if that is
  what you have.

**How the 4D set is used:** each phase is a *distinct true acoustic map* and a *distinct Bragg-peak
location*. Deformable registration (`register_phases.py`) relates phases so the same physical target
point can be tracked and the dose/labels propagated. The inhale (0%) and exhale (50%) phases are the
natural worst/best-case bracket for the robustness plots.

---

## 7. Physics the agent must implement correctly

**The two maps (from one CT), now with a lung branch.**

- *Stopping-power side (dose):* Schneider stoichiometric calibration converts HU → tissue
  composition + mass density ρ; TOPAS then produces per-phase dose and Bragg-peak depth. WET
  (water-equivalent thickness) is a verification output, not an input map.
- *Acoustic side:* HU → (ρ, c, α) per voxel, **piecewise by tissue regime** — pull every breakpoint
  from a cited source (Duck 1990 handbook; Mast 2000 for soft tissue; lung-specific refs below):
  - **soft tissue** (near water): c ≈ 1500 m/s, ρ ≈ 1000–1060 kg/m³, mild attenuation.
  - **aerated lung foam** (HU ≈ −900…−500): the hard branch. ρ ≈ 350–700 kg/m³ and **strongly
    dependent on inflation (⇒ on respiratory phase)**; effective c is low and dispersive (foam
    regime, ~25–70 m/s at low kHz; treat the protoacoustic-band value as uncertain and source it);
    attenuation very high, α = α₀·f^y with large α₀. **This branch is where the signal dies —
    model it, don't smooth it away.**
  - **air / large airways** (HU ≈ −1000): near-total reflector; enforce as an (almost) impenetrable
    acoustic boundary, not a mild gradient.
  - **rib / cortical bone** (HU high, ≈ +300…+1500): high c (~2400–3000+ m/s), high ρ; reflects and
    refracts. Ribs are the *other* obstacle to a chest-wall probe (they cast acoustic shadows).
  - Note ρ is shared with the dose side: one calibrated density map anchors both physics domains.

**Thermoacoustic source.** `p0 = Γ·ρ·D` (D in Gy = J/kg). Start with the instantaneous (δ-pulse)
assumption; add accelerator pulse-duration convolution as a later refinement (it broadens the signal
and shifts apparent TOF). Γ for water ≈ 0.11 (Hepler 1969 / Petrova 2013 chain, already in the
repo); for tissue, most protoacoustic work reuses the water value as a ~70–80%-water approximation —
mark that assumption explicitly in the YAML, do not silently generalize.

**Forward propagation.** Solve the wave equation on the heterogeneous (ρ, c, α) grid with PML
boundaries; record pressure at chest-wall sensor positions. See §9 for the lung-driven grid/CFL
tension.

**Time-reversal reconstruction (reuse).** Re-emit recorded sensor signals backward through the
*assumed* map; the wave refocuses at the source. In the robust experiments the assumed map/phase
differs from the true one — that mismatch is the whole point. Keep "assumed" and "true" as two
distinct objects in code.

**Two robustness axes (the core reformulation).** Localization must be robust to:
1. **θ_resp — respiratory phase** (real, from the 4D CT): each phase = different true acoustic map +
   different peak location. This axis is *measured*, not synthetic — its main virtue over the bone
   plan.
2. **θ_map — CT→acoustic mapping uncertainty** (as before, but larger in lung): inflation-dependent
   ρ, no-consensus HU→(c,α), foam-model uncertainty. Bound magnitudes from cited figures.

Robust objective: choose probe placement minimizing worst-case (or expected) localization error over
the joint distribution of (θ_resp, θ_map).

---

## 8. Staged plan (each stage ships a checkpoint)

### Stage 0 — Scaffolding + data + TOPAS bring-up
- Load the 4D lung CT (`load_4dct.py`); confirm phases, spacing, HU windows in `config/ct4d.yaml`.
- Stand up TOPAS with DICOM-RT Ion import; run a trivial CT dose and read it back (`topas_io.py`).
- Deformable registration between phases; propagate the target point + the 0%/50% landmarks.
- **Done when:** each respiratory phase loads as a labelled (ρ,c,α)-ready volume; TOPAS produces a
  dose grid on one phase; `pytest` water tests + CRB lower-bound tests still pass.

### Stage 1 — Acoustic engine validation in homogeneous water (KEEP)
- Analytical Bragg dose in a 2D water box → `p0 = Γ·ρ·D`; propagate in k-Wave; single-sensor TOF
  range estimate; repeat in j-Wave; confirm the engines agree.
- Separately, sanity-check TOPAS dose against the analytic Bragg curve in the same water box.
- **Done when:** homogeneous range error is sub-mm and k-Wave vs j-Wave agree to tolerance. *This is
  the regression test that guards every later change.*

### Stage 2 — Two-map conversion on real lung CT + heterogeneous forward (single phase)
- Implement `hu_to_acoustic.py` with all four branches (§7); build the (ρ,c,α) volume for **one**
  respiratory phase (start with **exhale 50%** — least air, best chance of signal).
- TOPAS dose on that phase → `p0`. Forward-propagate to a chest-wall sensor ring.
- Quantify signal survival: amplitude reaching each chest-wall position vs. a homogenized/water
  reference; identify which paths (through tumour/mediastinum/intercostal) carry signal and which are
  dead (through aerated lung / behind ribs).
- **Done when:** you reproduce and *quantify* the lung degradation — large amplitude loss and TOF
  error growth, qualitatively consistent with Jones 2018 (liver/prostate) and the Bioengineering
  2025 lung range errors (~mm-scale). *Reproducing the problem quantitatively is the trust
  checkpoint.*

### Stage 3 — Reconstruction + localization metric on the lung phase (REUSE)
- Time-reversal reconstruction in the heterogeneous lung medium.
- Compute (a) TOF/localization error and (b) TOF-CRB given the sensor signals + noise model.
- Build the **acoustic-window / CRB field** (`acoustic_windows.py`): for candidate chest-wall
  positions, map the achievable localization quality — a spatial picture of "where a probe can
  actually localize the peak."
- **Done when:** for a (phase, beam, probe-config) you get a single scalar localization-quality
  score, CRB tracks empirical error as noise varies (reuse the validated Pearson/lower-bound checks),
  and the CRB field clearly separates window vs. dead regions.

### Stage 4 — Probe-placement optimization (single phase)
- Parameterize probe positions along the accessible chest-wall surface; apply a **rib/intercostal
  mask** (probes live in intercostal spaces, not on bone) and a skin-contact constraint.
- Optimize the localization metric (CRB, or focus quality) over positions — j-Wave gradients with
  `optax`; Bayesian-opt fallback for the masked/non-smooth objective.
- **Done when:** the optimized config beats a naive/uniform placement on the same phase, with a clear
  before/after figure.

### Stage 5 — Robustness across respiratory phase + mapping uncertainty (THE result)
- Reconstruct with a *fixed assumed* map/phase (e.g. the planning phase) while the **true** state
  sweeps the real respiratory cycle (0%→90%) and the mapping-uncertainty distribution θ_map.
- Reformulate the objective as robust (worst-case or expected over the joint (θ_resp, θ_map)); solve
  for the robust placement.
- Compare robust vs. amplitude-only / single-phase-optimized placements under the same sweep. Use the
  landmarked 0%↔50% extremes as the headline inhale/exhale bracket.
- **Done when:** the robust design degrades measurably less across the breathing cycle and map
  perturbations than the naive design. *This single plot is the paper's core claim.* (If no placement
  survives, report the limits honestly — that is the §2.4 negative result.)

### Stage 6 — Surrogate acceleration (optional, likely needed here)
- 3D × 10 phases × TOPAS is expensive. If the sweep is too slow, train an emulator (probe-config +
  local anatomy/phase → localization metric), optimize on the surrogate, validate top candidates back
  in j-Wave.
- **Done when:** surrogate-driven optimization reaches configs within tolerance of the full-sim
  optimum at a fraction of the cost.

**Dimensionality discipline (unchanged principle):** develop and debug Stages 2–5 on a **2D axial
slice** through tumour + lung + chest wall (fast iteration), then lift to **3D** for the final result.
3D lung forward sims are orders of magnitude heavier.

---

## 9. Known pitfalls (lung-specific — watch these)

- **Grid/CFL double squeeze.** Grid resolution must resolve the *smallest* wavelength → set by the
  *lowest* sound speed (aerated lung) at the highest frequency ⇒ very fine grid. But the CFL-stable
  time step is set by the *highest* sound speed (ribs/bone, ~2400–3000 m/s) ⇒ small dt. Lung squeezes
  you from both ends; expect heavy cost and start in 2D. Enforce ≥3 points per wavelength and CFL≈0.3;
  validate stability before trusting anything.
- **Air must be a boundary, not a gradient.** Near-total reflection at air interfaces — model large
  airways/air pockets as (almost) impenetrable, or the solver will quietly leak signal through them.
- **Attenuation may kill the signal entirely.** That is a *result*, not a bug. Log amplitudes; don't
  auto-normalize traces in a way that hides how little energy survives.
- **Motion couples dose and acoustics.** The Bragg peak *moves* between phases; recompute the
  ground-truth peak position per phase from `beam_plan.py`. Do not assume a fixed target.
- **4D dose ≠ interplay dose.** The base plan uses per-phase *static* dose. The full interplay effect
  (beam-delivery timing vs. breathing) is a separate rabbit hole — flag it as a later refinement, not
  a Stage-2 requirement.
- **Dose once, acoustics many times.** Compute TOPAS dose per phase once; never recompute dose inside
  the probe-optimization loop.
- **Reconstruction map ≠ true map (Stage 5).** Keep "assumed" and "true" as distinct objects so the
  mismatch can't be accidentally removed.
- **δ-pulse vs realistic pulse.** The instantaneous assumption overstates achievable accuracy; add
  pulse convolution before any clinical-sounding claim.
- **Constants provenance.** Any acoustic constant without a citation in `physical_constants.yaml` is
  a bug — especially the shaky lung numbers.

---

## 10. Validation anchors (reproduce before you innovate)

- **Homogeneous sub-mm range accuracy** → Stage 1 (water regression, the trusted floor).
- **Heterogeneity-driven amplitude drop and TOF error** → Stage 2. Direct comparison paper: **Jones
  et al. 2018**, *Phys Med Biol* 63(2):025018 (liver + prostate). Lung magnitude cross-check:
  **Bioengineering 2025** (TOF, material heterogeneity; lung range errors up to ~3.72 mm).
- **Time-reversal reconstruction behaviour** → Stage 3. **Yu et al. 2019**, *Med Phys* 46(8):3649
  (and the 2021 3D head/liver extension).
- **Sound-speed robustness precedent** → Stage 5. **Patch et al. 2019**, *Med Phys* 46(1):318
  (±5% sound-speed robustness — the closest published analogue to the assumed-vs-true design).

Still to acquire (flagged in the literature review): **Jones 2018** and **Yu 2019** as PDFs. These
remain the two highest-priority missing papers — the Stage-2 and Stage-3 "done" criteria point
directly at them.

---

## 11. Recommended risk buy-back: a liver or prostate intermediate

Because the lung pivot **loses the Chen 2024 first-party anchor** (§2.5), consider validating the
full real-CT + TOPAS + time-reversal pipeline on a **liver or prostate case first** — the media where
the technique is known to work and where **Jones 2018 gives a direct quantitative comparison** — then
move to lung as the hard, novel case. Cost: one extra CT case. Benefit: a trusted, published
comparison point for the real-CT pipeline before betting the result on the medium where signal may
not survive. Strongly recommended; treat lung as the headline and liver/prostate as the validation
stepping-stone.

---

## 12. Making the target site a switch (lung first, others behind a flag)

You want to try lung even if it may not be feasible, and fall back to other anatomy if it isn't.
That is fully supported — treat the *site* as a first-class config object so a pivot is a flag
change, not a re-plan.

`config/site.yaml` (new): `site: lung_4d | liver_4d | prostate | head`, plus feature flags the rest
of the pipeline reads:

| Flag | lung_4d | liver_4d | prostate | head |
|---|---|---|---|---|
| `has_respiratory_4d` (θ_resp axis) | yes | yes (liver moves with breathing) | no (≈static) | no |
| `has_air_opacity` (foam/air windows) | yes | no | no | no |
| `has_bone_masking` (probe surface) | ribs | ribs (partial) | pelvis (partial) | skull |
| expected difficulty / SNR | hardest / lowest | moderate | easiest / highest | hard (skull) |
| direct validation anchor | weak (no first-party) | Jones 2018 (liver) | Jones 2018 (prostate) | **Chen 2024 (first-party)** |

**Universal core — identical across every site, do not re-derive per site:** the water regression
(Stage 1), TOPAS dose on the CT, HU→(ρ,c,α) branch maps, time-reversal reconstruction, the TOF-CRB
metric, accessible-surface probe parameterization with bone masking, and the assumed-vs-true
**mapping** robustness axis (θ_map).

**Toggles per site:** the **respiratory 4D axis** (collapses to a single phase when
`has_respiratory_4d=false`) and the **air / acoustic-window physics** (the Stage-2 window analysis
and air-as-boundary handling switch off when `has_air_opacity=false`).

**Recommended fallback progression if lung stalls:**
1. **prostate** — near-static, no air, best SNR; the cleanest place to prove the real-CT + TOPAS +
   time-reversal pipeline against Jones 2018 numbers.
2. **liver** — keeps the respiratory 4D axis (liver moves with breathing) but drops air opacity; a
   gentler version of the lung robustness story.
3. **head** — returns the **Chen 2024 first-party anchor** given up for lung; skull attenuation keeps
   probe placement meaningful.

Keep lung as the headline (highest novelty, hardest problem); the flag lets Claude Code fall back
without touching the core.

---

## 13. Config changes to make now

- `config/physical_constants.yaml`: add **lung-foam**, **air**, and **rib/cortical-bone** acoustic
  branches (ρ, c, α₀, y), each with a citation comment (Duck 1990; Mast 2000; lung-ultrasound refs).
  Retire the bone-slab-only constants (keep in git history).
- `config/acoustic_uncertainty.yaml`: add the **lung sound-speed / attenuation / inflation** band and
  register **respiratory phase** as a first-class uncertainty axis alongside the mapping band.
- `config/ct4d.yaml` (new): dataset path, phase list, HU windows per tissue branch, target point,
  beam geometry, planning phase.
- `config/sim.yaml`: recompute grid spacing from lung c_min and dt from rib/bone c_max (§9).

---

## 14. Definition of done for the whole project

A patient-specific pipeline that, given a **4D lung CT** and a beam plan, outputs a chest-wall probe
placement optimized for **robust** Bragg-peak localization, plus a figure showing that the robust
design holds up across the respiratory cycle and CT→acoustic mapping uncertainty where a naive design
fails — or, failing that, a quantified map of *when and where* protoacoustic lung range verification
is feasible at all. Stages 1–3 constitute a validated reproduction of the physics; Stages 4–5 are the
original contribution.

---

## Appendix — sources consulted for this revision

- Lung acoustic properties: Rueter et al., *Ultrasonics* (attenuation/speed vs. frequency &
  inflation); "Ultrasound properties of lung tissue and their measurements," *Ultrasonics*; Duck,
  *Physical Properties of Tissue* (1990). Aerated-lung c ≈ 25–70 m/s (<10 kHz), ρ ≈ 0.35–0.7 g/cm³,
  ~20–30 dB through-lung loss.
- Lung protoacoustic difficulty: Jones et al. 2018 (liver/prostate CT-based heterogeneity);
  Bioengineering 2025 (material-heterogeneity TOF study; lung range error up to ~3.72 mm).
- 4D lung CT: DIR-Lab 4DCT (10 phases, 0%/50% landmarked); TCIA 4D-Lung.
- TOPAS 4D / DICOM: TOPAS (Perl et al.); DICOM-RT Ion import; 4D MC lung interplay (Dowdell/
  Grassberger et al.).
- (Full bibliographic details live in `ionoacoustic_literature_review.md`.)
