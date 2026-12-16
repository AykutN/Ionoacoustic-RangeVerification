# Ionoacoustic Slice 2 — Heterogeneous Forward (Bone-Blocks-Path) Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a spatially-varying (heterogeneous) medium to the j-wave forward propagation, insert a bone slab directly between the true Bragg-peak source and one sensor while a second sensor at the same distance has a clear water-only path, and show the bone-blocked signal is measurably degraded relative to the clear signal — validated against first-principles acoustic impedance-mismatch physics (not an invented number, since no published benchmark exists for this exact geometry).

**Architecture:** Reuse Slice 1's dose/source pipeline unchanged (still 2D, still analytical Bortfeld dose in water). Extend `jwave_forward.run_forward` to optionally accept per-voxel `rho`/`c` arrays instead of only scalars (backward-compatible — Slice 1's tests must keep passing unmodified). A new `src/maps/material_regions.py` builds the heterogeneous field arrays (water background + a rectangular bone region). A new `src/maps/acoustic_impedance.py` computes the theoretical reflection/transmission prediction from cited bone/water properties, which the hard-gate test checks the simulated amplitude ratio against.

**Tech Stack:** Same as Slice 1 — `jwave`/JAX, `numpy`, `scipy`, `pyyaml`, `pytest`, `matplotlib`.

**Geometry (derived and pre-verified against the grid, do not redesign):**
- True peak `(peak_x, peak_z)` = actual `argmax(p0)` from Slice 1's `make_p0_field()` (~25.6mm, ~24.6mm; always recompute via argmax, never hardcode).
- Bone slab: rectangle `x ∈ [peak_x − 5mm, peak_x + 5mm]`, `z ∈ [peak_z + 6mm, peak_z + 11mm]` (5mm thick, "cortical-bone-like" scale, positioned partway along the path to the blocked sensor).
- **Blocked sensor**: `(peak_x, peak_z + 18mm)` — directly distal, on-axis. The straight vertical path from the peak to this sensor stays at `x = peak_x` for its full length, which lies inside the slab's x-range — guaranteed to pass through bone.
- **Clear sensor**: `(peak_x + 18mm, peak_z)` — same z as the peak, offset laterally by 18mm. The straight horizontal path from the peak to this sensor stays at `z = peak_z` for its full length, which is entirely outside the slab's z-range (slab starts at `peak_z + 6mm`) — guaranteed water-only path.
- Both sensors are **exactly 18mm from the peak** (by construction), so amplitude can be compared directly with no 1/r spreading correction needed.
- Both placements reuse Slice 1's PROVEN-SAFE patterns: the clear sensor is "same-z-as-peak, laterally offset" (Task 3's bug fix — verified negligible p0 contamination); the blocked sensor is "on-axis but distal" (Task 4's bug fix — distal locations sit past the Bragg curve's sharp falloff, so no entrance-plateau contamination). Domain is 256×256 @ dx=0.2mm (51.2mm box), PML=20 cells=4mm margin, usable interior `[4mm, 47.2mm]` — both sensors (43.6mm and 42.6mm in their respective axes) and the slab sit safely inside this with margin. **Do not change these geometry numbers without re-verifying PML margins.**

---

## Guardrails — hard-won lessons from Slice 1 (read before writing any code)

1. **True source location is the actual `argmax(p0)`, never nominal `R0`.** Range straggling shifts the peak ~0.2–0.4mm proximal. Always compute it via `np.unravel_index(np.argmax(p0), p0.shape)`.
2. **The beam deposits dose along its entire path** (Bragg curve's entrance plateau is ~8% of peak even at z=0, on-axis). Sensors placed *proximal* to the peak, on-axis, get contaminated TOF/amplitude picks. This plan's geometry avoids this by construction (see above) — do not move sensors closer to the peak or to the proximal side without re-checking p0 contamination the way Slice 1 did (`p0[sensor_index]` should be ≪ `p0.max()`).
3. **CRITICAL — noise-averaged metrics can produce fake effects.** `localization_score`/`localize_peak` always average over a FIXED, small, deterministic seed range (`0..n_reps-1`). In Slice 1, iteratively tuning geometry against that fixed sample TWICE produced a result that reversed under fresh, independent seeds — a costly rework. **This slice sidesteps that trap entirely**: the core comparison here (bone-blocked vs clear amplitude) is tested at **`noise_std=0`, a single deterministic forward simulation** — there is no noise-averaging in the hard gate, so there is no fixed-seed-overfitting risk. If you add any noise-averaged check, it is secondary/optional and MUST be verified against an independent fresh seed range before being trusted (same discipline as Slice 1's correction).
4. **jwave's Medium API for array-valued fields is UNVERIFIED — do not assume it works like the scalar case.** Slice 1 only ever passed scalar floats for `sound_speed`/`density`. Task 1 below is a dedicated spike to confirm jwave 0.2.1 actually accepts `jnp.ndarray` fields of the domain's shape (likely wrapped as a `FourierSeries`, same pattern as `p0`, but VERIFY, don't assume).
5. **k-Wave cross-check remains unavailable on this machine** (missing `libfftw3f`). Do not attempt to fix this as part of this slice — it's out of scope.
6. **Attenuation (absorption) modeling is a stretch goal, not a requirement.** The hard gate for this slice validates against the reflection-only theoretical prediction (impedance mismatch at the two slab interfaces), which is fully achievable with just `rho`/`c` arrays — no absorption support needed. If Task 1's spike finds jwave cleanly supports an absorption/attenuation field, a later optional task can add it; if not, do not spend time working around it — document the simplification instead.

---

## Task 0: Add cited bone/tissue constants to `physical_constants.yaml`

**Files:**
- Modify: `config/physical_constants.yaml`
- Test: `tests/test_bone_constants.py`

**Step 1: Write the failing test**

```python
import yaml
from pathlib import Path

_CONST_PATH = Path(__file__).resolve().parents[1] / "config" / "physical_constants.yaml"


def test_bone_cortical_constants_present():
    const = yaml.safe_load(_CONST_PATH.read_text())
    bone = const["bone_cortical"]
    assert 3000 < bone["sound_speed_m_s"] < 4000
    assert 1500 < bone["density_kg_m3"] < 2200
    assert bone["attenuation_alpha0_Np_per_MHz_pow_d_per_m"] > 0
    assert 0.5 < bone["attenuation_power_d"] < 2.0
```

**Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_bone_constants.py -v`
Expected: FAIL (`KeyError: 'bone_cortical'`)

**Step 3: Add the constants**

Append to `config/physical_constants.yaml` (do not touch the existing `water`/`proton_range_energy`/`bortfeld` sections):

```yaml

# Cortical bone acoustic properties. Source: Jones KC et al. 2018, "Acoustic-based
# proton range verification in heterogeneous tissue: simulation studies," Phys Med
# Biol 63:025018, Table 1 (cortical bone row, HU>1000).
# - sound_speed_m_s: Table 1 "c" literature-reported value, itself citing
#   Schneider U, Pedroni E, Lomax A. "The calibration of CT Hounsfield units for
#   radiotherapy treatment planning." Phys Med Biol 1996;41:111-124.
# - density_kg_m3: independently corroborated in Yu et al. 2019 (Med Phys
#   46(8):3649), which cites the same cortical-bone reference density
#   (rho=1.908 g/cm^3) via Ranu HS, "The thermal properties of human cortical
#   bone: an in vitro study," Eng Med 1987;16:175-176.
# - attenuation_alpha0 / attenuation_power_d: Jones 2018 Table 1, citing Mast TD,
#   "Empirical relationships between acoustic parameters in human soft tissues,"
#   Acoust Res Lett Online 2000;1:37-42, and Hasgall et al., IT'IS Database for
#   thermal and electromagnetic parameters of biological tissues, v3.0, 2014
#   (doi:10.13099/VIP21000-03-0). Units are Nepers * MHz^-d * m^-1 (NOT dB/cm --
#   do not convert without showing the conversion explicitly in code comments).
bone_cortical:
  sound_speed_m_s: 3515.0
  density_kg_m3: 1908.0
  attenuation_alpha0_Np_per_MHz_pow_d_per_m: 54.553
  attenuation_power_d: 1.05
```

**Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_bone_constants.py -v`
Expected: PASS. Then run full suite: `.venv/bin/pytest -q` — must still show the same pass/skip count as before (no regressions).

**Step 5: Commit**

```bash
git add config/physical_constants.yaml tests/test_bone_constants.py
git commit -m "feat: add cited cortical bone acoustic constants (Jones 2018 Table 1)"
```

---

## Task 1: Spike — verify jwave supports spatially-varying Medium fields

**Files:**
- Test: `tests/test_jwave_heterogeneous_spike.py`

This is a throwaway investigation test, not a permanent feature test — its job is to determine the actual API before Task 2/3 are written for real. Do not skip it or assume the API shape.

**Step 1: Write the exploratory test**

```python
import numpy as np
import jax.numpy as jnp
from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis
from jwave.acoustics import simulate_wave_propagation


def test_medium_accepts_array_valued_fields():
    """Spike: confirm jwave 0.2.1's Medium accepts per-voxel sound_speed/density
    arrays (not just scalars), and that propagation through a fast/dense region
    behaves differently than through water alone."""
    N, dx = (64, 64), (0.0005, 0.0005)
    domain = Domain(N, dx)

    c = np.full(N, 1500.0)
    rho = np.full(N, 1000.0)
    # a "bone-like" fast/dense block in the middle of the domain
    c[20:44, 20:44] = 3500.0
    rho[20:44, 20:44] = 1900.0

    # Try wrapping as FourierSeries, matching the p0 pattern from Slice 1.
    # If this errors, inspect jwave.geometry.Medium's signature
    # (`python -c "from jwave.geometry import Medium; help(Medium)"`) and adjust --
    # report the ACTUAL working construction in your task report, don't guess silently.
    c_field = FourierSeries(jnp.expand_dims(jnp.asarray(c), -1), domain)
    rho_field = FourierSeries(jnp.expand_dims(jnp.asarray(rho), -1), domain)

    medium = Medium(domain=domain, sound_speed=c_field, density=rho_field, pml_size=10)

    p0_arr = jnp.zeros(N).at[10, 32].set(1.0)
    p0 = FourierSeries(jnp.expand_dims(p0_arr, -1), domain)
    time_axis = TimeAxis.from_medium(medium, cfl=0.3, t_end=2e-5)

    out = simulate_wave_propagation(medium, time_axis, p0=p0)
    assert out is not None
```

**Step 2: Run it**

Run: `.venv/bin/pytest tests/test_jwave_heterogeneous_spike.py -v -s`

If it fails on construction, use the Read/inspect approach noted in the comment (`help(Medium)`, check `jwave.geometry` source at `.venv/lib/python3.12/site-packages/jwave/geometry.py`) to find the correct way to pass spatially-varying fields, fix the test, and re-run until it passes. **Do not proceed to Task 2 until this passes and you understand the working pattern** — Task 2/3 depend on it.

**Step 3: Commit the confirmed-working spike**

```bash
git add tests/test_jwave_heterogeneous_spike.py
git commit -m "test: confirm jwave Medium API for spatially-varying sound_speed/density"
```

**Report in your task summary**: the exact working construction (e.g., "Medium accepts FourierSeries-wrapped arrays for sound_speed/density, same pattern as p0" or whatever you actually found), so Task 2/3 can be written consistently with it.

---

## Task 2: Build the heterogeneous medium field (bone slab in water)

**Files:**
- Create: `src/maps/material_regions.py`
- Test: `tests/test_material_regions.py`

**Step 1: Write the failing test**

```python
import numpy as np
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium


def test_bone_slab_medium_shape_and_values():
    p0, meta = make_p0_field()
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * meta["dx"], iz * meta["dx"]

    rho_field, c_field, slab_bounds = make_bone_slab_medium(peak_x, peak_z)

    assert rho_field.shape == (meta["nx"], meta["nz"])
    assert c_field.shape == (meta["nx"], meta["nz"])

    # Background is water everywhere except inside the slab
    assert rho_field[0, 0] == 1000.0
    assert c_field[0, 0] == 1500.0

    # Inside the slab (center of the rectangle), values are bone
    (x0, x1), (z0, z1) = slab_bounds
    cix = int(round(((x0 + x1) / 2) / meta["dx"]))
    ciz = int(round(((z0 + z1) / 2) / meta["dx"]))
    assert rho_field[cix, ciz] == 1908.0
    assert c_field[cix, ciz] == 3515.0

    # The clear-sensor path (same z as peak) must be entirely outside the slab
    assert z0 > peak_z  # slab starts strictly distal to the peak's own depth
```

**Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_material_regions.py -v`
Expected: FAIL (module missing).

**Step 3: Implement**

```python
"""Heterogeneous medium builder: water background + a rectangular bone slab.

Geometry is fixed by design (see docs/plans/2026-07-06-ionoacoustic-slice2-
heterogeneous-implementation.md): the slab sits between the true source peak and
a distal, on-axis "blocked" sensor, while a same-depth, laterally-offset "clear"
sensor's straight path stays entirely outside the slab.
"""
import numpy as np
import yaml
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_CONST = yaml.safe_load((_ROOT / "config/physical_constants.yaml").read_text())
_SIM = yaml.safe_load((_ROOT / "config/sim.yaml").read_text())

SLAB_HALF_WIDTH_M = 0.005   # 5mm each side of peak_x -> 10mm total width
SLAB_Z_START_OFFSET_M = 0.006   # slab starts 6mm distal to the peak
SLAB_THICKNESS_M = 0.005        # 5mm thick


def make_bone_slab_medium(peak_x, peak_z):
    """Return (rho_field, c_field, slab_bounds) for the 2D grid.

    slab_bounds = ((x0, x1), (z0, z1)) in meters.
    """
    nx, nz = _SIM["grid"]["nx"], _SIM["grid"]["nz"]
    dx = _SIM["grid"]["dx_m"]

    rho_field = np.full((nx, nz), _CONST["water"]["density_kg_m3"], dtype=np.float64)
    c_field = np.full((nx, nz), _CONST["water"]["sound_speed_m_s"], dtype=np.float64)

    x0, x1 = peak_x - SLAB_HALF_WIDTH_M, peak_x + SLAB_HALF_WIDTH_M
    z0 = peak_z + SLAB_Z_START_OFFSET_M
    z1 = z0 + SLAB_THICKNESS_M

    ix0, ix1 = int(round(x0 / dx)), int(round(x1 / dx))
    iz0, iz1 = int(round(z0 / dx)), int(round(z1 / dx))

    rho_field[ix0:ix1, iz0:iz1] = _CONST["bone_cortical"]["density_kg_m3"]
    c_field[ix0:ix1, iz0:iz1] = _CONST["bone_cortical"]["sound_speed_m_s"]

    return rho_field, c_field, ((x0, x1), (z0, z1))
```

**Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_material_regions.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/maps/material_regions.py tests/test_material_regions.py
git commit -m "feat: heterogeneous medium builder (water background + bone slab)"
```

---

## Task 3: Extend `jwave_forward.run_forward` to accept heterogeneous fields (backward-compatible)

**Files:**
- Modify: `src/forward/jwave_forward.py`
- Test: `tests/test_jwave_forward_heterogeneous.py`

**CRITICAL guardrail:** Slice 1's existing `tests/test_jwave_forward.py` calls `run_forward(sensors_xz)` with NO extra arguments and must keep passing unchanged. Add new parameters with defaults; do not change the existing call signature's behavior when they're omitted.

**Step 1: Write the failing test**

```python
import numpy as np
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium
from src.forward.jwave_forward import run_forward


def test_run_forward_accepts_heterogeneous_fields():
    p0, meta = make_p0_field()
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * meta["dx"], iz * meta["dx"]
    rho_field, c_field, _ = make_bone_slab_medium(peak_x, peak_z)

    sensor_xz = np.array([[peak_x, peak_z + 0.018]])  # the "blocked" sensor
    traces, t = run_forward(sensor_xz, rho_field=rho_field, c_field=c_field)

    assert traces.shape[0] == 1
    assert traces.shape[1] == t.shape[0]
    assert np.isfinite(traces).all()


def test_run_forward_still_homogeneous_by_default():
    """Regression guard: calling run_forward with no rho_field/c_field must behave
    exactly as Slice 1 established (homogeneous water, scalar constants)."""
    sensor_xz = np.array([[0.0256, 0.0]])
    traces, t = run_forward(sensor_xz)
    assert traces.shape[0] == 1
    assert np.isfinite(traces).all()
```

**Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_jwave_forward_heterogeneous.py -v`
Expected: FAIL (`run_forward() got an unexpected keyword argument 'rho_field'`).

**Step 3: Modify `run_forward`**

Read the current file first (`src/forward/jwave_forward.py`) before editing. Add `rho_field=None, c_field=None` parameters; when both are `None`, behavior must be byte-for-byte identical to the current implementation (scalar `sound_speed`/`density` passed to `Medium`). When provided, wrap them the way Task 1's spike confirmed works (e.g. as `FourierSeries`, matching the `p0` pattern) and pass those to `Medium` instead of the scalars:

```python
def run_forward(sensors_xz, rho_field=None, c_field=None):
    """Propagate the thermoacoustic p0 field and record pressure at sensors.

    If rho_field/c_field (ndarrays shaped (nx, nz)) are given, use a spatially-
    varying medium (see src/maps/material_regions.py). Otherwise, homogeneous
    water (Slice 1 behavior) is used unchanged.
    """
    nx, nz = _SIM["grid"]["nx"], _SIM["grid"]["nz"]
    dx = _SIM["grid"]["dx_m"]
    domain = Domain((nx, nz), (dx, dx))

    if rho_field is not None and c_field is not None:
        # Use Task 1's confirmed working construction here -- e.g.:
        c_medium = FourierSeries(jnp.expand_dims(jnp.asarray(c_field), -1), domain)
        rho_medium = FourierSeries(jnp.expand_dims(jnp.asarray(rho_field), -1), domain)
        medium = Medium(domain=domain, sound_speed=c_medium, density=rho_medium,
                         pml_size=_SIM["pml_size"])
    else:
        c = _CONST["water"]["sound_speed_m_s"]
        rho = _CONST["water"]["density_kg_m3"]
        medium = Medium(domain=domain, sound_speed=c, density=rho, pml_size=_SIM["pml_size"])

    # ... rest of the function (p0 construction, sensors, time_axis, simulate_wave_propagation,
    # transpose handling) stays EXACTLY as it currently is.
```

Adjust the exact wrapping to whatever Task 1 found actually works — the above is illustrative, not gospel.

**Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest tests/test_jwave_forward_heterogeneous.py -v`
Expected: PASS. Then run the FULL suite including Slice 1's original tests: `.venv/bin/pytest -q` — the existing homogeneous tests (`test_jwave_forward.py`, `test_localization.py`, `test_metric.py`, `test_optimize.py`) must show the exact same results as before (this is the regression check — if any of these change behavior, STOP, you've broken backward compatibility, do not proceed).

**Step 5: Commit**

```bash
git add src/forward/jwave_forward.py tests/test_jwave_forward_heterogeneous.py
git commit -m "feat: support spatially-varying medium in run_forward (backward-compatible)"
```

---

## Task 4: Theoretical impedance-mismatch prediction (the physics validation reference)

**Files:**
- Create: `src/maps/acoustic_impedance.py`
- Test: `tests/test_acoustic_impedance.py`

**Step 1: Write the failing test**

```python
import yaml
from pathlib import Path
from src.maps.acoustic_impedance import reflection_coefficient, slab_transmission

_CONST = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config" / "physical_constants.yaml").read_text()
)


def test_reflection_coefficient_water_bone():
    z_water = _CONST["water"]["density_kg_m3"], _CONST["water"]["sound_speed_m_s"]
    z_bone = _CONST["bone_cortical"]["density_kg_m3"], _CONST["bone_cortical"]["sound_speed_m_s"]
    R = reflection_coefficient(*z_water, *z_bone)
    # Water->bone is a large impedance jump; expect a substantial reflection
    # coefficient, well above a "negligible interface" threshold.
    assert 0.4 < R < 0.9


def test_slab_transmission_is_meaningfully_below_one():
    z_water = _CONST["water"]["density_kg_m3"], _CONST["water"]["sound_speed_m_s"]
    z_bone = _CONST["bone_cortical"]["density_kg_m3"], _CONST["bone_cortical"]["sound_speed_m_s"]
    T = slab_transmission(*z_water, *z_bone)
    # Net pressure-amplitude transmission through water-bone-water, from the two
    # impedance-mismatch interfaces alone (no absorption yet) -- should be clearly
    # below 1 (meaningful loss) but well above 0 (not total blockage).
    assert 0.3 < T < 0.9
```

**Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_acoustic_impedance.py -v`
Expected: FAIL (module missing).

**Step 3: Implement**

```python
"""First-principles normal-incidence acoustic impedance mismatch physics.

Used to sanity-check the j-wave simulated bone-slab amplitude degradation
against a theoretical prediction, since no published benchmark exists for this
exact geometry (Jones et al. 2018 explicitly avoided bone directly blocking the
acoustic path -- see project docs).
"""


def acoustic_impedance(rho, c):
    """Z = rho * c, the specific acoustic impedance (Rayl, kg/(m^2 s))."""
    return rho * c


def reflection_coefficient(rho1, c1, rho2, c2):
    """Normal-incidence pressure reflection coefficient magnitude at an interface
    from medium 1 into medium 2. R = (Z2-Z1)/(Z2+Z1)."""
    z1, z2 = acoustic_impedance(rho1, c1), acoustic_impedance(rho2, c2)
    return abs((z2 - z1) / (z2 + z1))


def transmission_coefficient(rho1, c1, rho2, c2):
    """Normal-incidence pressure transmission coefficient from medium 1 into
    medium 2. T = 2*Z2/(Z1+Z2) (amplitude ratio; can exceed 1, this is expected
    for a pressure -- not power -- transmission coefficient)."""
    z1, z2 = acoustic_impedance(rho1, c1), acoustic_impedance(rho2, c2)
    return 2 * z2 / (z1 + z2)


def slab_transmission(rho_outer, c_outer, rho_slab, c_slab):
    """Net pressure-amplitude transmission through a slab of a different medium
    embedded in an outer medium (outer -> slab -> outer), from the TWO
    impedance-mismatch interfaces alone. Ignores intrinsic absorption and
    internal multiple reflections/resonance -- a first-order estimate, not an
    exact solution. Used only as an order-of-magnitude sanity check.
    """
    t_in = transmission_coefficient(rho_outer, c_outer, rho_slab, c_slab)
    t_out = transmission_coefficient(rho_slab, c_slab, rho_outer, c_outer)
    return t_in * t_out
```

**Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_acoustic_impedance.py -v`
Expected: PASS. (With the cited values: Z_water=1.5e6, Z_bone≈6.71e6 Rayl, R≈0.634, T≈0.597 — both tests should pass comfortably within their bounds.)

**Step 5: Commit**

```bash
git add src/maps/acoustic_impedance.py tests/test_acoustic_impedance.py
git commit -m "feat: first-principles impedance-mismatch reflection/transmission physics"
```

---

## Task 5: The hard gate — bone-blocked amplitude vs clear-path amplitude, validated against theory

**Files:**
- Create: `src/metric/heterogeneous_degradation.py`
- Test: `tests/test_heterogeneous_degradation.py`

**Step 1: Write the failing test**

```python
import numpy as np
from src.metric.heterogeneous_degradation import measure_bone_degradation


def test_bone_blocks_path_degrades_amplitude():
    result = measure_bone_degradation()

    # 1. The bone-blocked signal amplitude is measurably lower than the
    #    equal-distance clear-water-path signal (deterministic, noise_std=0 --
    #    no seed-averaging risk here, see plan guardrail #3).
    assert result["amplitude_blocked"] < result["amplitude_clear"]

    ratio = result["amplitude_blocked"] / result["amplitude_clear"]
    # 2. The degradation is REAL (not marginal/noise-level): require at least a
    #    10% amplitude drop.
    assert ratio < 0.9

    # 3. The degradation is in the same ballpark as the first-principles
    #    impedance-mismatch prediction (order of magnitude, not exact --
    #    2D diffraction/finite-slab-width effects mean exact agreement isn't
    #    expected). Theoretical T ~= 0.6 (see test_acoustic_impedance.py);
    #    require the simulated ratio to land in a broad but meaningful band
    #    around it, clearly distinguishing "some water-bone impedance effect
    #    happened" from "wildly unphysical."
    assert 0.15 < ratio < 0.95
```

**Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_heterogeneous_degradation.py -v`
Expected: FAIL (module missing).

**Step 3: Implement**

```python
"""Measure the bone-slab-blocked vs clear-water-path amplitude degradation.

Deterministic (noise_std=0) by design -- this is a single forward simulation
comparison, not a noise-averaged statistic, specifically to avoid the seed-
overfitting trap documented in Slice 1 (docs/plans/2026-07-06-ionoacoustic-
slice2-heterogeneous-implementation.md guardrail #3).
"""
import numpy as np
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium
from src.forward.jwave_forward import run_forward


def measure_bone_degradation():
    p0, meta = make_p0_field()
    dx = meta["dx"]
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * dx, iz * dx

    rho_field, c_field, slab_bounds = make_bone_slab_medium(peak_x, peak_z)

    blocked_xz = np.array([[peak_x, peak_z + 0.018]])
    clear_xz = np.array([[peak_x + 0.018, peak_z]])

    traces_blocked, _ = run_forward(blocked_xz, rho_field=rho_field, c_field=c_field)
    traces_clear, _ = run_forward(clear_xz, rho_field=rho_field, c_field=c_field)

    amp_blocked = float(np.max(np.abs(traces_blocked[0])))
    amp_clear = float(np.max(np.abs(traces_clear[0])))

    return {
        "amplitude_blocked": amp_blocked,
        "amplitude_clear": amp_clear,
        "slab_bounds": slab_bounds,
        "peak_xz": (peak_x, peak_z),
    }
```

**Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_heterogeneous_degradation.py -v`
Expected: PASS. If the ratio falls outside `(0.15, 0.95)`, do NOT loosen the assertion to force a pass — first check: (a) is the clear sensor's path genuinely bone-free (print `rho_field`/`c_field` along the line between peak and clear sensor to confirm all-water), (b) is the blocked sensor's path genuinely passing through the slab, (c) are both sensors truly the same distance from the peak. If the geometry checks out and the ratio is still outside the band, STOP and report the actual measured ratio plus your diagnostic findings rather than adjusting the test to pass — this would indicate either a modeling issue or a genuinely interesting finding worth flagging (analogous to Slice 1's Task 1 Bragg-curve bug and Task 5/6 statistical correction — both were caught by NOT forcing a pass).

Then run the full suite: `.venv/bin/pytest -q` — confirm no regressions to Slice 1's tests.

**Step 5: Commit**

```bash
git add src/metric/heterogeneous_degradation.py tests/test_heterogeneous_degradation.py
git commit -m "feat: bone-slab degradation hard gate, validated against impedance-mismatch theory"
```

---

## Task 6: Slice 2 deliverable — before/after trace figure

**Files:**
- Create: `experiments/slice2_bone_degradation.py`

**Step 1: Write the experiment script**

```python
"""Slice 2 deliverable: visualize the bone-blocked vs clear-path sensor traces,
and report the measured amplitude ratio against the theoretical prediction.
"""
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium
from src.maps.acoustic_impedance import slab_transmission
from src.forward.jwave_forward import run_forward

_CONST = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config" / "physical_constants.yaml").read_text()
)


def main():
    p0, meta = make_p0_field()
    dx = meta["dx"]
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * dx, iz * dx

    rho_field, c_field, slab_bounds = make_bone_slab_medium(peak_x, peak_z)
    blocked_xz = np.array([[peak_x, peak_z + 0.018]])
    clear_xz = np.array([[peak_x + 0.018, peak_z]])

    traces_blocked, t_blocked = run_forward(blocked_xz, rho_field=rho_field, c_field=c_field)
    traces_clear, t_clear = run_forward(clear_xz, rho_field=rho_field, c_field=c_field)

    amp_blocked = np.max(np.abs(traces_blocked[0]))
    amp_clear = np.max(np.abs(traces_clear[0]))
    ratio = amp_blocked / amp_clear

    theory_T = slab_transmission(
        _CONST["water"]["density_kg_m3"], _CONST["water"]["sound_speed_m_s"],
        _CONST["bone_cortical"]["density_kg_m3"], _CONST["bone_cortical"]["sound_speed_m_s"],
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t_clear * 1e6, traces_clear[0], label=f"clear water path (amp={amp_clear:.3g})")
    ax.plot(t_blocked * 1e6, traces_blocked[0], label=f"through bone slab (amp={amp_blocked:.3g})")
    ax.set_xlabel("time (microseconds)")
    ax.set_ylabel("pressure (a.u.)")
    ax.set_title(
        f"Slice 2: bone-slab degradation. Simulated ratio={ratio:.3f}, "
        f"theory (impedance-mismatch only)={theory_T:.3f}"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/slice2_bone_degradation.png", dpi=150)
    print(f"amplitude_ratio_simulated={ratio:.4f}  theory_impedance_only={theory_T:.4f}")


if __name__ == "__main__":
    main()
```

**Step 2: Run it**

Run: `.venv/bin/python experiments/slice2_bone_degradation.py`
Expected: prints the simulated ratio and theoretical prediction, creates `results/slice2_bone_degradation.png`.

**Step 3: Commit (force-add, `results/*.png` is gitignored by default per Slice 1's `.gitignore`)**

```bash
git add -f results/slice2_bone_degradation.png
git add experiments/slice2_bone_degradation.py
git commit -m "feat: slice 2 deliverable -- bone-blocked vs clear-path trace figure"
```

---

## Definition of done (Slice 2)

- [ ] `pytest -q` fully green (all Slice 1 tests unchanged/passing, all new Slice 2 tests passing).
- [ ] Bone-blocked sensor amplitude is measurably (>10%) lower than the equal-distance clear-water-path sensor, at `noise_std=0` (deterministic, no seed-fitting risk).
- [ ] The measured degradation ratio is within a broad, honest, order-of-magnitude band around the first-principles impedance-mismatch prediction — not exact-matched, and explicitly NOT claimed to reproduce any specific paper's number (documented as physics-first validation, since Jones et al. 2018 explicitly avoided this exact geometry).
- [ ] All new physical constants (bone_cortical) are cited with paper + table + the primary source that paper itself cites.
- [ ] `results/slice2_bone_degradation.png` shows the two traces and both the simulated ratio and theoretical prediction.
- [ ] Slice 1's homogeneous pipeline is provably unaffected (regression checks pass at every task).

## What this slice deliberately does NOT do (later slices)

Real CT/HU ingestion (still material-region-direct, phantom-first); attenuation/absorption modeling (reflection-only physics for this slice); TOF/localization-error analysis through the bone slab (amplitude only — TOF through a 2D heterogeneous medium with refraction is a more complex follow-on); 3D; multiple heterogeneity configurations (lung, soft-tissue combinations) — one clean bone-slab case is the target for this slice.
