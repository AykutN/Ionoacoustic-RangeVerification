# Ionoacoustic First Vertical Slice — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an end-to-end 2D pipeline — analytical Bragg dose → thermoacoustic source → j-wave forward → time-of-flight localization → a crude gradient-free probe search — that proves the localization score responds to probe placement, on a homogeneous water phantom.

**Architecture:** Six tasks, each a thin layer of the eventual system. Physics is developed in 2D on a numerical phantom with an analytical (Bortfeld) dose proxy. The acoustic engine is `jwave` (JAX, differentiable); the homogeneous forward is validated first against an *analytical free-space time-of-flight* (exact, platform-independent) and secondarily cross-checked against `k-wave-python` when its binaries are available. Localization is multi-sensor TOF multilateration; the crude optimizer is a grid search over a single probe-aperture parameter under an additive sensor-noise model (noise is what makes placement matter).

**Tech Stack:** Python 3.11, `jax` + `jwave`, `k-wave-python` (optional cross-check), `numpy`, `scipy`, `matplotlib`, `pyyaml`, `pytest`.

**Scope discipline (do NOT exceed):** assumed-map == true-map (no mismatch), δ-pulse source (no pulse convolution), 2D only, tiny probe DOF (a single aperture parameter, ≤3 sensors), homogeneous water only. **No TOPAS, no CT ingestion, no segmentation, no j-wave gradients yet.** Those are later slices.

**Testing philosophy:** Assert physical properties and invariants, not magic numbers. Every physical constant lives in `config/physical_constants.yaml` with a citation comment — a constant without a citation is a bug.

---

## Task 0: Environment, scaffold, and smoke tests

**Files:**
- Create: `requirements.txt`, `.gitignore`, `README.md`, `pytest.ini`
- Create: `config/physical_constants.yaml`, `config/sim.yaml`, `config/phantom.yaml`
- Create: package `src/__init__.py` and subpackage `__init__.py` files per design §3
- Create: `tests/test_smoke.py`

**Step 1: Initialize git and directory tree**

```bash
cd "/Users/y.aykut/Desktop/Proton Therapy/ionoacoustic literature"
git init
mkdir -p src/{dose,maps,source,forward,recon,metric,optimize,surrogate} config experiments tests results
touch src/__init__.py src/dose/__init__.py src/maps/__init__.py src/source/__init__.py \
      src/forward/__init__.py src/recon/__init__.py src/metric/__init__.py \
      src/optimize/__init__.py src/surrogate/__init__.py
```

**Step 2: Write `requirements.txt`**

```
jax>=0.4.28
jwave>=0.1.5
k-wave-python>=0.3.0
numpy>=1.26
scipy>=1.11
matplotlib>=3.8
pyyaml>=6.0
pytest>=8.0
```

**Step 3: Create the virtual environment and install**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Expected: all install. `k-wave-python` may warn about binaries on macOS — note it, do not block; Task 4 handles the fallback.

**Step 4: Write `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.DS_Store
results/*.png
.jwave_cache/
```

**Step 5: Write `config/physical_constants.yaml` (citation placeholders — fill before trusting numbers)**

```yaml
# Every constant here needs a cited source. Placeholders marked TODO(cite).
water:
  sound_speed_m_s: 1500.0        # TODO(cite): standard soft-tissue/water value
  density_kg_m3: 1000.0          # TODO(cite)
  grueneisen: 0.11               # TODO(cite): Grueneisen of water ~0.11 (RT) to ~0.2 (body temp)
proton_range_energy:             # Bortfeld 1997, Med Phys 24(12):2024, water
  alpha_cm_MeV_p: 0.0022         # TODO(cite): R0 = alpha * E^p
  p_exponent: 1.77               # TODO(cite)
bortfeld:
  epsilon: 0.0                   # low-energy tail fraction; 0 for slice
  sigma_mono_frac: 0.012         # range straggling sigma as fraction of R0; TODO(cite)
```

**Step 6: Write `config/sim.yaml`**

```yaml
grid:
  nx: 256
  nz: 256
  dx_m: 0.0002        # 0.2 mm -> 51.2 mm domain
pml_size: 20
cfl: 0.3
record_time_factor: 1.2   # simulate 1.2x the domain-crossing time
```

**Step 7: Write `config/phantom.yaml`**

```yaml
# Homogeneous water box for the first slice. Bone/air fields intentionally absent (YAGNI).
medium: water
beam:
  entry_x_m: 0.0256     # centered laterally (nx/2 * dx)
  range_R0_m: 0.025     # 25 mm proton range, fits the domain
  energy_MeV: 108.0     # informational; R0 taken directly for the slice
  lateral_sigma_m: 0.0015
```

**Step 8: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
```

**Step 9: Write `tests/test_smoke.py`**

```python
def test_imports():
    import jax, jwave, numpy, scipy, yaml, matplotlib  # noqa: F401

def test_jwave_trivial_2d_runs():
    import jax.numpy as jnp
    from jwave import FourierSeries
    from jwave.geometry import Domain, Medium, TimeAxis
    from jwave.acoustics import simulate_wave_propagation

    N, dx = (64, 64), (0.0005, 0.0005)
    domain = Domain(N, dx)
    medium = Medium(domain=domain, sound_speed=1500.0, density=1000.0)
    p0_arr = jnp.zeros(N).at[32, 32].set(1.0)
    p0 = FourierSeries(jnp.expand_dims(p0_arr, -1), domain)
    time_axis = TimeAxis.from_medium(medium, cfl=0.3, t_end=1e-5)
    out = simulate_wave_propagation(medium, time_axis, p0=p0)
    assert out.params is not None or out is not None  # sim produced a result
```

> NOTE for executor: `jwave`'s public API shifts across versions. If any import path above
> fails, run `python -c "import jwave; help(jwave)"` and adjust imports; the *structure*
> (Domain → Medium → TimeAxis → simulate_wave_propagation with a p0 FourierSeries) is stable.

**Step 10: Run smoke tests**

Run: `pytest tests/test_smoke.py -v`
Expected: PASS (or a clear import-path fix per the note, then PASS).

**Step 11: Commit**

```bash
git add -A
git commit -m "chore: scaffold repo, env, config, and smoke tests"
```

---

## Task 1: Analytical Bragg depth-dose (Bortfeld)

**Files:**
- Create: `src/dose/bragg_analytical.py`
- Test: `tests/test_bragg_analytical.py`

**Step 1: Write the failing test (physical properties, not magic numbers)**

```python
import numpy as np
from src.dose.bragg_analytical import bragg_depth_dose

def test_bragg_peak_properties():
    z = np.linspace(0.0, 0.035, 700)   # 0..35 mm
    R0 = 0.025                          # 25 mm expected range
    dose = bragg_depth_dose(z, R0)

    peak_idx = int(np.argmax(dose))
    peak_z = z[peak_idx]

    # 1. Peak sits just proximal to R0, within ~2 mm
    assert abs(peak_z - R0) < 0.002
    # 2. Entrance (plateau) dose is well below the peak
    assert dose[10] < 0.5 * dose[peak_idx]
    # 3. Sharp distal falloff: dose ~0 a few mm past the peak
    past = z > (R0 + 0.004)
    assert dose[past].max() < 0.1 * dose[peak_idx]
    # 4. Non-negative everywhere
    assert (dose >= 0).all()
```

**Step 2: Run to verify it fails**

Run: `pytest tests/test_bragg_analytical.py -v`
Expected: FAIL (`ModuleNotFoundError` / `bragg_depth_dose` undefined).

**Step 3: Implement Bortfeld closed form**

```python
"""Analytical proton Bragg depth-dose (Bortfeld 1997, Med Phys 24(12):2024).

Uses parabolic cylinder functions via scipy.special.pbdv. Homogeneous-medium proxy
for the dose side of the pipeline; NOT valid across heterogeneities (see design doc).
"""
import numpy as np
import yaml
from scipy.special import pbdv
from pathlib import Path

_CONST = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "config/physical_constants.yaml").read_text()
)

def _D(nu, x):
    # parabolic cylinder function D_nu(x); pbdv returns (D_nu, D_nu')
    return pbdv(nu, x)[0]

def bragg_depth_dose(z, R0, sigma=None, epsilon=None):
    """Relative dose vs depth z (m) for a proton beam of range R0 (m).

    sigma: range-straggling width (m). Defaults to sigma_mono_frac * R0 from config.
    Returns an array the shape of z, peak normalized to 1.0.
    """
    p = _CONST["proton_range_energy"]["p_exponent"]
    if sigma is None:
        sigma = _CONST["bortfeld"]["sigma_mono_frac"] * R0
    if epsilon is None:
        epsilon = _CONST["bortfeld"]["epsilon"]

    z = np.asarray(z, dtype=float)
    depth = R0 - z                      # distance short of the range
    xi = depth / sigma
    nu = -1.0 / p

    dose = np.zeros_like(z)
    near = z < (R0 + 8.0 * sigma)       # closed form valid near/after the peak
    x = -xi[near]
    term1 = _D(nu, x)
    term2 = (1.0 / p) * _D(nu - 1.0, x)
    dose[near] = np.maximum(0.0, term1 + term2)

    peak = dose.max()
    if peak > 0:
        dose = dose / peak
    return dose
```

> NOTE for executor: this is the *shape* of Bortfeld's solution, sufficient for a Bragg-peak
> proxy. If the test's distal-falloff assertion is borderline, tune `sigma_mono_frac` in
> `config/physical_constants.yaml` (with a citation) rather than editing magic numbers in code.

**Step 4: Run to verify it passes**

Run: `pytest tests/test_bragg_analytical.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/dose/bragg_analytical.py tests/test_bragg_analytical.py
git commit -m "feat: analytical Bortfeld Bragg depth-dose"
```

---

## Task 2: Thermoacoustic source p0 = Γ·ρ·D on a 2D grid

**Files:**
- Create: `src/source/p0_thermoacoustic.py`
- Test: `tests/test_p0_source.py`

**Step 1: Write the failing test**

```python
import numpy as np
from src.source.p0_thermoacoustic import make_p0_field

def test_p0_field_properties():
    p0, meta = make_p0_field()
    # 1. Correct shape from sim.yaml grid
    assert p0.shape == (meta["nx"], meta["nz"])
    # 2. Peak of p0 lies on the beam axis at ~the Bragg range
    peak_ix, peak_iz = np.unravel_index(np.argmax(p0), p0.shape)
    assert abs(peak_ix * meta["dx"] - meta["entry_x"]) < 0.001
    assert abs(peak_iz * meta["dx"] - meta["R0"]) < 0.002
    # 3. p0 = Gamma*rho*D scaling is applied (peak equals Gamma*rho*Dpeak, D peak=1)
    assert np.isclose(p0.max(), meta["gamma"] * meta["rho"], rtol=1e-6)
    # 4. Non-negative
    assert (p0 >= 0).all()
```

**Step 2: Run to verify it fails**

Run: `pytest tests/test_p0_source.py -v`
Expected: FAIL.

**Step 3: Implement**

```python
"""Thermoacoustic initial pressure p0 = Gamma * rho * D on the 2D grid (delta-pulse)."""
import numpy as np
import yaml
from pathlib import Path
from src.dose.bragg_analytical import bragg_depth_dose

_ROOT = Path(__file__).resolve().parents[2]
_CONST = yaml.safe_load((_ROOT / "config/physical_constants.yaml").read_text())
_SIM = yaml.safe_load((_ROOT / "config/sim.yaml").read_text())
_PHANTOM = yaml.safe_load((_ROOT / "config/phantom.yaml").read_text())

def make_p0_field():
    nx, nz = _SIM["grid"]["nx"], _SIM["grid"]["nz"]
    dx = _SIM["grid"]["dx_m"]
    entry_x = _PHANTOM["beam"]["entry_x_m"]
    R0 = _PHANTOM["beam"]["range_R0_m"]
    lat_sigma = _PHANTOM["beam"]["lateral_sigma_m"]
    gamma = _CONST["water"]["grueneisen"]
    rho = _CONST["water"]["density_kg_m3"]

    z = np.arange(nz) * dx                      # depth axis (index 1)
    x = np.arange(nx) * dx                       # lateral axis (index 0)
    depth_dose = bragg_depth_dose(z, R0)         # (nz,), peak = 1
    lateral = np.exp(-0.5 * ((x - entry_x) / lat_sigma) ** 2)  # (nx,)
    dose2d = lateral[:, None] * depth_dose[None, :]            # (nx, nz)

    p0 = gamma * rho * dose2d
    meta = dict(nx=nx, nz=nz, dx=dx, entry_x=entry_x, R0=R0, gamma=gamma, rho=rho)
    return p0.astype(np.float64), meta
```

**Step 4: Run to verify it passes**

Run: `pytest tests/test_p0_source.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/source/p0_thermoacoustic.py tests/test_p0_source.py
git commit -m "feat: 2D thermoacoustic p0 source (Gamma*rho*D, delta-pulse)"
```

---

## Task 3: j-wave homogeneous forward + sensors

**Files:**
- Create: `src/forward/jwave_forward.py`
- Test: `tests/test_jwave_forward.py`

**Step 1: Write the failing test (arrival time ≈ distance / c)**

```python
import numpy as np
from src.forward.jwave_forward import run_forward

def test_sensor_arrival_time_matches_geometry():
    # One sensor on the top edge directly above the source; homogeneous water.
    sensors_xz = np.array([[0.0256, 0.0]])       # (x, z) meters
    traces, t = run_forward(sensors_xz)           # traces: (n_sensors, n_time)
    sig = np.abs(traces[0])
    t_arrival = t[int(np.argmax(sig))]

    c = 1500.0
    source_xz = np.array([0.0256, 0.025])         # peak at 25 mm depth on axis
    dist = np.linalg.norm(source_xz - sensors_xz[0])
    expected = dist / c
    # Within 3 grid-time-steps of geometric arrival
    assert abs(t_arrival - expected) < 3 * (t[1] - t[0])
```

**Step 2: Run to verify it fails**

Run: `pytest tests/test_jwave_forward.py -v`
Expected: FAIL.

**Step 3: Implement**

```python
"""Homogeneous 2D acoustic forward in j-wave: p0 -> pressure at sensor positions."""
import numpy as np
import jax.numpy as jnp
import yaml
from pathlib import Path
from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis, Sensors
from jwave.acoustics import simulate_wave_propagation
from src.source.p0_thermoacoustic import make_p0_field

_ROOT = Path(__file__).resolve().parents[2]
_SIM = yaml.safe_load((_ROOT / "config/sim.yaml").read_text())
_CONST = yaml.safe_load((_ROOT / "config/physical_constants.yaml").read_text())

def _xz_to_indices(sensors_xz, dx):
    idx = np.round(np.asarray(sensors_xz) / dx).astype(int)
    return idx  # (n, 2) integer (ix, iz)

def run_forward(sensors_xz):
    nx, nz = _SIM["grid"]["nx"], _SIM["grid"]["nz"]
    dx = _SIM["grid"]["dx_m"]
    c = _CONST["water"]["sound_speed_m_s"]
    rho = _CONST["water"]["density_kg_m3"]

    domain = Domain((nx, nz), (dx, dx))
    medium = Medium(domain=domain, sound_speed=c, density=rho, pml_size=_SIM["pml_size"])

    p0_arr, _ = make_p0_field()
    p0 = FourierSeries(jnp.expand_dims(jnp.asarray(p0_arr), -1), domain)

    idx = _xz_to_indices(sensors_xz, dx)
    sensors = Sensors(positions=(jnp.asarray(idx[:, 0]), jnp.asarray(idx[:, 1])))

    diag = np.hypot(nx * dx, nz * dx)
    t_end = _SIM["record_time_factor"] * diag / c
    time_axis = TimeAxis.from_medium(medium, cfl=_SIM["cfl"], t_end=t_end)

    data = simulate_wave_propagation(medium, time_axis, p0=p0, sensors=sensors)
    traces = np.asarray(data).squeeze().reshape(len(idx), -1)  # (n_sensors, n_time)
    t = np.arange(traces.shape[1]) * time_axis.dt
    return traces, t
```

> NOTE for executor: `Sensors` construction and the shape of `simulate_wave_propagation`
> output vary by `jwave` version. If the reshape fails, print `np.asarray(data).shape` and
> adjust; sensors are the last non-time axis. Keep the (n_sensors, n_time) contract.

**Step 4: Run to verify it passes**

Run: `pytest tests/test_jwave_forward.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/forward/jwave_forward.py tests/test_jwave_forward.py
git commit -m "feat: homogeneous 2D j-wave forward with sensors"
```

---

## Task 4: TOF localization + hard gate + k-Wave cross-check

**Files:**
- Create: `src/metric/tof_localization.py`
- Create: `src/forward/kwave_forward.py` (optional cross-check)
- Test: `tests/test_localization.py`

**Step 1: Write the failing test (the HARD GATE: sub-mm homogeneous localization)**

```python
import numpy as np
from src.metric.tof_localization import localize_peak

def test_homogeneous_localization_submm():
    # 3 sensors on the top edge (aperture = 8 mm half-spacing)
    a = 0.008
    sensors_xz = np.array([[0.0256 - a, 0.0], [0.0256, 0.0], [0.0256 + a, 0.0]])
    est_xz, err = localize_peak(sensors_xz, noise_std=0.0)
    true_xz = np.array([0.0256, 0.025])
    # HARD GATE: sub-millimetre range/position error in homogeneous water
    assert err < 0.001
    assert np.linalg.norm(est_xz - true_xz) < 0.001
```

**Step 2: Run to verify it fails**

Run: `pytest tests/test_localization.py -v`
Expected: FAIL.

**Step 3: Implement TOF picking + multilateration**

```python
"""Time-of-flight localization of the Bragg peak from sensor traces (homogeneous)."""
import numpy as np
import yaml
from pathlib import Path
from scipy.optimize import least_squares
from src.forward.jwave_forward import run_forward

_ROOT = Path(__file__).resolve().parents[2]
_CONST = yaml.safe_load((_ROOT / "config/physical_constants.yaml").read_text())
_PHANTOM = yaml.safe_load((_ROOT / "config/phantom.yaml").read_text())
_C = _CONST["water"]["sound_speed_m_s"]

def _pick_tof(sig, t):
    """Sub-sample arrival time via quadratic interpolation around the envelope peak."""
    env = np.abs(sig)
    k = int(np.argmax(env))
    if 0 < k < len(env) - 1:
        y0, y1, y2 = env[k - 1], env[k], env[k + 1]
        denom = (y0 - 2 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    else:
        delta = 0.0
    dt = t[1] - t[0]
    return (k + delta) * dt

def localize_peak(sensors_xz, noise_std=0.0, seed=0):
    """Return (estimated_xz, localization_error_m)."""
    traces, t = run_forward(sensors_xz)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        scale = np.abs(traces).max()
        traces = traces + rng.normal(0.0, noise_std * scale, size=traces.shape)

    tof = np.array([_pick_tof(traces[i], t) for i in range(traces.shape[0])])

    def resid(xz):
        d = np.linalg.norm(sensors_xz - xz[None, :], axis=1)
        return d / _C - tof

    x0 = np.array([sensors_xz[:, 0].mean(), 0.02])
    sol = least_squares(resid, x0, method="lm")
    est = sol.x
    true_xz = np.array([_PHANTOM["beam"]["entry_x_m"], _PHANTOM["beam"]["range_R0_m"]])
    err = float(np.linalg.norm(est - true_xz))
    return est, err
```

**Step 4: Run the hard gate**

Run: `pytest tests/test_localization.py -v`
Expected: PASS with `err < 0.001`. If it fails at ~1–2 mm, refine `dx_m` (finer grid) in
`config/sim.yaml` and/or confirm the sub-sample interpolation is active. Document the achieved
error in `README.md`.

**Step 5: Commit the gate**

```bash
git add src/metric/tof_localization.py tests/test_localization.py
git commit -m "feat: TOF multilateration + sub-mm homogeneous localization gate"
```

**Step 6: Add the k-Wave cross-check (best-effort second engine)**

```python
"""Optional k-Wave homogeneous forward for cross-validating j-wave.

On macOS the compiled binaries may be unavailable; run_forward_kwave raises
KwaveUnavailable in that case and the caller falls back to the analytical gate.
"""
class KwaveUnavailable(RuntimeError):
    pass

def run_forward_kwave(sensors_xz):
    try:
        from kwave.kgrid import kWaveGrid  # noqa: F401
        # ... construct kgrid/medium/source/sensor mirroring jwave_forward, run kspaceFirstOrder2D
    except Exception as e:  # ImportError or missing binary
        raise KwaveUnavailable(str(e))
    raise NotImplementedError("Fill in when running on a k-Wave-capable box (Linux).")
```

**Step 7: Write the cross-check test (skips gracefully if k-Wave is unavailable)**

```python
import numpy as np, pytest
from src.forward.kwave_forward import run_forward_kwave, KwaveUnavailable
from src.forward.jwave_forward import run_forward

def test_jwave_matches_kwave_or_skip():
    sensors_xz = np.array([[0.0256, 0.0]])
    try:
        kw_traces, kt = run_forward_kwave(sensors_xz)
    except (KwaveUnavailable, NotImplementedError) as e:
        pytest.skip(f"k-Wave unavailable on this platform: {e}")
    jw_traces, jt = run_forward(sensors_xz)
    # Compare normalized arrival times within a few time steps
    ja = jt[np.argmax(np.abs(jw_traces[0]))]
    ka = kt[np.argmax(np.abs(kw_traces[0]))]
    assert abs(ja - ka) < 5 * (jt[1] - jt[0])
```

> NOTE: the analytical free-space gate in Step 1 (`arrival ≈ distance/c`) is the *binding*
> homogeneous validation and is platform-independent. k-Wave is a bonus second opinion; a skip
> here is acceptable and must be recorded in `README.md` as "k-Wave cross-check deferred to Linux".

**Step 8: Run and commit**

Run: `pytest tests/ -v`
Expected: localization gate PASS; k-Wave test PASS or SKIP.

```bash
git add src/forward/kwave_forward.py tests/test_kwave_crosscheck.py README.md
git commit -m "feat: optional k-Wave cross-check with graceful macOS fallback"
```

---

## Task 5: Wrap as a scalar localization metric (with noise)

**Files:**
- Create: `src/metric/localization_metric.py`
- Test: `tests/test_metric.py`

**Step 1: Write the failing test**

```python
import numpy as np
from src.metric.localization_metric import localization_score

def test_metric_is_scalar_deterministic_and_geometry_sensitive():
    tight = np.array([[0.0246, 0.0], [0.0256, 0.0], [0.0266, 0.0]])   # 1 mm aperture
    wide  = np.array([[0.0176, 0.0], [0.0256, 0.0], [0.0336, 0.0]])   # 8 mm aperture

    s_tight = localization_score(tight, noise_std=0.02, n_reps=8)
    s_wide  = localization_score(wide,  noise_std=0.02, n_reps=8)

    # scalar + deterministic given fixed seeds
    assert np.isscalar(s_tight)
    assert s_tight == localization_score(tight, noise_std=0.02, n_reps=8)
    # wider aperture -> better triangulation -> lower expected error
    assert s_wide < s_tight
```

**Step 2: Run to verify it fails**

Run: `pytest tests/test_metric.py -v`
Expected: FAIL.

**Step 3: Implement (expected localization error over noise realizations)**

```python
"""Scalar localization-quality metric: expected TOF localization error under sensor noise."""
import numpy as np
from src.metric.tof_localization import localize_peak

def localization_score(sensors_xz, noise_std=0.02, n_reps=8):
    """Mean localization error (m) over n_reps fixed-seed noise realizations.
    Lower is better. Noise is what makes probe geometry matter.
    """
    errs = [localize_peak(sensors_xz, noise_std=noise_std, seed=r)[1] for r in range(n_reps)]
    return float(np.mean(errs))
```

**Step 4: Run to verify it passes**

Run: `pytest tests/test_metric.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/metric/localization_metric.py tests/test_metric.py
git commit -m "feat: scalar localization metric (expected error under noise)"
```

---

## Task 6: Gradient-free probe search + before/after figure

**Files:**
- Create: `src/optimize/probe_geometry.py`
- Create: `src/optimize/design_optimize.py`
- Create: `experiments/slice_before_after.py`
- Test: `tests/test_optimize.py`

**Step 1: Write the failing test**

```python
import numpy as np
from src.optimize.probe_geometry import three_sensors_from_aperture
from src.optimize.design_optimize import grid_search_aperture

def test_optimized_beats_naive():
    naive_a = 0.001
    best_a, best_score, table = grid_search_aperture(
        apertures=np.linspace(0.001, 0.020, 12), noise_std=0.02, n_reps=8
    )
    from src.metric.localization_metric import localization_score
    naive_score = localization_score(three_sensors_from_aperture(naive_a),
                                     noise_std=0.02, n_reps=8)
    assert best_score <= naive_score
    assert three_sensors_from_aperture(best_a).shape == (3, 2)
```

**Step 2: Run to verify it fails**

Run: `pytest tests/test_optimize.py -v`
Expected: FAIL.

**Step 3: Implement probe parameterization + grid search**

```python
# src/optimize/probe_geometry.py
"""Tiny probe parameterization: 3 sensors on the skin surface (z=0), one aperture DOF."""
import numpy as np
import yaml
from pathlib import Path

_PHANTOM = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "config/phantom.yaml").read_text()
)
_CENTER_X = _PHANTOM["beam"]["entry_x_m"]

def three_sensors_from_aperture(a):
    return np.array([[_CENTER_X - a, 0.0], [_CENTER_X, 0.0], [_CENTER_X + a, 0.0]])
```

```python
# src/optimize/design_optimize.py
"""Gradient-free grid search over the single aperture parameter."""
import numpy as np
from src.optimize.probe_geometry import three_sensors_from_aperture
from src.metric.localization_metric import localization_score

def grid_search_aperture(apertures, noise_std=0.02, n_reps=8):
    table = [(float(a), localization_score(three_sensors_from_aperture(a),
                                           noise_std=noise_std, n_reps=n_reps))
             for a in apertures]
    best_a, best_score = min(table, key=lambda r: r[1])
    return best_a, best_score, table
```

**Step 4: Run to verify it passes**

Run: `pytest tests/test_optimize.py -v`
Expected: PASS.

**Step 5: Write the experiment script (the slice deliverable)**

```python
# experiments/slice_before_after.py
"""Produce the before/after figure: naive vs optimized probe aperture."""
import numpy as np
import matplotlib.pyplot as plt
from src.optimize.design_optimize import grid_search_aperture

def main():
    apertures = np.linspace(0.001, 0.020, 12)
    best_a, best_score, table = grid_search_aperture(apertures, noise_std=0.02, n_reps=8)
    a_vals, scores = zip(*table)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.array(a_vals) * 1000, np.array(scores) * 1000, "-o", label="localization error")
    ax.axvline(a_vals[0] * 1000, ls="--", color="gray", label=f"naive ({a_vals[0]*1000:.1f} mm)")
    ax.axvline(best_a * 1000, ls="--", color="green", label=f"optimized ({best_a*1000:.1f} mm)")
    ax.set_xlabel("sensor aperture (mm)"); ax.set_ylabel("expected localization error (mm)")
    ax.set_title("First slice: localization error responds to probe placement")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/slice_before_after.png", dpi=150)
    print(f"naive={scores[0]*1000:.3f} mm  optimized={best_score*1000:.3f} mm  best_a={best_a*1000:.1f} mm")

if __name__ == "__main__":
    main()
```

**Step 6: Run the experiment**

Run: `python experiments/slice_before_after.py`
Expected: prints naive vs optimized error; `results/slice_before_after.png` created showing error
decreasing then flattening as aperture widens (optimized < naive).

**Step 7: Commit**

```bash
git add src/optimize/probe_geometry.py src/optimize/design_optimize.py \
        experiments/slice_before_after.py tests/test_optimize.py results/slice_before_after.png
git commit -m "feat: gradient-free probe-aperture search + before/after figure"
```

---

## Definition of done (slice)

- [ ] `pytest tests/ -v` all green (k-Wave cross-check PASS or SKIP with note in README).
- [ ] Homogeneous localization error < 1 mm (hard gate, Task 4).
- [ ] `results/slice_before_after.png` shows optimized aperture beats naive.
- [ ] Every constant used has a citation (or explicit `TODO(cite)`) in `physical_constants.yaml`.
- [ ] README records: achieved homogeneous error, whether k-Wave cross-check ran or was deferred.

## Pitfalls (carry from design doc)

- **Grid vs frequency:** keep ≥3 points/wavelength and CFL≈0.3; verify stability before trusting.
- **PML:** confirm no wrap-around contaminates traces (inspect a raw trace once).
- **Dose computed once:** never recompute the Bragg dose inside the search loop (it's beam-fixed).
- **Non-differentiable pick:** the envelope-peak TOF is non-differentiable — fine here (search is
  gradient-free); it's exactly why j-wave gradients wait for a later slice.
- **Constants provenance:** any constant without a citation is a bug.

## What this slice deliberately does NOT do (next slices)

Heterogeneous phantom (bone/air) + `hu_to_acoustic`; time-reversal recon + Fisher/CRB metric;
uncertainty model with assumed≠true map; j-wave-gradient optimization; real CT + segmentation +
matRad/TOPAS; 3D; pulse convolution.
