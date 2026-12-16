"""Solver-neutral acoustic forward interface (2D and 3D).

One call site, two interchangeable backends, standardized outputs -- so patient
experiments and reconstruction can migrate from jWave to k-Wave (or run both) without
touching call sites. The validated jWave backend stays available and is unchanged.

Dimension-agnostic: p0/rho/c may be 2D or 3D; `sensors_idx` is (n_sensors, ndim); `dx`
is a scalar (isotropic) or a length-ndim sequence. No axis is hard-coded.

Key backend difference (see tests/test_jwave_attenuation_capability.py and
tests/test_kwave_qualification*.py):
  - jWave time-domain solver is LOSSLESS -- `attenuation` is not supported and raises.
  - k-Wave applies power-law absorption; `attenuation` is alpha0 in dB/(MHz^y cm)
    (amplitude-based) with exponent `attenuation_power`.

Sensor ordering is normalized to the INPUT order for both backends (k-Wave natively
returns column-major / Fortran mask order; we invert that here for any ndim), so callers
never see the F-order gotcha.
"""
from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import jax.numpy as jnp

from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis, Sensors
from jwave.acoustics import simulate_wave_propagation


@dataclass
class ForwardResult:
    traces: np.ndarray            # (n_sensors, n_time), INPUT sensor order
    t: np.ndarray                 # (n_time,) seconds
    dt: float
    sensor_order: str             # "input" -- normalized for both backends
    grid: dict                    # {"shape", "ndim", "N", "dx_m", "pml_size"}
    solver_name: str              # "jwave" | "kwave"
    solver_version: str
    attenuation_convention: str   # "" when no attenuation


def _ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "unknown"


def _spacing(dx, ndim):
    s = np.atleast_1d(np.asarray(dx, float))
    return tuple(float(s[0]) for _ in range(ndim)) if s.size == 1 else tuple(float(v) for v in s)


def run_acoustic_forward(p0, rho, c, sensors_idx, dx, *, solver="jwave",
                         attenuation=None, attenuation_power=None,
                         pml_size=16, cfl=0.3, t_end=None):
    """Run a 2D or 3D acoustic forward and return a standardized ForwardResult.

    p0, rho, c : (Nx, Ny[, Nz]) arrays, indexed [i0, i1[, i2]].
    sensors_idx : (n_sensors, ndim) integer grid indices matching p0.ndim.
    dx : grid spacing in m -- scalar (isotropic) or length-ndim sequence.
    solver : "jwave" | "kwave".
    attenuation : k-Wave only -- alpha0 in dB/(MHz^y cm), scalar or shape-of-p0. jWave raises.
    attenuation_power : k-Wave power-law exponent y (required if attenuation given).
    """
    p0 = np.asarray(p0, float); rho = np.asarray(rho, float); c = np.asarray(c, float)
    sensors_idx = np.asarray(sensors_idx, int)
    shape = p0.shape
    ndim = p0.ndim
    if ndim not in (2, 3):
        raise ValueError(f"only 2D or 3D supported, got ndim={ndim}")
    if rho.shape != shape or c.shape != shape:
        raise ValueError("p0, rho, c must share the same shape")
    if sensors_idx.ndim != 2 or sensors_idx.shape[1] != ndim:
        raise ValueError(f"sensors_idx must be (n_sensors, {ndim}) for a {ndim}D grid")
    spacing = _spacing(dx, ndim)
    if t_end is None:
        t_end = 1.3 * max(shape[d] * spacing[d] for d in range(ndim)) / float(np.max(c))
    args = (p0, rho, c, sensors_idx, shape, ndim, spacing, pml_size, cfl, t_end)
    if solver == "jwave":
        return _run_jwave(*args, attenuation)
    if solver == "kwave":
        return _run_kwave(*args, attenuation, attenuation_power)
    raise ValueError(f"unknown solver {solver!r}; use 'jwave' or 'kwave'")


def _grid_meta(shape, spacing, pml_size, ndim):
    return {"shape": tuple(shape), "ndim": ndim, "N": shape[0],
            "dx_m": spacing[0] if len(set(spacing)) == 1 else spacing, "pml_size": pml_size}


def _run_jwave(p0, rho, c, sensors_idx, shape, ndim, spacing, pml_size, cfl, t_end, attenuation):
    if attenuation is not None:
        raise NotImplementedError(
            "jWave time-domain solver is lossless; attenuation is not applied "
            "(see tests/test_jwave_attenuation_capability.py). Use solver='kwave'.")
    dom = Domain(tuple(shape), tuple(spacing))
    med = Medium(domain=dom,
                 sound_speed=FourierSeries(jnp.asarray(c[..., None]), dom),
                 density=FourierSeries(jnp.asarray(rho[..., None]), dom), pml_size=pml_size)
    ta = TimeAxis.from_medium(med, cfl=cfl, t_end=t_end)
    p0f = FourierSeries(jnp.asarray(p0[..., None]), dom)
    positions = tuple(jnp.asarray(sensors_idx[:, d]) for d in range(ndim))
    raw = np.squeeze(np.asarray(simulate_wave_propagation(med, ta, p0=p0f, sensors=Sensors(positions=positions))), -1)
    traces = raw.T if raw.shape[0] != len(sensors_idx) else raw
    dt = float(ta.dt)
    return ForwardResult(traces=np.asarray(traces), t=np.arange(traces.shape[1]) * dt, dt=dt,
                         sensor_order="input", grid=_grid_meta(shape, spacing, pml_size, ndim),
                         solver_name="jwave", solver_version=_ver("jwave"),
                         attenuation_convention="")


def _run_kwave(p0, rho, c, sensors_idx, shape, ndim, spacing, pml_size, cfl, t_end,
               attenuation, attenuation_power):
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    from kwave.data import Vector
    if ndim == 2:
        from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D as ksfo
    else:
        from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D as ksfo

    if attenuation is not None and attenuation_power is None:
        raise ValueError("attenuation_power (y) is required when attenuation is given")
    kg = kWaveGrid(Vector(list(shape)), Vector(list(spacing)))
    kg.makeTime(float(np.max(c)), cfl, t_end)
    alpha = None if attenuation is None else np.broadcast_to(np.asarray(attenuation, float), shape).copy()
    med = kWaveMedium(sound_speed=np.asarray(c), density=np.asarray(rho),
                      alpha_coeff=alpha, alpha_power=(attenuation_power if alpha is not None else None))
    src = kSource(); src.p0 = np.asarray(p0)
    mask = np.zeros(shape); mask[tuple(sensors_idx.T)] = 1
    so = SimulationOptions(save_to_disk=True, pml_inside=False, smooth_p0=False)
    eo = SimulationExecutionOptions(is_gpu_simulation=False, num_threads=4)
    out = ksfo(kgrid=kg, source=src, sensor=kSensor(mask=mask.copy()),
               medium=med, simulation_options=so, execution_options=eo)
    raw = np.atleast_2d(np.asarray(out['p'] if isinstance(out, dict) else out))
    n = len(sensors_idx)
    raw = raw if raw.shape[0] == n else raw.T                # -> (n_sensors, n_time), F-order
    # k-Wave returns sensors in column-major (Fortran) order of the mask; restore INPUT order.
    forder = np.argsort(np.ravel_multi_index(tuple(sensors_idx[:, d] for d in range(ndim)),
                                             shape, order="F"), kind="stable")
    inv = np.empty(n, int); inv[forder] = np.arange(n)
    traces = raw[inv]
    dt = float(kg.dt)
    conv = "" if alpha is None else ("k-Wave power law: alpha0 in dB/(MHz^y cm), amplitude-based; "
                                     "converted to Np/((rad/s)^y m) via db2neper")
    return ForwardResult(traces=traces, t=np.arange(traces.shape[1]) * dt, dt=dt,
                         sensor_order="input", grid=_grid_meta(shape, spacing, pml_size, ndim),
                         solver_name="kwave", solver_version=_ver("k-Wave-python"),
                         attenuation_convention=conv)
