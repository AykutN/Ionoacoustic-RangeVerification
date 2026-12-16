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
    return np.round(np.asarray(sensors_xz) / dx).astype(int)  # (n,2) -> (ix, iz)


def build_medium_and_time_axis(rho_field=None, c_field=None):
    """Construct the (domain, medium, time_axis) shared by the forward solver and
    time-reversal reconstruction.

    Homogeneous water by default; pass rho_field/c_field (ndarrays shaped (nx, nz))
    for a spatially-varying medium (see src/maps/material_regions.py). Keeping this
    in one place ensures the forward and reconstruction runs derive an identical
    time axis: the CFL time step is set by jwave from the medium's MAX sound speed
    (bone, not water, when a bone field is present -- see Slice 2 report), while
    t_end is the water-speed domain-crossing time scaled by record_time_factor.
    """
    nx, nz = _SIM["grid"]["nx"], _SIM["grid"]["nz"]
    dx = _SIM["grid"]["dx_m"]
    c = _CONST["water"]["sound_speed_m_s"]
    rho = _CONST["water"]["density_kg_m3"]

    domain = Domain((nx, nz), (dx, dx))

    if rho_field is not None and c_field is not None:
        c_medium = FourierSeries(jnp.expand_dims(jnp.asarray(c_field), -1), domain)
        rho_medium = FourierSeries(jnp.expand_dims(jnp.asarray(rho_field), -1), domain)
        medium = Medium(domain=domain, sound_speed=c_medium, density=rho_medium,
                         pml_size=_SIM["pml_size"])
    else:
        medium = Medium(domain=domain, sound_speed=c, density=rho, pml_size=_SIM["pml_size"])

    diag = np.hypot(nx * dx, nz * dx)
    t_end = _SIM["record_time_factor"] * diag / c
    time_axis = TimeAxis.from_medium(medium, cfl=_SIM["cfl"], t_end=t_end)
    return domain, medium, time_axis


def run_forward(sensors_xz, rho_field=None, c_field=None):
    """Propagate the thermoacoustic p0 field and record pressure time-series at the
    given sensor (x, z) meter coordinates.

    If rho_field/c_field (ndarrays shaped (nx, nz)) are given, a spatially-varying
    medium is used (see src/maps/material_regions.py). Otherwise, homogeneous water
    (Slice 1 behavior) is used unchanged.

    Returns
    -------
    traces : ndarray, shape (n_sensors, n_time)
    t : ndarray, shape (n_time,)  sample times in seconds
    """
    dx = _SIM["grid"]["dx_m"]
    domain, medium, time_axis = build_medium_and_time_axis(rho_field, c_field)

    p0_arr, _ = make_p0_field()
    p0 = FourierSeries(jnp.expand_dims(jnp.asarray(p0_arr), -1), domain)

    idx = _xz_to_indices(sensors_xz, dx)
    n_sensors = idx.shape[0]
    sensors = Sensors(positions=(jnp.asarray(idx[:, 0]), jnp.asarray(idx[:, 1])))

    data = np.asarray(simulate_wave_propagation(medium, time_axis, p0=p0, sensors=sensors))
    # Observed raw jwave 0.2.1 output shape for an N-sensor call: (n_time, n_sensors, 1),
    # i.e. TIME-MAJOR. Verified via 2-sensor diagnostic: squeezing the trailing size-1
    # channel axis yields (n_time, n_sensors) with distinct, non-scrambled traces.
    # We must return (n_sensors, n_time), so drop the channel axis then TRANSPOSE the
    # remaining (n_time, n_sensors) -> (n_sensors, n_time). Never reshape: that would
    # scramble samples across sensors.
    data = np.squeeze(data, axis=-1)  # (n_time, n_sensors, 1) -> (n_time, n_sensors)
    traces = np.atleast_2d(data).T    # (n_time, n_sensors) -> (n_sensors, n_time)
    assert traces.shape[0] == n_sensors, (traces.shape, n_sensors)

    t = np.arange(traces.shape[1]) * float(time_axis.dt)
    return traces, t
