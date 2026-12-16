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
