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


def make_bone_slab_medium(peak_x, peak_z, sound_speed=None, density=None):
    """Return (rho_field, c_field, slab_bounds) for the 2D grid.

    slab_bounds = ((x0, x1), (z0, z1)) in meters.

    sound_speed / density (m/s, kg/m^3) override the slab's bone properties; both
    default to the cited config values (config/physical_constants.yaml bone_cortical).
    The override lets Slice 1d build TRUE slabs at swept bone sound speeds from the
    config/acoustic_uncertainty.yaml band while holding density fixed -- default
    behaviour (Slice 2/3 callers) is unchanged.
    """
    nx, nz = _SIM["grid"]["nx"], _SIM["grid"]["nz"]
    dx = _SIM["grid"]["dx_m"]

    c_slab = _CONST["bone_cortical"]["sound_speed_m_s"] if sound_speed is None else sound_speed
    rho_slab = _CONST["bone_cortical"]["density_kg_m3"] if density is None else density

    rho_field = np.full((nx, nz), _CONST["water"]["density_kg_m3"], dtype=np.float64)
    c_field = np.full((nx, nz), _CONST["water"]["sound_speed_m_s"], dtype=np.float64)

    x0, x1 = peak_x - SLAB_HALF_WIDTH_M, peak_x + SLAB_HALF_WIDTH_M
    z0 = peak_z + SLAB_Z_START_OFFSET_M
    z1 = z0 + SLAB_THICKNESS_M

    ix0, ix1 = int(round(x0 / dx)), int(round(x1 / dx))
    iz0, iz1 = int(round(z0 / dx)), int(round(z1 / dx))

    rho_field[ix0:ix1, iz0:iz1] = rho_slab
    c_field[ix0:ix1, iz0:iz1] = c_slab

    return rho_field, c_field, ((x0, x1), (z0, z1))
