"""Analytical proton Bragg depth-dose.

Unstraggled Bragg-Kleeman power law (D ~ (R0 - z)^(1/p - 1)) convolved with a
Gaussian range-straggling kernel -- the numerically-stable equivalent of
Bortfeld's parabolic-cylinder closed form, without special-function overflow.
Homogeneous-medium proxy; NOT valid across heterogeneities.
Bortfeld 1997, Med Phys 24(12):2024.
"""
import numpy as np
import yaml
from pathlib import Path

_CONST = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "config/physical_constants.yaml").read_text()
)


def bragg_depth_dose(z, R0, sigma=None):
    """Relative dose vs depth z (m) for a proton beam of range R0 (m).

    Peak normalized to 1.0. sigma defaults to bortfeld.sigma_mono_frac * R0.
    """
    p = _CONST["proton_range_energy"]["p_exponent"]
    if sigma is None:
        sigma = _CONST["bortfeld"]["sigma_mono_frac"] * R0

    z = np.asarray(z, dtype=float)
    zmin = min(float(z.min()), 0.0)
    zmax = max(float(z.max()), R0 + 8.0 * sigma)
    dz = min(sigma / 10.0, (zmax - zmin) / 4000.0)
    grid = np.arange(zmin, zmax + dz, dz)

    exponent = 1.0 / p - 1.0
    with np.errstate(divide="ignore"):  # 0**negative at grid==R0 is scrubbed below
        dhat = np.where(grid < R0, np.power(np.clip(R0 - grid, 0.0, None), exponent), 0.0)
    dhat = np.nan_to_num(dhat, nan=0.0, posinf=0.0, neginf=0.0)

    half = int(np.ceil(5.0 * sigma / dz))
    k = np.arange(-half, half + 1) * dz
    kernel = np.exp(-0.5 * (k / sigma) ** 2)
    kernel /= kernel.sum()

    straggled = np.convolve(dhat, kernel, mode="same")
    dose = np.interp(z, grid, straggled)
    peak = dose.max()
    if peak > 0:
        dose = dose / peak
    return np.maximum(dose, 0.0)
