"""Regression tests for the constrained time-reversal refocus localizer.

Two layers, both patient-data independent:
  1. Pure-function tests on synthetic reversed-time fields -- PML/sensor/body/ROI
     masking, the extended-track fail-loud contract, and artifact rejection. Fast and
     deterministic (no wave solve).
  2. End-to-end refocus regressions on a SMALL synthetic homogeneous grid solved with
     jwave -- point, compact Gaussian, and extended-track-with-distal-ROI sources.

Grid spacing for every end-to-end test in this module is DX = 1.0 mm (N = 96, PML = 12).
Tolerances are resolution-aware and reported in each assertion message.
"""
import numpy as np
import jax.numpy as jnp
import pytest
from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis, Sensors, Sources
from jwave.acoustics import simulate_wave_propagation

from src.recon.time_reversal import (
    locate_refocus, refocus_search_region, beam_axis_distal_roi)

# --- shared end-to-end grid -------------------------------------------------
N = 96
DX = 1.0e-3          # 1.0 mm/cell -> 96 mm domain
PML = 12
CENTER = (48, 48)


def _ring(cx, cz, radius=30, n=8, start=0.0, span=2 * np.pi):
    a = start + np.linspace(0.0, span, n, endpoint=False)
    ix = np.round(cx + radius * np.cos(a)).astype(int)
    iz = np.round(cz + radius * np.sin(a)).astype(int)
    return np.stack([ix, iz], axis=1)


def _forward_tr(source_img, sensors_idx, t_end=8.3e-5):
    """Matched homogeneous-water forward + time-reversal on the small grid.

    Returns the reversed-time field (nt, N, N). Homogeneous medium => forward and TR
    share one CFL dt, so no resampling is needed (matched case).
    """
    domain = Domain((N, N), (DX, DX))
    medium = Medium(domain=domain, sound_speed=1500.0, density=1000.0, pml_size=PML)
    ta = TimeAxis.from_medium(medium, cfl=0.3, t_end=t_end)
    p0 = FourierSeries(jnp.asarray(source_img[..., None].astype(np.float64)), domain)
    pos = (jnp.asarray(sensors_idx[:, 0]), jnp.asarray(sensors_idx[:, 1]))
    sensors = Sensors(positions=pos)
    raw = np.squeeze(np.asarray(simulate_wave_propagation(medium, ta, p0=p0, sensors=sensors)), -1)
    traces = raw.T                                         # (nt, n) time-major -> (n, nt)
    src = Sources(positions=pos, signals=jnp.asarray(traces[:, ::-1]), dt=float(ta.dt),
                  domain=domain)
    field = np.squeeze(np.asarray(
        simulate_wave_propagation(medium, ta, sources=src, sensors=None).on_grid), -1)
    return field


def _err_vox(loc, true_ix, true_iz):
    return float(np.hypot(loc["est_ix"] - true_ix, loc["est_iz"] - true_iz))


# ============================ end-to-end refocus ============================
def test_point_source_exact_voxel():
    """Point source, matched TR, dx=1.0 mm: within 0.5 voxel (typically exact)."""
    idx = _ring(*CENTER)
    img = np.zeros((N, N)); img[CENTER] = 1.0
    loc = locate_refocus(_forward_tr(img, idx), idx, dx=DX, pml_size=PML)
    e = _err_vox(loc, *CENTER)
    assert e <= 0.5, f"point refocus err {e:.2f} vox > 0.5 (dx={DX*1e3:.1f} mm)"


def test_compact_gaussian_within_two_voxels():
    """Compact Gaussian (sigma=2 cells), dx=1.0 mm: within ~2 voxels of the centroid."""
    idx = _ring(*CENTER)
    yy, xx = np.mgrid[0:N, 0:N]
    img = np.exp(-((xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2) / (2 * 2.0 ** 2))
    loc = locate_refocus(_forward_tr(img, idx), idx, dx=DX, pml_size=PML)
    e = _err_vox(loc, *CENTER)
    assert e <= 2.0, f"gaussian refocus err {e:.2f} vox > 2 (dx={DX*1e3:.1f} mm)"


def test_extended_track_distal_roi_recovers_bragg():
    """Extended track (bright distal end) with a distal beam-axis ROI, dx=1.0 mm.

    Tolerance 3 voxels: justified by the finite grid + partial info + the ROI band
    width; the measured error is ~1 voxel.
    """
    idx = _ring(*CENTER)
    distal = (48, 66)
    img = np.zeros((N, N)); img[48, 30:67] = 0.4; img[48, 64:67] = 1.0   # plateau + Bragg
    field = _forward_tr(img, idx)
    roi = beam_axis_distal_roi((N, N), (48 * DX, 28 * DX), (distal[0] * DX, distal[1] * DX),
                               DX, half_width_m=6e-3)
    loc = locate_refocus(field, idx, dx=DX, pml_size=PML, roi=roi, search_mode="extended_track")
    assert roi[loc["est_ix"], loc["est_iz"]], "estimate fell outside the distal ROI"
    e = _err_vox(loc, *distal)
    assert e <= 3.0, f"extended-track distal err {e:.2f} vox > 3 (dx={DX*1e3:.1f} mm)"


def test_sensor_order_consistency():
    """Shuffling the sensor order must not move the point-source refocus (dx=1.0 mm)."""
    idx = _ring(*CENTER)
    img = np.zeros((N, N)); img[CENTER] = 1.0
    loc_a = locate_refocus(_forward_tr(img, idx), idx, dx=DX, pml_size=PML)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(idx))
    loc_b = locate_refocus(_forward_tr(img, idx[perm]), idx[perm], dx=DX, pml_size=PML)
    assert (loc_a["est_ix"], loc_a["est_iz"]) == (loc_b["est_ix"], loc_b["est_iz"])


# ============================ pure-function masking ============================
def _field_with_peaks(shape, peaks):
    """(2, nx, nz) field whose terminal frame holds the given {(ix,iz): value} peaks."""
    nx, nz = shape
    fld = np.zeros((2, nx, nz))
    for (ix, iz), v in peaks.items():
        fld[-1, ix, iz] = v
    return fld


def test_pml_border_excluded_independently():
    mask = refocus_search_region((40, 40), np.zeros((0, 2), int), pml_size=8)
    assert not mask[:8, :].any() and not mask[-8:, :].any()
    assert not mask[:, :8].any() and not mask[:, -8:].any()
    assert mask[20, 20]                                     # interior kept


def test_pml_artifact_rejected():
    """A huge terminal-frame value in the PML corner must not win over a real interior peak."""
    fld = _field_with_peaks((40, 40), {(2, 2): 1e6, (20, 20): 1.0})
    loc = locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=8)
    assert (loc["est_ix"], loc["est_iz"]) == (20, 20)


def test_sensor_cell_excluded_independently():
    sensors = np.array([[25, 25]])
    mask = refocus_search_region((40, 40), sensors, pml_size=4, sensor_exclusion_cells=4)
    assert not mask[25, 25] and not mask[21, 21] and not mask[29, 29]
    assert mask[10, 10]


def test_sensor_injection_artifact_rejected():
    sensors = np.array([[25, 25]])
    fld = _field_with_peaks((40, 40), {(25, 25): 1e6, (18, 18): 1.0})
    loc = locate_refocus(fld, sensors, dx=DX, pml_size=4)
    assert (loc["est_ix"], loc["est_iz"]) == (18, 18)


def test_body_mask_restricts_independently():
    body = np.zeros((40, 40), bool); body[15:25, 15:25] = True
    mask = refocus_search_region((40, 40), np.zeros((0, 2), int), pml_size=4, body_mask=body)
    assert mask[20, 20] and not mask[5, 5] and not mask[30, 30]


def test_body_mask_rejects_out_of_body_peak():
    body = np.zeros((40, 40), bool); body[15:25, 15:25] = True
    fld = _field_with_peaks((40, 40), {(30, 30): 1e6, (20, 20): 1.0})
    loc = locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=4, body_mask=body)
    assert (loc["est_ix"], loc["est_iz"]) == (20, 20)


def test_roi_restricts_independently():
    roi = np.zeros((40, 40), bool); roi[28:34, 18:22] = True
    mask = refocus_search_region((40, 40), np.zeros((0, 2), int), pml_size=4, roi=roi)
    assert mask[30, 20] and not mask[20, 20]


def test_refocus_search_region_3d():
    """The masking generalizes to 3D: PML excluded on all 6 faces, sensor box excluded,
    interior kept -- so 3D matched-TR localization can reuse it."""
    shape = (20, 20, 20)
    sensors = np.array([[10, 10, 3]])
    m = refocus_search_region(shape, sensors, pml_size=3)
    assert not m[:3].any() and not m[-3:].any()             # x faces
    assert not m[:, :3].any() and not m[:, -3:].any()       # y faces
    assert not m[:, :, :3].any() and not m[:, :, -3:].any()  # z faces
    assert m[10, 10, 10]                                    # interior kept
    assert not m[10, 10, 3]                                 # sensor cell excluded


def test_search_region_order_independent():
    a = np.array([[10, 10], [30, 30], [20, 12]])
    m1 = refocus_search_region((40, 40), a, pml_size=4)
    m2 = refocus_search_region((40, 40), a[::-1], pml_size=4)
    assert np.array_equal(m1, m2)


# ============================ extended-track contract ============================
def test_extended_track_requires_roi():
    fld = _field_with_peaks((40, 40), {(20, 20): 1.0})
    with pytest.raises(ValueError, match="extended_track"):
        locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=4, search_mode="extended_track")


def test_extended_track_roi_beats_global_argmax():
    """Bright entrance + dim distal: point mode picks the entrance; extended_track + a
    distal ROI recovers the distal peak. Proves the ROI is doing the work."""
    fld = _field_with_peaks((40, 40), {(10, 20): 1.0, (30, 20): 0.3})   # entrance brighter
    point = locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=4)
    assert (point["est_ix"], point["est_iz"]) == (10, 20)              # global argmax = entrance
    roi = np.zeros((40, 40), bool); roi[26:34, 16:24] = True           # distal window only
    ext = locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=4,
                         roi=roi, search_mode="extended_track")
    assert (ext["est_ix"], ext["est_iz"]) == (30, 20)


def test_unknown_search_mode_raises():
    fld = _field_with_peaks((40, 40), {(20, 20): 1.0})
    with pytest.raises(ValueError, match="search_mode"):
        locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=4, search_mode="bogus")


def test_empty_search_region_raises():
    body = np.zeros((40, 40), bool)                        # nothing in-body
    fld = _field_with_peaks((40, 40), {(20, 20): 1.0})
    with pytest.raises(ValueError, match="empty"):
        locate_refocus(fld, np.zeros((0, 2), int), dx=DX, pml_size=4, body_mask=body)


# ============================ beam-axis ROI geometry ============================
def test_beam_axis_distal_roi_geometry():
    """ROI is a band around the entry->Bragg axis, confined to the distal segment."""
    shape = (60, 60)
    roi = beam_axis_distal_roi(shape, (10 * DX, 30 * DX), (50 * DX, 30 * DX), DX,
                               half_width_m=3e-3, distal_start_frac=0.55, distal_end_frac=1.1)
    assert roi[48, 30]                     # near the Bragg peak (distal) -> included
    assert not roi[15, 30]                 # entrance/plateau -> excluded (proximal)
    assert not roi[48, 40]                 # off-axis beyond the half-width -> excluded
    assert roi.sum() > 0


def test_beam_axis_roi_degenerate_raises():
    with pytest.raises(ValueError, match="coincide"):
        beam_axis_distal_roi((40, 40), (20 * DX, 20 * DX), (20 * DX, 20 * DX), DX,
                             half_width_m=3e-3)
