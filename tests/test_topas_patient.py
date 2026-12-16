"""Tests for the TOPAS patient-dose processing pipeline (src/dose/topas_patient.py).

All fixtures are tiny synthetic dose volumes -- no patient data. They verify the
raw/cleaned/p0 separation, that an out-of-body scoring artefact can never reach p0, that
cleaning preserves the physical Bragg peak, and the DICOM<->TOPAS<->jWave coordinate and
orientation transforms.
"""
import numpy as np
import pytest

from src.dose.topas_patient import (
    DoseGeometry, load_raw_dose, clean_dose, bragg_peak_voxel, integral_depth_dose,
    dose_to_p0, resample_to_acoustic_grid)

SHAPE = (6, 20, 30)          # (Z, Y, X); beam along X (axis 2)
Z0, Y0 = 3, 10               # beam-line slice/row


def _synthetic_dose():
    """Plateau along X with a coherent distal Bragg peak, plus an out-of-body artefact."""
    dose = np.zeros(SHAPE)
    dose[Z0, Y0, 4:23] = 0.4                        # entrance/plateau X=4..22
    dose[Z0 - 1:Z0 + 2, Y0 - 1:Y0 + 2, 23:26] = 0.8  # coherent 3x3x3 Bragg blob X=23..25
    dose[Z0, Y0, 24] = 1.2                          # peak voxel at X=24
    dose[1, 2, 1] = 5.0                             # OUT-OF-BODY artefact (huge, boundary)
    return dose


def _body_mask():
    body = np.zeros(SHAPE, bool)
    body[1:5, 4:16, 3:28] = True             # central box; excludes the (1,2,1) artefact
    return body


# --------------------------------------------------------------------- raw immutability
def test_load_raw_dose_is_immutable(tmp_path):
    arr = _synthetic_dose()
    p = tmp_path / "d.bin"
    arr.astype(np.float64).tofile(p)
    geom = DoseGeometry(SHAPE, (2.0, 2.0, 3.0), (-30.0, -20.0, -9.0))
    raw = load_raw_dose(p, geom)
    assert raw.shape == SHAPE and not raw.flags.writeable
    with pytest.raises(ValueError):
        raw[0, 0, 0] = 1.0


def test_load_raw_dose_size_mismatch_raises(tmp_path):
    p = tmp_path / "d.bin"
    np.zeros(10).astype(np.float64).tofile(p)
    geom = DoseGeometry(SHAPE, (2.0, 2.0, 3.0), (-30.0, -20.0, -9.0))
    with pytest.raises(ValueError, match="size"):
        load_raw_dose(p, geom)


def test_clean_dose_does_not_mutate_raw(tmp_path):
    arr = _synthetic_dose()
    p = tmp_path / "d.bin"
    arr.astype(np.float64).tofile(p)
    geom = DoseGeometry(SHAPE, (2.0, 2.0, 3.0), (-30.0, -20.0, -9.0))
    raw = load_raw_dose(p, geom)
    before = np.array(raw, copy=True)
    clean_dose(raw, _body_mask())
    assert np.array_equal(np.asarray(raw), before)          # raw untouched


# ------------------------------------------------------------------------- cleaning
def test_out_of_body_artifact_zeroed_and_absent_from_p0():
    dose = _synthetic_dose()
    body = _body_mask()
    cleaned, log = clean_dose(dose, body)
    assert cleaned[1, 2, 1] == 0.0                          # artefact removed
    assert log.n_out_of_body_zeroed >= 1
    # p0 on the artefact's slice must be zero at the artefact location
    rho = np.full(SHAPE[1:], 1000.0)
    p0 = dose_to_p0(cleaned[1], rho, body[1])
    assert p0[2, 1] == 0.0
    assert p0[~body[1]].max() == 0.0


def test_cleaning_preserves_bragg_peak():
    """No global percentile cap: the coherent Bragg peak must survive cleaning."""
    dose = _synthetic_dose()
    body = _body_mask()
    cleaned, log = clean_dose(dose, body)                   # speckle_factor=None (default)
    assert log.n_speckle_replaced == 0
    assert cleaned[Z0, Y0, 24] == pytest.approx(1.2)        # peak intact
    assert cleaned.max() == pytest.approx(1.2)              # in-body max == the Bragg peak


def test_speckle_removal_preserves_peak_removes_spike():
    dose = _synthetic_dose()
    body = _body_mask()
    dose = dose.copy()
    dose[2, 6, 6] = 50.0                                    # isolated in-body MC spike
    cleaned, log = clean_dose(dose, body, speckle_factor=5.0, speckle_size=3)
    assert cleaned[2, 6, 6] < 50.0                          # isolated spike suppressed
    assert log.n_speckle_replaced >= 1
    assert cleaned[Z0, Y0, 24] == pytest.approx(1.2)        # coherent Bragg peak preserved


def test_clean_dose_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        clean_dose(np.zeros(SHAPE), np.zeros((2, 2), bool))


# ------------------------------------------------------------------------- Bragg peak
def test_bragg_peak_voxel_finds_distal_peak():
    dose = _synthetic_dose()
    cleaned, _ = clean_dose(dose, _body_mask())
    x, y, z = bragg_peak_voxel(cleaned, beam_axis=2)
    assert (x, y, z) == (24, Y0, Z0)                        # distal Bragg, on the beam line


def test_integral_depth_dose_axis():
    dose = _synthetic_dose()
    idd = integral_depth_dose(dose, beam_axis=2)
    assert idd.shape == (SHAPE[2],)
    assert int(np.argmax(idd)) == 24                       # distal Bragg column


# ------------------------------------------------------- coordinate-order safety
def test_zyx_array_order_vs_xyz_voxel_order_cannot_be_confused():
    """bragg_peak_voxel returns (x, y, z) while the array is [z, y, x]; the two orders
    must never be silently interchangeable. Uses an asymmetric peak (x!=y!=z) with a
    shape where x exceeds the z-dimension, so mis-indexing raises instead of aliasing."""
    shape = (4, 8, 14)                     # (Z, Y, X): x can reach 13 > z-dim 4
    dose = np.zeros(shape)
    # coherent 3x3x3 blob centred at [z=1, y=3, x=11] so the IDD peak is unambiguous
    dose[0:3, 2:5, 10:13] = 0.5
    dose[1, 3, 11] = 1.0
    x, y, z = bragg_peak_voxel(dose, beam_axis=2)
    assert (x, y, z) == (11, 3, 1)                         # DICOM-voxel order
    assert dose[z, y, x] == dose.max()                     # array order [z, y, x] is correct
    # treating the (x, y, z) tuple as array indices must fail loudly, not silently alias
    with pytest.raises(IndexError):
        _ = dose[x, y, z]                                  # dose[11, ...] -> z out of range
    # geometry transform consumes (x, y, z); swapping args gives a detectably different mm
    geom = DoseGeometry(shape, (1.0, 2.0, 4.0), (0.0, 0.0, 0.0))
    assert geom.voxel_to_dicom_mm(x, y, z) != geom.voxel_to_dicom_mm(z, y, x)


# --------------------------------------------------------------------- coordinates
def test_voxel_to_dicom_mm():
    geom = DoseGeometry(SHAPE, (2.0, 2.0, 3.0), (-30.0, -20.0, -9.0))
    assert geom.voxel_to_dicom_mm(0, 0, 0) == (-30.0, -20.0, -9.0)
    assert geom.voxel_to_dicom_mm(10, 5, 2) == (-10.0, -10.0, -3.0)


def test_translation_places_target_at_isocenter():
    """A patient translation equal to minus the target's offset-from-centre maps that
    voxel to the isocentre -- the mechanism used for the real tumour placement."""
    shape = SHAPE
    spacing = (2.0, 2.0, 3.0)
    nx, ny, nz = shape[2], shape[1], shape[0]
    cx, cy, cz = (nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2
    target = (20, 12, 3)
    offset = ((target[0] - cx) * spacing[0], (target[1] - cy) * spacing[1],
              (target[2] - cz) * spacing[2])
    geom = DoseGeometry(shape, spacing, (0.0, 0.0, 0.0),
                        patient_translation_mm=(-offset[0], -offset[1], -offset[2]))
    iec = geom.voxel_to_topas_iec_mm(*target)
    assert np.allclose(iec, (0.0, 0.0, 0.0), atol=1e-9)


# --------------------------------------------------------------------- orientation
def test_resample_preserves_peak_location_identity():
    field = np.zeros((20, 30))
    field[8, 22] = 1.0                                     # peak at (row=8, col=22)
    small = resample_to_acoustic_grid(field, factor=2)
    assert small.shape == (10, 15)
    r, c = np.unravel_index(int(np.argmax(small)), small.shape)
    assert (r, c) == (4, 11)                               # (8//2, 22//2): identity, no transpose


def test_resample_non_divisible_raises():
    with pytest.raises(ValueError, match="divisible"):
        resample_to_acoustic_grid(np.zeros((21, 30)), factor=2)


# ------------------------------------------------------------------------- p0 formula
def test_dose_to_p0_formula_and_body_guard():
    d = np.array([[1.0, 2.0], [3.0, 4.0]])
    rho = np.array([[1000.0, 1000.0], [1000.0, 1000.0]])
    body = np.array([[True, True], [False, True]])
    p0 = dose_to_p0(d, rho, body, gamma=0.2)
    assert p0[0, 0] == pytest.approx(0.2 * 1000.0 * 1.0)
    assert p0[1, 0] == 0.0                                  # out-of-body forced to zero
