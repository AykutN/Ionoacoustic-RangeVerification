"""Tests for the RIDER-LungCT loader.

Pure geometry / crop / mask tests run everywhere (synthetic arrays). DICOM-reading tests
skip when the RIDER dataset is not present on this machine (same policy as the k-Wave
qualification tests). No patient data is committed.
"""
import numpy as np
import pytest

from src.data.rider_loader import (
    RiderCase, CTVolume, compute_crop, body_mask, lung_mask, AXIAL_IOP,
)

DX = 0.68359


def _synthetic_ct(nz=40, ny=60, nx=60, sx=DX, sy=DX, sz=1.25, x0=-100.0, y0=-90.0, z0=-200.0):
    hu = np.full((nz, ny, nx), -1000.0, np.float32)
    zs = z0 + np.arange(nz) * sz
    return CTVolume(hu=hu, zs=zs, origin_xyz_mm=(x0, y0, z0),
                    spacing_xyz_mm=(sx, sy, sz), iop=AXIAL_IOP,
                    frame_of_reference_uid="FoR", series_uid="UID")


# --------------------------------------------------------------- geometry / array order
def test_voxel_lps_roundtrip_and_axis_order():
    ct = _synthetic_ct()
    # (i=x/col, j=y/row, k=z/slice)
    i, j, k = 10, 20, 5
    x, y, z = ct.voxel_to_lps_mm(i, j, k)
    assert x == pytest.approx(-100.0 + i * DX)
    assert y == pytest.approx(-90.0 + j * DX)
    assert z == pytest.approx(ct.zs[k])
    ii, jj, kk = ct.lps_mm_to_voxel(x, y, z)
    assert (round(ii), round(jj), kk) == (i, j, k)
    # array is indexed [z, y, x] -- writing at [k, j, i] must land at that physical point
    ct.hu[k, j, i] = 42.0
    assert ct.hu[k, j, i] == 42.0 and ct.hu.shape == (40, 60, 60)


def test_config_loads_and_paths_resolve():
    case = RiderCase.load()
    assert case.subject == "RIDER-1346917136"
    assert case.cfg["primary_ct"]["thickness_mm"] == 1.25
    assert case.cfg["primary_ct"]["kernel"] == "STANDARD"
    # SEG maps by referenced-series UID + IPP, not by FoR equality
    assert case.cfg["tumor_seg"]["map_by"] == "referenced_series_uid_and_ipp"
    assert case.cfg["tumor_seg"]["seg_frame_of_reference_uid"] != case.cfg["frame_of_reference_uid"]
    assert str(case.primary_ct_dir()).endswith("4.000000-NA-26499")


# --------------------------------------------------------------- masks
def test_body_and_lung_masks_on_phantom():
    # solid tissue disk with an internal air cavity (the "lung")
    nz, ny, nx = 12, 80, 80
    hu = np.full((nz, ny, nx), -1000.0, np.float32)     # exterior air
    yy, xx = np.mgrid[0:ny, 0:nx]
    disk = (xx - 40) ** 2 + (yy - 40) ** 2 <= 30 ** 2
    cav = (xx - 40) ** 2 + (yy - 40) ** 2 <= 15 ** 2
    for k in range(nz):
        hu[k][disk] = 40.0        # soft tissue
        hu[k][cav] = -800.0       # enclosed air cavity
    body = body_mask(hu, thresh_hu=-500.0)
    assert body[:, 40, 40].all()                        # cavity filled as body
    assert body.sum() > disk.sum() * nz * 0.9
    lung = lung_mask(hu, body, air_hu=-400.0, min_component=100)
    assert lung[:, 40, 40].all()                        # cavity recovered as lung
    assert not lung[:, 40, 5].any()                     # exterior air is NOT lung


# --------------------------------------------------------------- crop
def test_compute_crop_encloses_tumor_right_lateral():
    ct = _synthetic_ct(nz=60, ny=120, nx=200, x0=-140.0, y0=-90.0, z0=-260.0)
    # body: solid block spanning most of the field
    body = np.zeros(ct.hu.shape, bool)
    body[:, 10:110, 20:180] = True
    # tumor block in the RIGHT (low-x) side
    tumor = np.zeros(ct.hu.shape, bool)
    tumor[20:40, 50:70, 30:50] = True
    case = RiderCase.load()
    crop = compute_crop(case, ct, tumor, body)
    # crop box must fully contain the tumor's physical extent
    sx, sy, _ = ct.spacing_xyz_mm; ox, oy, _ = ct.origin_xyz_mm
    tx = [ox + 30 * sx, ox + 49 * sx]; ty = [oy + 50 * sy, oy + 69 * sy]
    assert crop.box_mm["x"][0] <= tx[0] and crop.box_mm["x"][1] >= tx[1]
    assert crop.box_mm["y"][0] <= ty[0] and crop.box_mm["y"][1] >= ty[1]
    assert crop.box_mm["z"][0] <= ct.zs[20] and crop.box_mm["z"][1] >= ct.zs[39]
    # right-lateral: distal (+x) side extends past the tumor by ~distal margin
    assert crop.box_mm["x"][1] >= tx[1] + 20.0
    # indices are consistent with the reported shape
    kz, jy, ix = crop.idx
    assert crop.shape_zyx == (kz.stop - kz.start, jy.stop - jy.start, ix.stop - ix.start)


# --------------------------------------------------------------- DICOM integration (skip if absent)
_case = RiderCase.load()


@pytest.mark.skipif(not _case.available, reason="RIDER-LungCT dataset not present")
def test_load_primary_ct_shape_and_geometry():
    from src.data.rider_loader import load_ct_volume
    ct = load_ct_volume(_case.primary_ct_dir())
    assert ct.hu.ndim == 3 and ct.hu.shape[1:] == (512, 512)
    assert 280 <= ct.hu.shape[0] <= 290                 # ~285 slices
    assert np.allclose(ct.iop, AXIAL_IOP, atol=1e-3)
    assert ct.spacing_xyz_mm[0] == pytest.approx(DX, abs=1e-3)
    assert ct.spacing_xyz_mm[2] == pytest.approx(1.25, abs=1e-3)
    assert np.all(np.diff(ct.zs) > 0)                   # ascending, sorted


@pytest.mark.skipif(not _case.available, reason="RIDER-LungCT dataset not present")
def test_load_tumor_mask_maps_to_ct():
    from src.data.rider_loader import load_ct_volume, load_tumor_mask
    ct = load_ct_volume(_case.primary_ct_dir())
    tumor = load_tumor_mask(_case.tumor_seg_dir(), ct,
                            expect_ct_uid=_case.cfg["tumor_seg"]["references_ct_uid"])
    assert tumor.shape == ct.hu.shape and tumor.dtype == bool
    assert tumor.any()
    n_slices = int(tumor.any(axis=(1, 2)).sum())
    assert 40 <= n_slices <= 52                          # ~46 annotated slices
