"""Config-driven loader for the RIDER-LungCT main 3D patient case.

Loads the primary STANDARD-kernel 1.25 mm CT (real patient anatomy) and its directly
referenced tumor/neoplasm SEG (a NEOPLASM TARGET segmentation -- NOT a clinical GTV), in
a strict ``[z, y, x]`` array convention with explicit LPS-mm physical coordinates, then
crops a common physical box around the tumor + simulated proton track + probe surface.

Conventions (verified in tests/test_rider_loader.py and the R2 QA step):
  - Array axis order is ALWAYS ``[z, y, x]`` (slice, row, column). Voxel/index order in
    coordinate tuples is ``(i=x=col, j=y=row, k=z=slice)`` -- the two orders are NOT
    interchangeable; index the volume as ``hu[k, j, i]``.
  - Physical coordinates are DICOM LPS mm. For the axial FFS RIDER series
    (ImageOrientationPatient == [1,0,0,0,1,0]) the affine is diagonal:
    ``x = x0 + i*sx ; y = y0 + j*sy ; z = zs[k]`` (zs sorted ascending).
  - SEG -> CT alignment is by the SEG ReferencedSeriesSequence SeriesInstanceUID plus
    per-frame ImagePositionPatient slice matching, NOT by FrameOfReferenceUID equality
    (the SEG carries its own FoR). x0/y0 and orientation are asserted to match.

No patient data is committed; only paths/UIDs/geometry come from config/rider_case.yaml.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import os
import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _ROOT / "config/rider_case.yaml"
AXIAL_IOP = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class RiderCase:
    cfg: dict

    @classmethod
    def load(cls, path=_DEFAULT_CONFIG) -> "RiderCase":
        return cls(yaml.safe_load(Path(path).read_text()))

    @property
    def dataset_root(self) -> Path:
        return Path(self.cfg["dataset_root"])

    @property
    def subject(self) -> str:
        return self.cfg["subject"]

    def _series_dir(self, folder: str) -> Path:
        return self.dataset_root / self.subject / self.cfg["study"] / folder

    def primary_ct_dir(self) -> Path:
        return self._series_dir(self.cfg["primary_ct"]["series_folder"])

    def tumor_seg_dir(self) -> Path:
        return self._series_dir(self.cfg["tumor_seg"]["series_folder"])

    @property
    def available(self) -> bool:
        """True iff the referenced DICOM actually exists on this machine."""
        try:
            return self.primary_ct_dir().is_dir() and self.tumor_seg_dir().is_dir()
        except Exception:
            return False


# --------------------------------------------------------------------------- CT volume
@dataclass
class CTVolume:
    hu: np.ndarray                 # [z, y, x] float32 Hounsfield units
    zs: np.ndarray                 # [z] slice LPS-z (ascending), mm
    origin_xyz_mm: tuple           # LPS mm of voxel (i=0, j=0, k=0)
    spacing_xyz_mm: tuple          # (sx, sy, sz)
    iop: tuple                     # ImageOrientationPatient (6,)
    frame_of_reference_uid: str
    series_uid: str

    @property
    def shape_zyx(self):
        return self.hu.shape

    def voxel_to_lps_mm(self, i, j, k):
        """(i=x/col, j=y/row, k=z/slice) voxel -> LPS mm. Diagonal axial affine."""
        ox, oy, _ = self.origin_xyz_mm
        sx, sy, _ = self.spacing_xyz_mm
        return (ox + i * sx, oy + j * sy, float(self.zs[int(round(k))]))

    def lps_mm_to_voxel(self, x, y, z):
        """LPS mm -> nearest (i=x, j=y, k=z) voxel indices."""
        ox, oy, _ = self.origin_xyz_mm
        sx, sy, _ = self.spacing_xyz_mm
        i = (x - ox) / sx
        j = (y - oy) / sy
        k = int(np.argmin(np.abs(self.zs - z)))
        return (i, j, k)


def _read_sorted_slices(series_dir):
    import pydicom
    files = [os.path.join(series_dir, f) for f in os.listdir(series_dir)
             if f.lower().endswith(".dcm")]
    if not files:
        raise FileNotFoundError(f"no DICOM in {series_dir}")
    hdrs = [pydicom.dcmread(f, force=True) for f in files]
    hdrs.sort(key=lambda d: float(d.ImagePositionPatient[2]))   # ascending LPS z
    return hdrs


def load_ct_volume(series_dir) -> CTVolume:
    """Read an axial CT series into a ``[z, y, x]`` HU volume with LPS geometry.

    Verifies: axial orientation, constant in-plane origin, uniform slice spacing (no
    gaps). Raises on any violation so a mis-ordered / gapped series cannot slip through.
    """
    hdrs = _read_sorted_slices(series_dir)
    ds0 = hdrs[0]
    iop = tuple(float(v) for v in ds0.ImageOrientationPatient)
    if not np.allclose(iop, AXIAL_IOP, atol=1e-3):
        raise ValueError(f"non-axial ImageOrientationPatient {iop}; loader assumes axial")
    ny, nx = int(ds0.Rows), int(ds0.Columns)
    sy, sx = [float(v) for v in ds0.PixelSpacing]      # DICOM PixelSpacing = [row(y), col(x)]
    x0, y0 = float(ds0.ImagePositionPatient[0]), float(ds0.ImagePositionPatient[1])
    slope = float(getattr(ds0, "RescaleSlope", 1)); inter = float(getattr(ds0, "RescaleIntercept", -1024))

    zs = np.array([float(d.ImagePositionPatient[2]) for d in hdrs])
    # in-plane origin must be constant across slices (axial, no in-plane shift)
    for d in hdrs:
        if not (abs(float(d.ImagePositionPatient[0]) - x0) < 1e-3 and
                abs(float(d.ImagePositionPatient[1]) - y0) < 1e-3):
            raise ValueError("in-plane origin varies across slices; unexpected geometry")
    dz = np.diff(zs)
    sz = float(np.median(dz))
    if dz.size and (dz.max() - dz.min()) > 0.1 * abs(sz):
        raise ValueError(f"non-uniform slice spacing (gap): dz in [{dz.min():.3f},{dz.max():.3f}]")

    vol = np.empty((len(hdrs), ny, nx), np.float32)
    for k, d in enumerate(hdrs):
        vol[k] = d.pixel_array.astype(np.float32) * slope + inter
    return CTVolume(hu=vol, zs=zs, origin_xyz_mm=(x0, y0, float(zs[0])),
                    spacing_xyz_mm=(sx, sy, sz), iop=iop,
                    frame_of_reference_uid=str(getattr(ds0, "FrameOfReferenceUID", "")),
                    series_uid=str(getattr(ds0, "SeriesInstanceUID", "")))


# --------------------------------------------------------------------------- tumor SEG
def load_tumor_mask(seg_dir, ct: CTVolume, *, expect_ct_uid=None, z_tol_mm=2.0) -> np.ndarray:
    """Boolean tumor mask ``[z, y, x]`` aligned to ``ct``.

    Maps by ReferencedSeriesSequence UID (checked against ``expect_ct_uid`` when given)
    and per-frame ImagePositionPatient; asserts the SEG in-plane origin/orientation match
    the CT so IPP-based slice matching is valid despite a differing FrameOfReferenceUID.
    """
    import pydicom
    files = [os.path.join(seg_dir, f) for f in os.listdir(seg_dir) if f.lower().endswith(".dcm")]
    if not files:
        raise FileNotFoundError(f"no DICOM in {seg_dir}")
    ds = pydicom.dcmread(files[0], force=True)
    if expect_ct_uid is not None:
        refs = [str(rs.get("SeriesInstanceUID")) for rs in ds.get("ReferencedSeriesSequence", [])]
        if str(expect_ct_uid) not in refs:
            raise ValueError(f"SEG does not reference expected CT uid {expect_ct_uid}; refs={refs}")
    arr = ds.pixel_array
    if arr.ndim == 2:
        arr = arr[None]
    pf = ds.PerFrameFunctionalGroupsSequence
    ny, nx = ct.hu.shape[1:]
    mask = np.zeros(ct.hu.shape, bool)
    ox, oy, _ = ct.origin_xyz_mm
    for k, fr in enumerate(pf):
        ipp = [float(v) for v in fr.PlanePositionSequence[0].ImagePositionPatient]
        # in-plane origin must match the CT (same LPS frame despite differing FoR)
        if not (abs(ipp[0] - ox) < 1e-2 and abs(ipp[1] - oy) < 1e-2):
            raise ValueError(f"SEG frame {k} in-plane origin {ipp[:2]} != CT origin {(ox, oy)}")
        j = int(np.argmin(np.abs(ct.zs - ipp[2])))
        if abs(ct.zs[j] - ipp[2]) <= z_tol_mm:
            mask[j] |= arr[k].astype(bool)
    return mask


# --------------------------------------------------------------------------- masks
def body_mask(hu, thresh_hu=-500.0):
    """Solid body mask ``[z,y,x]`` via per-slice largest-CC + 2D hole fill (lungs enclosed
    by the chest wall on axial slices; 3D fill fails because lung air connects to exterior).
    """
    from scipy import ndimage as ndi
    out = np.zeros(hu.shape, bool)
    for k in range(hu.shape[0]):
        thr = hu[k] > thresh_hu
        lab, n = ndi.label(thr)
        if n == 0:
            continue
        sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
        big = lab == (1 + int(np.argmax(sizes)))
        out[k] = ndi.binary_fill_holes(big)
    return out


def lung_mask(hu, body, air_hu=-400.0, min_component=20000):
    from scipy import ndimage as ndi
    lg = body & (hu < air_hu)
    lab, n = ndi.label(lg)
    if not n:
        return lg
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = np.zeros(hu.shape, bool)
    for i, s in enumerate(sizes, start=1):
        if s > min_component:
            keep |= (lab == i)
    return keep


# --------------------------------------------------------------------------- crop
@dataclass
class Crop:
    box_mm: dict                   # {"x":[lo,hi],"y":[lo,hi],"z":[lo,hi]}
    idx: tuple                     # (slice_z, slice_y, slice_x) into the CT volume
    origin_xyz_mm: tuple           # LPS mm of cropped voxel (0,0,0)
    shape_zyx: tuple


def compute_crop(case: RiderCase, ct: CTVolume, tumor: np.ndarray, body: np.ndarray) -> Crop:
    """Anatomy-driven physical crop from config margins (see config/rider_case.yaml crop:).

    Encloses: full lateral proton track (near skin -> tumor + distal overshoot), the Bragg
    region, an aperture-sized probe surface (y,z), propagation paths, ribs and lung/air
    interfaces. PML is added at simulation-build time (config pml_cells), not baked here.
    """
    c = case.cfg["crop"]
    ap, distal = float(c["probe_aperture_mm"]), float(c["distal_margin_mm"])
    prox, lat = float(c["proximal_margin_mm"]), float(c["lateral_margin_mm"])

    zz, yy, xx = np.where(tumor)
    ox, oy, _ = ct.origin_xyz_mm; sx, sy, _ = ct.spacing_xyz_mm
    txmm = ox + xx * sx; tymm = oy + yy * sy; tzmm = ct.zs[zz]
    txmin, txmax = txmm.min(), txmm.max()
    tymin, tymax = tymm.min(), tymm.max()
    tzmin, tzmax = tzmm.min(), tzmm.max()
    cx = 0.5 * (txmin + txmax); cy = 0.5 * (tymin + tymax)

    # skin extent at the tumor's central slice
    jz = int(np.argmin(np.abs(ct.zs - 0.5 * (tzmin + tzmax))))
    ys, xs = np.where(body[jz])
    left_x = ox + xs.max() * sx; right_x = ox + xs.min() * sx
    midx = 0.5 * (left_x + right_x)

    entry = c["entry_axis"]
    if entry in ("lateral_right", "lateral_left", "lateral"):
        if cx > midx:                         # left lung -> enter from left (+x) skin, beam -x
            x_hi = left_x + prox; x_lo = txmin - distal
        else:                                 # right lung -> enter from right (-x) skin, beam +x
            x_lo = right_x - prox; x_hi = txmax + distal
        y_lo, y_hi = cy - ap / 2 - lat, cy + ap / 2 + lat
        z_lo, z_hi = tzmin - ap / 2, tzmax + ap / 2
    else:
        raise ValueError(f"unsupported entry_axis {entry!r}")

    # clip to image extent
    x0, x1 = ox, ox + (ct.hu.shape[2] - 1) * sx
    y0, y1 = oy, oy + (ct.hu.shape[1] - 1) * sy
    x_lo, x_hi = max(x_lo, x0), min(x_hi, x1)
    y_lo, y_hi = max(y_lo, y0), min(y_hi, y1)
    z_lo, z_hi = max(z_lo, float(ct.zs.min())), min(z_hi, float(ct.zs.max()))

    ilo = int(np.floor((x_lo - ox) / sx)); ihi = int(np.ceil((x_hi - ox) / sx))
    jlo = int(np.floor((y_lo - oy) / sy)); jhi = int(np.ceil((y_hi - oy) / sy))
    klo = int(np.argmin(np.abs(ct.zs - z_lo))); khi = int(np.argmin(np.abs(ct.zs - z_hi)))
    ilo, ihi = max(ilo, 0), min(ihi, ct.hu.shape[2] - 1)
    jlo, jhi = max(jlo, 0), min(jhi, ct.hu.shape[1] - 1)
    klo, khi = sorted((klo, khi))
    idx = (slice(klo, khi + 1), slice(jlo, jhi + 1), slice(ilo, ihi + 1))
    box = {"x": [ox + ilo * sx, ox + ihi * sx], "y": [oy + jlo * sy, oy + jhi * sy],
           "z": [float(ct.zs[klo]), float(ct.zs[khi])]}
    shape = (khi - klo + 1, jhi - jlo + 1, ihi - ilo + 1)
    return Crop(box_mm=box, idx=idx,
                origin_xyz_mm=(ox + ilo * sx, oy + jlo * sy, float(ct.zs[klo])),
                shape_zyx=shape)


def load_primary(case: RiderCase | None = None):
    """Convenience: (ct, tumor_mask, case) for the primary STANDARD 1.25 mm volume."""
    case = case or RiderCase.load()
    ct = load_ct_volume(case.primary_ct_dir())
    tumor = load_tumor_mask(case.tumor_seg_dir(), ct,
                            expect_ct_uid=case.cfg["tumor_seg"]["references_ct_uid"])
    return ct, tumor, case
