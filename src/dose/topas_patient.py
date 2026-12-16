"""Reproducible TOPAS patient-dose -> thermoacoustic-source processing (Part B).

Three clearly separated objects, never conflated:

  1. RAW dose        -- exactly what TOPAS wrote (DoseToMedium binary), returned read-only.
                        Never mutated by this module.
  2. CLEANED dose    -- a NEW array for scientific use: out-of-body voxels zeroed and MC
                        hot-voxel spikes capped. Every operation is recorded in a log dict.
  3. Acoustic p0     -- a THIRD derived object, p0 = Gamma * rho * D, built only from the
                        cleaned dose and forced to zero outside the body, so an out-of-body
                        TOPAS scoring artefact can never become an acoustic source.

Coordinates of the Bragg peak are reported in four frames: DICOM voxel, DICOM-mm (LPS),
TOPAS/IEC-mm, and the down-sampled jWave grid. The DICOM<->TOPAS transform is fixed by
the TsDicomPatient centring plus the control-file patient translation (which, for the
validated run, places the tumour at isocentre).

Reproduction inputs (patient 100 / phase 50%, right-lateral 125 MeV; nothing patient-
derived is committed -- these live on disk only):
  - DICOM series directory `ct_phase50/` (142 slices, 0.9766 x 0.9766 x 3.0 mm),
  - TOPAS control file with gantry 90 deg, 125 MeV, DoseToMedium on the patient,
    patient TransX/Y/Z = (15.1, -15.1, -55.5) mm (tumour -> isocentre),
  - the scored binary `*_dose.bin` reshaped [Z, Y, X] (X fastest),
  - `geometry.json` with shape_zyx / spacing_xyz_mm / origin_xyz_mm.
Run: `topas patient_hi.txt` (200k histories, 12 threads) then this module's functions.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

# Soft-tissue Grueneisen (dimensionless), the existing forward-model convention. This is
# a provisional amplitude scale; spatially-varying / literature Gamma is a later-phase
# refinement and does not change where p0 peaks along the beam.
DEFAULT_GAMMA_TISSUE = 0.20


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class DoseGeometry:
    """DICOM/TOPAS geometry for the scored dose grid (all mm; LPS)."""
    shape_zyx: tuple            # (NZ, NY, NX)
    spacing_xyz_mm: tuple       # (sx, sy, sz)
    origin_xyz_mm: tuple        # DICOM ImagePositionPatient of voxel (0,0,0)
    patient_translation_mm: tuple = (0.0, 0.0, 0.0)   # control-file TransX/Y/Z

    @classmethod
    def from_json(cls, path, patient_translation_mm=(0.0, 0.0, 0.0)) -> "DoseGeometry":
        g = json.loads(Path(path).read_text())
        return cls(tuple(g["shape_zyx"]), tuple(g["spacing_xyz_mm"]),
                   tuple(g["origin_xyz_mm"]), tuple(patient_translation_mm))

    @property
    def shape_xyz(self):
        nz, ny, nx = self.shape_zyx
        return (nx, ny, nz)

    def voxel_to_dicom_mm(self, x, y, z):
        ox, oy, oz = self.origin_xyz_mm
        sx, sy, sz = self.spacing_xyz_mm
        return (ox + x * sx, oy + y * sy, oz + z * sz)

    def voxel_to_topas_iec_mm(self, x, y, z):
        """TsDicomPatient centres the volume at its component origin; the patient
        translation then shifts it. So a voxel's IEC position is its offset from the
        volume centre plus the translation."""
        nx, ny, nz = self.shape_xyz
        sx, sy, sz = self.spacing_xyz_mm
        cx, cy, cz = (nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0
        tx, ty, tz = self.patient_translation_mm
        return ((x - cx) * sx + tx, (y - cy) * sy + ty, (z - cz) * sz + tz)


# --------------------------------------------------------------------------- raw dose
def load_raw_dose(bin_path, geom: DoseGeometry, dtype=np.float64) -> np.ndarray:
    """Load the TOPAS binary as an IMMUTABLE [Z, Y, X] array (X fastest).

    The returned array is marked read-only so downstream code cannot silently mutate the
    raw scientific record; clean_dose() copies before modifying.
    """
    raw = np.fromfile(bin_path, dtype=dtype)
    expected = int(np.prod(geom.shape_zyx))
    if raw.size != expected:
        raise ValueError(f"dose size {raw.size} != prod(shape_zyx)={expected} for {bin_path}")
    raw = raw.reshape(geom.shape_zyx)
    raw.setflags(write=False)
    return raw


# --------------------------------------------------------------------------- cleaning
@dataclass
class CleaningLog:
    n_out_of_body_zeroed: int
    speckle_factor: float          # None-> disabled; else the local-median threshold used
    speckle_size: int
    n_speckle_replaced: int
    raw_max: float
    cleaned_max: float
    notes: list = field(default_factory=list)


def clean_dose(raw, body_mask, *, speckle_factor=None, speckle_size=3):
    """Return (cleaned_dose, CleaningLog). `raw` is never modified.

    Documented operations, in order:
      1. zero every voxel outside `body_mask` -- this alone removes the Geant4
         parallel-world out-of-body scoring artefacts flagged in the TOPAS run header
         (e.g. the col~48 boundary spike, which sits outside the body).
      2. optional isolated-speckle removal (OFF by default; `speckle_factor=None`):
         replace only voxels exceeding `speckle_factor` x their local median in a
         `speckle_size`^3 neighbourhood with that median. Because the Bragg peak's
         neighbours are also high, its local median is high, so the PHYSICAL peak is
         preserved; only genuinely isolated MC spikes are removed. A global percentile
         cap is deliberately NOT used -- it would clip the Bragg peak (the most important
         dose feature), which for protoacoustics is exactly wrong.
    """
    raw = np.asarray(raw)
    body_mask = np.asarray(body_mask, dtype=bool)
    if body_mask.shape != raw.shape:
        raise ValueError(f"body_mask shape {body_mask.shape} != dose shape {raw.shape}")

    cleaned = np.array(raw, dtype=float, copy=True)     # explicit copy -> raw stays immutable
    out_of_body = ~body_mask
    n_oob = int(np.count_nonzero(out_of_body & (cleaned > 0)))
    cleaned[out_of_body] = 0.0

    n_speckle = 0
    if speckle_factor is not None:
        from scipy.ndimage import median_filter
        med = median_filter(cleaned, size=speckle_size)
        # isolated spike: much larger than its local median (which stays low for a lone
        # hot voxel but is high inside the coherent Bragg peak, so the peak survives).
        spike = cleaned > speckle_factor * np.maximum(med, np.finfo(float).tiny)
        spike &= body_mask
        n_speckle = int(np.count_nonzero(spike))
        cleaned[spike] = med[spike]

    log = CleaningLog(n_out_of_body_zeroed=n_oob, speckle_factor=speckle_factor,
                      speckle_size=speckle_size, n_speckle_replaced=n_speckle,
                      raw_max=float(raw.max()), cleaned_max=float(cleaned.max()))
    return cleaned, log


# --------------------------------------------------------------------------- Bragg peak
def integral_depth_dose(dose3d, beam_axis=2):
    """1D integral depth-dose along `beam_axis` (sum over the other two axes)."""
    other = tuple(a for a in range(3) if a != beam_axis)
    return np.asarray(dose3d).sum(axis=other)


def bragg_peak_voxel(clean_dose3d, beam_axis=2):
    """Bragg peak (x, y, z) DICOM voxel of the CLEANED dose.

    The distal peak is the argmax of the integral depth-dose along the beam axis; the
    transverse position is the in-plane argmax of the dose at that depth. Using the
    cleaned dose guarantees the result cannot be an out-of-body artefact.

    This is the project's CANONICAL "planned Bragg range position" (full-3D integral
    depth-dose peak along the known beam axis). The single-voxel dose maximum, the
    working-slice dose maximum, and the p0 maximum are DIFFERENT quantities and must be
    reported separately -- they can differ by a voxel or two from this one due to
    Monte-Carlo statistics, slice selection, and density weighting.

    Returns (x, y, z) in DICOM-voxel order; the input array is [Z, Y, X]. The two orders
    are NOT interchangeable -- index the array as dose[z, y, x].
    """
    dose = np.asarray(clean_dose3d)
    idd = integral_depth_dose(dose, beam_axis)
    depth = int(np.argmax(idd))
    plane = np.take(dose, depth, axis=beam_axis)                  # 2D over the other axes
    a1, a2 = [a for a in range(3) if a != beam_axis]              # (Z,Y) if beam_axis=X
    p1, p2 = np.unravel_index(int(np.argmax(plane)), plane.shape)
    coord = [0, 0, 0]
    coord[beam_axis] = depth
    coord[a1] = int(p1)
    coord[a2] = int(p2)
    z, y, x = coord                                              # dose axes are (Z, Y, X)
    return (x, y, z)


# --------------------------------------------------------------------------- p0 source
def dose_to_p0(clean_dose_slice, rho_slice, body_mask_slice, *, gamma=DEFAULT_GAMMA_TISSUE):
    """Acoustic source p0 = Gamma * rho * D for one 2D slice ([Y, X]).

    Built ONLY from the cleaned dose and forced to zero outside the body -- a defensive
    second guard so an out-of-body scoring artefact can never become an acoustic source
    even if a caller passes an imperfectly cleaned dose.
    """
    clean_dose_slice = np.asarray(clean_dose_slice, dtype=float)
    rho_slice = np.asarray(rho_slice, dtype=float)
    body_mask_slice = np.asarray(body_mask_slice, dtype=bool)
    p0 = gamma * rho_slice * clean_dose_slice
    p0[~body_mask_slice] = 0.0
    return p0


# --------------------------------------------------------------------------- orientation
def resample_to_acoustic_grid(field2d, factor=2):
    """Down-sample a [Y, X] slice to the jWave grid by factor x factor block mean.

    Orientation is IDENTITY (no transpose/flip): row=Y, col=X are preserved, so the
    Bragg voxel maps to (col//factor, row//factor). Verified against the 0.0 mm
    point-source refocus, which uses this same [row=Y, col=X] convention.
    """
    a = np.asarray(field2d, dtype=float)
    ny, nx = a.shape
    if ny % factor or nx % factor:
        raise ValueError(f"shape {a.shape} not divisible by factor {factor}")
    return a.reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))
