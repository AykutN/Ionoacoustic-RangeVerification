"""Reproducible TOPAS patient-dose -> thermoacoustic-source pipeline (Part B).

Wires src/dose/topas_patient.py on the validated patient-100 / phase-50% run
(right-lateral 125 MeV, 200k-history DoseToMedium). Patient inputs are read from disk
via env vars and are NEVER committed; only this code is.

Inputs (override with env vars; defaults point at the local scratchpad):
  TOPAS_PATIENT_DATA : dir with geometry.json, ct_phase50.nii.gz, slice_data.npz
  TOPAS_DOSE_BIN     : the scored dose binary (default: <DATA>/patient_hi_dose.bin)

Produces a verification report (raw/cleaned/p0 kept distinct; Bragg peak in DICOM-voxel,
DICOM-mm, TOPAS-IEC and jWave frames) and figures under results/topas_verify/, and saves
the derived p0 to <DATA>/p0_clean.npz (git-ignored).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.ndimage import binary_fill_holes, label as cclabel

from src.dose.topas_patient import (
    DoseGeometry, load_raw_dose, clean_dose, bragg_peak_voxel, integral_depth_dose,
    dose_to_p0, resample_to_acoustic_grid, DEFAULT_GAMMA_TISSUE)
from src.maps.hu_to_acoustic import hu_to_acoustic

DATA = Path(os.environ.get(
    "TOPAS_PATIENT_DATA",
    "/private/tmp/claude-501/-Users-y-aykut-Desktop-Proton-Therapy-ionoacoustic-literature--claude-worktrees-bold-haibt-4eb426/4a2d8c59-73b7-4cff-8381-b7b051d1a280/scratchpad/topas_lung"))
DOSE_BIN = os.environ.get("TOPAS_DOSE_BIN", str(DATA / "patient_hi_dose.bin"))
OUT = Path(__file__).resolve().parents[1] / "results" / "topas_verify"
OUT.mkdir(parents=True, exist_ok=True)

PATIENT_TRANSLATION_MM = (15.1, -15.1, -55.5)   # lat2.txt TransX/Y/Z (tumour -> isocentre)
BEAM_AXIS = 2                                    # dose axes (Z, Y, X): beam runs along X
ZSLICE = 89                                      # working axial slice (tumour centroid)


def _largest_body(ct2d):
    body = binary_fill_holes(ct2d > -350)
    lab, n = cclabel(body)
    if n == 0:
        return body
    biggest = 1 + int(np.argmax([(lab == i).sum() for i in range(1, n + 1)]))
    return lab == biggest


def _body_mask_3d(ct3d):
    return np.stack([_largest_body(ct3d[z]) for z in range(ct3d.shape[0])])


def _load_oriented_ct(nii_path, ref_slice2d, zslice):
    """Load the CT volume and orient it to the dose frame [Z, Y, X] by matching its
    z-slice against a known [Y, X] reference. Returns (ct3d, description)."""
    import nibabel as nib
    a = np.asarray(nib.load(nii_path).dataobj).astype(np.float64)  # (512, 512, 142)
    base = np.moveaxis(a, 2, 0)                                    # (142, dim0, dim1)
    best, best_desc, best_c = None, None, -1.0
    for swap in (False, True):
        c0 = np.swapaxes(base, 1, 2) if swap else base
        for f0 in (False, True):
            for f1 in (False, True):
                c = c0
                if f0:
                    c = c[:, ::-1, :]
                if f1:
                    c = c[:, :, ::-1]
                s = c[zslice]
                if s.shape != ref_slice2d.shape:
                    continue
                cc = float(np.corrcoef(s.ravel(), ref_slice2d.ravel())[0, 1])
                if cc > best_c:
                    best, best_c = c, cc
                    best_desc = f"swap={swap} flipY={f0} flipX={f1} corr={cc:.4f}"
    if best_c < 0.99:
        raise RuntimeError(f"could not orient CT to the dose frame (best corr {best_c:.3f})")
    return np.ascontiguousarray(best), best_desc


def main():
    geom = DoseGeometry.from_json(DATA / "geometry.json", PATIENT_TRANSLATION_MM)
    raw = load_raw_dose(DOSE_BIN, geom)
    ref = np.load(DATA / "slice_data.npz")["ct"]
    ct3d, orient = _load_oriented_ct(DATA / "ct_phase50.nii.gz", ref, ZSLICE)
    body3d = _body_mask_3d(ct3d)

    cleaned, log = clean_dose(raw, body3d)
    bx, by, bz = bragg_peak_voxel(cleaned, beam_axis=BEAM_AXIS)
    dicom_mm = geom.voxel_to_dicom_mm(bx, by, bz)
    iec_mm = geom.voxel_to_topas_iec_mm(bx, by, bz)

    ct_slice = ct3d[ZSLICE]
    rho_slice = np.where(body3d[ZSLICE], hu_to_acoustic(ct_slice).density, 1000.0)
    p0_512 = dose_to_p0(cleaned[ZSLICE], rho_slice, body3d[ZSLICE], gamma=DEFAULT_GAMMA_TISSUE)
    p0n = p0_512 / (p0_512.max() + 1e-30)
    p0_256 = resample_to_acoustic_grid(p0n, 2)
    bragg256 = (bx // 2, by // 2)

    print("=" * 78)
    print("TOPAS PATIENT-DOSE PIPELINE (reproducible)")
    print("=" * 78)
    print(f"dose file   : {Path(DOSE_BIN).name}  grid[Z,Y,X]={geom.shape_zyx}  (raw immutable={not raw.flags.writeable})")
    print(f"CT orient   : {orient}")
    print(f"beam        : right-lateral gantry 90 deg, 125 MeV; axis=X; slice Z={ZSLICE}")
    print("\n--- cleaning (raw -> cleaned/scientific dose) ---")
    print(f"  out-of-body voxels zeroed : {log.n_out_of_body_zeroed}")
    print(f"  speckle removal           : factor={log.speckle_factor} ({log.n_speckle_replaced} voxels replaced)")
    print(f"  raw max = {log.raw_max:.3e}  cleaned max = {log.cleaned_max:.3e} Gy  (Bragg peak preserved)")
    print("\n--- Bragg peak in four frames ---")
    print(f"  DICOM voxel (X,Y,Z) : ({bx}, {by}, {bz})")
    print(f"  DICOM mm (LPS)      : ({dicom_mm[0]:.2f}, {dicom_mm[1]:.2f}, {dicom_mm[2]:.2f})")
    print(f"  TOPAS/IEC mm        : ({iec_mm[0]:.2f}, {iec_mm[1]:.2f}, {iec_mm[2]:.2f})  (~isocentre)")
    print(f"  jWave 256 (col,row) : {bragg256}")
    print(f"\n--- p0 = Gamma*rho*D (Gamma={DEFAULT_GAMMA_TISSUE}) ---")
    print(f"  p0 peak voxel (X,Y) = {np.unravel_index(int(np.argmax(p0n)), p0n.shape)[::-1]} (Bragg {bx},{by})")
    print(f"  p0 outside body max = {p0_512[~body3d[ZSLICE]].max():.3e} (must be 0.0)")

    _figures(ct_slice, cleaned[ZSLICE], p0n, p0_256, (bx, by), bragg256, geom, BEAM_AXIS, cleaned)
    np.savez(DATA / "p0_clean.npz", p0_512=p0n, p0_256=p0_256, ct_512=ct_slice,
             bragg_xyz=(bx, by, bz), gamma=DEFAULT_GAMMA_TISSUE, dx_256_m=geom.spacing_xyz_mm[0] * 2 / 1000.0)
    print(f"\nsaved figures -> {OUT}\nsaved derived p0 -> {DATA/'p0_clean.npz'} (git-ignored)")


def _figures(ct, dose_slice, p0n, p0_256, bragg_xy, bragg256, geom, beam_axis, cleaned3d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    ax[0].imshow(ct, cmap="gray")
    ax[0].imshow(np.ma.masked_less(dose_slice, 0.05 * dose_slice.max()), cmap="jet", alpha=0.6)
    ax[0].scatter([bragg_xy[0]], [bragg_xy[1]], marker="x", c="magenta", s=160, linewidths=3)
    ax[0].set_title("cleaned dose on CT (slice)")
    idd = integral_depth_dose(cleaned3d, beam_axis)
    ax[1].plot(idd, lw=1.4); ax[1].axvline(bragg_xy[0], color="magenta", ls="--", label=f"Bragg X={bragg_xy[0]}")
    ax[1].set_xlim(50, 300); ax[1].set_xlabel("X (beam depth)"); ax[1].set_ylabel("integral depth-dose")
    ax[1].set_title("3D integral depth-dose (Bragg curve)"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[2].imshow(resample_to_acoustic_grid(ct, 2), cmap="gray")
    ax[2].imshow(np.ma.masked_less(p0_256, 0.02), cmap="hot", alpha=0.8)
    ax[2].scatter([bragg256[0]], [bragg256[1]], marker="x", c="cyan", s=140, linewidths=2)
    ax[2].set_title(f"p0 -> jWave 256 grid (col,row)={bragg256}")
    fig.suptitle("TOPAS patient-dose pipeline: raw -> cleaned -> p0", weight="bold")
    fig.tight_layout(); fig.savefig(OUT / "topas_patient_pipeline.png", dpi=125); plt.close(fig)


if __name__ == "__main__":
    main()
