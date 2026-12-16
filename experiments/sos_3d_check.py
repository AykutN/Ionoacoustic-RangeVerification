"""3D check of the SoS-mismatch result, main case RIDER-1346917136, fixed acoustic map (v3).

Stages (resumable; outputs under scratchpad/sos_3d_check_v1/):
    domain    3D k-Wave domain at dx = 1.25 mm (Phase B complete-domain definition) -> domain.json
    topas     TOPAS at the 9 v2 template energies with the seeds of the existing 2D runs; the
              full 3D dose is kept, cropped to the domain bounds (native CT grid) -> dose_<tag>.npz
    check     slab reproduction vs the 2D runs, and the v2 template drop rule on the working
              slice and on a 3D cylinder around the beam axis -> topas_check.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d_v2 as v2  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from src.data.rider_complete_domain import (  # noqa: E402
    acoustic_margin_mm, complete_domain_definition, thoracic_bone_cage,
)
from src.data.rider_loader import body_mask, load_primary, lung_mask  # noqa: E402

OUT = REPO / "scratchpad/sos_3d_check_v1"
DX_MM = 1.25
PML_CELLS = 10
ANGLE = 0.0


def log(message):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(OUT / "progress.log", "a") as handle:
        handle.write(line + "\n")


def stage_domain():
    ct, tumor, case = load_primary()
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    spacing_zyx = (abs(float(ct.spacing_xyz_mm[2])), float(ct.spacing_xyz_mm[1]), float(ct.spacing_xyz_mm[0]))
    cage = thoracic_bone_cage(ct.hu, body, lung, spacing_zyx, max_lung_distance_mm=50.0)
    margin = acoustic_margin_mm(pml_cells=PML_CELLS, grid_spacing_mm=DX_MM, wavelengths=2.0,
                                reference_speed_m_s=1540.0, reference_frequency_hz=70000.0)
    domain = complete_domain_definition(ct, lung, cage, grid_spacing_mm=DX_MM, margin_mm=margin)
    crop = [[max(0, lo), min(size - 1, hi)] for (lo, hi), size in zip(domain.bounds_zyx, ct.hu.shape)]
    info = {"subject": case.cfg["subject"], "ct_shape_zyx": list(ct.hu.shape), "spacing_zyx_mm": spacing_zyx,
            "margin_mm": margin, "bounds_zyx": domain.bounds_zyx, "native_shape_zyx": domain.native_shape_zyx,
            "isotropic_shape_zyx": domain.isotropic_shape_zyx, "padded_faces": domain.padded_faces,
            "dose_crop_zyx": crop}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "domain.json").write_text(json.dumps(info, indent=1))
    log(f"domain {domain.isotropic_shape_zyx} at {DX_MM} mm, dose crop {crop}")


def run_topas_3d(tag, meta):
    path = OUT / f"dose_{tag}.npz"
    if path.exists():
        return
    old = dict(np.load(exp.ROOT / "topas" / v2.DOSE_NAMES[tag] / "slab.npz"))
    directory = OUT / "topas" / tag
    directory.mkdir(parents=True, exist_ok=True)
    for dest, src in {directory / "HUtoMaterialSchneider.txt": exp.HU_TABLE,
                      directory / "rider_standard_1p25": exp.patient_ct_dir()}.items():
        if not (dest.exists() or dest.is_symlink()):
            dest.symlink_to(src, target_is_directory=src.is_dir())
    (directory / "control.txt").write_text(exp.topas_control(
        ANGLE, float(old["energy"]), int(old["seed"]), int(old["histories"]), meta["topas_translation_mm"]))
    started = time.monotonic()
    result = subprocess.run([exp.TOPAS, "control.txt"], cwd=directory, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (directory / "topas.log").write_text(result.stdout[-20000:])
    dose_bin = directory / "dose.bin"
    if result.returncode or not dose_bin.exists():
        raise RuntimeError(f"TOPAS failed for {tag} (code {result.returncode})")
    runtime = time.monotonic() - started
    info = json.loads((OUT / "domain.json").read_text())
    dose = np.memmap(dose_bin, dtype=np.float64, mode="r", shape=tuple(meta["ct_shape"]))
    (z0, z1), (y0, y1), (x0, x1) = info["dose_crop_zyx"]
    k = meta["slice_k"]
    np.savez_compressed(path, dose=np.asarray(dose[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]).astype(np.float32),
                        slab=np.asarray(dose[k - 2:k + 3]).astype(np.float32),
                        crop_zyx=np.array(info["dose_crop_zyx"]), total_dose_sum=float(np.asarray(dose).sum()),
                        energy=float(old["energy"]), seed=int(old["seed"]), histories=int(old["histories"]),
                        runtime_s=runtime)
    del dose
    dose_bin.unlink()
    log(f"TOPAS 3D {tag} E={float(old['energy']):.3f} seed={int(old['seed'])}: {runtime:.0f}s")


def stage_topas():
    exp.select_patient(None)
    _, meta = exp.load_context()
    for tag in v2.TEMPLATE_ORDER:
        run_topas_3d(tag, meta)


def axis_profile_3d(volume, target_zyx, u_zyx, step_mm, spacing_zyx, radius_mm):
    """Sum of a 3D volume over a cylinder (radius_mm) around the beam axis, per depth (mm)."""
    from scipy.ndimage import map_coordinates
    sp = np.asarray(spacing_zyx, float)
    t = np.arange(-250.0, 80.0, step_mm)
    v = np.cross(u_zyx, [1.0, 0.0, 0.0])
    if np.linalg.norm(v) < 1e-6:
        v = np.cross(u_zyx, [0.0, 1.0, 0.0])
    v /= np.linalg.norm(v)
    w = np.cross(u_zyx, v)
    r = np.arange(-radius_mm, radius_mm + 1e-9, step_mm)
    a, b = np.meshgrid(r, r, indexing="ij")
    inside = a ** 2 + b ** 2 <= radius_mm ** 2
    a, b = a[inside], b[inside]
    pts = (target_zyx[None, None, :] * sp + t[:, None, None] * u_zyx + a[None, :, None] * v
           + b[None, :, None] * w) / sp
    values = map_coordinates(volume, pts.reshape(-1, 3).T, order=1, mode="constant").reshape(len(t), len(a))
    return t, values.sum(axis=1)


def stage_check():
    exp.select_patient(None)
    data, meta = exp.load_context()
    fixed, _, _, _, _ = v3.fixed_context()
    info = json.loads((OUT / "domain.json").read_text())
    report = {"slab_reproduction": {}, "drop_rule": {}}

    # 1. working-slice reproduction and slice drop rule (identical to v3 if the slabs match)
    slice_doses = {}
    for tag in v2.TEMPLATE_ORDER:
        new = np.load(OUT / f"dose_{tag}.npz")
        old = np.load(exp.ROOT / "topas" / v2.DOSE_NAMES[tag] / "slab.npz")
        diff = np.abs(new["slab"].astype(float) - old["slab"].astype(float))
        report["slab_reproduction"][tag] = {"max_abs_diff_gy": float(diff.max()),
                                            "max_abs_gy": float(np.abs(old["slab"]).max()),
                                            "runtime_s": float(new["runtime_s"])}
        slice_doses[tag] = new
    doses = v2.template_doses(fixed, meta, v2.TEMPLATE_ORDER)
    r0 = doses["e0"]["bragg_mm"]
    coords = {t: doses[t]["bragg_mm"] - r0 for t in v2.TEMPLATE_ORDER}
    peaks = {t: v2.p0_axis_peak_mm(doses[t]["p0"], fixed, meta) - r0 for t in v2.TEMPLATE_ORDER}
    kept = v2.kept_templates(peaks, coords)
    report["drop_rule"]["slice"] = {"coord_mm": coords, "p0_peak_mm": peaks, "kept": kept}

    # 2. 3D drop rule: dose and p0 integrated over a cylinder around the 3D beam axis
    from rider_acoustic_fixed import build_rider_acoustic_maps_fixed
    from src.pipeline.rider_baseline import build_p0
    ct, _, _ = load_primary()
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    (z0, z1), (y0, y1), (x0, x1) = info["dose_crop_zyx"]
    sl = (slice(z0, z1 + 1), slice(y0, y1 + 1), slice(x0, x1 + 1))
    density = np.empty(ct.hu[sl].shape, np.float32)
    for kk in range(density.shape[0]):
        maps, _ = build_rider_acoustic_maps_fixed(ct.hu[sl][kk], body[sl][kk], lung[sl][kk],
                                                  float(info["spacing_zyx_mm"][1]))
        density[kk] = maps.density
    spacing = info["spacing_zyx_mm"]
    k = meta["slice_k"]
    r_off, c_off = meta["offset_rc"]
    target_zyx = np.array([k - z0, meta["target_rc"][0] + r_off - y0, meta["target_rc"][1] + c_off - x0], float)
    u_rc = exp.beam_unit_rc(ANGLE)
    u_zyx = np.array([0.0, u_rc[0], u_rc[1]])
    radius = float(exp.CONFIG["beam"]["axis_transverse_half_width_mm"])
    coords3, peaks3 = {}, {}
    for tag in v2.TEMPLATE_ORDER:
        npz = np.load(OUT / f"dose_{tag}.npz")
        d = npz["dose"].astype(float)
        t, prof = axis_profile_3d(d, target_zyx, u_zyx, 0.25, spacing, radius)
        coords3[tag] = exp.bragg_position_mm(t, prof)[0]
        p0 = build_p0(d * exp.protons_per_pulse() / float(npz["histories"]), density, body[sl], gamma=exp.CONFIG["source"]["gamma"])
        t, prof = axis_profile_3d(p0, target_zyx, u_zyx, 0.25, spacing, radius)
        peaks3[tag] = exp.bragg_position_mm(t, prof)[0]
    r3 = coords3["e0"]
    coords3 = {t: v - r3 for t, v in coords3.items()}
    peaks3 = {t: v - r3 for t, v in peaks3.items()}
    report["drop_rule"]["cylinder_3d"] = {"radius_mm": radius, "coord_mm": coords3, "p0_peak_mm": peaks3,
                                          "kept": v2.kept_templates(peaks3, coords3)}
    (OUT / "topas_check.json").write_text(json.dumps(report, indent=1))
    log(f"check: slice kept {kept}; 3D kept {report['drop_rule']['cylinder_3d']['kept']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["domain", "topas", "check"])
    args = parser.parse_args()
    {"domain": stage_domain, "topas": stage_topas, "check": stage_check}[args.stage]()
