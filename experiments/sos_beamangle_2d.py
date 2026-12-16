"""2D slice experiments on the RIDER main case.

A. Does sound-speed (SoS) uncertainty move the optimal single-detector position?
B. Does verifiability (best single-detector range CRB) vary with proton beam angle?

Range CRB for one skin detector p (all other parameters known):
    sigma_R(p) = sigma_n / sqrt( sum_t (d s_p / d R)^2 * dt / dt_ref )
d s_p / d R comes from PHYSICAL TOPAS energy pairs (E -/+ 1 MeV) and their measured Bragg
positions, never from a synthetic translation (standing rule of this project). k-Wave is
linear in p0, so the derivative traces are ONE forward of q = (p0+ - p0-) / (R+ - R-).

Stages (each resumable, outputs under config artifact_root):
    prepare  slice, masks, candidates, beam plans for all angles, context figure
    topas    TOPAS queue (QA replicate, dry runs, energy correction, production pairs)
    expA     nominal + perturbed-SoS forwards at the verified right-lateral beam
    expB     one forward per admissible beam angle
    report   tables and figures
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import binary_erosion, label, map_coordinates
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from src.data.rider_loader import RiderCase, body_mask, load_primary, lung_mask
from src.maps.rider_acoustic import (
    BONE_CORTICAL, BONE_TRABECULAR, FREE_AIR, LUNG_PARENCHYMA, SOFT_TISSUE,
    build_rider_acoustic_maps, build_rider_attenuation_map, regularize_density_for_solver,
)
from src.pipeline.rider_baseline import build_p0
from src.pipeline.rider_uncertainty import run_kwave_forward_2d
from src.source.temporal_pulse import apply_temporal_pulse

CONFIG = yaml.safe_load((REPO / "config/sos_beamangle_2d.yaml").read_text())
BASE = REPO / CONFIG["artifact_root"]
HDF5_SHIM = BASE / "hdf5_shim"
MAIN_SUBJECT = CONFIG["subject"]
ROOT = BASE
PATIENT = {"subject": MAIN_SUBJECT, "main": True}


def select_patient(subject):
    """Main case keeps artifact_root; extra patients live under artifact_root/patients/<subject>."""
    global ROOT, PATIENT
    if subject in (None, MAIN_SUBJECT):
        ROOT, PATIENT = BASE, {"subject": MAIN_SUBJECT, "main": True}
    else:
        ROOT, PATIENT = BASE / "patients" / subject, {"subject": subject, "main": False,
                                                     **CONFIG["extra_patients"][subject]}
    ROOT.mkdir(parents=True, exist_ok=True)


def patient_ct_dir():
    if PATIENT["main"]:
        return RiderCase.load().primary_ct_dir()
    return RiderCase.load().dataset_root / PATIENT["subject"] / PATIENT["study"] / PATIENT["series"]


def load_patient():
    if PATIENT["main"]:
        ct, tumor, _ = load_primary()
        return ct, tumor
    from src.data.rider_loader import load_ct_volume, load_tumor_mask

    ct = load_ct_volume(patient_ct_dir())
    seg = patient_ct_dir().parent / PATIENT["seg"]
    return ct, load_tumor_mask(seg, ct, expect_ct_uid=ct.series_uid)
TOPAS = "/Users/y.aykut/shellScripts/topas"
HU_TABLE = Path("/Applications/TOPAS/OpenTOPAS-install/examples/Patient/HUtoMaterialSchneider.txt")
CLASS_NAMES = ["air_lung", "fat", "soft_tissue", "bone"]


def log(message):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(ROOT / "progress.log", "a") as handle:
        handle.write(line + "\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=float))


# --------------------------------------------------------------------------- geometry
def beam_unit_rc(angle_deg):
    """Beam travel direction in (row, col). Verified by TOPAS dry runs: 0 deg -> +col
    (patient right -> left), 90 deg -> -row (posterior -> anterior)."""
    phi = np.radians(angle_deg)
    return np.array([-np.sin(phi), np.cos(phi)])


def ray_samples(start_rc, end_rc, step_px=0.25):
    length = float(np.linalg.norm(np.subtract(end_rc, start_rc)))
    n = max(2, int(np.ceil(length / step_px)) + 1)
    t = np.linspace(0.0, 1.0, n)
    return np.asarray(start_rc)[None, :] + t[:, None] * (np.subtract(end_rc, start_rc))[None, :], length


def nearest(array, points_rc):
    idx = np.clip(np.rint(points_rc).astype(int), 0, np.array(array.shape) - 1)
    return array[idx[:, 0], idx[:, 1]]


def exit_point(mask, start_rc, direction_rc, step_px=0.25):
    """Last in-mask point walking from start along direction."""
    point = np.asarray(start_rc, float)
    last = point.copy()
    for _ in range(int(4 * max(mask.shape) / step_px)):
        point = point + step_px * direction_rc
        idx = np.rint(point).astype(int)
        if np.any(idx < 0) or np.any(idx >= mask.shape):
            break
        if mask[idx[0], idx[1]]:
            last = point.copy()
        elif np.linalg.norm(point - last) > 10.0:
            break
    return last


def skin_candidates(body, spacing_px):
    from skimage.measure import find_contours

    contour = max(find_contours(body.astype(float), 0.5), key=len)
    seg = np.linalg.norm(np.diff(contour, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    samples = np.arange(0.0, arc[-1], spacing_px)
    points = np.stack([np.interp(samples, arc, contour[:, 0]), np.interp(samples, arc, contour[:, 1])], 1)
    boundary = body & ~binary_erosion(body)
    brc = np.argwhere(boundary)
    _, nn = cKDTree(brc).query(points)
    pixels, arc_px, seen = [], [], set()
    for s, index in zip(samples, nn):
        key = tuple(brc[index])
        if key in seen:
            continue
        seen.add(key)
        pixels.append(key)
        arc_px.append(s)
    return np.array(pixels, int), np.array(arc_px), float(arc[-1])


def admissible_paths(hu, sensors_rc, bragg_rc, blocking_hu, skip_px):
    ok = np.zeros(len(sensors_rc), bool)
    for i, sensor in enumerate(sensors_rc):
        points, length = ray_samples(sensor.astype(float), bragg_rc)
        dist = np.linspace(0.0, length, len(points))
        values = nearest(hu, points[dist > skip_px])
        ok[i] = bool(np.all(values > blocking_hu))
    return ok


def arc_distance_mm(a, b, perimeter, dx_mm):
    d = np.abs(np.asarray(a) - np.asarray(b))
    return np.minimum(d, perimeter - d) * dx_mm


# --------------------------------------------------------------------------- context
def build_context():
    ct, tumor = load_patient()
    body3 = body_mask(ct.hu)
    lung3 = lung_mask(ct.hu, body3)
    k = int(CONFIG["slice"]["target_slice_k"] if PATIENT["main"] else PATIENT["target_slice_k"])
    yy, xx = np.nonzero(tumor[k])
    target_full = np.array([yy.mean(), xx.mean()])
    nz, ny, nx = ct.hu.shape
    center = np.array(ct.voxel_to_lps_mm((nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2))
    target_lps = np.array(ct.voxel_to_lps_mm(xx.mean(), yy.mean(), k))
    dx_mm = float(ct.spacing_xyz_mm[0])
    hu_full, lung_full = ct.hu[k].astype(float), lung3[k]
    body_full = detach_thin_structures(body3[k], CONFIG["slice"]["pad_opening_radius_px"])
    lung_full &= body_full

    margin = int(np.ceil(CONFIG["slice"]["crop_margin_mm"] / dx_mm))
    rows, cols = np.nonzero(body_full)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, hu_full.shape[0])
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, hu_full.shape[1])
    r0, r1 = smooth_span(r0, r1, hu_full.shape[0])
    c0, c1 = smooth_span(c0, c1, hu_full.shape[1])
    ctx = {
        "k": k, "dx_mm": dx_mm, "offset_rc": np.array([r0, c0]),
        "hu_full": hu_full, "body_full": body_full,
        "hu": hu_full[r0:r1, c0:c1], "body": body_full[r0:r1, c0:c1],
        "lung": lung_full[r0:r1, c0:c1], "tumor": tumor[k, r0:r1, c0:c1],
        "target_rc": target_full - np.array([r0, c0]), "ct_shape": ct.hu.shape,
        "target_lps_mm": target_lps, "topas_translation_mm": center - target_lps,
    }
    return ctx


def smooth_span(lo, hi, limit):
    """Grow [lo, hi) to a 7-smooth length (fast k-Wave FFTs, see CLAUDE.md section 4)."""
    from multi_patient_placement_foundation import _next_smooth_size

    size = _next_smooth_size(hi - lo)
    grow = size - (hi - lo)
    hi_new = min(hi + grow, limit)
    return hi_new - size, hi_new


def detach_thin_structures(body, radius_px):
    """Remove thin external devices (positioning pad) that body_mask merges into the body:
    morphological opening, largest component, hole fill, never adding voxels."""
    from scipy.ndimage import binary_fill_holes, binary_opening

    yy, xx = np.mgrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    opened = binary_opening(body, structure=(yy ** 2 + xx ** 2) <= radius_px ** 2)
    lab, n = label(opened)
    largest = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    return binary_fill_holes(largest) & body


def acoustic_maps(ctx):
    maps = build_rider_acoustic_maps(ctx["hu"], ctx["body"], ctx["lung"], scenario_id="nominal")
    attenuation = build_rider_attenuation_map(maps.density, maps.material_labels)
    labels, hu = maps.material_labels, ctx["hu"]
    classes = np.full(hu.shape, -1, int)
    classes[(labels == FREE_AIR) | (labels == LUNG_PARENCHYMA)] = 0
    fat_lo, fat_hi = CONFIG["tissue_classes_hu"]["fat_hu"]
    soft = labels == SOFT_TISSUE
    classes[soft & (hu >= fat_lo) & (hu <= fat_hi)] = 1
    classes[soft & ~((hu >= fat_lo) & (hu <= fat_hi))] = 2
    classes[(labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)] = 3
    return maps, attenuation, classes


def lateral_angle_from_tumor_side(ctx):
    """Lateral beam entering on the tumor's side: 0 deg (enters patient right) if the target
    lies right of the body's centre column in the image, else 180 deg (enters patient left)."""
    body_centre_col = np.nonzero(ctx["body"])[1].mean()
    return 0.0 if ctx["target_rc"][1] < body_centre_col else 180.0


def couch_mask(ctx):
    cfg = CONFIG["beam"]
    outside = ~ctx["body_full"] & (ctx["hu_full"] > cfg["couch_hu_min"])
    lab, n = label(outside)
    keep = np.zeros_like(outside)
    for i in range(1, n + 1):
        component = lab == i
        if component.sum() >= cfg["couch_min_component_px"]:
            keep |= component
    return keep


def rsp_from_hu(hu):
    """Two-segment density RSP proxy -- same as the Phase B beam-plan seed
    (scratchpad/rider_placement_topas_v1/compute_beam_plan.py)."""
    hu = np.asarray(hu, float)
    return np.clip(np.where(hu < 0, 1.0 + hu / 1000.0, 1.0 + hu * 0.0006), 0.001, None)


def energy_from_range_cm(range_cm):
    b = CONFIG["beam"]
    return float((range_cm / b["bragg_kleeman_alpha_cm_mev"]) ** (1.0 / b["bragg_kleeman_p"]))


def range_cm_from_energy(energy):
    b = CONFIG["beam"]
    return float(b["bragg_kleeman_alpha_cm_mev"] * energy ** b["bragg_kleeman_p"])


def beam_plan(ctx, couch, angle):
    u = beam_unit_rc(angle)
    target = ctx["target_rc"]
    entry = exit_point(ctx["body"], target, -u)
    points, length = ray_samples(entry, target)
    wepl_cm = float(rsp_from_hu(nearest(ctx["hu"], points)).mean() * length * ctx["dx_mm"] / 10.0)
    path_hu = nearest(ctx["hu"], points)
    frac_lung = float(np.mean(path_hu <= CONFIG["candidates"]["blocking_hu_max"]))
    frac_bone = float(np.mean(path_hu > 200.0))
    full_target = target + ctx["offset_rc"]
    far = full_target - u * 2 * max(ctx["hu_full"].shape)
    ray, _ = ray_samples(full_target, far, 0.5)
    inside = np.all((ray >= 0) & (ray < np.array(ctx["hu_full"].shape) - 0.5), axis=1)
    crosses_couch = bool(np.any(nearest(couch, ray[inside])))
    return {
        "angle_deg": float(angle), "entry_rc": entry.tolist(),
        "path_length_mm": float(length * ctx["dx_mm"]), "wepl_cm": wepl_cm,
        "energy_wepl_mev": energy_from_range_cm(wepl_cm),
        "frac_path_lung_wepl_ray": frac_lung, "frac_path_bone_wepl_ray": frac_bone,
        "crosses_couch": crosses_couch,
    }


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    ctx = build_context()
    maps, attenuation, classes = acoustic_maps(ctx)
    cand = CONFIG["candidates"]
    sensors, arc_px, perimeter = skin_candidates(ctx["body"], cand["contour_spacing_mm"] / ctx["dx_mm"])
    couch = couch_mask(ctx)
    step = CONFIG["beam"]["angles_deg_step"]
    plans = [beam_plan(ctx, couch, a) for a in np.arange(0.0, 360.0, step)]
    np.savez_compressed(
        ROOT / "context.npz", hu=ctx["hu"], body=ctx["body"], lung=ctx["lung"], tumor=ctx["tumor"],
        classes=classes, sound_speed=maps.sound_speed, density=maps.density,
        labels=maps.material_labels, alpha=attenuation.alpha_coeff, sensors=sensors,
        arc_px=arc_px, couch_full=couch, hu_full=ctx["hu_full"], body_full=ctx["body_full"],
    )
    meta = {
        "slice_k": ctx["k"], "dx_mm": ctx["dx_mm"], "offset_rc": ctx["offset_rc"].tolist(),
        "shape": list(ctx["hu"].shape), "ct_shape": list(ctx["ct_shape"]),
        "target_rc": ctx["target_rc"].tolist(), "perimeter_px": perimeter,
        "target_lps_mm": ctx["target_lps_mm"].tolist(),
        "topas_translation_mm": ctx["topas_translation_mm"].tolist(),
        "subject": PATIENT["subject"], "exp_a_angle_deg": lateral_angle_from_tumor_side(ctx),
        "n_candidates": int(len(sensors)), "alpha_power": attenuation.alpha_power,
        "class_voxels": {n: int((classes == i).sum()) for i, n in enumerate(CLASS_NAMES)},
        "beam_plans": plans,
    }
    write_json(ROOT / "context.json", meta)
    log(f"prepare: slice k={ctx['k']} shape={ctx['hu'].shape} candidates={len(sensors)} "
        f"couch_px={int(couch.sum())} skipped_angles="
        f"{[p['angle_deg'] for p in plans if p['crosses_couch']]}")
    _context_figure(ctx, sensors, couch, plans)


def _context_figure(ctx, sensors, couch, plans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    off = ctx["offset_rc"]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(ctx["hu_full"], cmap="gray", vmin=-1000, vmax=400)
    ax.contour(couch, [0.5], colors="orange", linewidths=0.8)
    ax.plot(sensors[:, 1] + off[1], sensors[:, 0] + off[0], ".", ms=1, color="cyan")
    t = ctx["target_rc"] + off
    for plan in plans:
        e = np.array(plan["entry_rc"]) + off
        ax.plot([e[1], t[1]], [e[0], t[0]], "-", lw=0.6, color="red" if plan["crosses_couch"] else "lime")
    ax.plot(t[1], t[0], "y+", ms=10)
    ax.set_title("slice, skin candidates (cyan), beams (green; red = couch), couch (orange)")
    fig.savefig(ROOT / "context_slice.png", dpi=130)
    plt.close(fig)


def load_context():
    data = dict(np.load(ROOT / "context.npz"))
    meta = json.loads((ROOT / "context.json").read_text())
    return data, meta


# --------------------------------------------------------------------------- TOPAS
def topas_control(angle, energy, seed, histories, translation):
    b = CONFIG["beam"]
    tx, ty, tz = translation
    return f'''includeFile = HUtoMaterialSchneider.txt
s:Ge/World/Material = "G4_AIR"
d:Ge/World/HLX = 0.6 m
d:Ge/World/HLY = 0.6 m
d:Ge/World/HLZ = 0.6 m
b:Ge/World/Invisible = "TRUE"
s:Ge/AxialG/Parent = "World"
s:Ge/AxialG/Type = "Group"
d:Ge/AxialG/RotZ = {float(angle):.1f} deg
s:Ge/IEC_G/Parent = "AxialG"
s:Ge/IEC_G/Type = "Group"
d:Ge/IEC_G/RotY = 90.0 deg
s:Ge/IEC_S/Parent = "World"
s:Ge/IEC_S/Type = "Group"
d:Ge/IEC_S/RotZ = 0.0 deg
s:Ge/DICOM_to_IEC/Parent = "IEC_S"
s:Ge/DICOM_to_IEC/Type = "Group"
s:Ge/Patient/Parent = "DICOM_to_IEC"
s:Ge/Patient/Material = "G4_AIR"
s:Ge/Patient/Type = "TsDicomPatient"
s:Ge/Patient/DicomDirectory = "rider_standard_1p25"
d:Ge/Patient/TransX = {tx:.3f} mm
d:Ge/Patient/TransY = {ty:.3f} mm
d:Ge/Patient/TransZ = {tz:.3f} mm
s:Ge/BeamPosition/Parent = "IEC_G"
d:Ge/BeamPosition/TransZ = 30. cm
s:Sc/Dose/Quantity = "DoseToMedium"
s:Sc/Dose/Component = "Patient"
s:Sc/Dose/IfOutputFileAlreadyExists = "Overwrite"
s:Sc/Dose/OutputType = "binary"
s:Sc/Dose/OutputFile = "dose"
s:So/Beam/Type = "Beam"
s:So/Beam/Component = "BeamPosition"
s:So/Beam/BeamParticle = "proton"
d:So/Beam/BeamEnergy = {float(energy):.3f} MeV
u:So/Beam/BeamEnergySpread = {b["energy_spread"]:g}
s:So/Beam/BeamPositionDistribution = "Flat"
s:So/Beam/BeamPositionCutoffShape = "Ellipse"
d:So/Beam/BeamPositionCutoffX = {b["beam_cutoff_cm"]:g} cm
d:So/Beam/BeamPositionCutoffY = {b["beam_cutoff_cm"]:g} cm
s:So/Beam/BeamAngularDistribution = "None"
i:So/Beam/NumberOfHistoriesInRun = {int(histories)}
i:Ts/Seed = {int(seed)}
i:Ts/NumberOfThreads = {int(b["topas_threads"])}
i:Ts/ShowHistoryCountAtInterval = 1000000
b:Ts/PauseBeforeQuit = "False"
'''


def run_topas_case(name, angle, energy, seed, histories, meta):
    """Run one TOPAS case; keep only a 5-slice slab around the working slice."""
    directory = ROOT / "topas" / name
    slab_path = directory / "slab.npz"
    if slab_path.exists():
        return dict(np.load(slab_path))
    directory.mkdir(parents=True, exist_ok=True)
    dicom = patient_ct_dir()
    for dest, src in {directory / "HUtoMaterialSchneider.txt": HU_TABLE,
                      directory / "rider_standard_1p25": dicom}.items():
        if not (dest.exists() or dest.is_symlink()):
            dest.symlink_to(src, target_is_directory=src.is_dir())
    (directory / "control.txt").write_text(
        topas_control(angle, energy, seed, histories, meta["topas_translation_mm"]))
    started = time.monotonic()
    result = subprocess.run([TOPAS, "control.txt"], cwd=directory, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (directory / "topas.log").write_text(result.stdout[-20000:])
    dose_bin = directory / "dose.bin"
    if result.returncode or not dose_bin.exists():
        raise RuntimeError(f"TOPAS failed for {name} (code {result.returncode})")
    return _store_slab(dose_bin, slab_path, meta, angle=angle, energy=energy, seed=seed,
                       histories=histories, runtime_s=time.monotonic() - started, delete=True)


def _store_slab(dose_bin, slab_path, meta, *, delete, **info):
    k = meta["slice_k"]
    dose = np.memmap(dose_bin, dtype=np.float64, mode="r", shape=tuple(meta["ct_shape"]))
    slab = np.asarray(dose[k - 2:k + 3]).astype(np.float32)
    total = float(np.asarray(dose).sum(dtype=np.float64))
    del dose
    np.savez_compressed(slab_path, slab=slab, total_dose_sum=total, **info)
    if delete:
        Path(dose_bin).unlink()
    return dict(np.load(slab_path))


def dose_slice(slab, meta):
    r0, c0 = meta["offset_rc"]
    h, w = meta["shape"]
    return np.asarray(slab["slab"][2], float)[r0:r0 + h, c0:c0 + w]


def axis_profile(dose2d, target_rc, angle, dx_mm, body):
    """Laterally integrated depth-dose along the beam axis through the target.
    Returns (t_mm relative to target, profile) with t > 0 beyond the target."""
    u = beam_unit_rc(angle)
    v = np.array([u[1], -u[0]])
    half = CONFIG["beam"]["axis_transverse_half_width_mm"] / dx_mm
    t = np.arange(-250.0 / dx_mm, 80.0 / dx_mm, 0.5)
    w = np.arange(-half, half + 1e-9, 0.5)
    pts = target_rc[None, None, :] + t[:, None, None] * u + w[None, :, None] * v
    flat = pts.reshape(-1, 2).T
    values = map_coordinates(dose2d * body, flat, order=1, mode="constant").reshape(len(t), len(w))
    return t * dx_mm, values.sum(axis=1)


def lateral_offset_mm(dose2d, target_rc, angle, dx_mm, body, bragg_mm):
    """Dose-weighted transverse centroid of the beam over the 30 mm proximal to the Bragg peak."""
    u = beam_unit_rc(angle)
    v = np.array([u[1], -u[0]])
    t = np.arange((bragg_mm - 30.0) / dx_mm, (bragg_mm - 5.0) / dx_mm, 0.5)
    w = np.arange(-15.0 / dx_mm, 15.0 / dx_mm, 0.5)
    pts = target_rc[None, None, :] + t[:, None, None] * u + w[None, :, None] * v
    values = map_coordinates(dose2d * body, pts.reshape(-1, 2).T, order=1).reshape(len(t), len(w)).sum(0)
    return float((values * w).sum() / values.sum() * dx_mm)


def bragg_position_mm(t_mm, profile):
    i = int(np.argmax(profile))
    offset = 0.0
    if 0 < i < len(profile) - 1:
        a, b, c = profile[i - 1:i + 2]
        denominator = a - 2 * b + c
        if denominator != 0:
            offset = float(np.clip(0.5 * (a - c) / denominator, -1, 1))
    step = t_mm[1] - t_mm[0]
    peak = t_mm[i] + offset * step
    distal = np.flatnonzero(profile[i:] < 0.8 * profile[i])
    r80 = float(t_mm[i + distal[0]]) if len(distal) else float("nan")
    return float(peak), r80


def topas_queue(angles_only=None):
    data, meta = load_context()
    body = data["body"].astype(bool)
    target = np.array(meta["target_rc"])
    b = CONFIG["beam"]
    plans = {p["angle_deg"]: p for p in meta["beam_plans"]}
    summary_path = ROOT / "topas_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for angle in sorted(plans):
        if angles_only is not None and angle not in angles_only:
            continue
        plan = plans[angle]
        key = f"{angle:05.1f}"
        if plan["crosses_couch"] or (key in summary and summary[key].get("done")):
            continue
        entry = {"angle_deg": angle, "energy_wepl_mev": plan["energy_wepl_mev"]}
        name = f"dry_a{int(angle):03d}"
        log(f"TOPAS dry run angle {angle} E={plan['energy_wepl_mev']:.2f}")
        slab = run_topas_case(name, angle, plan["energy_wepl_mev"], 100000 + int(angle),
                              b["histories_dryrun"], meta)
        dose2d = dose_slice(slab, meta)
        t, prof = axis_profile(dose2d, target, angle, meta["dx_mm"], body)
        miss, _ = bragg_position_mm(t, prof)
        rsp_local = float(rsp_from_hu(nearest(data["hu"], target[None, :]))[0])
        corrected = energy_from_range_cm(range_cm_from_energy(plan["energy_wepl_mev"])
                                         - miss * rsp_local / 10.0)
        entry.update(dryrun_bragg_mm=miss, energy_corrected_mev=corrected, rsp_target=rsp_local,
                     dryrun_lateral_offset_mm=lateral_offset_mm(dose2d, target, angle, meta["dx_mm"], body, miss),
                     dryrun_slab_fraction=float(slab["slab"].sum() / slab["total_dose_sum"]),
                     dryrun_center_slice_fraction=float(slab["slab"][2].sum() / slab["total_dose_sum"]))
        log(f"  dry-run Bragg {miss:+.2f} mm from target, lateral offset "
            f"{entry['dryrun_lateral_offset_mm']:+.2f} mm, slab fraction {entry['dryrun_slab_fraction']:.2f} "
            f"-> E corrected {corrected:.2f} MeV")
        e0 = entry["energy_corrected_mev"]
        de = b["energy_half_step_mev"]
        pair = {}
        for sign, tag in ((-1, "minus"), (1, "plus")):
            name = f"prod_a{int(angle):03d}_{tag}"
            log(f"TOPAS production angle {angle} E={e0 + sign * de:.2f}")
            pair[tag] = run_topas_case(name, angle, e0 + sign * de,
                                       200000 + 10 * int(angle) + (sign > 0),
                                       b["histories_production"], meta)
        for tag in ("minus", "plus"):
            t, prof = axis_profile(dose_slice(pair[tag], meta), target, angle, meta["dx_mm"], body)
            peak, r80 = bragg_position_mm(t, prof)
            entry[f"bragg_{tag}_mm"], entry[f"r80_{tag}_mm"] = peak, r80
        entry["bragg_mid_mm"] = 0.5 * (entry["bragg_minus_mm"] + entry["bragg_plus_mm"])
        entry["delta_r_mm"] = entry["bragg_plus_mm"] - entry["bragg_minus_mm"]
        entry["done"] = True
        summary[key] = entry
        write_json(summary_path, summary)
        if angle == 0.0 and PATIENT["main"]:
            log("TOPAS QA replicate of the 0-degree minus energy (new seed)")
            run_topas_case("qa_replicate_a000_minus", 0.0, e0 - de, 300001, b["histories_production"], meta)
        log(f"  angle {angle}: Bragg -/+ {entry['bragg_minus_mm']:+.2f}/{entry['bragg_plus_mm']:+.2f} mm, "
            f"dR {entry['delta_r_mm']:.3f} mm")


def pair_slabs(angle):
    names = [f"prod_a{int(angle):03d}_minus", f"prod_a{int(angle):03d}_plus"]
    return [dict(np.load(ROOT / "topas" / n / "slab.npz")) for n in names]


# --------------------------------------------------------------------------- sources + forward
def protons_per_pulse():
    s = CONFIG["source"]
    return s["clinical_pulse_charge_c"] / s["elementary_charge_c"]


def derivative_source(angle, data, meta, summary):
    """q = (p0(E+) - p0(E-)) / (R+ - R-) in Pa/mm, clinical-pulse scaled."""
    entry = summary[f"{angle:05.1f}"]
    body = data["body"].astype(bool)
    p0 = []
    for slab in pair_slabs(angle):
        dose = dose_slice(slab, meta) * protons_per_pulse() / float(slab["histories"])
        p0.append(build_p0(dose, data["density"], body, gamma=CONFIG["source"]["gamma"]))
    return (p0[1] - p0[0]) / entry["delta_r_mm"], 0.5 * (p0[0] + p0[1])


def forward(source, sound_speed, data, meta, t_end_s):
    f = CONFIG["forward"]
    os.environ["DYLD_LIBRARY_PATH"] = str(HDF5_SHIM)
    density, _ = regularize_density_for_solver(data["density"], f["density_floor_kg_m3"])
    return run_kwave_forward_2d(
        sound_speed, density, source, data["sensors"], meta["dx_mm"] * 1e-3,
        pml=f["pml_cells"], cfl=f["cfl"], t_end_s=t_end_s, c_reference=f["c_reference_m_s"],
        threads=f["threads"],
        attenuation=(data["alpha"] if f["attenuation_enabled"] else None),
        attenuation_power=(meta["alpha_power"] if f["attenuation_enabled"] else None),
    )


def t_end(data, meta):
    f = CONFIG["forward"]
    distance = np.linalg.norm(data["sensors"] - np.array(meta["target_rc"]), axis=1).max()
    return f["t_end_factor"] * distance * meta["dx_mm"] * 1e-3 / f["min_path_speed_m_s"]


def crb_mm(traces, dt, direct_time_s=None):
    """Full-window CRB (mm) and Fisher; with direct_time_s also the Fisher of each gated window
    [0, T_direct + gate] for gate in CONFIG crb.gates_after_direct_s -> shape (n_gates, n_sensors)."""
    c = CONFIG["crb"]
    pulsed = apply_temporal_pulse(traces, dt, c["pulse_fwhm_s"])
    cumulative = np.cumsum(pulsed ** 2, axis=1) * dt / c["noise_reference_dt_s"] / c["noise_rms_pa"] ** 2
    fisher = cumulative[:, -1]
    with np.errstate(divide="ignore"):
        crb = np.where(fisher > 0, 1.0 / np.sqrt(fisher), np.inf)
    if direct_time_s is None:
        return crb, fisher
    gated = []
    for gate in c["gates_after_direct_s"]:
        index = np.clip(((direct_time_s + gate) / dt).astype(int), 0, traces.shape[1] - 1)
        gated.append(cumulative[np.arange(len(index)), index])
    return crb, fisher, np.array(gated)


def to_crb(fisher):
    fisher = np.asarray(fisher, float)
    with np.errstate(divide="ignore"):
        return np.where(fisher > 0, 1.0 / np.sqrt(fisher), np.inf)


def direct_travel_time(data, meta, bragg_rc, sound_speed):
    """Straight-ray travel time (s) from the Bragg point to every candidate through sound_speed."""
    dx = meta["dx_mm"] * 1e-3
    times = np.zeros(len(data["sensors"]))
    for i, sensor in enumerate(data["sensors"]):
        points, length = ray_samples(np.asarray(bragg_rc, float), sensor.astype(float))
        times[i] = np.mean(1.0 / nearest(sound_speed, points)) * length * dx
    return times


def bragg_rc(meta, angle, bragg_mm):
    return np.array(meta["target_rc"]) + beam_unit_rc(angle) * bragg_mm / meta["dx_mm"]


def admissible(data, meta, angle, bragg_mm, exclusion_mm):
    cand = CONFIG["candidates"]
    dx = meta["dx_mm"]
    target = np.array(meta["target_rc"])
    bragg = target + beam_unit_rc(angle) * bragg_mm / dx
    path_ok = admissible_paths(data["hu"], data["sensors"], bragg, cand["blocking_hu_max"],
                               cand["skin_partial_volume_skip_mm"] / dx)
    entry = np.array(next(p for p in meta["beam_plans"] if p["angle_deg"] == angle)["entry_rc"])
    far_from_entry = np.linalg.norm(data["sensors"] - entry, axis=1) * dx >= exclusion_mm
    return path_ok, far_from_entry


# --------------------------------------------------------------------------- experiment A
def experiment_a():
    data, meta = load_context()
    summary = json.loads((ROOT / "topas_summary.json").read_text())
    angle = meta["exp_a_angle_deg"]
    key = f"{angle:05.1f}"
    q, _ = derivative_source(angle, data, meta, summary)
    out = ROOT / "expA"
    out.mkdir(exist_ok=True)
    tend = t_end(data, meta)
    c_nom = data["sound_speed"].astype(float)
    classes = data["classes"]
    direct = direct_travel_time(data, meta, bragg_rc(meta, angle, summary[key]["bragg_mid_mm"]), c_nom)

    def run(name, factors):
        path = out / f"{name}.npz"
        if path.exists():
            return
        c = c_nom.copy()
        for i, factor in enumerate(factors):
            c[classes == i] *= factor
        result = forward(q, c, data, meta, tend)
        crb, fisher, gated = crb_mm(result.traces, result.dt, direct)
        np.savez_compressed(path, crb=crb, fisher=fisher, fisher_gated=gated, factors=np.asarray(factors),
                            dt=result.dt, runtime_s=result.runtime_s)
        if name == "nominal":
            np.savez_compressed(out / "nominal_traces.npz", traces=result.traces.astype(np.float32), dt=result.dt)
        log(f"expA {name}: factors={np.round(factors, 4).tolist()} runtime={result.runtime_s:.1f}s")

    run("nominal", [1.0, 1.0, 1.0, 1.0])
    rng = np.random.default_rng(CONFIG["experiment_a"]["seed"])
    for sigma in CONFIG["experiment_a"]["sigmas"]:
        for draw in range(CONFIG["experiment_a"]["draws_per_sigma"]):
            factors = 1.0 + rng.normal(0.0, sigma, size=len(CLASS_NAMES))
            run(f"s{int(round(sigma * 1000)):03d}_d{draw:02d}", factors)


def mc_noise_qa():
    """Monte Carlo noise fraction of the derivative Fisher information at 0 degrees:
    forward (p0_seedA - p0_seedB)/dR at the SAME energy through the nominal map."""
    data, meta = load_context()
    summary = json.loads((ROOT / "topas_summary.json").read_text())
    path = ROOT / "expA" / "qa_mc_noise.npz"
    if path.exists():
        return
    body = data["body"].astype(bool)
    slabs = [dict(np.load(ROOT / "topas" / n / "slab.npz"))
             for n in ("prod_a000_minus", "qa_replicate_a000_minus")]
    p0 = [build_p0(dose_slice(s, meta) * protons_per_pulse() / float(s["histories"]), data["density"], body,
                   gamma=CONFIG["source"]["gamma"]) for s in slabs]
    noise_source = (p0[1] - p0[0]) / summary["000.0"]["delta_r_mm"]
    c_nom = data["sound_speed"].astype(float)
    direct = direct_travel_time(data, meta, bragg_rc(meta, 0.0, summary["000.0"]["bragg_mid_mm"]), c_nom)
    result = forward(noise_source, c_nom, data, meta, t_end(data, meta))
    _, fisher_noise, gated = crb_mm(result.traces, result.dt, direct)
    np.savez_compressed(path, fisher_noise=fisher_noise, fisher_noise_gated=gated)
    log("expA MC-noise QA forward done")


# --------------------------------------------------------------------------- experiment B
def experiment_b():
    data, meta = load_context()
    summary = json.loads((ROOT / "topas_summary.json").read_text())
    out = ROOT / "expB"
    out.mkdir(exist_ok=True)
    tend = t_end(data, meta)
    for key, entry in sorted(summary.items()):
        angle = entry["angle_deg"]
        path = out / f"a{int(angle):03d}.npz"
        if path.exists() or not entry.get("done"):
            continue
        q, p0_mid = derivative_source(angle, data, meta, summary)
        c_nom = data["sound_speed"].astype(float)
        direct = direct_travel_time(data, meta, bragg_rc(meta, angle, entry["bragg_mid_mm"]), c_nom)
        result = forward(q, c_nom, data, meta, tend)
        crb, fisher, gated = crb_mm(result.traces, result.dt, direct)
        np.savez_compressed(path, crb=crb, fisher=fisher, fisher_gated=gated, direct_time_s=direct,
                            p0_mid=p0_mid.astype(np.float32), q=q.astype(np.float32))
        log(f"expB angle {angle}: runtime {result.runtime_s:.1f}s")


# --------------------------------------------------------------------------- A6 repeat scan
def _sitk_image(ct):
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(ct.hu.astype(np.float32))
    image.SetSpacing((float(ct.spacing_xyz_mm[0]), float(ct.spacing_xyz_mm[1]), float(ct.zs[1] - ct.zs[0])))
    image.SetOrigin((float(ct.origin_xyz_mm[0]), float(ct.origin_xyz_mm[1]), float(ct.zs[0])))
    return image


def _dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def repeat_scan():
    """Scan 2 (same-day repeat) as SoS truth, scan 1 as nominal. Rigid, bone-driven registration."""
    import SimpleITK as sitk
    from scipy.ndimage import binary_dilation
    from src.data.rider_loader import load_ct_volume, load_tumor_mask

    cfg = CONFIG["repeat_scan"]
    out = ROOT / "repeat"
    out.mkdir(exist_ok=True)
    ct1, tumor1, case = load_primary()
    study = case.primary_ct_dir().parent
    ct2 = load_ct_volume(study / cfg["series_folder"])
    tumor2 = load_tumor_mask(study / cfg["seg_folder"], ct2, expect_ct_uid=ct2.series_uid)
    for ct in (ct1, ct2):
        if np.max(np.abs(np.subtract(ct.iop, (1, 0, 0, 0, 1, 0)))) > 1e-4:
            raise ValueError("non-axial orientation")
    fixed, moving = _sitk_image(ct1), _sitk_image(ct2)
    body1 = body_mask(ct1.hu)
    bone1 = body1 & (ct1.hu > 200)
    bone_mask = sitk.GetImageFromArray(binary_dilation(bone1, iterations=3).astype(np.uint8))
    bone_mask.CopyInformation(fixed)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricFixedMask(bone_mask)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, seed=20260924)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-4, numberOfIterations=300)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY))
    transform = reg.Execute(fixed, moving)
    warped = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, -1000.0))
    tumor_img = sitk.GetImageFromArray(tumor2.astype(np.uint8))
    tumor_img.CopyInformation(moving)
    tumor2w = sitk.GetArrayFromImage(sitk.Resample(tumor_img, fixed, transform, sitk.sitkNearestNeighbor, 0)) > 0
    identity = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, sitk.Transform(), sitk.sitkLinear, -1000.0))
    tumor2i = sitk.GetArrayFromImage(sitk.Resample(tumor_img, fixed, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0

    def quality(hu2, t2):
        body2 = body_mask(hu2)
        lung1, lung2 = lung_mask(ct1.hu, body1), lung_mask(hu2, body2)
        both = body1 & body2
        a, b = ct1.hu[both].astype(float), hu2[both].astype(float)
        c1 = np.array(np.nonzero(tumor1)).mean(1) * np.array([ct1.zs[1] - ct1.zs[0], *ct1.spacing_xyz_mm[1::-1]])
        c2 = np.array(np.nonzero(t2)).mean(1) * np.array([ct1.zs[1] - ct1.zs[0], *ct1.spacing_xyz_mm[1::-1]])
        return {"bone_dice": _dice(bone1, body2 & (hu2 > 200)), "lung_dice": _dice(lung1, lung2),
                "body_dice": _dice(body1, body2),
                "ncc_in_body": float(np.corrcoef(a, b)[0, 1]),
                "tumor_centroid_distance_mm": float(np.linalg.norm(c1 - c2)),
                "tumor_dice": _dice(tumor1, t2)}

    report = {"transform_parameters": list(transform.GetParameters()),
              "optimizer_stop": reg.GetOptimizerStopConditionDescription(),
              "metric_value": reg.GetMetricValue(),
              "before_registration_identity": quality(identity, tumor2i),
              "after_registration": quality(warped, tumor2w)}
    write_json(out / "registration.json", report)
    log(f"repeat-scan registration: {report['after_registration']}")

    data, meta = load_context()
    k = meta["slice_k"]
    r0, c0 = meta["offset_rc"]
    h, w = meta["shape"]
    hu2_full = warped[k].astype(float)
    body2_full = detach_thin_structures(body_mask(warped[k - 1:k + 2])[1], CONFIG["slice"]["pad_opening_radius_px"])
    lung2_full = lung_mask(warped[k - 1:k + 2], body_mask(warped[k - 1:k + 2]), min_component=2000)[1] & body2_full
    hu2, body2, lung2 = (x[r0:r0 + h, c0:c0 + w] for x in (hu2_full, body2_full, lung2_full))
    maps2 = build_rider_acoustic_maps(hu2, body2, lung2, scenario_id="nominal")
    att2 = build_rider_attenuation_map(maps2.density, maps2.material_labels)
    body1 = data["body"].astype(bool)
    overlap = body1 & body2
    c_truth = data["sound_speed"].astype(float).copy()
    c_truth[overlap] = maps2.sound_speed[overlap]
    write_json(out / "slice_stats.json", {
        "body1_voxels": int(body1.sum()), "body2_voxels": int(body2.sum()),
        "body1_not_in_body2": int((body1 & ~body2).sum()), "body2_not_in_body1": int((body2 & ~body1).sum()),
        "mean_abs_sos_difference_in_overlap_m_s": float(np.abs(c_truth - data["sound_speed"])[overlap].mean()),
    })
    np.savez_compressed(out / "scan2_slice.npz", hu=hu2, body=body2, lung=lung2, sound_speed=maps2.sound_speed,
                        density=maps2.density, alpha=att2.alpha_coeff)
    summary = json.loads((ROOT / "topas_summary.json").read_text())
    q, _ = derivative_source(0.0, data, meta, summary)
    tend = t_end(data, meta)
    variants = {
        "sos_only": (c_truth, data),
        "full_maps": (maps2.sound_speed.astype(float),
                      {**data, "density": maps2.density, "alpha": att2.alpha_coeff}),
    }
    direct = direct_travel_time(data, meta, bragg_rc(meta, 0.0, summary["000.0"]["bragg_mid_mm"]),
                                data["sound_speed"].astype(float))
    for name, (c, d) in variants.items():
        path = out / f"{name}.npz"
        if path.exists():
            continue
        result = forward(q, c, d, meta, tend)
        crb, fisher, gated = crb_mm(result.traces, result.dt, direct)
        np.savez_compressed(path, crb=crb, fisher=fisher, fisher_gated=gated)
        log(f"repeat-scan {name}: forward {result.runtime_s:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "topas", "expA", "qa", "expB", "repeat"])
    parser.add_argument("--angles", type=float, nargs="*")
    parser.add_argument("--patient", default=None)
    args = parser.parse_args()
    select_patient(args.patient)
    {"prepare": prepare, "topas": lambda: topas_queue(args.angles), "expA": experiment_a,
     "qa": mc_noise_qa, "expB": experiment_b, "repeat": repeat_scan}[args.stage]()
