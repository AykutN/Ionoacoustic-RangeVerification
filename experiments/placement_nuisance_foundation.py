"""Phase B: does the placement conclusion survive marginalising over unknown tissue
sound speed, and what does the full 360 deg skin surface buy?

Phase A answered "does placement matter" with a POSITION-ONLY Jacobian and a fixed
150 deg arc. Two things were left open, and both can flip a conclusion:

  1. Nuisance parameters. With sound speed assumed perfectly known, time-of-arrival
     pins down depth very well -- which is why Phase A found range to be the STRONGER
     axis. But "the source is 2 mm deeper" and "the average sound speed along this ray
     is slightly different" predict nearly the same arrival time. Marginalising over
     sound speed therefore creates a genuine degeneracy ALONG THE LINE OF SIGHT, and
     only angular diversity breaks it. This is the regime the project's
     GPS/fourth-satellite argument is actually about, and Phase A never entered it.

  2. Arc width. Phase A hard-coded one 150 deg arc and DELETED rib-shadowed sites, so
     neither could be varied without a 3-5 h re-run per patient.

This run fixes both:

  - Records the FULL 360 deg skin surface over a +/-80 mm z band, storing the
    rib-shadow decision as a per-sensor FLAG rather than a deletion. Arc width and
    accessibility policy become post-processing. Measured cost of the extra sensors:
    0.2% runtime (see scratchpad/b0_sensor_count_cost.py) -- recording is free
    because k-Wave computes the wavefield over the whole domain regardless.

  - Extends the Jacobian with three nuisance columns: a fractional perturbation of
    the sound speed of each tissue class (bone, lung, soft tissue). Parametrised as a
    DIMENSIONLESS fractional scale eps (c -> c*(1+eps)) because that is how the
    uncertainty actually enters -- we know these speeds to within a few percent, not
    to within a fixed m/s. Costs 3 extra forwards per patient.

  - Reports sigma_range both WITHOUT marginalisation (nuisance assumed known, the
    Phase A assumption) and WITH Schur-complement marginalisation over the nuisance
    block. The ratio between them is the price of not knowing the tissue.

Pulse-width and timing derivatives are deliberately NOT simulated: they are linear
post-processing on the recorded waveforms (convolution with the pulse derivative), so
they cost no forwards and can be added from the cache later.

7 forwards per patient: 1 centre + 3 position shifts + 3 sound-speed perturbations.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.rider_loader import body_mask, load_ct_volume, load_tumor_mask, lung_mask
from src.data.rider_complete_domain import (
    acoustic_margin_mm,
    complete_domain_definition,
    extract_domain,
    isotropic_kji_to_lps,
    thoracic_bone_cage,
)
from src.maps.hu_to_acoustic import TISSUE_HU_MAX
from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    LUNG_PARENCHYMA,
    SOFT_TISSUE,
    build_rider_acoustic_maps,
    build_rider_attenuation_map,
    regularize_density_for_solver,
)
from src.pipeline.rider_baseline import full_skin_surface, resample_to_isotropic
from src.pipeline.rider_uncertainty import run_kwave_forward_3d
from src.source.temporal_pulse import apply_temporal_pulse
from experiments.multi_patient_placement_foundation import _gaussian_p0, _next_smooth_size

SCHEMA_VERSION = 3

DATA_ROOT = Path(os.environ.get(
    "IONOACOUSTIC_DATA_ROOT",
    str(REPO / "Dataset/RIDER-LungCT/manifest-1719341001457/RIDER Lung CT"),
))
OUT_ROOT = Path(os.environ.get(
    "IONOACOUSTIC_OUT_ROOT", str(REPO / "scratchpad/placement_nuisance_v1"),
))
LOG_PATH = OUT_ROOT / "progress.log"
GPU = os.environ.get("IONOACOUSTIC_KWAVE_GPU", "0") == "1"

DX_MM = 1.25
PML_CELLS = 10
CFL = 0.15
C_REFERENCE_M_S = 3400.0
ATTENUATION_POWER = 1.45
ABSOLUTE_NOISE_PA = 0.027
PULSE_FWHM_S = 3.7e-6
SOURCE_PEAK_PA = 27.0
SOURCE_SIGMA_MM = 2.0

MAX_SENSORS = 900
Z_HALF_MM = 80.0
NUISANCE_EPS = 0.01          # 1% fractional sound-speed perturbation per tissue class
NUISANCE_CLASSES = ("bone", "lung", "soft")
MAX_DOMAIN_VOXELS = int(os.environ.get("IONOACOUSTIC_MAX_DOMAIN_VOXELS", "60000000"))

# Fastest three patients from the Phase A run (1382-1943 s per forward), chosen so a
# 7-forward-per-patient run fits one night. Breadth is NOT the goal here.
CANDIDATES = [
    ("RIDER-2541949645", "03-09-2007-NA-NA-93555", "4.000000-NA-56687", "4.000000-Tumor Segmentation-21026"),
    ("RIDER-1532432635", "04-11-2007-NA-NA-74649", "103.000000-NA-58175", "103.000000-Tumor Segmentation-18650"),
    ("RIDER-1332496276", "01-28-2007-NA-NA-65863", "8.000000-NA-67825", "8.000000-Tumor Segmentation-22148"),
    # 4th patient, added for the results paper so every Phase B claim rests on n=4
    # rather than n=3. Already characterised in Phase A (largest domain of the set,
    # so the slowest: roughly 2900 s per forward after smooth-prime padding).
    ("RIDER-1225316081", "01-30-2007-NA-NA-58990", "104.000000-NA-48565", "104.000000-Tumor Segmentation-75476"),
]
TARGET_N_PATIENTS = int(os.environ.get("IONOACOUSTIC_TARGET_PATIENTS", "4"))


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as handle:
        handle.write(line + "\n")


def class_masks(labels):
    return {
        "bone": (labels == BONE_CORTICAL) | (labels == BONE_TRABECULAR),
        "lung": labels == LUNG_PARENCHYMA,
        "soft": labels == SOFT_TISSUE,
    }


def marginalised_covariance(jacobian_columns, sigma, n_position=3):
    """Position covariance after Schur-complement marginalisation over the nuisance block.

    jacobian_columns: (n_params, n_sensors, n_samples); first `n_position` are position.
    Returns (cov_marginalised, cov_position_only) as 3x3, or (None, None) if singular.
    """
    design = np.stack([c.ravel() for c in jacobian_columns], axis=1)
    fisher = (design.T @ design) / sigma ** 2
    f_pp = fisher[:n_position, :n_position]
    if np.linalg.matrix_rank(f_pp) < n_position:
        return None, None
    cov_position_only = np.linalg.inv(f_pp)

    if fisher.shape[0] == n_position:
        return cov_position_only, cov_position_only
    f_pn = fisher[:n_position, n_position:]
    f_nn = fisher[n_position:, n_position:]
    if np.linalg.matrix_rank(f_nn) < f_nn.shape[0]:
        return None, cov_position_only
    schur = f_pp - f_pn @ np.linalg.solve(f_nn, f_pn.T)
    if np.linalg.matrix_rank(schur) < n_position:
        return None, cov_position_only
    return np.linalg.inv(schur), cov_position_only


def project(cov, u):
    if cov is None:
        return {"range": float("inf"), "transverse": float("inf"), "total3d": float("inf")}
    total = float(np.trace(cov))
    rng = float(u @ cov @ u)
    return {
        "range": float(np.sqrt(max(rng, 0.0))),
        "transverse": float(np.sqrt(max(total - rng, 0.0))),
        "total3d": float(np.sqrt(max(total, 0.0))),
    }


def score_subset(columns, ids, sigma, u):
    """Both marginalised and non-marginalised projections for one sensor subset."""
    sub = [c[np.asarray(ids, int)] for c in columns]
    cov_marg, cov_known = marginalised_covariance(sub, sigma)
    return {
        "nuisance_known": project(cov_known, u),
        "nuisance_marginalised": project(cov_marg, u),
    }


def process_patient(subject, study, ct_folder, seg_folder):
    t0 = time.time()
    ct = load_ct_volume(DATA_ROOT / subject / study / ct_folder)
    tumor = load_tumor_mask(DATA_ROOT / subject / study / seg_folder, ct,
                            expect_ct_uid=ct.series_uid)
    if not tumor.any():
        raise ValueError("empty tumor mask")
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    if not lung.any():
        raise ValueError("empty lung mask")

    spacing_zyx = (abs(float(ct.spacing_xyz_mm[2])), float(ct.spacing_xyz_mm[1]),
                   float(ct.spacing_xyz_mm[0]))
    cage = thoracic_bone_cage(ct.hu, body, lung, spacing_zyx, max_lung_distance_mm=50.0)
    margin = acoustic_margin_mm(pml_cells=PML_CELLS, grid_spacing_mm=DX_MM, wavelengths=2.0,
                                reference_speed_m_s=1540.0, reference_frequency_hz=70000.0)
    domain = complete_domain_definition(ct, lung, cage, grid_spacing_mm=DX_MM, margin_mm=margin)
    voxels = int(np.prod(domain.isotropic_shape_zyx))
    log(f"{subject}: domain {domain.isotropic_shape_zyx} = {voxels / 1e6:.1f}M voxels")
    if voxels > MAX_DOMAIN_VOXELS:
        raise ValueError(f"domain too large ({voxels / 1e6:.1f}M voxels)")

    hu_d = extract_domain(ct.hu, domain, fill_value=-1000.0)
    body_d = extract_domain(body, domain, fill_value=False)
    lung_d = extract_domain(lung, domain, fill_value=False)
    tumor_d = extract_domain(tumor, domain, fill_value=False)
    bone_native = body_d & (hu_d > TISSUE_HU_MAX)
    maps = build_rider_acoustic_maps(hu_d, body_d, lung_d, bone_mask=bone_native,
                                     scenario_id="nominal")
    attenuation = build_rider_attenuation_map(maps.density, maps.material_labels)

    sound_speed = resample_to_isotropic(maps.sound_speed, spacing_zyx, DX_MM, order=1).astype(np.float32)
    density_physical = resample_to_isotropic(maps.density, spacing_zyx, DX_MM, order=1).astype(np.float32)
    density_solver, _ = regularize_density_for_solver(density_physical, 100.0)
    labels = resample_to_isotropic(maps.material_labels, spacing_zyx, DX_MM, order=0).astype(np.uint8)
    alpha = resample_to_isotropic(attenuation.alpha_coeff, spacing_zyx, DX_MM, order=1).astype(np.float32)
    body_iso = resample_to_isotropic(body_d.astype(np.uint8), spacing_zyx, DX_MM, order=0).astype(bool)
    tumor_iso = resample_to_isotropic(tumor_d.astype(np.uint8), spacing_zyx, DX_MM, order=0).astype(bool)

    shape0 = sound_speed.shape
    smooth_shape = tuple(_next_smooth_size(s) for s in shape0)
    pad_after = tuple(t - s for s, t in zip(shape0, smooth_shape))
    if any(pad_after):
        spec = [(0, p) for p in pad_after]
        sound_speed = np.pad(sound_speed, spec, mode="edge")
        density_solver = np.pad(density_solver, spec, mode="edge")
        labels = np.pad(labels, spec, mode="edge")
        alpha = np.pad(alpha, spec, mode="edge")
        body_iso = np.pad(body_iso, spec, mode="edge")
        tumor_iso = np.pad(tumor_iso, spec, mode="edge")
        log(f"{subject}: padded {shape0} -> {smooth_shape} "
            f"(+{100 * (np.prod(smooth_shape) / np.prod(shape0) - 1):.1f}% voxels)")

    if not tumor_iso.any():
        raise ValueError("tumor mask vanished after resampling")
    tz, ty, tx = np.where(tumor_iso)
    target_kji = (int(round(tz.mean())), int(round(ty.mean())), int(round(tx.mean())))

    by_, bx = np.where(body_iso[target_kji[0]])
    body_center_ji = (float(by_.mean()), float(bx.mean()))
    beam_dj = target_kji[1] - body_center_ji[0]
    beam_di = target_kji[2] - body_center_ji[1]
    arc_center_deg = float(np.degrees(np.arctan2(beam_dj, beam_di)) % 360.0)
    beam_norm = float(np.hypot(beam_dj, beam_di))
    u_beam_kji = np.array([0.0, beam_dj / beam_norm, beam_di / beam_norm])

    bone_iso = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    sensors, rib_shadowed, theta_deg = full_skin_surface(
        body_iso, bone_iso, target_kji, z_half=int(round(Z_HALF_MM / DX_MM)),
        pml=PML_CELLS, max_sensors=MAX_SENSORS,
    )
    if len(sensors) < 50:
        raise ValueError(f"too few skin sensors recorded ({len(sensors)})")
    log(f"{subject}: {len(sensors)} skin sensors over 360 deg, "
        f"{int(rib_shadowed.sum())} flagged rib-shadowed ({100 * rib_shadowed.mean():.0f}%), "
        f"arc_center={arc_center_deg:.0f} deg")

    masks = class_masks(labels)
    for name, m in masks.items():
        log(f"{subject}: class '{name}' = {int(m.sum()) / 1e6:.2f}M voxels")

    sigma_vox = SOURCE_SIGMA_MM / DX_MM
    p0_center = _gaussian_p0(labels.shape, target_kji, body_iso, sigma_vox, SOURCE_PEAK_PA)

    def forward(c_map, p0, tag):
        result = run_kwave_forward_3d(
            c_map, density_solver, p0, sensors, DX_MM / 1000.0,
            pml=PML_CELLS, cfl=CFL, c_reference=C_REFERENCE_M_S,
            attenuation=alpha, attenuation_power=ATTENUATION_POWER, attenuation_mode=None,
            gpu=GPU,
        )
        log(f"{subject}: forward[{tag}] {result.runtime_s:.1f}s")
        return apply_temporal_pulse(result.traces, result.dt, PULSE_FWHM_S), result.dt

    traces_center, dt = forward(sound_speed, p0_center, "center")

    position_columns = []
    for axis, tag in enumerate(("dz", "dy", "dxr")):
        shifted = list(target_kji)
        shifted[axis] += 1
        p0 = _gaussian_p0(labels.shape, tuple(shifted), body_iso, sigma_vox, SOURCE_PEAK_PA)
        tr, _ = forward(sound_speed, p0, tag)
        position_columns.append((tr - traces_center) / DX_MM)   # per mm

    nuisance_columns = []
    for name in NUISANCE_CLASSES:
        perturbed = sound_speed.copy()
        perturbed[masks[name]] *= (1.0 + NUISANCE_EPS)
        tr, _ = forward(perturbed, p0_center, f"c_{name}+{NUISANCE_EPS:.0%}")
        nuisance_columns.append((tr - traces_center) / NUISANCE_EPS)  # per unit fraction

    columns = position_columns + nuisance_columns
    sigma = ABSOLUTE_NOISE_PA
    sig_rms = np.sqrt(np.mean(traces_center ** 2, axis=1))
    snr_db = 20.0 * np.log10(np.maximum(sig_rms, 1e-30) / sigma)

    coords_lps = np.stack([isotropic_kji_to_lps(s, domain, DX_MM) for s in sensors])
    cache_path = OUT_ROOT / f"{subject}_jacobian.npz"
    np.savez_compressed(
        cache_path,
        jz=columns[0].astype(np.float32), jy=columns[1].astype(np.float32),
        jx=columns[2].astype(np.float32),
        j_c_bone=columns[3].astype(np.float32), j_c_lung=columns[4].astype(np.float32),
        j_c_soft=columns[5].astype(np.float32),
        traces_center=traces_center.astype(np.float32),
        sensors_kji=sensors, rib_shadowed=rib_shadowed, theta_deg=theta_deg,
        coords_lps=coords_lps, target_kji=np.array(target_kji), u_beam_kji=u_beam_kji,
        sigma=np.float64(sigma), dt=np.float64(dt), nuisance_eps=np.float64(NUISANCE_EPS),
        nuisance_classes=np.array(NUISANCE_CLASSES), snr_db=snr_db.astype(np.float32),
    )
    cache_mb = cache_path.stat().st_size / 1e6
    log(f"{subject}: cache written {cache_path.name} ({cache_mb:.1f} MB, "
        f"6 Jacobian columns x {len(sensors)} sensors x {columns[0].shape[1]} samples)")

    # --- headline: full accessible set, with and without nuisance marginalisation ---
    accessible = np.flatnonzero(~rib_shadowed)
    oracle = score_subset(columns, accessible, sigma, u_beam_kji)
    known, marg = oracle["nuisance_known"], oracle["nuisance_marginalised"]
    penalty = marg["range"] / known["range"] if known["range"] > 0 else float("inf")
    log(f"{subject}: ORACLE range  known={known['range']:.5f}  "
        f"marginalised={marg['range']:.5f}  penalty={penalty:.1f}x")
    log(f"{subject}: ORACLE range/transverse  known={known['range'] / known['transverse']:.2f}  "
        f"marginalised={marg['range'] / marg['transverse']:.2f}")

    # --- arc-width sweep, now a free post-processing choice ---
    arcs = {}
    for arc_deg in (150.0, 210.0, 270.0, 360.0):
        d = (theta_deg - arc_center_deg + 180.0) % 360.0 - 180.0
        in_arc = np.abs(d) <= arc_deg / 2.0
        ids = np.flatnonzero(in_arc & ~rib_shadowed)
        if len(ids) < 4:
            arcs[f"{int(arc_deg)}deg"] = {"n_sensors": int(len(ids)), "note": "too few"}
            continue
        arcs[f"{int(arc_deg)}deg"] = {
            "n_sensors": int(len(ids)),
            **score_subset(columns, ids, sigma, u_beam_kji),
        }
        a = arcs[f"{int(arc_deg)}deg"]
        log(f"{subject}: arc {arc_deg:.0f} deg ({len(ids)} sensors) range "
            f"known={a['nuisance_known']['range']:.5f} "
            f"marg={a['nuisance_marginalised']['range']:.5f}")

    # --- placement spread at N=2,3,4, marginalised vs not ---
    rng = np.random.default_rng(20260725)
    placements = {}
    for count in (2, 3, 4):
        rows_known, rows_marg = [], []
        for _ in range(300):
            ids = rng.choice(accessible, size=count, replace=False)
            s = score_subset(columns, ids, sigma, u_beam_kji)
            if np.isfinite(s["nuisance_known"]["range"]):
                rows_known.append(s["nuisance_known"]["range"])
            if np.isfinite(s["nuisance_marginalised"]["range"]):
                rows_marg.append(s["nuisance_marginalised"]["range"])

        def summarise(vals):
            if not vals:
                return None
            v = np.array(vals)
            return {"best": float(v.min()), "p5": float(np.percentile(v, 5)),
                    "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                    "worst": float(v.max()), "n": int(v.size),
                    "spread_p95_p5": float(np.percentile(v, 95) / np.percentile(v, 5))}

        placements[f"N{count}"] = {
            "nuisance_known": summarise(rows_known),
            "nuisance_marginalised": summarise(rows_marg),
        }
        pk, pm = placements[f"N{count}"]["nuisance_known"], placements[f"N{count}"]["nuisance_marginalised"]
        if pk and pm:
            log(f"{subject}: N={count} spread(p95/p5) known={pk['spread_p95_p5']:.1f}x "
                f"marginalised={pm['spread_p95_p5']:.1f}x  "
                f"[{pm['n']}/300 identifiable when marginalised]")

    return {
        "schema_version": SCHEMA_VERSION,
        "subject": subject,
        "study": study,
        "domain_isotropic_shape_zyx": list(smooth_shape),
        "target_kji": list(target_kji),
        "arc_center_deg": arc_center_deg,
        "u_beam_kji": u_beam_kji.tolist(),
        "beam_axis_assumption": (
            "axial in-plane direction from body center to tumor centroid; "
            "no per-patient TOPAS beam sim"),
        "n_sensors_recorded": int(len(sensors)),
        "n_rib_shadowed": int(rib_shadowed.sum()),
        "z_half_mm": Z_HALF_MM,
        "nuisance_classes": list(NUISANCE_CLASSES),
        "nuisance_eps": NUISANCE_EPS,
        "snr_db": {"median": float(np.median(snr_db)), "min": float(snr_db.min()),
                   "max": float(snr_db.max())},
        "oracle_accessible": oracle,
        "nuisance_penalty_range": float(penalty),
        "arcs": arcs,
        "placements": placements,
        "jacobian_cache_mb": cache_mb,
        "wall_time_s": time.time() - t0,
        "dt_s": float(dt),
    }


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log("=== phase B: nuisance-marginalised placement foundation ===")
    log(f"target patients: {TARGET_N_PATIENTS}; 7 forwards each "
        f"(1 centre + 3 position + {len(NUISANCE_CLASSES)} sound-speed)")

    completed = []
    for subject, study, ct_folder, seg_folder in CANDIDATES:
        if len(completed) >= TARGET_N_PATIENTS:
            break
        out_path = OUT_ROOT / f"{subject}.json"
        if out_path.exists():
            log(f"{subject}: already completed, reusing")
            completed.append(json.loads(out_path.read_text()))
            continue
        log(f"--- starting {subject} ---")
        try:
            result = process_patient(subject, study, ct_folder, seg_folder)
        except Exception as exc:  # noqa: BLE001 -- log and continue to the next patient
            log(f"FAILED {subject}: {type(exc).__name__}: {exc}")
            log(traceback.format_exc())
            continue
        out_path.write_text(json.dumps(result, indent=2))
        completed.append(result)
        log(f"DONE {subject} ({result['wall_time_s'] / 60.0:.1f} min)")
        (OUT_ROOT / "summary.json").write_text(json.dumps(completed, indent=2))

    log(f"=== ALL DONE: {len(completed)}/{TARGET_N_PATIENTS} ===")
    (OUT_ROOT / "summary.json").write_text(json.dumps(completed, indent=2))


if __name__ == "__main__":
    main()
