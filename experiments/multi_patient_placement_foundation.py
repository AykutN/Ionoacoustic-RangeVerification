"""Multi-patient foundation: does sensor placement change localization precision,
and consistently across different patients?

This is the make-or-break test for the probe-placement-optimization phase of the
project: if precision does not vary meaningfully with placement, across multiple
patients, optimization has nothing to offer.

Source model (explicit, honest limitation): a synthetic isotropic Gaussian
thermoacoustic test source at each patient's tumor centroid, NOT a TOPAS Bragg dose.
Unlike the earlier range-axis inverse crime (where a rigid *translation* stood in for
a real proton-energy change and was wrong because a real Bragg dose's SHAPE changes
with range), a Gaussian test source really is translation-invariant by construction --
so building a position-sensitivity library from independently simulated, genuinely
shifted source positions is not a shortcut here, it is the correct construction. This
isolates the GEOMETRY question (does sensor placement matter) from proton-range
physics, which is out of scope for this slice.

Per patient:
  1. Load real CT + tumor SEG (RIDER-LungCT, TCIA), build body/lung/thoracic-cage
     masks (existing generic HU-threshold code), and the SAME "complete domain"
     (both lungs + full cage + margin) recipe already validated for the main case --
     no small-crop shortcuts.
  2. Build the nominal heterogeneous acoustic map (sound speed, density, attenuation)
     on that domain, exactly as for the main RIDER case.
  3. Place a 90-sensor candidate arc on the near-side, rib-shadow-filtered chest wall
     (existing generic function), with the arc centered toward the tumor's side of
     the body (laterality-aware, since other patients' tumors are not all right-sided
     like the main case).
  4. Run FOUR real, independent, full 3D k-Wave forwards (attenuation on) of the
     Gaussian source: at the tumor centroid, and shifted by one isotropic voxel along
     each of z, y, x. Apply the same clinical 3.7 us pulse used throughout the project.
  5. Build a one-sided finite-difference FULL-WAVEFORM position Jacobian per sensor
     (3 columns: d(trace)/d(z,y,x) in mm), and a closed-form Cramer-Rao bound (fixed
     absolute 27 mPa noise, consistent with the rest of the project) for the summed
     3D positional variance of ANY sensor subset -- no template library and no further
     forwards needed, so hundreds of Monte Carlo placement draws are free.
  6. Score named placements (clustered / spread / diverse, generic geometric
     heuristics -- not hand-picked per patient) plus 300 random N-sensor draws at
     N=2,3,4, to see the full achievable distribution, not just four points.

Nothing is tuned after seeing a result. A patient that fails to load or resample is
logged and skipped; it does not stop the run. Patient-derived arrays are NOT
committed (scratchpad only, gitignored).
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
    build_rider_acoustic_maps,
    build_rider_attenuation_map,
    regularize_density_for_solver,
)
from src.pipeline.rider_baseline import baseline_sensor_surface, resample_to_isotropic
from src.pipeline.rider_uncertainty import run_kwave_forward_3d
from src.source.temporal_pulse import apply_temporal_pulse

# All paths/flags below are overridable via environment variables so this SAME file
# runs unmodified locally (CPU, Mac) or on Colab (GPU, Linux) -- no forked copy.
DATA_ROOT = Path(os.environ.get(
    "IONOACOUSTIC_DATA_ROOT",
    str(REPO / "Dataset/RIDER-LungCT/manifest-1719341001457/RIDER Lung CT"),
))
OUT_ROOT = Path(os.environ.get(
    "IONOACOUSTIC_OUT_ROOT", str(REPO / "scratchpad/multi_patient_placement_v1"),
))
LOG_PATH = OUT_ROOT / "progress.log"
GPU = os.environ.get("IONOACOUSTIC_KWAVE_GPU", "0") == "1"

# v2: placements report crb_range_mm / crb_transverse_mm / crb_total3d_mm (projected
# onto an explicit per-patient beam axis u_beam_kji) instead of the old single
# total-3D "*_mm" fields, and each patient's full-waveform position Jacobian
# (jz, jy, jx) is cached to "<subject>_jacobian.npz" so CRB can be re-scored under
# any projection without a k-Wave re-run. v1 result JSONs (patients processed before
# this change) are reused as-is on resume and do NOT have these fields -- see the
# schema_version check in main().
SCHEMA_VERSION = 2

DX_MM = 1.25
PML_CELLS = 10
CFL = 0.15
C_REFERENCE_M_S = 3400.0
ATTENUATION_POWER = 1.45
ABSOLUTE_NOISE_PA = 0.027
PULSE_FWHM_S = 3.7e-6
SOURCE_PEAK_PA = 27.0
SOURCE_SIGMA_MM = 2.0
TARGET_N_PATIENTS = int(os.environ.get("IONOACOUSTIC_TARGET_PATIENTS", "6"))
# ~19 GB at the measured ~380 bytes/voxel at the CPU (36 GB RAM) default; raise this
# via IONOACOUSTIC_MAX_DOMAIN_VOXELS when running with more VRAM/RAM on Colab.
MAX_DOMAIN_VOXELS = int(os.environ.get("IONOACOUSTIC_MAX_DOMAIN_VOXELS", "50000000"))

# (subject, study, ct_series_folder, seg_series_folder), best-z-coverage series per
# distinct subject, ordered by candidate DICOM file count (proxy for full chest
# coverage). Probed once via DICOM headers only (SliceThickness<=1.5mm, axial
# orientation, matching numeric-prefix Tumor Segmentation series, >=200 files).
CANDIDATES = [
    ("RIDER-1500037140", "08-20-2006-NA-NA-83984", "12.000000-NA-91860", "12.000000-Tumor Segmentation-90632"),
    ("RIDER-2539508879", "11-15-2006-NA-NA-52395", "103.000000-NA-80593", "103.000000-Tumor Segmentation-40356"),
    ("RIDER-1225316081", "01-30-2007-NA-NA-58990", "104.000000-NA-48565", "104.000000-Tumor Segmentation-75476"),
    ("RIDER-1332496276", "01-28-2007-NA-NA-65863", "8.000000-NA-67825", "8.000000-Tumor Segmentation-22148"),
    ("RIDER-1532432635", "04-11-2007-NA-NA-74649", "103.000000-NA-58175", "103.000000-Tumor Segmentation-18650"),
    ("RIDER-1129164940", "10-24-2006-NA-NA-40065", "100.000000-NA-91224", "100.000000-Tumor Segmentation-63313"),
    # fallback pool if any of the above fails to load/resample
    ("RIDER-2541949645", "03-09-2007-NA-NA-93555", "4.000000-NA-56687", "4.000000-Tumor Segmentation-21026"),
    ("RIDER-2655999012", "01-04-2007-NA-NA-10411", "202.000000-NA-24667", "202.000000-Tumor Segmentation-27714"),
    ("RIDER-6324870494", "01-09-2007-NA-NA-92413", "4.000000-NA-30466", "4.000000-Tumor Segmentation-77759"),
    ("RIDER-2799584460", "03-01-2007-NA-NA-38479", "4.000000-NA-41683", "4.000000-Tumor Segmentation-48965"),
    ("RIDER-1344011628", "01-26-2007-NA-NA-00365", "4.000000-NA-63657", "4.000000-Tumor Segmentation-56351"),
    ("RIDER-2151469008", "02-08-2007-NA-NA-03814", "100.000000-NA-14982", "100.000000-Tumor Segmentation-66679"),
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as handle:
        handle.write(line + "\n")


def _next_smooth_size(n, small_primes=(2, 3, 5, 7)):
    """Smallest m >= n whose prime factorization uses only small_primes.

    k-Wave's k-space method FFTs every dimension every timestep; a dimension whose
    size has a large prime factor (or IS prime, e.g. 373) forces a slow non-composite
    FFT path. Padding up to a "smooth" size lets k-Wave use fast radix algorithms.
    Empirically validated (prime_pad_test.py, patient-1 crop): padding 184 (factor 23)
    -> 192 (2^6*3) gave 1.60x wall-clock speedup with sensor-trace cross-correlation
    0.992-0.9998 and zero timing shift against the unpadded run -- i.e. free speed,
    not an approximation.
    """
    m = int(n)
    while True:
        x = m
        for p in small_primes:
            while x % p == 0:
                x //= p
        if x == 1:
            return m
        m += 1


def _gaussian_p0(shape_zyx, center_kji, body_iso, sigma_vox, peak_pa):
    zz, yy, xx = np.indices(shape_zyx)
    r2 = (
        (zz - center_kji[0]) ** 2
        + (yy - center_kji[1]) ** 2
        + (xx - center_kji[2]) ** 2
    )
    p0 = (peak_pa * np.exp(-0.5 * r2 / sigma_vox ** 2)).astype(np.float32)
    p0[~body_iso] = 0.0
    return p0


def _crb_covariance(jz, jy, jx, ids, sigma):
    """Full 3x3 CRB position-error covariance (kji, mm^2) for a sensor subset, or
    None if the subset does not identify all three position components (rank < 3)."""
    ids = np.asarray(ids, int)
    design = np.stack([jz[ids].ravel(), jy[ids].ravel(), jx[ids].ravel()], axis=1)
    fisher = (design.T @ design) / sigma ** 2
    if np.linalg.matrix_rank(fisher) < 3:
        return None
    return np.linalg.inv(fisher)


def _project_crb(cov, u_beam_kji):
    """Project a 3x3 covariance onto the beam axis (range) and its orthogonal
    complement (transverse), plus the old total-3D number for continuity."""
    if cov is None:
        inf = float("inf")
        return {"crb_total3d_mm": inf, "crb_range_mm": inf, "crb_transverse_mm": inf}
    total_var = float(np.trace(cov))
    range_var = float(u_beam_kji @ cov @ u_beam_kji)
    return {
        "crb_total3d_mm": float(np.sqrt(max(total_var, 0.0))),
        "crb_range_mm": float(np.sqrt(max(range_var, 0.0))),
        "crb_transverse_mm": float(np.sqrt(max(total_var - range_var, 0.0))),
    }


def score_placements(jz, jy, jx, sensors, target_kji, coords_lps, u_beam_kji, sigma, *,
                     n_random_draws=300, seed=20260724):
    """All CRB scoring (heuristics + random draws + oracle), factored out of
    process_patient() so it can also run from a cached Jacobian with no k-Wave call."""
    n = len(sensors)
    theta = np.degrees(np.arctan2(
        sensors[:, 1] - target_kji[1], sensors[:, 2] - target_kji[2],
    )) % 360.0
    order_theta = np.argsort(theta)

    def clustered(count):
        m = len(order_theta)
        ext = np.concatenate([theta[order_theta], theta[order_theta] + 360.0])
        best, best_spread = None, np.inf
        for start in range(m):
            window = ext[start:start + count]
            spread = window.max() - window.min()
            if spread < best_spread:
                best_spread = spread
                best = [int(order_theta[(start + k) % m]) for k in range(count)]
        return best

    def spread_pick(count):
        sel = np.linspace(0, n - 1, count).round().astype(int)
        picked = order_theta[np.unique(sel)]
        return picked[:count].tolist() if len(picked) >= count else order_theta[:count].tolist()

    def diverse(count):
        chosen = [int(np.argmax(np.linalg.norm(coords_lps - coords_lps.mean(0), axis=1)))]
        for _ in range(count - 1):
            dists = np.min(np.linalg.norm(
                coords_lps[:, None, :] - coords_lps[chosen][None, :, :], axis=2,
            ), axis=1)
            dists[chosen] = -1.0
            chosen.append(int(np.argmax(dists)))
        return chosen

    def score(ids):
        return _project_crb(_crb_covariance(jz, jy, jx, ids, sigma), u_beam_kji)

    rng = np.random.default_rng(seed)
    placements = {}
    for count in (2, 3, 4):
        # Random draws are cheap linear algebra on the cached Jacobian (no forward
        # solve), so the fixed seed + n_random_draws fully reproduce this block from
        # the cache alone -- individual draw covariances are not persisted.
        rows = []
        for _ in range(n_random_draws):
            ids = rng.choice(n, size=count, replace=False)
            metrics = score(ids)
            if np.isfinite(metrics["crb_total3d_mm"]):
                rows.append(metrics)
        cell = {
            "clustered": score(clustered(count)),
            "spread": score(spread_pick(count)),
            "diverse": score(diverse(count)),
            "random_draws": len(rows),
        }
        for axis in ("crb_total3d_mm", "crb_range_mm", "crb_transverse_mm"):
            values = [row[axis] for row in rows]
            cell[f"random_{axis}"] = {
                "best": float(np.min(values)) if values else None,
                "p5": float(np.percentile(values, 5)) if values else None,
                "median": float(np.median(values)) if values else None,
                "p95": float(np.percentile(values, 95)) if values else None,
                "worst": float(np.max(values)) if values else None,
            }
        placements[f"N{count}"] = cell

    oracle = score(np.arange(n))
    return placements, oracle


def process_patient(subject, study, ct_folder, seg_folder):
    t0 = time.time()
    ct_dir = DATA_ROOT / subject / study / ct_folder
    seg_dir = DATA_ROOT / subject / study / seg_folder

    ct = load_ct_volume(ct_dir)
    tumor = load_tumor_mask(seg_dir, ct, expect_ct_uid=ct.series_uid)
    if not tumor.any():
        raise ValueError("empty tumor mask")

    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    if not lung.any():
        raise ValueError("empty lung mask")

    spacing_zyx = (
        abs(float(ct.spacing_xyz_mm[2])),
        float(ct.spacing_xyz_mm[1]),
        float(ct.spacing_xyz_mm[0]),
    )
    cage = thoracic_bone_cage(ct.hu, body, lung, spacing_zyx, max_lung_distance_mm=50.0)
    margin = acoustic_margin_mm(
        pml_cells=PML_CELLS, grid_spacing_mm=DX_MM, wavelengths=2.0,
        reference_speed_m_s=1540.0, reference_frequency_hz=70000.0,
    )
    domain = complete_domain_definition(ct, lung, cage, grid_spacing_mm=DX_MM, margin_mm=margin)
    voxels = int(np.prod(domain.isotropic_shape_zyx))
    log(f"{subject}: domain isotropic shape {domain.isotropic_shape_zyx} = {voxels / 1e6:.1f}M voxels")
    if voxels > MAX_DOMAIN_VOXELS:
        raise ValueError(f"domain too large for local RAM ({voxels / 1e6:.1f}M voxels)")

    hu_d = extract_domain(ct.hu, domain, fill_value=-1000.0)
    body_d = extract_domain(body, domain, fill_value=False)
    lung_d = extract_domain(lung, domain, fill_value=False)
    tumor_d = extract_domain(tumor, domain, fill_value=False)
    bone_native = body_d & (hu_d > TISSUE_HU_MAX)

    maps = build_rider_acoustic_maps(hu_d, body_d, lung_d, bone_mask=bone_native, scenario_id="nominal")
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
        pad_spec = [(0, p) for p in pad_after]
        # High-side-only, edge-replicate: target/sensor voxel indices (computed below,
        # well inside the original volume) are unaffected, and the added margin
        # matches the existing boundary value -- no new acoustic interface introduced.
        sound_speed = np.pad(sound_speed, pad_spec, mode="edge")
        density_solver = np.pad(density_solver, pad_spec, mode="edge")
        labels = np.pad(labels, pad_spec, mode="edge")
        alpha = np.pad(alpha, pad_spec, mode="edge")
        body_iso = np.pad(body_iso, pad_spec, mode="edge")
        tumor_iso = np.pad(tumor_iso, pad_spec, mode="edge")
        log(f"{subject}: padded grid {shape0} -> {smooth_shape} for FFT-friendly prime "
            f"factors ({int(np.prod(smooth_shape) - np.prod(shape0)):,} extra voxels, "
            f"+{100 * (np.prod(smooth_shape) / np.prod(shape0) - 1):.1f}%)")

    bone_iso = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)

    if not tumor_iso.any():
        raise ValueError("tumor mask vanished after resampling to the isotropic grid")
    tz, ty, tx = np.where(tumor_iso)
    target_kji = (int(round(tz.mean())), int(round(ty.mean())), int(round(tx.mean())))

    by_, bx = np.where(body_iso[target_kji[0]])
    if by_.size == 0:
        raise ValueError("body mask empty at the tumor's axial slice")
    body_center_ji = (float(by_.mean()), float(bx.mean()))
    beam_dj = target_kji[1] - body_center_ji[0]
    beam_di = target_kji[2] - body_center_ji[1]
    arc_center_deg = float(np.degrees(np.arctan2(beam_dj, beam_di)) % 360.0)
    # Beam axis assumption (explicit, honest limitation): these synthetic multi-patient
    # candidates have no per-patient TOPAS beam sim, so "range" is defined as the axial
    # in-plane direction from the body center toward the tumor -- i.e. the same
    # near-side lateral-entry laterality already used to place the accessible sensor
    # arc (arc_center_deg above), consistent with the real RIDER main case's lateral
    # entry (config/rider_case.yaml: entry_axis=lateral_right). NOT derived from a
    # simulated proton entry point for these patients.
    beam_axis_assumption = (
        "axial in-plane direction from body center to tumor centroid "
        "(matches accessible-arc laterality; no per-patient TOPAS beam sim)"
    )
    beam_norm = float(np.hypot(beam_dj, beam_di))
    u_beam_kji = np.array([0.0, beam_dj / beam_norm, beam_di / beam_norm])

    sensors, dropped = baseline_sensor_surface(
        body_iso, bone_iso, target_kji, arc_center_deg=arc_center_deg,
        arc_deg=150.0, z_half=int(round(45.0 / DX_MM)), pml=PML_CELLS, max_sensors=90,
    )
    if len(sensors) < 20:
        raise ValueError(f"too few candidate sensors on the accessible arc ({len(sensors)})")
    log(f"{subject}: {len(sensors)} candidate sensors, {dropped} rib-shadowed dropped, arc_center={arc_center_deg:.0f} deg")

    sigma_vox = SOURCE_SIGMA_MM / DX_MM
    stencil = {
        "center": target_kji,
        "dz": (target_kji[0] + 1, target_kji[1], target_kji[2]),
        "dy": (target_kji[0], target_kji[1] + 1, target_kji[2]),
        "dxr": (target_kji[0], target_kji[1], target_kji[2] + 1),
    }
    traces = {}
    dt = None
    for name, pos in stencil.items():
        p0 = _gaussian_p0(labels.shape, pos, body_iso, sigma_vox, SOURCE_PEAK_PA)
        result = run_kwave_forward_3d(
            sound_speed, density_solver, p0, sensors, DX_MM / 1000.0,
            pml=PML_CELLS, cfl=CFL, c_reference=C_REFERENCE_M_S,
            attenuation=alpha, attenuation_power=ATTENUATION_POWER, attenuation_mode=None,
            gpu=GPU,
        )
        traces[name] = apply_temporal_pulse(result.traces, result.dt, PULSE_FWHM_S)
        dt = result.dt
        log(f"{subject}: forward[{name}] {result.runtime_s:.1f}s")

    step_mm = DX_MM
    jz = (traces["dz"] - traces["center"]) / step_mm
    jy = (traces["dy"] - traces["center"]) / step_mm
    jx = (traces["dxr"] - traces["center"]) / step_mm
    sigma = ABSOLUTE_NOISE_PA
    sig_rms = np.sqrt(np.mean(traces["center"] ** 2, axis=1))
    snr_db = 20.0 * np.log10(np.maximum(sig_rms, 1e-30) / sigma)

    n = len(sensors)
    coords_lps = np.stack([isotropic_kji_to_lps(s, domain, DX_MM) for s in sensors])

    jacobian_path = OUT_ROOT / f"{subject}_jacobian.npz"
    np.savez_compressed(
        jacobian_path, jz=jz.astype(np.float32), jy=jy.astype(np.float32),
        jx=jx.astype(np.float32), sensors_kji=sensors, target_kji=np.array(target_kji),
        coords_lps=coords_lps, u_beam_kji=u_beam_kji, sigma=np.float64(sigma),
    )
    cache_mb = jacobian_path.stat().st_size / 1e6
    log(f"{subject}: Jacobian cache written ({jz.shape[0]} sensors x {jz.shape[1]} "
        f"samples, 3 axes) -> {jacobian_path.name}, {cache_mb:.1f} MB on disk")
    if cache_mb > 200.0:
        log(f"{subject}: WARNING cache is {cache_mb:.1f} MB -- consider downsampling "
            f"before caching the remaining patients")

    placements, oracle = score_placements(jz, jy, jx, sensors, target_kji, coords_lps, u_beam_kji, sigma)

    return {
        "schema_version": SCHEMA_VERSION,
        "subject": subject,
        "study": study,
        "ct_folder": ct_folder,
        "domain_isotropic_shape_zyx": list(domain.isotropic_shape_zyx),
        "domain_voxels": voxels,
        "target_kji": list(target_kji),
        "arc_center_deg": arc_center_deg,
        "u_beam_kji": u_beam_kji.tolist(),
        "beam_axis_assumption": beam_axis_assumption,
        "n_candidate_sensors": n,
        "rib_shadowed_dropped": int(dropped),
        "snr_db": {
            "median": float(np.median(snr_db)),
            "min": float(np.min(snr_db)),
            "max": float(np.max(snr_db)),
        },
        "oracle": oracle,
        "placements": placements,
        "jacobian_cache_path": str(jacobian_path),
        "jacobian_cache_mb": cache_mb,
        "wall_time_s": time.time() - t0,
        "dt_s": dt,
    }


def load_cached_jacobian(subject, out_root=None):
    path = (out_root or OUT_ROOT) / f"{subject}_jacobian.npz"
    data = np.load(path)
    return {name: data[name] for name in data.files}


def rescore_from_cache(subject, out_root=None, **score_kwargs):
    """Re-run CRB scoring (any heuristic/random-draw/projection change) from the
    cached Jacobian, with NO k-Wave forward solve."""
    cached = load_cached_jacobian(subject, out_root)
    placements, oracle = score_placements(
        cached["jz"], cached["jy"], cached["jx"], cached["sensors_kji"],
        cached["target_kji"], cached["coords_lps"], cached["u_beam_kji"],
        float(cached["sigma"]), **score_kwargs,
    )
    return {"placements": placements, "oracle": oracle}


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log("=== multi-patient placement foundation: starting ===")
    log(f"target patients: {TARGET_N_PATIENTS}; candidate pool: {len(CANDIDATES)}")

    completed = []
    for subject, study, ct_folder, seg_folder in CANDIDATES:
        if len(completed) >= TARGET_N_PATIENTS:
            break
        out_path = OUT_ROOT / f"{subject}.json"
        if out_path.exists():
            cached_result = json.loads(out_path.read_text())
            if cached_result.get("schema_version") != SCHEMA_VERSION:
                log(f"{subject}: reusing cached result -- OLD SCHEMA "
                    f"(schema_version={cached_result.get('schema_version', 'v1 (pre-versioning)')}, "
                    f"expected {SCHEMA_VERSION}). No crb_range_mm/crb_transverse_mm or "
                    f"Jacobian cache for this patient; not recomputed to stay within the "
                    f"local time budget. Downstream code must handle mixed schemas.")
            else:
                log(f"{subject}: already completed, reusing cached result")
            completed.append(cached_result)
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
        p4 = result["placements"]["N4"]
        log(
            f"DONE {subject} ({result['wall_time_s'] / 60.0:.1f} min): "
            f"oracle_range={result['oracle']['crb_range_mm']:.4f}mm  "
            f"N4 clustered_range={p4['clustered']['crb_range_mm']:.4f} "
            f"spread_range={p4['spread']['crb_range_mm']:.4f} "
            f"diverse_range={p4['diverse']['crb_range_mm']:.4f} "
            f"random_range[{p4['random_crb_range_mm']['best']:.4f}-{p4['random_crb_range_mm']['worst']:.4f}]mm"
        )
        (OUT_ROOT / "summary.json").write_text(json.dumps(completed, indent=2))

    log(f"=== ALL DONE: {len(completed)}/{TARGET_N_PATIENTS} patients completed ===")
    (OUT_ROOT / "summary.json").write_text(json.dumps(completed, indent=2))


if __name__ == "__main__":
    main()
