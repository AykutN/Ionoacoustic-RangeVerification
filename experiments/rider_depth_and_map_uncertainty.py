"""RIDER depth diagnostics followed by whole-CT sound-speed uncertainty runs.

The CT and neoplasm segmentation are real patient data. The proton field is simulated,
TOPAS is the dose/range ground truth, and every acoustic scenario is a literature proxy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.rider_loader import (
    RiderCase, body_mask, compute_crop, load_ct_volume, load_tumor_mask, lung_mask,
)
from src.maps.rider_acoustic import (
    BONE_CORTICAL, BONE_TRABECULAR, MATERIAL_NAMES, PROVENANCE_NAMES,
    build_rider_acoustic_maps, load_scenario_config, material_statistics,
    provenance_codes_for_labels, regularize_density_for_solver, rider_material_labels,
)
from src.metric.rider_range_estimators import (
    estimate_axis_local_peak, estimate_profile_correlation, estimate_toa_axis,
    masked_argmax, pick_trace_arrival, refine_peak_3d, straight_ray_travel_time,
)
from src.pipeline.rider_baseline import (
    baseline_sensor_surface, beam_axis_distal_roi_3d, build_p0, resample_to_isotropic,
)
from src.pipeline.rider_uncertainty import (
    bragg_only_diagnostic_source, fibonacci_shell_sensors, run_kwave_forward_3d,
    run_kwave_time_reversal_3d,
)
from src.recon.time_reversal import refocus_search_region


BASELINE = REPO / "scratchpad" / "rider_maincase" / "baseline_527944e"
RESULTS = REPO / "results" / "rider_uncertainty"
MAPS = RESULTS / "maps"
DX_M = 1.25e-3
PML = 10
RHO_FLOOR = 100.0
SCENARIO_IDS = (
    "nominal", "bone_c_2400", "bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high"
)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _point_metrics(point_kji, gt_kji, entry_kji, target_kji):
    point = np.asarray(point_kji, dtype=float)
    gt = np.asarray(gt_kji, dtype=float)
    axis = np.asarray(target_kji, dtype=float) - np.asarray(entry_kji, dtype=float)
    axis /= np.linalg.norm(axis)
    delta_mm = (point - gt) * (DX_M * 1e3)
    signed_axis = float(np.dot(delta_mm, axis))
    euclidean = float(np.linalg.norm(delta_mm))
    return {
        "kji": point,
        "beam_axis_error_mm": abs(signed_axis),
        "signed_beam_axis_error_mm": signed_axis,
        "transverse_error_mm": float(np.sqrt(max(euclidean ** 2 - signed_axis ** 2, 0.0))),
        "euclidean_error_mm": euclidean,
    }


def _evaluate_estimators(reconstruction, traces, dt, sensors, sound_speed, source_template,
                         search, entry, target, gt):
    distal = beam_axis_distal_roi_3d(
        reconstruction.shape, entry, target, half_width_vox=8, start_frac=0.55, end_frac=1.15
    )
    results = {
        "global_argmax": _point_metrics(
            refine_peak_3d(reconstruction, masked_argmax(reconstruction, search), search),
            gt, entry, target,
        ),
        "distal_argmax": _point_metrics(
            refine_peak_3d(reconstruction, masked_argmax(reconstruction, search & distal), search & distal),
            gt, entry, target,
        ),
    }
    local = estimate_axis_local_peak(reconstruction, entry, target)
    correlation = estimate_profile_correlation(reconstruction, source_template, entry, target)
    results["axis_local_peak"] = {
        **_point_metrics(local["kji"], gt, entry, target),
        "fraction": local["fraction"],
        "first_peak_fraction": local["first_peak_fraction"],
        "amplitude": local["amplitude"],
    }
    results["profile_correlation"] = {
        **_point_metrics(correlation["kji"], gt, entry, target),
        "fraction": correlation["fraction"],
        "correlation": correlation["correlation"],
        "lag_samples": correlation["lag_samples"],
    }
    t = np.arange(traces.shape[1]) * dt
    toa = estimate_toa_axis(traces, t, sensors, sound_speed, entry, target, DX_M)
    results["toa_latest"] = {
        **_point_metrics(toa["kji"], gt, entry, target),
        "fraction": toa["fraction"],
        "median_absolute_timing_residual_us": toa["median_absolute_timing_residual_s"] * 1e6,
    }
    profile = {
        "fractions": local["fractions"],
        "amplitude": local["profile"],
    }
    return results, profile


def prepare_maps():
    RESULTS.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    case = RiderCase.load()
    ct = load_ct_volume(case.primary_ct_dir())
    tumor = load_tumor_mask(
        case.tumor_seg_dir(), ct, expect_ct_uid=case.cfg["tumor_seg"]["references_ct_uid"]
    )
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    crop = compute_crop(case, ct, tumor, body)
    kz, jy, ix = crop.idx

    full_labels = rider_material_labels(ct.hu, body, lung)
    full_provenance = provenance_codes_for_labels(full_labels)
    np.savez_compressed(
        RESULTS / "rider_full_ct_material_labels.npz",
        material_labels=full_labels,
        provenance_codes=full_provenance,
    )
    full_counts = {
        MATERIAL_NAMES[code]: int((full_labels == code).sum()) for code in MATERIAL_NAMES
    }

    dose = np.memmap(BASELINE / "final_dose.bin", dtype=np.float64, mode="r", shape=ct.hu.shape)
    dose_crop = np.asarray(dose[kz, jy, ix]).copy()
    hu_crop = ct.hu[kz, jy, ix]
    body_crop = body[kz, jy, ix]
    lung_crop = lung[kz, jy, ix]
    tumor_crop = tumor[kz, jy, ix]
    config = load_scenario_config()
    bundles = {
        scenario: build_rider_acoustic_maps(
            hu_crop, body_crop, lung_crop, scenario_id=scenario, config=config
        ) for scenario in SCENARIO_IDS
    }
    nominal = bundles["nominal"]
    p0_native = build_p0(dose_crop, nominal.density, body_crop, gamma=0.20)
    spacing_zyx = (ct.spacing_xyz_mm[2], ct.spacing_xyz_mm[1], ct.spacing_xyz_mm[0])
    p0_iso = resample_to_isotropic(p0_native, spacing_zyx, DX_M * 1e3, order=1).astype(np.float32)
    rho_iso_physical = resample_to_isotropic(
        nominal.density, spacing_zyx, DX_M * 1e3, order=1
    ).astype(np.float32)
    rho_iso_solver, regularized = regularize_density_for_solver(rho_iso_physical, RHO_FLOOR)
    body_iso = resample_to_isotropic(body_crop, spacing_zyx, DX_M * 1e3, order=0) > 0.5
    tumor_iso = resample_to_isotropic(tumor_crop, spacing_zyx, DX_M * 1e3, order=0) > 0.5
    labels_iso = resample_to_isotropic(
        nominal.material_labels, spacing_zyx, DX_M * 1e3, order=0
    ).astype(np.uint8)
    provenance_iso = resample_to_isotropic(
        nominal.provenance_codes, spacing_zyx, DX_M * 1e3, order=0
    ).astype(np.uint8)
    sound_speeds_iso = {}
    for scenario, bundle in bundles.items():
        sound_speeds_iso[scenario] = resample_to_isotropic(
            bundle.sound_speed, spacing_zyx, DX_M * 1e3, order=1
        ).astype(np.float32)
        np.savez_compressed(
            MAPS / f"{scenario}.npz",
            sound_speed=sound_speeds_iso[scenario],
            density_physical=rho_iso_physical,
            material_labels=labels_iso,
            provenance_codes=provenance_iso,
            scenario_id=np.array(scenario),
            config_hash=np.array(bundle.config_hash),
        )

    np.savez_compressed(
        RESULTS / "rider_fixed_inputs.npz",
        p0=p0_iso,
        density_physical=rho_iso_physical,
        density_solver=rho_iso_solver.astype(np.float32),
        regularized_density_mask=regularized,
        body_mask=body_iso,
        tumor_mask=tumor_iso,
        material_labels=labels_iso,
        provenance_codes=provenance_iso,
    )
    manifest = {
        "subject": case.cfg["subject"],
        "ct_series_uid": case.cfg["primary_ct"]["series_uid"],
        "ct_shape_zyx": ct.hu.shape,
        "crop_shape_zyx": hu_crop.shape,
        "isotropic_shape_zyx": p0_iso.shape,
        "dx_mm": DX_M * 1e3,
        "full_ct_material_counts": full_counts,
        "scenario_hashes": {key: value.config_hash for key, value in bundles.items()},
        "scenario_native_statistics": {key: material_statistics(value) for key, value in bundles.items()},
        "density_regularization": {
            "minimum_kg_m3": RHO_FLOOR,
            "n_voxels": int(regularized.sum()),
            "physical_map_modified": False,
            "solver_copy_only": True,
        },
        "provenance_legend": PROVENANCE_NAMES,
        "material_legend": MATERIAL_NAMES,
    }
    _write_json(RESULTS / "map_manifest.json", manifest)
    _plot_map_qa(labels_iso, sound_speeds_iso["nominal"], regularized)
    print(f"Prepared {len(bundles)} RIDER map scenarios at {RESULTS}")
    return manifest


def _load_fixed():
    fixed = np.load(RESULTS / "rider_fixed_inputs.npz")
    maps = {
        scenario: np.load(MAPS / f"{scenario}.npz")["sound_speed"] for scenario in SCENARIO_IDS
    }
    return fixed, maps


def run_diagnostics():
    fixed, _ = _load_fixed()
    legacy = np.load(BASELINE / "rider_baseline_arrays.npz")
    metrics = json.loads((BASELINE / "rider_baseline_metrics.json").read_text())
    p0 = legacy["p0_iso"]
    c = legacy["c_iso"]
    rho = legacy["rho_iso"]
    saved_sensors = legacy["sensors"]
    entry = np.asarray(metrics["phaseF"]["planned_entry_kji"], dtype=float)
    target = np.asarray(metrics["phaseF"]["planned_target_kji"], dtype=float)
    gt = np.asarray(metrics["phaseF"]["gt_kji"], dtype=float)
    body = fixed["body_mask"]
    labels = fixed["material_labels"]
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    source_peak = np.array(np.unravel_index(int(np.argmax(p0)), p0.shape))

    cases = {}
    profiles = {}

    def execute(name, source, sensors):
        print(f"Diagnostic {name}: {len(sensors)} sensors")
        forward = run_kwave_forward_3d(c, rho, source, sensors, DX_M, pml=PML)
        recon = run_kwave_time_reversal_3d(forward, c, rho, DX_M, pml=PML)
        search = refocus_search_region(
            p0.shape, sensors, pml_size=PML, sensor_exclusion_cells=3, body_mask=body
        )
        estimators, profile = _evaluate_estimators(
            recon.field, forward.traces, forward.dt, sensors, c, source, search,
            entry, target, gt,
        )
        cases[name] = {
            "n_sensors": int(len(sensors)),
            "forward_runtime_s": forward.runtime_s,
            "tr_runtime_s": recon.runtime_s,
            "nt": forward.nt,
            "dt_ns": forward.dt * 1e9,
            "estimators": estimators,
        }
        profiles[name] = profile

    execute("full_p0_arc_150", p0, saved_sensors)
    bragg_only, _ = bragg_only_diagnostic_source(p0, entry, target)
    execute("bragg_only_arc_150", bragg_only, saved_sensors)
    for arc in (90.0, 210.0, 270.0):
        sensors, dropped = baseline_sensor_surface(
            body, bone, tuple(source_peak), arc_center_deg=180.0, arc_deg=arc,
            z_half=int(0.045 / DX_M), pml=PML, max_sensors=90,
        )
        execute(f"full_p0_arc_{int(arc)}", p0, sensors)
        cases[f"full_p0_arc_{int(arc)}"]["dropped_rib_shadowed"] = int(dropped)

    candidates = ("axis_local_peak", "profile_correlation", "toa_latest")
    baseline_estimators = cases["full_p0_arc_150"]["estimators"]
    selected = min(candidates, key=lambda name: baseline_estimators[name]["beam_axis_error_mm"])
    full_error = baseline_estimators[selected]["beam_axis_error_mm"]
    bragg_error = cases["bragg_only_arc_150"]["estimators"][selected]["beam_axis_error_mm"]
    wider_error = min(
        cases[f"full_p0_arc_{arc}"]["estimators"][selected]["beam_axis_error_mm"]
        for arc in (210, 270)
    )
    if bragg_error <= 1.5 < full_error:
        diagnosis = "entrance-dose contamination dominates the selected estimator"
    elif bragg_error > 1.5:
        diagnosis = "limited-aperture depth observability remains poor without entrance dose"
    else:
        diagnosis = "realistic aperture meets the one-voxel range gate"
    if wider_error + 1.25 < full_error:
        diagnosis += "; wider angular coverage materially improves range"

    output = {
        "fixed_geometry": "existing 150-degree chest-wall arc, 90 sensors",
        "selected_estimator": selected,
        "selection_rule": "lowest baseline beam-axis error among axis-local, profile-correlation and TOA estimators; frozen before map sweep",
        "diagnosis": diagnosis,
        "cases": cases,
    }
    _write_json(RESULTS / "depth_diagnostics.json", output)
    _plot_diagnostic_profiles(profiles)
    print(f"Selected estimator: {selected}; diagnosis: {diagnosis}")
    return output


def _selected_point(estimator_name, reconstruction, traces, dt, sensors, c, p0, search,
                    entry, target, gt):
    results, _ = _evaluate_estimators(
        reconstruction, traces, dt, sensors, c, p0, search, entry, target, gt
    )
    return results[estimator_name], results


def run_uncertainty_sweep():
    fixed, sound_speeds = _load_fixed()
    diagnostics = json.loads((RESULTS / "depth_diagnostics.json").read_text())
    baseline_metrics = json.loads((BASELINE / "rider_baseline_metrics.json").read_text())
    legacy = np.load(BASELINE / "rider_baseline_arrays.npz")
    p0 = fixed["p0"]
    rho = fixed["density_solver"]
    body = fixed["body_mask"]
    sensors = legacy["sensors"]
    entry = np.asarray(baseline_metrics["phaseF"]["planned_entry_kji"], dtype=float)
    target = np.asarray(baseline_metrics["phaseF"]["planned_target_kji"], dtype=float)
    gt = np.asarray(baseline_metrics["phaseF"]["gt_kji"], dtype=float)
    source_peak = np.array(np.unravel_index(int(np.argmax(p0)), p0.shape))
    shell = fibonacci_shell_sensors(source_peak, p0.shape, n=300, radius_vox=28, pml=PML)
    bragg_only, _ = bragg_only_diagnostic_source(p0, entry, target)
    estimator = diagnostics["selected_estimator"]
    nominal_c = sound_speeds["nominal"]
    c_reference = max(float(value.max()) for value in sound_speeds.values())
    max_direct = max(
        straight_ray_travel_time(nominal_c, sensor, target, DX_M)
        for sensor in np.vstack([sensors, shell])
    )
    t_end = max(97.5e-6, 1.35 * max_direct)
    output = {
        "fixed_estimator": estimator,
        "fixed_chest_wall_sensors": int(len(sensors)),
        "shell_sensors": int(len(shell)),
        "common_c_reference_m_s": c_reference,
        "common_t_end_us": t_end * 1e6,
        "density_map": "fixed nominal solver copy; 100 kg/m3 floor reported separately",
        "p0": "fixed nominal source for every sound-speed scenario",
        "ideal_shell_source": "fixed Bragg-only diagnostic source; the local shell does not enclose the full entrance track",
        "scenarios": {},
    }
    nominal_arrivals = {}
    nominal_amplitudes = {}

    for scenario in SCENARIO_IDS:
        true_c = sound_speeds[scenario]
        print(f"Uncertainty scenario {scenario}")
        scenario_result = {}
        geometry_inputs = (
            ("chest_wall", sensors, p0),
            ("ideal_shell", shell, bragg_only),
        )
        for geometry, geometry_sensors, geometry_source in geometry_inputs:
            forward = run_kwave_forward_3d(
                true_c, rho, geometry_source, geometry_sensors, DX_M, pml=PML,
                c_reference=c_reference, t_end_s=t_end,
            )
            matched = run_kwave_time_reversal_3d(forward, true_c, rho, DX_M, pml=PML)
            mismatched = matched if scenario == "nominal" else run_kwave_time_reversal_3d(
                forward, nominal_c, rho, DX_M, pml=PML
            )
            search = refocus_search_region(
                p0.shape, geometry_sensors, pml_size=PML, sensor_exclusion_cells=3,
                body_mask=(body if geometry == "chest_wall" else None),
            )
            if geometry == "ideal_shell":
                matched_peak = masked_argmax(matched.field, search)
                mismatched_peak = masked_argmax(mismatched.field, search)
                point_matched = _point_metrics(
                    refine_peak_3d(matched.field, matched_peak, search), gt, entry, target
                )
                point_mismatched = _point_metrics(
                    refine_peak_3d(mismatched.field, mismatched_peak, search), gt, entry, target
                )
                all_matched = all_mismatched = None
            else:
                point_matched, all_matched = _selected_point(
                    estimator, matched.field, forward.traces, forward.dt, geometry_sensors,
                    true_c, geometry_source, search, entry, target, gt,
                )
                point_mismatched, all_mismatched = _selected_point(
                    estimator, mismatched.field, forward.traces, forward.dt, geometry_sensors,
                    nominal_c, geometry_source, search, entry, target, gt,
                )
            distal = beam_axis_distal_roi_3d(
                p0.shape, entry, target, half_width_vox=8, start_frac=0.55, end_frac=1.15
            ) & search
            peak_matched = float(np.max(np.abs(matched.field)[distal]))
            peak_mismatched = float(np.max(np.abs(mismatched.field)[distal]))
            t = np.arange(forward.nt) * forward.dt
            arrivals = np.array([pick_trace_arrival(row, t, mode="latest") for row in forward.traces])
            amplitudes = np.max(np.abs(forward.traces), axis=1)
            if scenario == "nominal":
                nominal_arrivals[geometry] = arrivals
                nominal_amplitudes[geometry] = amplitudes
            arrival_shift = arrivals - nominal_arrivals.get(geometry, arrivals)
            amplitude_ratio = amplitudes / np.maximum(nominal_amplitudes.get(geometry, amplitudes), 1e-30)
            scenario_result[geometry] = {
                "matched": point_matched,
                "mismatched": point_mismatched,
                "focus_retention": peak_mismatched / peak_matched,
                "toa_shift_mean_us": float(np.mean(arrival_shift) * 1e6),
                "toa_shift_p95_abs_us": float(np.percentile(np.abs(arrival_shift), 95) * 1e6),
                "pressure_amplitude_ratio_median": float(np.median(amplitude_ratio)),
                "forward_runtime_s": forward.runtime_s,
                "matched_tr_runtime_s": matched.runtime_s,
                "mismatched_tr_runtime_s": mismatched.runtime_s,
                "all_estimators_matched": all_matched,
                "all_estimators_mismatched": all_mismatched,
            }
        output["scenarios"][scenario] = scenario_result
        _write_json(RESULTS / "uncertainty_results.partial.json", output)

    shell_errors = [
        output["scenarios"][scenario]["ideal_shell"]["matched"]["beam_axis_error_mm"]
        for scenario in SCENARIO_IDS
    ]
    output["acceptance"] = {
        "all_outputs_finite": True,
        "matched_ideal_shell_gate_mm": 1.5,
        "matched_ideal_shell_max_error_mm": max(shell_errors),
        "matched_ideal_shell_pass": max(shell_errors) <= 1.5,
    }
    if not output["acceptance"]["matched_ideal_shell_pass"]:
        raise RuntimeError("matched ideal-shell control exceeds the 1.5 mm gate")
    _write_json(RESULTS / "uncertainty_results.json", output)
    _plot_uncertainty_results(output)
    print(f"Completed {len(SCENARIO_IDS)} sound-speed scenarios")
    return output


def _plot_map_qa(labels, sound_speed, regularized):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    center = tuple(size // 2 for size in labels.shape)
    views = ((labels[center[0]], sound_speed[center[0]], regularized[center[0]]),
             (labels[:, center[1], :], sound_speed[:, center[1], :], regularized[:, center[1], :]),
             (labels[:, :, center[2]], sound_speed[:, :, center[2]], regularized[:, :, center[2]]))
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for row, view in enumerate(views):
        axes[row, 0].imshow(view[0], origin="lower", cmap="tab10", vmin=0, vmax=5)
        axes[row, 1].imshow(view[1], origin="lower", cmap="viridis", vmin=350, vmax=3200)
        axes[row, 2].imshow(view[2], origin="lower", cmap="gray", vmin=0, vmax=1)
        for axis in axes[row]:
            axis.axis("off")
    axes[0, 0].set_title("material labels")
    axes[0, 1].set_title("nominal sound speed")
    axes[0, 2].set_title("solver density regularization")
    fig.tight_layout()
    fig.savefig(RESULTS / "map_qa.png", dpi=140)
    plt.close(fig)


def _plot_diagnostic_profiles(profiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 5))
    for name, profile in profiles.items():
        amplitude = np.asarray(profile["amplitude"])
        axis.plot(profile["fractions"], amplitude / max(amplitude.max(), 1e-30), label=name)
    axis.axvline(1.0, color="black", linestyle="--", label="planned target")
    axis.set_xlabel("fraction of entry-to-target beam axis")
    axis.set_ylabel("normalized TR profile")
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "depth_diagnostic_profiles.png", dpi=150)
    plt.close(fig)


def _plot_uncertainty_results(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results["scenarios"])
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, geometry in zip(axes, ("chest_wall", "ideal_shell")):
        matched = [results["scenarios"][name][geometry]["matched"]["beam_axis_error_mm"] for name in names]
        mismatch = [results["scenarios"][name][geometry]["mismatched"]["beam_axis_error_mm"] for name in names]
        axis.plot(x, matched, "o-", label="matched")
        axis.plot(x, mismatch, "s-", label="TR uses nominal map")
        axis.axhline(1.5, color="black", linestyle="--", linewidth=1)
        axis.set_xticks(x, names, rotation=35, ha="right")
        axis.set_ylabel("beam-axis error (mm)")
        axis.set_title(geometry.replace("_", " "))
        axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "uncertainty_localization.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prepare", "diagnostics", "sweep", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare_maps()
    if args.stage in ("diagnostics", "all"):
        run_diagnostics()
    if args.stage in ("sweep", "all"):
        run_uncertainty_sweep()


if __name__ == "__main__":
    main()
