"""Unblocked RIDER path-composition and full-source model-template study."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.ndimage import shift as ndimage_shift


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    LUNG_PARENCHYMA,
    load_scenario_config,
)
from src.metric.rider_path_composition import (
    nuisance_design_diagnostics,
    project_shift_onto_position_subspace,
    regress_shift_on_path,
    select_path_groups,
    sensor_path_composition,
    sensor_slowness_shift,
    template_match_range,
)
from src.metric.rider_range_estimators import (
    estimate_axis_local_peak,
    masked_argmax,
    refine_peak_3d,
    tof_position_jacobian_2d,
    track_feature_delays,
)
from src.pipeline.rider_baseline import beam_axis_distal_roi_3d
from src.pipeline.rider_uncertainty import (
    bragg_only_diagnostic_source,
    fibonacci_shell_sensors,
    forward_result_from_input_traces,
    run_kwave_forward_3d,
    run_kwave_time_reversal_3d,
)
from src.recon.time_reversal import refocus_search_region


BASELINE = REPO / "scratchpad" / "rider_maincase" / "baseline_527944e"
UNCERTAINTY = REPO / "results" / "rider_uncertainty"
RESULTS = REPO / "results" / "rider_path_composition_unblocked"
TRACES = RESULTS / "traces"
DX_M = 1.25e-3
PML = 10
SCENARIOS = ("nominal", "bone_c_2400", "bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high")
PERTURBED_BONE = ("bone_c_3000", "bone_c_3170")
TEMPLATE_SHIFTS = np.arange(-3.0, 5.0, 1.0)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _point_metrics(point_kji, truth_kji, entry_kji, target_kji):
    point = np.asarray(point_kji, dtype=float)
    truth = np.asarray(truth_kji, dtype=float)
    axis = np.asarray(target_kji, dtype=float) - np.asarray(entry_kji, dtype=float)
    axis /= np.linalg.norm(axis)
    delta_mm = (point - truth) * (DX_M * 1e3)
    signed = float(np.dot(delta_mm, axis))
    return {
        "kji": point,
        "beam_axis_error_mm": abs(signed),
        "signed_beam_axis_error_mm": signed,
        "euclidean_error_mm": float(np.linalg.norm(delta_mm)),
    }


def _load_context():
    fixed = np.load(UNCERTAINTY / "rider_fixed_inputs.npz")
    legacy = np.load(BASELINE / "rider_baseline_arrays.npz")
    metrics = json.loads((BASELINE / "rider_baseline_metrics.json").read_text())["phaseF"]
    maps = {
        scenario: np.load(UNCERTAINTY / "maps" / f"{scenario}.npz")["sound_speed"]
        for scenario in SCENARIOS
    }
    entry = np.asarray(metrics["planned_entry_kji"], dtype=float)
    target = np.asarray(metrics["planned_target_kji"], dtype=float)
    axis = target - entry
    axis /= np.linalg.norm(axis)
    prior_results = json.loads((UNCERTAINTY / "uncertainty_results.json").read_text())
    return {
        "p0": fixed["p0"],
        "density": fixed["density_solver"],
        "body": fixed["body_mask"],
        "labels": fixed["material_labels"],
        "sensors": legacy["sensors"],
        "entry": entry,
        "target": target,
        "ground_truth": np.asarray(metrics["gt_kji"], dtype=float),
        "axis": axis,
        "maps": maps,
        "c_reference": max(float(value.max()) for value in maps.values()),
        "t_end_s": float(prior_results["common_t_end_us"]) * 1e-6,
    }


def _trace_path(kind, scenario):
    return TRACES / f"{kind}_{scenario}.npz"


def _run_forward(context, sound_speed, source, sensors=None):
    return run_kwave_forward_3d(
        sound_speed,
        context["density"],
        source,
        context["sensors"] if sensors is None else sensors,
        DX_M,
        pml=PML,
        c_reference=context["c_reference"],
        t_end_s=context["t_end_s"],
    )


def _save_forward(path, forward, sensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, traces=forward.traces.astype(np.float32), dt=forward.dt, sensors=sensors)


def ensure_bragg_traces(context, force=False):
    bragg, _ = bragg_only_diagnostic_source(context["p0"], context["entry"], context["target"])
    nominal_path = _trace_path("bragg", "nominal")
    for scenario in SCENARIOS:
        path = _trace_path("bragg", scenario)
        if path.exists() and not force:
            continue
        if scenario == "bone_c_2400" and nominal_path.exists():
            shutil.copyfile(nominal_path, path)
            continue
        print(f"Part A forward: {scenario}")
        forward = _run_forward(context, context["maps"][scenario], bragg)
        _save_forward(path, forward, context["sensors"])
    return bragg


def _r_squared_against_prediction(measured, predicted):
    measured = np.asarray(measured, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total = float(np.sum((measured - measured.mean()) ** 2))
    residual = measured - predicted
    return {
        "r_squared": 1.0 - float(np.sum(residual ** 2)) / total if total > 0 else 1.0,
        "residual_rms_s": float(np.sqrt(np.mean(residual ** 2))),
        "residuals_s": residual,
    }


def run_part_a(context, force=False):
    ensure_bragg_traces(context, force=force)
    path = sensor_path_composition(
        context["labels"], context["ground_truth"], context["sensors"], DX_M * 1e3
    )
    position_jacobian, _ = tof_position_jacobian_2d(
        context["maps"]["nominal"], context["sensors"], context["target"],
        context["entry"], DX_M,
    )
    traces = {scenario: np.load(_trace_path("bragg", scenario)) for scenario in SCENARIOS}
    nominal = traces["nominal"]["traces"]
    dt = float(traces["nominal"]["dt"])
    delays = {}
    correlations = {}
    predictions = {}
    for scenario in SCENARIOS:
        scenario_traces = traces[scenario]["traces"]
        if np.array_equal(nominal, scenario_traces):
            delays[scenario] = np.zeros(len(nominal), dtype=float)
            correlations[scenario] = np.ones(len(nominal), dtype=float)
        else:
            delays[scenario], correlations[scenario] = track_feature_delays(
                nominal, scenario_traces, dt, max_shift_s=12e-6
            )
        predictions[scenario] = sensor_slowness_shift(
            context["maps"]["nominal"], context["maps"][scenario],
            context["ground_truth"], context["sensors"], DX_M,
        )

    config = load_scenario_config()
    labels = context["labels"]
    result = {
        "source": "Bragg-only diagnostic source",
        "n_sensors": int(len(context["sensors"])),
        "path_summary_mm": {
            key: {
                "minimum": float(value.min()),
                "median": float(np.median(value)),
                "maximum": float(value.max()),
                "nonzero_sensors": int(np.count_nonzero(value)),
            }
            for key, value in path.items()
        },
        "scenarios": {},
    }
    for scenario in SCENARIOS:
        if scenario.startswith("bone"):
            path_key = "L_bone_mm"
            nominal_reference = float(config["scenarios"]["nominal"]["bone_reference_speed_m_s"])
            varied_reference = float(config["scenarios"][scenario]["bone_reference_speed_m_s"])
        elif scenario.startswith("lung"):
            path_key = "L_lung_mm"
            lung = labels == LUNG_PARENCHYMA
            nominal_reference = float(np.median(context["maps"]["nominal"][lung]))
            varied_reference = float(np.median(context["maps"][scenario][lung]))
        else:
            path_key = "L_bone_mm"
            nominal_reference = varied_reference = float(
                config["scenarios"]["nominal"]["bone_reference_speed_m_s"]
            )
        regression = regress_shift_on_path(path[path_key], delays[scenario])
        analytic_slope = 1000.0 * (1.0 / varied_reference - 1.0 / nominal_reference)
        prediction_fit = _r_squared_against_prediction(delays[scenario], predictions[scenario])
        projection = project_shift_onto_position_subspace(delays[scenario], position_jacobian)
        result["scenarios"][scenario] = {
            "path_variable": path_key,
            "measured_slope_us_per_mm": regression["slope_s_per_mm"] * 1e6,
            "measured_intercept_us": regression["intercept_s"] * 1e6,
            "measured_r_squared": regression["r_squared"],
            "regression_residual_rms_us": regression["residual_rms_s"] * 1e6,
            "analytic_reference_slope_us_per_mm": analytic_slope,
            "straight_path_integral_r_squared": prediction_fit["r_squared"],
            "straight_path_integral_residual_rms_us": prediction_fit["residual_rms_s"] * 1e6,
            "position_subspace_inside_norm_us": projection["inside_norm_s"] * 1e6,
            "position_subspace_orthogonal_norm_us": projection["orthogonal_norm_s"] * 1e6,
            "position_subspace_inside_fraction": projection["inside_fraction"],
            "position_subspace_orthogonal_fraction": projection["orthogonal_fraction"],
            "angle_to_position_subspace_deg": projection["angle_to_position_subspace_deg"],
            "median_waveform_correlation": float(np.median(correlations[scenario])),
            "delta_tof_us": delays[scenario] * 1e6,
            "analytic_path_integral_us": predictions[scenario] * 1e6,
            "regression_residuals_us": regression["residuals_s"] * 1e6,
        }

    nominal_amplitude = np.max(np.abs(nominal), axis=1)
    early_rms = np.sqrt(np.mean(nominal[:, : max(8, nominal.shape[1] // 10)] ** 2, axis=1))
    numerical_snr = 20.0 * np.log10(nominal_amplitude / np.maximum(early_rms, 1e-30))
    rows = []
    for sensor_id, sensor in enumerate(context["sensors"]):
        row = {
            "sensor_id": sensor_id,
            "k": int(sensor[0]),
            "j": int(sensor[1]),
            "i": int(sensor[2]),
            **{key: float(value[sensor_id]) for key, value in path.items()},
            "nominal_peak_amplitude_pa": float(nominal_amplitude[sensor_id]),
            "nominal_numerical_snr_db": float(numerical_snr[sensor_id]),
        }
        for scenario in SCENARIOS:
            row[f"delta_tof_us_{scenario}"] = float(delays[scenario][sensor_id] * 1e6)
            row[f"waveform_correlation_{scenario}"] = float(correlations[scenario][sensor_id])
            row[f"analytic_shift_us_{scenario}"] = float(predictions[scenario][sensor_id] * 1e6)
        rows.append(row)
    csv_path = RESULTS / "per_sensor_path_and_tof.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(RESULTS / "part_a_results.json", result)
    _plot_part_a(result, path, delays)
    return result, path, delays, position_jacobian


def _shift_source_along_axis(source, axis_kji, shift_vox):
    return ndimage_shift(
        np.asarray(source, dtype=float),
        np.asarray(axis_kji, dtype=float) * float(shift_vox),
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ).astype(np.float32)


def ensure_template_library(context, force=False):
    path = RESULTS / "full_source_template_library.npz"
    if path.exists() and not force:
        saved = np.load(path)
        if np.array_equal(saved["shifts_vox"], TEMPLATE_SHIFTS):
            return saved["traces"], float(saved["dt"])
    templates = []
    dt = None
    for shift_vox in TEMPLATE_SHIFTS:
        print(f"Part B nominal template: dR={shift_vox:+.0f} vox")
        source = _shift_source_along_axis(context["p0"], context["axis"], shift_vox)
        forward = _run_forward(context, context["maps"]["nominal"], source)
        templates.append(forward.traces.astype(np.float32))
        dt = forward.dt
    traces = np.stack(templates)
    np.savez_compressed(path, traces=traces, shifts_vox=TEMPLATE_SHIFTS, dt=dt, sensors=context["sensors"])
    return traces, float(dt)


def run_part_b(context, force=False):
    templates, dt = ensure_template_library(context, force=force)
    nominal_index = int(np.flatnonzero(TEMPLATE_SHIFTS == 0)[0])
    shifted_index = int(np.flatnonzero(TEMPLATE_SHIFTS == 2)[0])
    nominal = template_match_range(templates[nominal_index], templates, TEMPLATE_SHIFTS)
    shifted = template_match_range(templates[shifted_index], templates, TEMPLATE_SHIFTS)
    nominal_point = context["target"] + context["axis"] * nominal["estimated_shift_vox"]
    nominal_metrics = _point_metrics(
        nominal_point, context["ground_truth"], context["entry"], context["target"]
    )
    recovery_fraction = shifted["estimated_shift_vox"] / 2.0
    result = {
        "estimator": "joint full-waveform least-squares template matching with one global amplitude scale",
        "template_shifts_vox": TEMPLATE_SHIFTS,
        "nominal": {
            **nominal_metrics,
            "estimated_shift_vox": nominal["estimated_shift_vox"],
            "best_template_shift_vox": nominal["best_template_shift_vox"],
        },
        "known_plus_2_voxel": {
            "estimated_shift_vox": shifted["estimated_shift_vox"],
            "recovery_fraction": recovery_fraction,
            "recovery_percent": recovery_fraction * 100.0,
            "best_template_shift_vox": shifted["best_template_shift_vox"],
        },
        "gates": {
            "known_shift_minimum_recovery_fraction": 0.95,
            "known_shift_pass": recovery_fraction >= 0.95,
            "nominal_error_limit_mm": 1.5,
            "nominal_pass": nominal_metrics["beam_axis_error_mm"] <= 1.5,
        },
    }
    result["pass"] = result["gates"]["known_shift_pass"] and result["gates"]["nominal_pass"]
    _write_json(RESULTS / "part_b_results.json", result)
    return result, templates, dt


def ensure_mismatch_traces(context, force=False):
    result = {}
    for scenario in PERTURBED_BONE:
        path = _trace_path("full", scenario)
        if not path.exists() or force:
            print(f"Part C mismatch forward: {scenario}")
            forward = _run_forward(context, context["maps"][scenario], context["p0"])
            _save_forward(path, forward, context["sensors"])
        result[scenario] = np.load(path)["traces"]
    return result


def run_part_c_subsets(context, path_lengths, position_jacobian, templates, force=False):
    observed = ensure_mismatch_traces(context, force=force)
    counts = (3, 4, 6, 8, 90)
    output = {"scenarios": {}, "counts": counts, "groups": ("low", "high", "mixed")}
    for scenario in PERTURBED_BONE:
        scenario_result = {}
        for count in counts:
            groups = select_path_groups(path_lengths["L_bone_mm"], count)
            group_result = {}
            for name, sensor_ids in groups.items():
                estimate = template_match_range(
                    observed[scenario], templates, TEMPLATE_SHIFTS, sensor_indices=sensor_ids
                )
                point = context["target"] + context["axis"] * estimate["estimated_shift_vox"]
                nuisance = nuisance_design_diagnostics(
                    position_jacobian[sensor_ids], path_lengths["L_bone_mm"][sensor_ids]
                )
                group_result[name] = {
                    **_point_metrics(point, context["ground_truth"], context["entry"], context["target"]),
                    "estimated_shift_vox": estimate["estimated_shift_vox"],
                    "map_mismatch_bias_mm": abs(estimate["estimated_shift_vox"]) * DX_M * 1e3,
                    "best_template_shift_vox": estimate["best_template_shift_vox"],
                    "sensor_ids": sensor_ids,
                    "bone_path_min_mm": float(path_lengths["L_bone_mm"][sensor_ids].min()),
                    "bone_path_max_mm": float(path_lengths["L_bone_mm"][sensor_ids].max()),
                    "bone_path_spread_mm": float(np.ptp(path_lengths["L_bone_mm"][sensor_ids])),
                    "nuisance_rank": nuisance["rank"],
                    "nuisance_unknowns": nuisance["unknowns"],
                    "nuisance_residual_dof": nuisance["residual_degrees_of_freedom"],
                    "nuisance_condition_number": nuisance["condition_number_column_normalized"],
                    "bone_signature_angle_deg": nuisance["bone_signature_angle_deg"],
                }
            biases = [value["map_mismatch_bias_mm"] for value in group_result.values()]
            group_result["summary"] = {
                "mismatch_bias_spread_mm": float(max(biases) - min(biases)),
                "low_degrades_less_than_high": (
                    group_result["low"]["map_mismatch_bias_mm"]
                    <= group_result["high"]["map_mismatch_bias_mm"]
                ),
                "mixed_has_largest_separability_angle": (
                    group_result["mixed"]["bone_signature_angle_deg"]
                    >= max(
                        group_result["low"]["bone_signature_angle_deg"],
                        group_result["high"]["bone_signature_angle_deg"],
                    )
                ),
            }
            scenario_result[str(count)] = group_result
        small_to_large = [
            scenario_result[str(count)]["summary"]["mismatch_bias_spread_mm"]
            for count in counts
        ]
        scenario_result["cross_count_summary"] = {
            "mismatch_bias_spread_by_count_mm": dict(
                zip((str(value) for value in counts), small_to_large)
            ),
            "gap_grows_as_count_shrinks": all(
                small_to_large[index] >= small_to_large[index + 1] - 1e-9
                for index in range(len(small_to_large) - 1)
            ),
            "n3_exactly_determined_by_group": {
                name: scenario_result["3"][name]["nuisance_rank"] == 3
                and scenario_result["3"][name]["nuisance_residual_dof"] == 0
                for name in ("low", "high", "mixed")
            },
            "n4_first_redundant_by_group": {
                name: scenario_result["4"][name]["nuisance_rank"] == 3
                and scenario_result["4"][name]["nuisance_residual_dof"] == 1
                for name in ("low", "high", "mixed")
            },
        }
        output["scenarios"][scenario] = scenario_result
    _write_json(RESULTS / "part_c_subset_results.json", output)
    _plot_subset_results(output)
    return output


def _distal_refined_peak(field, source_shape, entry, target, search):
    distal = beam_axis_distal_roi_3d(
        source_shape, entry, target, half_width_vox=8, start_frac=0.75, end_frac=1.15
    )
    allowed = distal & search
    discrete = masked_argmax(field, allowed)
    return refine_peak_3d(field, discrete, allowed)


def run_ideal_shell_control(context, force=False):
    bragg, _ = bragg_only_diagnostic_source(context["p0"], context["entry"], context["target"])
    chest_saved = np.load(_trace_path("bragg", "nominal"))
    chest_forward = forward_result_from_input_traces(
        chest_saved["traces"], context["sensors"], context["p0"].shape,
        float(chest_saved["dt"]), cfl_reference_m_s=context["c_reference"],
    )
    chest_recon = run_kwave_time_reversal_3d(
        chest_forward, context["maps"]["nominal"], context["density"], DX_M, pml=PML
    )
    source_peak = np.array(np.unravel_index(int(np.argmax(bragg)), bragg.shape))
    shell = fibonacci_shell_sensors(source_peak, bragg.shape, n=300, radius_vox=28, pml=PML)
    shell_path = RESULTS / "traces" / "bragg_nominal_ideal_shell.npz"
    if not shell_path.exists() or force:
        shell_forward = _run_forward(context, context["maps"]["nominal"], bragg, sensors=shell)
        _save_forward(shell_path, shell_forward, shell)
    shell_saved = np.load(shell_path)
    shell_forward = forward_result_from_input_traces(
        shell_saved["traces"], shell, bragg.shape, float(shell_saved["dt"]),
        cfl_reference_m_s=context["c_reference"],
    )
    shell_recon = run_kwave_time_reversal_3d(
        shell_forward, context["maps"]["nominal"], context["density"], DX_M, pml=PML
    )
    chest_search = refocus_search_region(
        bragg.shape, context["sensors"], pml_size=PML, sensor_exclusion_cells=3,
        body_mask=context["body"],
    )
    shell_search = refocus_search_region(
        bragg.shape, shell, pml_size=PML, sensor_exclusion_cells=3, body_mask=None
    )
    source_search = np.ones(bragg.shape, dtype=bool)
    source_point = _distal_refined_peak(
        bragg, bragg.shape, context["entry"], context["target"], source_search
    )
    chest_point = _distal_refined_peak(
        chest_recon.field, bragg.shape, context["entry"], context["target"], chest_search
    )
    shell_point = _distal_refined_peak(
        shell_recon.field, bragg.shape, context["entry"], context["target"], shell_search
    )
    result = {
        "comparison": "same Bragg-only source, nominal maps, distal 3D quadratic estimator",
        "sampled_p0_peak": {
            "kji": source_point,
            "versus_topas": _point_metrics(
                source_point, context["ground_truth"], context["entry"], context["target"]
            ),
        },
        "chest_wall": {
            "n_sensors": int(len(context["sensors"])),
            "versus_topas": _point_metrics(
                chest_point, context["ground_truth"], context["entry"], context["target"]
            ),
            "versus_sampled_p0": _point_metrics(
                chest_point, source_point, context["entry"], context["target"]
            ),
        },
        "ideal_shell": {
            "n_sensors": int(len(shell)),
            "versus_topas": _point_metrics(
                shell_point, context["ground_truth"], context["entry"], context["target"]
            ),
            "versus_sampled_p0": _point_metrics(
                shell_point, source_point, context["entry"], context["target"]
            ),
        },
    }
    result["explanation"] = (
        "The earlier anomaly compared different sources and estimators. This matched control uses "
        "the sampled p0 peak as the machinery reference and TOPAS as a separate physical reference."
    )
    _write_json(RESULTS / "ideal_shell_control.json", result)
    return result


def _plot_part_a(result, paths, delays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = ("bone_c_2400", "bone_c_3000", "bone_c_3170")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    x = paths["L_bone_mm"]
    line_x = np.linspace(0.0, max(float(x.max()), 1e-6), 100)
    for axis, scenario in zip(axes, scenarios):
        values = result["scenarios"][scenario]
        axis.scatter(x, delays[scenario] * 1e6, s=18, alpha=0.75, label="full-wave shift")
        axis.plot(
            line_x,
            values["analytic_reference_slope_us_per_mm"] * line_x,
            color="black",
            linestyle="--",
            label="straight-ray reference",
        )
        axis.set_title(scenario)
        axis.set_xlabel("bone path length (mm)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("waveform delay relative to nominal (us)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "dtof_vs_bone_path.png", dpi=160)
    plt.close(fig)


def _plot_subset_results(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = [3, 4, 6, 8, 90]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, scenario in zip(axes, PERTURBED_BONE):
        for group in ("low", "high", "mixed"):
            values = [
                output["scenarios"][scenario][str(count)][group]["map_mismatch_bias_mm"]
                for count in counts
            ]
            axis.plot(counts, values, "o-", label=group)
        axis.set_xscale("log")
        axis.set_xticks(counts, [str(value) for value in counts])
        axis.set_xlabel("sensor count")
        axis.set_title(scenario)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("map-mismatch range bias (mm)")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "subset_localization_errors.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    context = _load_context()
    part_a, paths, _, position_jacobian = run_part_a(context, force=args.force)
    part_b, templates, _ = run_part_b(context, force=args.force)
    summary = {"part_a": "complete", "part_b_pass": part_b["pass"]}
    if not part_b["pass"]:
        summary.update({"stopped_after": "Part B", "part_c_run": False})
        _write_json(RESULTS / "run_summary.json", summary)
        print("STOP: Part B hard gate failed; Part C was not run.")
        return
    part_c = run_part_c_subsets(context, paths, position_jacobian, templates, force=args.force)
    shell = run_ideal_shell_control(context, force=args.force)
    summary.update({
        "part_c_run": True,
        "subset_scenarios": list(part_c["scenarios"]),
        "ideal_shell_control": shell,
    })
    _write_json(RESULTS / "run_summary.json", summary)
    print("Completed Parts A-C; Part B gates passed.")


if __name__ == "__main__":
    main()
