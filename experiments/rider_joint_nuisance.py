"""Deprecated translated-range RIDER nuisance experiment.

The sound-speed forwards remain genuine, but this module's historical range
library spatially shifted one p0. Current range/CRB work must use measured
TOPAS-energy coordinates from ``rider_physical_range_templates.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.rider_path_composition_unblocked import (
    DX_M,
    PML,
    TEMPLATE_SHIFTS,
    _load_context,
    _run_forward,
    _save_forward,
    _shift_source_along_axis,
)
from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    LUNG_PARENCHYMA,
    load_scenario_config,
)
from src.metric.rider_path_composition import (
    dominant_frequency_hz,
    finite_difference_derivative,
    fresnel_weighted_path_composition,
    regress_shift_on_path,
    select_path_groups,
    sensor_path_composition,
    subset_geometry_diagnostics,
    template_match_joint,
    template_match_range,
    waveform_fisher_crb,
)
from src.metric.rider_range_estimators import tof_position_jacobian_2d, track_feature_delays
from src.pipeline.rider_baseline import rib_shadowed_contrast_surface
from src.pipeline.rider_uncertainty import bragg_only_diagnostic_source


PREVIOUS = REPO / "results" / "rider_path_composition_unblocked"
RESULTS = REPO / "results" / "rider_joint_nuisance"
TRACES = RESULTS / "traces"
TEMPLATES = RESULTS / "templates"
JOINT_SHIFTS = np.arange(-2.0, 3.0, 1.0)
COUNTS = (3, 4, 6, 8, 90)
GROUPS = ("low", "high", "mixed")
CORRELATION_GATE = 0.95
SCENARIOS = ("nominal", "bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high")
MAP_VERSION = "support_corrected"


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _scenario_values(context, parameter):
    config = load_scenario_config()
    if parameter == "bone":
        scenarios = ("nominal", "bone_c_3000", "bone_c_3170")
        values = np.array([
            config["scenarios"][scenario]["bone_reference_speed_m_s"]
            for scenario in scenarios
        ], dtype=float)
        return scenarios, values, "bone_reference_speed_m_s"
    scenarios = ("lung_c_low", "nominal", "lung_c_high")
    lung = context["labels"] == LUNG_PARENCHYMA
    values = np.array([
        np.median(context["maps"][scenario][lung]) for scenario in scenarios
    ], dtype=float)
    order = np.argsort(values)
    return tuple(scenarios[index] for index in order), values[order], "median_lung_speed_m_s"


def _support_corrected_maps(context):
    original = context["maps"]
    nominal = original["nominal"]
    bone = (
        (context["labels"] == BONE_TRABECULAR)
        | (context["labels"] == BONE_CORTICAL)
    )
    lung = context["labels"] == LUNG_PARENCHYMA
    corrected = {"nominal": nominal}
    audit = {}
    for scenario in SCENARIOS[1:]:
        support = bone if scenario.startswith("bone") else lung
        original_changed = np.abs(original[scenario] - nominal) > 1e-6
        corrected_map = nominal.copy()
        corrected_map[support] = original[scenario][support]
        corrected_changed = np.abs(corrected_map - nominal) > 1e-6
        corrected[scenario] = corrected_map
        audit[scenario] = {
            "original_changed_voxels": int(np.count_nonzero(original_changed)),
            "original_changed_outside_intended_label": int(np.count_nonzero(
                original_changed & ~support
            )),
            "corrected_changed_voxels": int(np.count_nonzero(corrected_changed)),
            "corrected_changed_outside_intended_label": int(np.count_nonzero(
                corrected_changed & ~support
            )),
        }
    context["maps"] = corrected
    context["c_reference"] = max(float(value.max()) for value in corrected.values())
    return audit


def _bragg_trace_path(sensor_set, scenario):
    return TRACES / f"bragg_{MAP_VERSION}_{sensor_set}_{scenario}.npz"


def ensure_bragg_traces(context, sensors, sensor_set, force=False):
    bragg, _ = bragg_only_diagnostic_source(context["p0"], context["entry"], context["target"])
    for scenario in SCENARIOS:
        destination = _bragg_trace_path(sensor_set, scenario)
        if destination.exists() and not force:
            continue
        if sensor_set == "clinical" and scenario == "nominal":
            source = PREVIOUS / "traces" / f"bragg_{scenario}.npz"
            if source.exists() and not force:
                saved = np.load(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    destination,
                    traces=saved["traces"],
                    dt=float(saved["dt"]),
                    sensors=sensors,
                )
                continue
        print(f"Wave-zone Bragg forward: {sensor_set} {scenario}")
        forward = _run_forward(context, context["maps"][scenario], bragg, sensors=sensors)
        _save_forward(destination, forward, sensors)
    return bragg


def _regression_summary(predictor, shifts):
    result = regress_shift_on_path(predictor, shifts)
    return {
        "slope_us_per_mm": result["slope_s_per_mm"] * 1e6,
        "intercept_us": result["intercept_s"] * 1e6,
        "r_squared": result["r_squared"],
        "residual_rms_us": result["residual_rms_s"] * 1e6,
    }


def run_wave_zone(context, sensors, sensor_set, force=False):
    ensure_bragg_traces(context, sensors, sensor_set, force=force)
    saved = {
        scenario: np.load(_bragg_trace_path(sensor_set, scenario)) for scenario in SCENARIOS
    }
    nominal = saved["nominal"]["traces"]
    dt = float(saved["nominal"]["dt"])
    frequency = dominant_frequency_hz(nominal, dt)
    straight = sensor_path_composition(
        context["labels"], context["ground_truth"], sensors, DX_M * 1e3
    )
    fresnel = fresnel_weighted_path_composition(
        context["labels"], context["ground_truth"], sensors, DX_M * 1e3, frequency
    )
    scenario_results = {}
    delays = {}
    correlations = {}
    for scenario in SCENARIOS:
        traces = saved[scenario]["traces"]
        if np.array_equal(traces, nominal):
            delays[scenario] = np.zeros(len(sensors))
            correlations[scenario] = np.ones(len(sensors))
        else:
            delays[scenario], correlations[scenario] = track_feature_delays(
                nominal, traces, dt, max_shift_s=12e-6
            )
        tissue = "bone" if scenario.startswith("bone") else (
            "lung" if scenario.startswith("lung") else None
        )
        if tissue is None:
            scenario_results[scenario] = {
                "median_waveform_correlation": 1.0,
                "timing_integrity_pass": True,
            }
            continue
        ray_key = f"L_{tissue}_mm"
        fresnel_key = f"L_{tissue}_eff_mm"
        median_correlation = float(np.median(correlations[scenario]))
        scenario_results[scenario] = {
            "tissue": tissue,
            "median_waveform_correlation": median_correlation,
            "timing_integrity_threshold": CORRELATION_GATE,
            "timing_integrity_pass": median_correlation >= CORRELATION_GATE,
            "ray_regression": _regression_summary(straight[ray_key], delays[scenario]),
            "fresnel_regression": _regression_summary(fresnel[fresnel_key], delays[scenario]),
            "shift_min_us": float(delays[scenario].min() * 1e6),
            "shift_max_us": float(delays[scenario].max() * 1e6),
        }

    bone_mask = (
        (context["labels"] == BONE_TRABECULAR)
        | (context["labels"] == BONE_CORTICAL)
    )
    map_audit = {}
    for scenario in ("bone_c_3000", "bone_c_3170"):
        changed = np.abs(context["maps"][scenario] - context["maps"]["nominal"]) > 1e-6
        map_audit[scenario] = {
            "changed_voxels": int(np.count_nonzero(changed)),
            "changed_outside_bone_mask": int(np.count_nonzero(changed & ~bone_mask)),
        }
    zero_ray = straight["L_bone_mm"] == 0
    result = {
        "sensor_set": sensor_set,
        "n_sensors": int(len(sensors)),
        "dominant_frequency_hz": frequency,
        "soft_tissue_wavelength_mm": 1540.0e3 / frequency,
        "fresnel_radius_median_mm": float(np.median(fresnel["fresnel_radius_max_mm"])),
        "fresnel_radius_max_mm": float(fresnel["fresnel_radius_max_mm"].max()),
        "path_summary": {
            "straight_bone_mm": [float(straight["L_bone_mm"].min()),
                                  float(np.median(straight["L_bone_mm"])),
                                  float(straight["L_bone_mm"].max())],
            "straight_lung_mm": [float(straight["L_lung_mm"].min()),
                                  float(np.median(straight["L_lung_mm"])),
                                  float(straight["L_lung_mm"].max())],
            "fresnel_bone_eff_mm": [float(fresnel["L_bone_eff_mm"].min()),
                                     float(np.median(fresnel["L_bone_eff_mm"])),
                                     float(fresnel["L_bone_eff_mm"].max())],
            "fresnel_lung_eff_mm": [float(fresnel["L_lung_eff_mm"].min()),
                                     float(np.median(fresnel["L_lung_eff_mm"])),
                                     float(fresnel["L_lung_eff_mm"].max())],
        },
        "zero_straight_bone_path": {
            "n_sensors": int(np.count_nonzero(zero_ray)),
            "with_bone_voxels_in_fresnel_zone": int(np.count_nonzero(
                zero_ray & (fresnel["bone_voxels_in_fresnel_zone"] > 0)
            )),
            "bone_voxel_count_median": float(np.median(
                fresnel["bone_voxels_in_fresnel_zone"][zero_ray]
            )),
            "bone_voxel_count_max": int(
                fresnel["bone_voxels_in_fresnel_zone"][zero_ray].max(initial=0)
            ),
        },
        "bone_map_audit": map_audit,
        "scenarios": scenario_results,
    }
    _write_wave_zone_csv(sensor_set, sensors, straight, fresnel, delays, correlations)
    _write_json(RESULTS / f"wave_zone_{sensor_set}.json", result)
    _plot_wave_zone(sensor_set, scenario_results)
    return result, straight, fresnel


def _write_wave_zone_csv(sensor_set, sensors, straight, fresnel, delays, correlations):
    rows = []
    for sensor_id, sensor in enumerate(sensors):
        row = {"sensor_id": sensor_id, "k": int(sensor[0]), "j": int(sensor[1]), "i": int(sensor[2])}
        row.update({key: float(value[sensor_id]) for key, value in straight.items()})
        row.update({key: float(value[sensor_id]) for key, value in fresnel.items()})
        for scenario in SCENARIOS:
            row[f"shift_us_{scenario}"] = float(delays[scenario][sensor_id] * 1e6)
            row[f"correlation_{scenario}"] = float(correlations[scenario][sensor_id])
        rows.append(row)
    path = RESULTS / f"wave_zone_{sensor_set}_per_sensor.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_wave_zone(sensor_set, scenario_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = ("bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high")
    ray = [scenario_results[name]["ray_regression"]["r_squared"] for name in scenarios]
    fresnel = [scenario_results[name]["fresnel_regression"]["r_squared"] for name in scenarios]
    x = np.arange(len(scenarios))
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.bar(x - 0.18, ray, 0.36, label="straight ray")
    axis.bar(x + 0.18, fresnel, 0.36, label="Fresnel weighted")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(x, scenarios, rotation=25, ha="right")
    axis.set_ylabel("regression R2")
    axis.set_title(f"{sensor_set}: path model comparison")
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / f"wave_zone_r2_{sensor_set}.png", dpi=160)
    plt.close(fig)


def _scenario_template_path(sensor_set, scenario):
    return TEMPLATES / f"{MAP_VERSION}_{sensor_set}_{scenario}.npz"


def ensure_scenario_templates(context, sensors, sensor_set, scenario, force=False):
    path = _scenario_template_path(sensor_set, scenario)
    if path.exists() and not force:
        saved = np.load(path)
        if np.array_equal(saved["shifts_vox"], JOINT_SHIFTS):
            return saved["traces"], float(saved["dt"])
    if sensor_set == "clinical" and scenario == "nominal" and not force:
        previous = np.load(PREVIOUS / "full_source_template_library.npz")
        indices = [int(np.flatnonzero(previous["shifts_vox"] == value)[0]) for value in JOINT_SHIFTS]
        traces = previous["traces"][indices]
        TEMPLATES.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, traces=traces, shifts_vox=JOINT_SHIFTS,
            dt=float(previous["dt"]), sensors=sensors,
        )
        return traces, float(previous["dt"])

    traces = []
    dt = None
    for shift_vox in JOINT_SHIFTS:
        print(f"Joint template: {sensor_set} {scenario} dR={shift_vox:+.0f} vox")
        source = _shift_source_along_axis(context["p0"], context["axis"], shift_vox)
        forward = _run_forward(context, context["maps"][scenario], source, sensors=sensors)
        traces.append(forward.traces.astype(np.float32))
        dt = forward.dt
    traces = np.stack(traces)
    TEMPLATES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, traces=traces, shifts_vox=JOINT_SHIFTS, dt=dt, sensors=sensors)
    return traces, float(dt)


def ensure_joint_library(context, sensors, sensor_set, parameter, force=False):
    scenarios, values, value_name = _scenario_values(context, parameter)
    grids = []
    dt = None
    for scenario in scenarios:
        traces, scenario_dt = ensure_scenario_templates(
            context, sensors, sensor_set, scenario, force=force
        )
        grids.append(traces)
        dt = scenario_dt
    return {
        "parameter": parameter,
        "value_name": value_name,
        "scenarios": scenarios,
        "values": values,
        "traces": np.stack(grids),
        "dt": float(dt),
    }


def _parameter_path(parameter, paths):
    return paths["L_bone_mm"] if parameter == "bone" else paths["L_lung_mm"]


def _joint_subset_result(context, sensors, position_jacobian, library, predictor,
                         true_scenario, true_value):
    scenario_index = library["scenarios"].index(true_scenario)
    zero_index = int(np.flatnonzero(JOINT_SHIFTS == 0)[0])
    observed = library["traces"][scenario_index, zero_index]
    nominal_index = library["scenarios"].index("nominal")
    result = {}
    for count in COUNTS:
        groups = select_path_groups(predictor, count)
        count_result = {}
        for name, sensor_ids in groups.items():
            joint = template_match_joint(
                observed, library["traces"], JOINT_SHIFTS, library["values"],
                sensor_indices=sensor_ids,
            )
            frozen = template_match_range(
                observed, library["traces"][nominal_index], JOINT_SHIFTS,
                sensor_indices=sensor_ids,
            )
            geometry = subset_geometry_diagnostics(
                sensors[sensor_ids], context["target"], position_jacobian[sensor_ids]
            )
            count_result[name] = {
                "sensor_ids": sensor_ids,
                "path_min_mm": float(predictor[sensor_ids].min()),
                "path_max_mm": float(predictor[sensor_ids].max()),
                "path_spread_mm": float(np.ptp(predictor[sensor_ids])),
                "joint_range_shift_vox": joint["estimated_shift_vox"],
                "joint_range_bias_mm": abs(joint["estimated_shift_vox"]) * DX_M * 1e3,
                "recovered_nuisance": joint["estimated_nuisance"],
                "true_nuisance": true_value,
                "nuisance_error": abs(joint["estimated_nuisance"] - true_value),
                "frozen_range_shift_vox": frozen["estimated_shift_vox"],
                "frozen_range_bias_mm": abs(frozen["estimated_shift_vox"]) * DX_M * 1e3,
                **geometry,
            }
        count_result["prediction"] = {
            "mixed_beats_high_range": (
                count_result["mixed"]["joint_range_bias_mm"]
                <= count_result["high"]["joint_range_bias_mm"] + 1e-12
            ),
            "mixed_recovers_nuisance_at_least_as_well_as_high": (
                count_result["mixed"]["nuisance_error"]
                <= count_result["high"]["nuisance_error"] + 1e-12
            ),
            "high_worse_conditioned_than_low": (
                count_result["high"]["position_jacobian_condition_number"]
                > count_result["low"]["position_jacobian_condition_number"]
            ),
        }
        result[str(count)] = count_result
    return result


def run_joint_estimation(context, sensors, sensor_set, paths, force=False):
    position_jacobian, _ = tof_position_jacobian_2d(
        context["maps"]["nominal"], sensors, context["target"], context["entry"], DX_M
    )
    output = {
        "sensor_set": sensor_set,
        "counts": COUNTS,
        "groups": GROUPS,
        "parameter_count": 3,
        "count_interpretation": (
            "For a timing-only 2D position plus one nuisance model, N=3 is exactly "
            "determined and N=4 is the first redundant count. The waveform estimator "
            "uses many samples per sensor, so this counting argument is descriptive, "
            "not its algebraic rank."
        ),
        "grouping": (
            "straight-line tissue length retained for comparison with the prior Part C groups; "
            "Fresnel-zone content is reported separately in the wave-zone analysis"
        ),
        "parameters": {},
        "combined_bone_lung": {
            "run": False,
            "reason": (
                "The pairwise grids already require five map branches per sensor set; "
                "a 3x3x5 combined grid would add 45 full 3D forwards per sensor set "
                "without an independently validated combined-map scenario."
            ),
        },
    }
    libraries = {}
    for parameter in ("bone", "lung"):
        library = ensure_joint_library(context, sensors, sensor_set, parameter, force=force)
        libraries[parameter] = library
        parameter_result = {
            "value_name": library["value_name"],
            "template_values": library["values"],
            "scenarios": {},
        }
        true_scenarios = (
            ("bone_c_3000", "bone_c_3170")
            if parameter == "bone" else ("lung_c_low", "lung_c_high")
        )
        predictor = _parameter_path(parameter, paths)
        for scenario in true_scenarios:
            scenario_index = library["scenarios"].index(scenario)
            true_value = float(library["values"][scenario_index])
            parameter_result["scenarios"][scenario] = _joint_subset_result(
                context, sensors, position_jacobian, library, predictor, scenario, true_value
            )
        output["parameters"][parameter] = parameter_result
    _write_json(RESULTS / f"joint_estimation_{sensor_set}.json", output)
    _plot_joint_estimation(sensor_set, output)
    return output, libraries, position_jacobian


def _plot_joint_estimation(sensor_set, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, parameter in zip(axes, ("bone", "lung")):
        scenario = list(output["parameters"][parameter]["scenarios"])[-1]
        values = output["parameters"][parameter]["scenarios"][scenario]
        for group in GROUPS:
            frozen = [values[str(count)][group]["frozen_range_bias_mm"] for count in COUNTS]
            joint = [values[str(count)][group]["joint_range_bias_mm"] for count in COUNTS]
            axis.plot(COUNTS, frozen, "--", alpha=0.45)
            axis.plot(COUNTS, joint, "o-", label=f"{group} joint")
        axis.set_xscale("log")
        axis.set_xticks(COUNTS, [str(value) for value in COUNTS])
        axis.set_xlabel("sensor count")
        axis.set_title(f"{parameter}: {scenario}")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("range bias (mm)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"joint_range_bias_{sensor_set}.png", dpi=160)
    plt.close(fig)


def _crb_derivatives(library):
    if "range_coordinates_mm" not in library:
        raise RuntimeError(
            "refusing synthetic shifted-range CRB: the library must provide "
            "measured physical TOPAS range_coordinates_mm; use "
            "experiments/rider_physical_range_templates.py"
        )
    center_scenario = "bone_c_3000" if library["parameter"] == "bone" else "nominal"
    center_index = library["scenarios"].index(center_scenario)
    range_coordinates = np.asarray(library["range_coordinates_mm"], dtype=float)
    zero_index = int(np.argmin(np.abs(range_coordinates)))
    range_derivative = finite_difference_derivative(
        library["traces"][center_index], range_coordinates, at=0.0
    )
    nuisance_derivative = finite_difference_derivative(
        library["traces"][:, zero_index], library["values"],
        at=library["values"][center_index],
    )
    return {
        "center_scenario": center_scenario,
        "center_index": center_index,
        "center_value": float(library["values"][center_index]),
        "signal": library["traces"][center_index, zero_index],
        "range_derivative_per_mm": range_derivative,
        "nuisance_derivative": nuisance_derivative,
    }


def _monte_carlo_joint(library, derivatives, sensor_ids, snr_db, repetitions, rng):
    signal = derivatives["signal"]
    signal_rms = float(np.sqrt(np.mean(signal[sensor_ids] ** 2)))
    noise_std = signal_rms / (10.0 ** (float(snr_db) / 20.0))
    estimates_mm = []
    nuisance_estimates = []
    for _ in range(int(repetitions)):
        observed = signal.copy()
        observed[sensor_ids] += rng.normal(0.0, noise_std, observed[sensor_ids].shape)
        estimate = template_match_joint(
            observed, library["traces"], JOINT_SHIFTS, library["values"],
            sensor_indices=sensor_ids,
        )
        estimates_mm.append(estimate["estimated_shift_vox"] * DX_M * 1e3)
        nuisance_estimates.append(estimate["estimated_nuisance"])
    crb = waveform_fisher_crb(
        derivatives["range_derivative_per_mm"], derivatives["nuisance_derivative"],
        noise_std, library["dt"], sensor_indices=sensor_ids,
    )
    empirical_variance = float(np.var(estimates_mm, ddof=1))
    predicted_variance = float(crb["marginal_c_variance_mm2"])
    ratio = empirical_variance / predicted_variance if np.isfinite(predicted_variance) else 0.0
    return {
        "snr_db": float(snr_db),
        "repetitions": int(repetitions),
        "noise_std_pa": noise_std,
        "empirical_range_mean_mm": float(np.mean(estimates_mm)),
        "empirical_range_variance_mm2": empirical_variance,
        "crb_marginal_range_variance_mm2": predicted_variance,
        "empirical_to_crb_ratio": ratio,
        "tracks_within_factor_two": 0.5 <= ratio <= 2.0,
        "empirical_nuisance_mean": float(np.mean(nuisance_estimates)),
        "empirical_nuisance_std": float(np.std(nuisance_estimates, ddof=1)),
    }


def run_crb(context, sensors, paths, libraries, position_jacobian):
    output = {
        "sensor_set": "clinical",
        "reference_snr_db": 30.0,
        "fim_definition": (
            "waveform derivative integral; independent sample noise is represented by "
            "sigma_density_squared = sigma_sample_squared * dt"
        ),
        "parameters": {},
    }
    rng = np.random.default_rng(20260714)
    for parameter, library in libraries.items():
        derivatives = _crb_derivatives(library)
        predictor = _parameter_path(parameter, paths)
        parameter_result = {
            "center_scenario": derivatives["center_scenario"],
            "center_nuisance_value": derivatives["center_value"],
            "subsets": {},
            "monte_carlo": {},
        }
        selected_groups = {}
        for count in COUNTS:
            groups = select_path_groups(predictor, count)
            count_result = {}
            for name, sensor_ids in groups.items():
                signal_rms = float(np.sqrt(np.mean(derivatives["signal"][sensor_ids] ** 2)))
                noise_std = signal_rms / (10.0 ** (30.0 / 20.0))
                crb = waveform_fisher_crb(
                    derivatives["range_derivative_per_mm"],
                    derivatives["nuisance_derivative"],
                    noise_std, library["dt"], sensor_indices=sensor_ids,
                )
                geometry = subset_geometry_diagnostics(
                    sensors[sensor_ids], context["target"], position_jacobian[sensor_ids]
                )
                count_result[name] = {
                    "sensor_ids": sensor_ids,
                    "noise_std_pa": noise_std,
                    **crb,
                    **geometry,
                }
                if count == 4 or (count == 90 and name == "mixed"):
                    selected_groups[f"N{count}_{name}"] = sensor_ids
            parameter_result["subsets"][str(count)] = count_result

        for group_name, sensor_ids in selected_groups.items():
            parameter_result["monte_carlo"][group_name] = [
                _monte_carlo_joint(
                    library, derivatives, sensor_ids, snr_db,
                    repetitions=80, rng=rng,
                )
                for snr_db in (20.0, 30.0, 40.0)
            ]
        parameter_result["monte_carlo_validation_pass"] = all(
            row["tracks_within_factor_two"]
            for rows in parameter_result["monte_carlo"].values()
            for row in rows
        )
        output["parameters"][parameter] = parameter_result
    _write_json(RESULTS / "waveform_crb_clinical.json", output)
    _plot_crb(output)
    return output


def _plot_crb(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, parameter in zip(axes, ("bone", "lung")):
        subsets = output["parameters"][parameter]["subsets"]
        for group in GROUPS:
            fixed = [subsets[str(count)][group]["fixed_c_std_mm"] for count in COUNTS]
            marginal = [subsets[str(count)][group]["marginal_c_std_mm"] for count in COUNTS]
            axis.plot(COUNTS, fixed, "--", alpha=0.4)
            axis.plot(COUNTS, marginal, "o-", label=f"{group} marginalized")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(COUNTS, [str(value) for value in COUNTS])
        axis.set_xlabel("sensor count")
        axis.set_title(parameter)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("range standard-deviation bound (mm)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "waveform_crb_clinical.png", dpi=160)
    plt.close(fig)


def _load_wave_paths(sensor_set):
    rows = np.genfromtxt(
        RESULTS / f"wave_zone_{sensor_set}_per_sensor.csv", delimiter=",", names=True
    )
    return {
        "L_bone_mm": rows["L_bone_mm"],
        "L_lung_mm": rows["L_lung_mm"],
        "L_bone_eff_mm": rows["L_bone_eff_mm"],
        "L_lung_eff_mm": rows["L_lung_eff_mm"],
    }


def _contrast_sensors(context):
    bone = (
        (context["labels"] == BONE_TRABECULAR)
        | (context["labels"] == BONE_CORTICAL)
    )
    sensors = rib_shadowed_contrast_surface(
        context["body"], bone, tuple(context["target"]), z_half=36,
        pml=PML, max_sensors=90,
    )
    if len(sensors) != 90:
        raise RuntimeError(f"expected 90 rib-shadowed contrast sensors, found {len(sensors)}")
    return sensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("wave", "joint", "crb", "all"), default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    context = _load_context()
    map_support_audit = _support_corrected_maps(context)
    clinical = context["sensors"]
    contrast = _contrast_sensors(context)

    if args.stage in ("wave", "all"):
        clinical_wave, clinical_straight, clinical_fresnel = run_wave_zone(
            context, clinical, "clinical", force=args.force
        )
        contrast_wave, contrast_straight, contrast_fresnel = run_wave_zone(
            context, contrast, "rib_shadowed_contrast", force=args.force
        )
        clinical_paths = {**clinical_straight, **clinical_fresnel}
        contrast_paths = {**contrast_straight, **contrast_fresnel}
    else:
        clinical_wave = json.loads((RESULTS / "wave_zone_clinical.json").read_text())
        contrast_wave = json.loads((RESULTS / "wave_zone_rib_shadowed_contrast.json").read_text())
        clinical_paths = _load_wave_paths("clinical")
        contrast_paths = _load_wave_paths("rib_shadowed_contrast")

    if args.stage in ("joint", "crb", "all"):
        clinical_joint, clinical_libraries, clinical_jacobian = run_joint_estimation(
            context, clinical, "clinical", clinical_paths, force=args.force
        )
        contrast_joint, _, _ = run_joint_estimation(
            context, contrast, "rib_shadowed_contrast", contrast_paths, force=args.force
        )
    else:
        clinical_joint = contrast_joint = None
        clinical_libraries = clinical_jacobian = None

    crb = None
    if args.stage in ("crb", "all"):
        crb = run_crb(
            context, clinical, clinical_paths, clinical_libraries, clinical_jacobian
        )

    summary = {
        "clinical_integrity": {
            scenario: clinical_wave["scenarios"][scenario]["timing_integrity_pass"]
            for scenario in ("bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high")
        },
        "contrast_integrity": {
            scenario: contrast_wave["scenarios"][scenario]["timing_integrity_pass"]
            for scenario in ("bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high")
        },
        "joint_estimation_run": clinical_joint is not None,
        "crb_run": crb is not None,
        "combined_bone_lung_run": False,
        "sensor_optimization_run": False,
        "map_support_audit": map_support_audit,
    }
    _write_json(RESULTS / "run_summary.json", summary)
    print(f"Completed RIDER joint-nuisance stage: {args.stage}")


if __name__ == "__main__":
    main()
