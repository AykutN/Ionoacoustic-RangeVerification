"""Validate continuous local joint range and acoustic-nuisance estimation."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.rider_joint_nuisance import (
    COUNTS,
    DX_M,
    JOINT_SHIFTS,
    _crb_derivatives,
    _load_context,
    _load_wave_paths,
    _run_forward,
    _save_forward,
    _shift_source_along_axis,
    _support_corrected_maps,
    ensure_joint_library,
)
from src.metric.rider_path_composition import (
    estimate_continuous_joint,
    estimate_linearized_joint,
    interpolate_joint_waveform,
    select_path_groups,
    waveform_fisher_crb,
)


RESULTS = REPO / "results" / "rider_continuous_joint"
TRACES = RESULTS / "traces"
TRUE_VALUES = {"bone": 3085.0, "lung": 588.0}
TRUE_RANGE_SHIFTS_VOX = (0.0, 2.0)
SNR_VALUES_DB = (20.0, 30.0, 40.0)
MONTE_CARLO_REPETITIONS = 80
RANGE_STEP_MM = DX_M * 1e3
MAX_BIAS_FRACTION_OF_STEP = 0.25
MIN_KNOWN_SHIFT_RECOVERY = 0.90


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _interpolate_true_map(context, library, true_value):
    values = np.asarray(library["values"], dtype=float)
    if not values.min() < true_value < values.max() or np.any(values == true_value):
        raise ValueError("true nuisance value must lie strictly between template nodes")
    upper = int(np.searchsorted(values, true_value))
    lower = upper - 1
    fraction = float((true_value - values[lower]) / (values[upper] - values[lower]))
    lower_map = context["maps"][library["scenarios"][lower]]
    upper_map = context["maps"][library["scenarios"][upper]]
    sound_speed = lower_map + fraction * (upper_map - lower_map)
    return sound_speed, {
        "lower_scenario": library["scenarios"][lower],
        "upper_scenario": library["scenarios"][upper],
        "lower_value": float(values[lower]),
        "upper_value": float(values[upper]),
        "interpolation_fraction": fraction,
    }


def _trace_path(parameter, true_value, shift_vox):
    value = str(true_value).replace(".", "p")
    shift = str(shift_vox).replace(".", "p")
    return TRACES / f"{parameter}_c_{value}_range_{shift}_vox.npz"


def _ensure_offgrid_traces(context, sound_speed, parameter, true_value, sensors):
    saved = {}
    for shift_vox in TRUE_RANGE_SHIFTS_VOX:
        path = _trace_path(parameter, true_value, shift_vox)
        if not path.exists():
            print(f"Off-grid forward: {parameter} c={true_value:g}, dR={shift_vox:+g} vox")
            source = _shift_source_along_axis(context["p0"], context["axis"], shift_vox)
            forward = _run_forward(context, sound_speed, source, sensors=sensors)
            _save_forward(path, forward, sensors)
        saved[shift_vox] = np.load(path)["traces"]
    return saved


def _estimate_one_step(observed, derivatives, sensor_ids):
    estimate = estimate_linearized_joint(
        observed,
        derivatives["signal"],
        derivatives["range_derivative_per_mm"],
        derivatives["nuisance_derivative"],
        sensor_indices=sensor_ids,
    )
    estimate["nuisance_value"] = (
        derivatives["center_value"] + estimate["nuisance_shift"]
    )
    return estimate


def _estimate(observed, library, derivatives, sensor_ids):
    return estimate_continuous_joint(
        observed,
        library["traces"],
        JOINT_SHIFTS * RANGE_STEP_MM,
        library["values"],
        initial_range_mm=0.0,
        initial_nuisance=derivatives["center_value"],
        sensor_indices=sensor_ids,
    )


def _monte_carlo(observed, library, derivatives, sensor_ids, true_value, snr_db, rng):
    signal_rms = float(np.sqrt(np.mean(observed[sensor_ids] ** 2)))
    noise_std = signal_rms / 10.0 ** (float(snr_db) / 20.0)
    range_estimates = []
    nuisance_estimates = []
    for _ in range(MONTE_CARLO_REPETITIONS):
        noisy = observed.copy()
        noisy[sensor_ids] += rng.normal(0.0, noise_std, noisy[sensor_ids].shape)
        estimate = _estimate(noisy, library, derivatives, sensor_ids)
        range_estimates.append(estimate["range_shift_mm"])
        nuisance_estimates.append(estimate["nuisance_value"])

    _, range_derivative, nuisance_derivative = interpolate_joint_waveform(
        library["traces"],
        JOINT_SHIFTS * RANGE_STEP_MM,
        library["values"],
        0.0,
        true_value,
    )
    crb = waveform_fisher_crb(
        range_derivative,
        nuisance_derivative,
        noise_std,
        derivatives["dt"],
        sensor_indices=sensor_ids,
    )
    empirical_variance = float(np.var(range_estimates, ddof=1))
    predicted_variance = float(crb["marginal_c_variance_mm2"])
    variance_ratio = empirical_variance / predicted_variance
    range_bias_mm = float(np.mean(range_estimates))
    bias_fraction = abs(range_bias_mm) / RANGE_STEP_MM
    variance_pass = 0.5 <= variance_ratio <= 2.0
    bias_pass = bias_fraction <= MAX_BIAS_FRACTION_OF_STEP
    return {
        "snr_db": float(snr_db),
        "repetitions": MONTE_CARLO_REPETITIONS,
        "noise_std_pa": noise_std,
        "range_mean_mm": range_bias_mm,
        "range_bias_mm": range_bias_mm,
        "range_bias_fraction_of_step": bias_fraction,
        "empirical_range_variance_mm2": empirical_variance,
        "crb_marginal_range_variance_mm2": predicted_variance,
        "empirical_to_crb_variance_ratio": variance_ratio,
        "variance_within_factor_two": variance_pass,
        "range_bias_pass": bias_pass,
        "success": variance_pass and bias_pass,
        "nuisance_mean": float(np.mean(nuisance_estimates)),
        "nuisance_bias": float(np.mean(nuisance_estimates) - true_value),
        "nuisance_std": float(np.std(nuisance_estimates, ddof=1)),
    }


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    context = _load_context()
    support_audit = _support_corrected_maps(context)
    sensors = context["sensors"]
    paths = _load_wave_paths("clinical")
    rng = np.random.default_rng(20260715)
    output = {
        "estimator": "continuous waveform-surface Gauss-Newton solve for [dR, c]",
        "range_step_mm": RANGE_STEP_MM,
        "maximum_bias_fraction_of_step": MAX_BIAS_FRACTION_OF_STEP,
        "minimum_known_shift_recovery": MIN_KNOWN_SHIFT_RECOVERY,
        "variance_acceptance": "empirical/marginalized-CRB variance ratio in [0.5, 2.0]",
        "monte_carlo_repetitions": MONTE_CARLO_REPETITIONS,
        "support_audit": support_audit,
        "parameters": {},
    }

    all_success = True
    for parameter, true_value in TRUE_VALUES.items():
        library = ensure_joint_library(context, sensors, "clinical", parameter)
        derivatives = _crb_derivatives(library)
        derivatives["dt"] = library["dt"]
        true_map, interpolation = _interpolate_true_map(context, library, true_value)
        offgrid = _ensure_offgrid_traces(
            context, true_map, parameter, true_value, sensors
        )
        predictor = paths["L_bone_mm" if parameter == "bone" else "L_lung_mm"]
        parameter_result = {
            "true_nuisance_value": true_value,
            "linearization_center": derivatives["center_value"],
            "interpolation": interpolation,
            "offgrid_is_template_node": bool(np.any(library["values"] == true_value)),
            "subsets": {},
        }

        for count in COUNTS:
            groups = select_path_groups(predictor, count)
            if count == 90:
                groups = {"oracle": groups["mixed"]}
            count_result = {}
            for group_name, sensor_ids in groups.items():
                noiseless_zero = _estimate(
                    offgrid[0.0], library, derivatives, sensor_ids
                )
                noiseless_shifted = _estimate(
                    offgrid[2.0], library, derivatives, sensor_ids
                )
                one_step_shifted = _estimate_one_step(
                    offgrid[2.0], derivatives, sensor_ids
                )
                shifted_true_mm = 2.0 * RANGE_STEP_MM
                known_shift_recovery = (
                    noiseless_shifted["range_shift_mm"] / shifted_true_mm
                )
                monte_carlo = [
                    _monte_carlo(
                        offgrid[0.0], library, derivatives, sensor_ids,
                        true_value, snr_db, rng
                    )
                    for snr_db in SNR_VALUES_DB
                ]
                group_success = all(row["success"] for row in monte_carlo)
                known_shift_pass = known_shift_recovery >= MIN_KNOWN_SHIFT_RECOVERY
                group_success = group_success and known_shift_pass
                all_success = all_success and group_success
                count_result[group_name] = {
                    "sensor_ids": sensor_ids,
                    "noiseless_offgrid_range_bias_mm": noiseless_zero["range_shift_mm"],
                    "noiseless_offgrid_nuisance_estimate": noiseless_zero["nuisance_value"],
                    "known_plus_2_voxel_range_estimate_mm": noiseless_shifted["range_shift_mm"],
                    "known_plus_2_voxel_recovery_fraction": known_shift_recovery,
                    "known_plus_2_voxel_recovery_pass": known_shift_pass,
                    "known_plus_2_voxel_nuisance_estimate": noiseless_shifted["nuisance_value"],
                    "one_step_plus_2_voxel_recovery_fraction": (
                        one_step_shifted["range_shift_mm"] / shifted_true_mm
                    ),
                    "monte_carlo": monte_carlo,
                    "success": group_success,
                }
            parameter_result["subsets"][str(count)] = count_result
        output["parameters"][parameter] = parameter_result

    output["success"] = all_success
    destination = RESULTS / "continuous_joint_results.json"
    destination.write_text(json.dumps(output, indent=2, default=_json_default) + "\n")
    print(f"Continuous joint estimator success: {all_success}")
    for parameter, result in output["parameters"].items():
        n4 = result["subsets"]["4"]
        print(parameter)
        for group, values in n4.items():
            row = values["monte_carlo"][1]
            print(
                f"  N4 {group}: bias={row['range_bias_mm']:.4f} mm, "
                f"variance/CRB={row['empirical_to_crb_variance_ratio']:.3f}, "
                f"c={row['nuisance_mean']:.3f}"
            )
    return output


if __name__ == "__main__":
    run()
