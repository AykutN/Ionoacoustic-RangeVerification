"""Lock down the RIDER estimator and expose the future CRB objective."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.rider_continuous_joint_estimator import (
    MAX_BIAS_FRACTION_OF_STEP,
    MIN_KNOWN_SHIFT_RECOVERY,
    MONTE_CARLO_REPETITIONS,
    RANGE_STEP_MM,
    SNR_VALUES_DB,
    _ensure_offgrid_traces,
    _estimate,
    _interpolate_true_map,
    _monte_carlo,
)
from experiments.rider_joint_nuisance import (
    COUNTS,
    _crb_derivatives,
    _load_context,
    _load_wave_paths,
    _support_corrected_maps,
    ensure_joint_library,
)
from src.metric.rider_path_composition import (
    marginalized_crb_cost,
    select_path_groups,
)


RESULTS = REPO / "results" / "rider_estimator_lockdown"
OFFGRID_CASES = {
    "reference": {"bone": 3085.0, "lung": 588.0},
    "replication": {"bone": 3120.0, "lung": 601.0},
}
NOISE_SEEDS = (20260715, 20260716)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _rng(seed, case_index, parameter_index, count, group_index, snr_db):
    sequence = np.random.SeedSequence([
        int(seed), int(case_index), int(parameter_index), int(count),
        int(group_index), int(snr_db),
    ])
    return np.random.default_rng(sequence)


def _crb_cost_rows(libraries, paths):
    rows = []
    for parameter, library in libraries.items():
        derivatives = _crb_derivatives(library)
        predictor = paths["L_bone_mm" if parameter == "bone" else "L_lung_mm"]
        for count in COUNTS:
            groups = select_path_groups(predictor, count)
            for group, sensor_ids in groups.items():
                rows.append({
                    "parameter": parameter,
                    "sensor_count": int(count),
                    "group": group,
                    "marginalization_cost_ratio": marginalized_crb_cost(
                        derivatives["range_derivative_per_mm"],
                        derivatives["nuisance_derivative"],
                        sensor_indices=sensor_ids,
                    ),
                    "path_min_mm": float(predictor[sensor_ids].min()),
                    "path_max_mm": float(predictor[sensor_ids].max()),
                    "path_spread_mm": float(np.ptp(predictor[sensor_ids])),
                    "sensor_ids": sensor_ids,
                })
    return rows


def _write_cost_csv(rows):
    columns = (
        "parameter", "sensor_count", "group", "marginalization_cost_ratio",
        "path_min_mm", "path_max_mm", "path_spread_mm",
    )
    destination = RESULTS / "marginalization_cost.csv"
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in columns})


def _summarize_validation(rows):
    def summarize(selected):
        ratios = np.array([
            row["empirical_to_crb_variance_ratio"] for row in selected
        ])
        biases = np.abs([row["range_bias_mm"] for row in selected])
        return {
            "row_count": len(selected),
            "all_pass": bool(all(row["success"] for row in selected)),
            "variance_ratio_min": float(ratios.min()),
            "variance_ratio_median": float(np.median(ratios)),
            "variance_ratio_max": float(ratios.max()),
            "maximum_absolute_range_bias_mm": float(np.max(biases)),
        }

    n3 = [row for row in rows if row["sensor_count"] == 3]
    redundant = [row for row in rows if row["sensor_count"] > 3]
    return {
        "all": summarize(rows),
        "smallest_count_n3": summarize(n3),
        "redundant_counts": summarize(redundant),
    }


def _write_validation_csv(rows):
    columns = (
        "case", "parameter", "true_nuisance_value", "noise_seed",
        "sensor_count", "group", "snr_db", "range_bias_mm",
        "empirical_range_variance_mm2", "crb_marginal_range_variance_mm2",
        "empirical_to_crb_variance_ratio", "nuisance_bias", "success",
    )
    destination = RESULTS / "crb_replication.csv"
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in columns})


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    context = _load_context()
    support_audit = _support_corrected_maps(context)
    sensors = context["sensors"]
    paths = _load_wave_paths("clinical")
    libraries = {
        parameter: ensure_joint_library(context, sensors, "clinical", parameter)
        for parameter in ("bone", "lung")
    }

    cost_rows = _crb_cost_rows(libraries, paths)
    _write_cost_csv(cost_rows)

    validation_rows = []
    known_shift_rows = []
    for case_index, (case, values) in enumerate(OFFGRID_CASES.items()):
        for parameter_index, (parameter, true_value) in enumerate(values.items()):
            library = libraries[parameter]
            derivatives = _crb_derivatives(library)
            derivatives["dt"] = library["dt"]
            true_map, interpolation = _interpolate_true_map(
                context, library, true_value
            )
            offgrid = _ensure_offgrid_traces(
                context, true_map, parameter, true_value, sensors
            )
            predictor = paths[
                "L_bone_mm" if parameter == "bone" else "L_lung_mm"
            ]
            for count in COUNTS:
                groups = select_path_groups(predictor, count)
                noiseless_cache = {}
                monte_carlo_cache = {}
                for group_index, (group, sensor_ids) in enumerate(groups.items()):
                    sensor_key = tuple(int(value) for value in sensor_ids)
                    if sensor_key not in noiseless_cache:
                        zero = _estimate(
                            offgrid[0.0], library, derivatives, sensor_ids
                        )
                        shifted = _estimate(
                            offgrid[2.0], library, derivatives, sensor_ids
                        )
                        noiseless_cache[sensor_key] = (zero, shifted)
                    zero, shifted = noiseless_cache[sensor_key]
                    recovery = shifted["range_shift_mm"] / (2.0 * RANGE_STEP_MM)
                    known_shift_rows.append({
                        "case": case,
                        "parameter": parameter,
                        "true_nuisance_value": true_value,
                        "interpolation": interpolation,
                        "sensor_count": int(count),
                        "group": group,
                        "offgrid_range_bias_mm": zero["range_shift_mm"],
                        "offgrid_nuisance_estimate": zero["nuisance_value"],
                        "plus_2_voxel_range_estimate_mm": shifted["range_shift_mm"],
                        "plus_2_voxel_recovery_fraction": recovery,
                        "plus_2_voxel_recovery_pass": bool(
                            recovery >= MIN_KNOWN_SHIFT_RECOVERY
                        ),
                    })
                    for seed in NOISE_SEEDS:
                        for snr_db in SNR_VALUES_DB:
                            cache_key = (sensor_key, seed, snr_db)
                            if cache_key not in monte_carlo_cache:
                                monte_carlo_cache[cache_key] = _monte_carlo(
                                    offgrid[0.0], library, derivatives, sensor_ids,
                                    true_value, snr_db,
                                    _rng(
                                        seed, case_index, parameter_index, count,
                                        group_index, snr_db,
                                    ),
                                )
                            row = dict(monte_carlo_cache[cache_key])
                            row.update({
                                "case": case,
                                "parameter": parameter,
                                "true_nuisance_value": true_value,
                                "noise_seed": int(seed),
                                "sensor_count": int(count),
                                "group": group,
                            })
                            validation_rows.append(row)
                print(
                    f"Validated {case} {parameter} N={count}", flush=True
                )

    summary = _summarize_validation(validation_rows)
    output = {
        "estimator": (
            "continuous waveform-surface Gauss-Newton solve for range and one "
            "tissue-speed nuisance"
        ),
        "offgrid_cases": OFFGRID_CASES,
        "noise_seeds": NOISE_SEEDS,
        "snr_values_db": SNR_VALUES_DB,
        "monte_carlo_repetitions_per_row": MONTE_CARLO_REPETITIONS,
        "variance_acceptance": (
            "empirical/marginalized-CRB variance ratio in [0.5, 2.0]"
        ),
        "maximum_bias_fraction_of_range_step": MAX_BIAS_FRACTION_OF_STEP,
        "n3_interpretation": (
            "N=3 is exactly determined for the earlier timing-only 2D-position "
            "plus one-speed model. This waveform estimator solves range plus one "
            "speed nuisance from many samples, so N=3 is its smallest clinical "
            "sensor count but not algebraically a three-equation system."
        ),
        "support_audit": support_audit,
        "validation_summary": summary,
        "validation_rows": validation_rows,
        "known_shift_rows": known_shift_rows,
        "future_optimization_metric": {
            "callable": (
                "src.metric.rider_path_composition.marginalized_crb_cost"
            ),
            "definition": (
                "CRB_range(tissue speed marginalized) / "
                "CRB_range(tissue speed known)"
            ),
            "optimized_in_this_slice": False,
            "rows": cost_rows,
        },
        "limitations": [
            "Lossless propagation only; attenuation is not modeled.",
            "Bone and lung speeds are marginalized separately, not jointly.",
            "One patient and one proton beam are evaluated.",
            "The nominal bone map is the low-speed endpoint, so bone perturbations are one-sided.",
            "The reconstruction grid spacing is 1.25 mm.",
        ],
    }
    output["success"] = bool(
        summary["all"]["all_pass"]
        and all(row["plus_2_voxel_recovery_pass"] for row in known_shift_rows)
    )
    destination = RESULTS / "estimator_lockdown.json"
    destination.write_text(
        json.dumps(output, indent=2, default=_json_default) + "\n"
    )
    _write_validation_csv(validation_rows)
    print(f"Estimator lockdown success: {output['success']}")
    return output


if __name__ == "__main__":
    run()
