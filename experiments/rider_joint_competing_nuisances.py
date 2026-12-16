"""Test geometry with simultaneous range, bone-speed, and lung-speed unknowns."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.rider_joint_nuisance import (
    COUNTS,
    DX_M,
    _load_context,
    _load_wave_paths,
    _run_forward,
    _save_forward,
    _shift_source_along_axis,
    _support_corrected_maps,
)
from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    LUNG_PARENCHYMA,
)
from src.metric.rider_path_composition import (
    estimate_continuous_joint_two_nuisances,
    interpolate_joint_waveform_two_nuisances,
    select_path_groups,
    waveform_fisher_crb_multi,
)


RESULTS = REPO / "results" / "rider_joint_competing_nuisances"
TRACES = RESULTS / "traces"
TEMPLATE_BONE_SPEEDS = np.array([2400.0, 3000.0, 3200.0])
TEMPLATE_RANGE_VOX = np.array([-2.0, 0.0, 2.0])
TRUTH_BONE_SPEEDS = np.array([2400.0, 2600.0, 2800.0, 3000.0, 3200.0])
TRUTH_LUNG_SPEEDS = np.array([450.0, 525.0, 600.0, 675.0, 750.0])
OFFGRID_BONE_SPEED = 3085.0
OFFGRID_LUNG_SPEED = 588.0
CLINICAL_TOLERANCE_MM = 1.5
MONTE_CARLO_REPETITIONS = 80
SNR_VALUES_DB = (20.0, 30.0, 40.0)
NOISE_SEED = 20260715
C_REFERENCE_M_S = 3400.0

# Fixed before running the sweep. Each shorter placement is a prefix.
PLACEMENT_SENSOR_IDS = {
    "clustered": np.array([4, 8, 15, 22]),
    "spread": np.array([0, 35, 69, 89]),
    "diverse-path": np.array([88, 20, 85, 55]),
}


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _value_token(value):
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def _trace_path(kind, bone_speed, lung_speed, range_vox):
    return TRACES / (
        f"{kind}_bone_{_value_token(bone_speed)}_"
        f"lung_{_value_token(lung_speed)}_range_{_value_token(range_vox)}.npz"
    )


def _material_masks(context):
    labels = context["labels"]
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    lung = labels == LUNG_PARENCHYMA
    return bone, lung


def _nominal_lung_speed(context):
    _, lung = _material_masks(context)
    return float(np.median(context["maps"]["nominal"][lung]))


def _joint_speed_map(context, bone_speed, lung_speed):
    nominal = context["maps"]["nominal"]
    bone, lung = _material_masks(context)
    result = nominal.copy()
    result[bone] = nominal[bone] * (float(bone_speed) / 2400.0)
    result[lung] = nominal[lung] * (
        float(lung_speed) / _nominal_lung_speed(context)
    )
    return result


def _ensure_trace(context, kind, bone_speed, lung_speed, range_vox):
    destination = _trace_path(kind, bone_speed, lung_speed, range_vox)
    if not destination.exists():
        print(
            f"Forward {kind}: bone={bone_speed:g}, lung={lung_speed:g}, "
            f"dR={range_vox:+g} vox",
            flush=True,
        )
        sound_speed = _joint_speed_map(context, bone_speed, lung_speed)
        source = _shift_source_along_axis(
            context["p0"], context["axis"], range_vox
        )
        forward = _run_forward(context, sound_speed, source)
        _save_forward(destination, forward, context["sensors"])
    saved = np.load(destination)
    return saved["traces"], float(saved["dt"])


def _template_surface(context, lung_nodes):
    surface = []
    dt_values = []
    for bone_speed in TEMPLATE_BONE_SPEEDS:
        bone_rows = []
        for lung_speed in lung_nodes:
            range_rows = []
            for range_vox in TEMPLATE_RANGE_VOX:
                traces, dt = _ensure_trace(
                    context, "template", bone_speed, lung_speed, range_vox
                )
                range_rows.append(traces)
                dt_values.append(dt)
            bone_rows.append(np.stack(range_rows))
        surface.append(np.stack(bone_rows))
    if not np.allclose(dt_values, dt_values[0], rtol=0.0, atol=1e-15):
        raise RuntimeError("joint template traces do not share one time grid")
    return np.stack(surface), float(dt_values[0])


def _estimate(observed, surface, range_mm, lung_nodes, sensor_ids):
    nominal_lung = float(lung_nodes[1])
    return estimate_continuous_joint_two_nuisances(
        observed, surface, range_mm, TEMPLATE_BONE_SPEEDS, lung_nodes,
        initial_range_mm=0.0, initial_bone=2400.0,
        initial_lung=nominal_lung, sensor_indices=sensor_ids,
    )


def _derivatives(surface, range_mm, lung_nodes, range_value, bone_value,
                 lung_value):
    _, dr, db, dl = interpolate_joint_waveform_two_nuisances(
        surface, range_mm, TEMPLATE_BONE_SPEEDS, lung_nodes,
        range_value, bone_value, lung_value,
    )
    return dr, db, dl


def _joint_crb(dr, db, dl, sensor_ids, noise_std=1.0, dt=1.0):
    return waveform_fisher_crb_multi(
        dr, np.stack([db, dl]), noise_std, dt,
        sensor_indices=sensor_ids,
    )


def _existing_group_costs(surface, range_mm, lung_nodes, paths):
    dr, db, dl = _derivatives(
        surface, range_mm, lung_nodes, 0.0, 2400.0, lung_nodes[1]
    )
    rows = []
    for count in COUNTS:
        groups = select_path_groups(paths["L_bone_mm"], count)
        for group, sensor_ids in groups.items():
            crb = _joint_crb(dr, db, dl, sensor_ids)
            rows.append({
                "sensor_count": int(count),
                "group": group,
                "grouping_variable": "L_bone_mm",
                "sensor_ids": sensor_ids,
                "joint_marginalization_cost": crb["marginalization_cost_ratio"],
                "rank": crb["rank"],
                "condition_number_normalized": crb[
                    "condition_number_normalized"
                ],
                "bone_path_min_mm": float(paths["L_bone_mm"][sensor_ids].min()),
                "bone_path_max_mm": float(paths["L_bone_mm"][sensor_ids].max()),
                "lung_path_min_mm": float(paths["L_lung_mm"][sensor_ids].min()),
                "lung_path_max_mm": float(paths["L_lung_mm"][sensor_ids].max()),
            })
    return rows


def _offgrid_validation(context, surface, range_mm, lung_nodes, paths, dt):
    observed_zero, observed_dt = _ensure_trace(
        context, "offgrid", OFFGRID_BONE_SPEED, OFFGRID_LUNG_SPEED, 0.0
    )
    observed_shifted, shifted_dt = _ensure_trace(
        context, "offgrid", OFFGRID_BONE_SPEED, OFFGRID_LUNG_SPEED, 2.0
    )
    if not np.isclose(observed_dt, dt) or not np.isclose(shifted_dt, dt):
        raise RuntimeError("off-grid and template traces use different time grids")
    dr, db, dl = _derivatives(
        surface, range_mm, lung_nodes, 0.0,
        OFFGRID_BONE_SPEED, OFFGRID_LUNG_SPEED,
    )
    rows = []
    rng = np.random.default_rng(NOISE_SEED)
    cache = {}
    for count in COUNTS:
        groups = select_path_groups(paths["L_bone_mm"], count)
        for group, sensor_ids in groups.items():
            sensor_key = tuple(int(value) for value in sensor_ids)
            if sensor_key not in cache:
                cache[sensor_key] = (
                    _estimate(
                        observed_zero, surface, range_mm, lung_nodes, sensor_ids
                    ),
                    _estimate(
                        observed_shifted, surface, range_mm, lung_nodes, sensor_ids
                    ),
                )
            noiseless, shifted = cache[sensor_key]
            for snr_db in SNR_VALUES_DB:
                signal_rms = float(np.sqrt(np.mean(observed_zero[sensor_ids] ** 2)))
                noise_std = signal_rms / 10.0 ** (snr_db / 20.0)
                crb = _joint_crb(
                    dr, db, dl, sensor_ids, noise_std=noise_std, dt=dt
                )
                range_estimates = []
                bone_estimates = []
                lung_estimates = []
                for _ in range(MONTE_CARLO_REPETITIONS):
                    noisy = observed_zero.copy()
                    noisy[sensor_ids] += rng.normal(
                        0.0, noise_std, noisy[sensor_ids].shape
                    )
                    estimate = _estimate(
                        noisy, surface, range_mm, lung_nodes, sensor_ids
                    )
                    range_estimates.append(estimate["range_shift_mm"])
                    bone_estimates.append(estimate["bone_speed_m_s"])
                    lung_estimates.append(estimate["lung_speed_m_s"])
                empirical_variance = float(
                    np.var(range_estimates, ddof=1)
                )
                predicted_variance = float(crb["marginal_variance_mm2"])
                ratio = empirical_variance / predicted_variance
                range_bias = float(np.mean(range_estimates))
                rows.append({
                    "sensor_count": int(count),
                    "group": group,
                    "sensor_ids": sensor_ids,
                    "snr_db": snr_db,
                    "repetitions": MONTE_CARLO_REPETITIONS,
                    "rank": crb["rank"],
                    "condition_number_normalized": crb[
                        "condition_number_normalized"
                    ],
                    "joint_marginalization_cost": crb[
                        "marginalization_cost_ratio"
                    ],
                    "noiseless_range_bias_mm": noiseless["range_shift_mm"],
                    "noiseless_bone_error_m_s": (
                        noiseless["bone_speed_m_s"] - OFFGRID_BONE_SPEED
                    ),
                    "noiseless_lung_error_m_s": (
                        noiseless["lung_speed_m_s"] - OFFGRID_LUNG_SPEED
                    ),
                    "plus_2_voxel_range_recovery_fraction": (
                        shifted["range_shift_mm"] / (2.0 * DX_M * 1e3)
                    ),
                    "range_bias_mm": range_bias,
                    "bone_bias_m_s": float(
                        np.mean(bone_estimates) - OFFGRID_BONE_SPEED
                    ),
                    "lung_bias_m_s": float(
                        np.mean(lung_estimates) - OFFGRID_LUNG_SPEED
                    ),
                    "empirical_range_variance_mm2": empirical_variance,
                    "joint_crb_range_variance_mm2": predicted_variance,
                    "empirical_to_crb_variance_ratio": ratio,
                    "variance_within_factor_two": bool(0.5 <= ratio <= 2.0),
                })
    return rows


def _truth_sweep(context, surface, range_mm, lung_nodes):
    traces = {}
    oracle_rows = []
    all_sensors = np.arange(len(context["sensors"]))
    for bone_speed in TRUTH_BONE_SPEEDS:
        for lung_speed in TRUTH_LUNG_SPEEDS:
            kind = (
                "template"
                if bone_speed in TEMPLATE_BONE_SPEEDS and lung_speed in lung_nodes
                else "truth"
            )
            observed, _ = _ensure_trace(
                context, kind, bone_speed, lung_speed, 0.0
            )
            traces[(float(bone_speed), float(lung_speed))] = observed
            estimate = _estimate(
                observed, surface, range_mm, lung_nodes, all_sensors
            )
            oracle_rows.append({
                "bone_speed_m_s": bone_speed,
                "lung_speed_m_s": lung_speed,
                "range_error_mm": estimate["range_shift_mm"],
                "bone_error_m_s": estimate["bone_speed_m_s"] - bone_speed,
                "lung_error_m_s": estimate["lung_speed_m_s"] - lung_speed,
                "rank": estimate["rank"],
                "condition_number_normalized": estimate[
                    "condition_number_normalized"
                ],
            })
    return traces, oracle_rows


def _directional_spread_deg(sensors, source, sensor_ids):
    vectors = sensors[sensor_ids].astype(float) - np.asarray(source, dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    cosines = np.clip(vectors @ vectors.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosines)).max())


def _band_summary(errors):
    errors = np.asarray(errors, dtype=float)
    passing = np.abs(errors) < CLINICAL_TOLERANCE_MM
    locations = np.argwhere(passing)
    if len(locations):
        bone_values = TRUTH_BONE_SPEEDS[locations[:, 0]]
        lung_values = TRUTH_LUNG_SPEEDS[locations[:, 1]]
        bone_span = float(np.ptp(bone_values))
        lung_span = float(np.ptp(lung_values))
    else:
        bone_span = 0.0
        lung_span = 0.0
    return {
        "passing_grid_points": int(np.count_nonzero(passing)),
        "total_grid_points": int(passing.size),
        "passing_fraction": float(np.mean(passing)),
        "passing_bone_span_m_s": bone_span,
        "passing_lung_span_m_s": lung_span,
        "maximum_absolute_range_error_mm": float(np.max(np.abs(errors))),
    }


def _placement_results(context, surface, range_mm, lung_nodes, paths,
                       truth_traces):
    dr, db, dl = _derivatives(
        surface, range_mm, lung_nodes, 0.0, 2400.0, lung_nodes[1]
    )
    rows = []
    matrices = {}
    for count in (2, 3, 4):
        for name, ordered_ids in PLACEMENT_SENSOR_IDS.items():
            sensor_ids = ordered_ids[:count]
            crb = _joint_crb(dr, db, dl, sensor_ids)
            errors = np.empty((len(TRUTH_BONE_SPEEDS), len(TRUTH_LUNG_SPEEDS)))
            for bone_index, bone_speed in enumerate(TRUTH_BONE_SPEEDS):
                for lung_index, lung_speed in enumerate(TRUTH_LUNG_SPEEDS):
                    estimate = _estimate(
                        truth_traces[(float(bone_speed), float(lung_speed))],
                        surface, range_mm, lung_nodes, sensor_ids,
                    )
                    errors[bone_index, lung_index] = estimate["range_shift_mm"]
            matrices[(count, name)] = errors
            rows.append({
                "sensor_count": count,
                "placement": name,
                "sensor_ids": sensor_ids,
                "joint_marginalization_cost": crb[
                    "marginalization_cost_ratio"
                ],
                "rank": crb["rank"],
                "condition_number_normalized": crb[
                    "condition_number_normalized"
                ],
                "directional_spread_deg": _directional_spread_deg(
                    context["sensors"], context["ground_truth"], sensor_ids
                ),
                "bone_path_min_mm": float(paths["L_bone_mm"][sensor_ids].min()),
                "bone_path_max_mm": float(paths["L_bone_mm"][sensor_ids].max()),
                "lung_path_min_mm": float(paths["L_lung_mm"][sensor_ids].min()),
                "lung_path_max_mm": float(paths["L_lung_mm"][sensor_ids].max()),
                **_band_summary(errors),
            })
    return rows, matrices


def _matrix_from_rows(rows):
    matrix = np.empty((len(TRUTH_BONE_SPEEDS), len(TRUTH_LUNG_SPEEDS)))
    for row in rows:
        bone_index = int(np.flatnonzero(
            TRUTH_BONE_SPEEDS == row["bone_speed_m_s"]
        )[0])
        lung_index = int(np.flatnonzero(
            TRUTH_LUNG_SPEEDS == row["lung_speed_m_s"]
        )[0])
        matrix[bone_index, lung_index] = row["range_error_mm"]
    return matrix


def _plot_heatmap(axis, matrix, title, limit):
    image = axis.imshow(
        matrix, origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit,
        aspect="auto",
    )
    axis.set_xticks(np.arange(len(TRUTH_LUNG_SPEEDS)), TRUTH_LUNG_SPEEDS.astype(int))
    axis.set_yticks(np.arange(len(TRUTH_BONE_SPEEDS)), TRUTH_BONE_SPEEDS.astype(int))
    axis.set_xlabel("true median lung speed (m/s)")
    axis.set_ylabel("true bone reference speed (m/s)")
    axis.set_title(title)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column, row, f"{matrix[row, column]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if abs(matrix[row, column]) > 0.55 * limit else "black",
            )
    return image


def _write_figures(oracle_rows, placement_rows, placement_matrices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oracle = _matrix_from_rows(oracle_rows)
    matrices = [oracle, *placement_matrices.values()]
    limit = max(
        CLINICAL_TOLERANCE_MM,
        float(np.max([np.max(np.abs(matrix)) for matrix in matrices])),
    )
    fig, axis = plt.subplots(figsize=(7.4, 5.4), constrained_layout=True)
    image = _plot_heatmap(axis, oracle, "90-sensor joint estimator", limit)
    fig.colorbar(image, ax=axis, label="signed range error (mm)")
    fig.savefig(RESULTS / "oracle_joint_speed_sweep.png", dpi=170)
    plt.close(fig)

    row_lookup = {
        (row["sensor_count"], row["placement"]): row for row in placement_rows
    }
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), constrained_layout=True)
    for row_index, count in enumerate((2, 3, 4)):
        for column_index, name in enumerate(PLACEMENT_SENSOR_IDS):
            row = row_lookup[(count, name)]
            title = (
                f"N={count} {name}\n"
                f"cost={row['joint_marginalization_cost']:.3f}, "
                f"pass={row['passing_fraction']:.0%}"
            )
            image = _plot_heatmap(
                axes[row_index, column_index],
                placement_matrices[(count, name)], title, limit,
            )
    fig.colorbar(image, ax=axes, label="signed range error (mm)", shrink=0.75)
    fig.savefig(RESULTS / "placement_joint_speed_sweeps.png", dpi=170)
    plt.close(fig)


def _write_table(rows):
    columns = (
        "sensor_count", "placement", "sensor_ids",
        "joint_marginalization_cost", "rank",
        "condition_number_normalized", "directional_spread_deg",
        "passing_grid_points", "total_grid_points", "passing_fraction",
        "passing_bone_span_m_s", "passing_lung_span_m_s",
        "maximum_absolute_range_error_mm",
    )
    with (RESULTS / "make_or_break_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            values = {name: row[name] for name in columns}
            values["sensor_ids"] = " ".join(str(value) for value in row["sensor_ids"])
            writer.writerow(values)


def _geometry_conclusion(rows):
    lookup = {(row["sensor_count"], row["placement"]): row for row in rows}
    better_counts = []
    lower_cost_counts = []
    lower_max_error_counts = []
    for count in (2, 3, 4):
        clustered = lookup[(count, "clustered")]
        diverse = lookup[(count, "diverse-path")]
        if (
            diverse["joint_marginalization_cost"]
            < clustered["joint_marginalization_cost"]
        ):
            lower_cost_counts.append(count)
        if (
            diverse["maximum_absolute_range_error_mm"]
            < clustered["maximum_absolute_range_error_mm"]
        ):
            lower_max_error_counts.append(count)
        if (
            diverse["passing_fraction"] > clustered["passing_fraction"]
            and diverse["joint_marginalization_cost"]
            < clustered["joint_marginalization_cost"]
        ):
            better_counts.append(count)
    if len(better_counts) >= 2:
        conclusion = "geometry thesis supported by the named placements"
    else:
        conclusion = (
            "no consistent diverse-path advantage; reframe as when geometry matters"
        )
    return {
        "conclusion": conclusion,
        "diverse_wider_band_counts": better_counts,
        "diverse_lower_cost_counts": lower_cost_counts,
        "diverse_lower_max_error_counts": lower_max_error_counts,
    }


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    context = _load_context()
    support_audit = _support_corrected_maps(context)
    context["c_reference"] = C_REFERENCE_M_S
    paths = _load_wave_paths("clinical")
    nominal_lung = _nominal_lung_speed(context)
    lung_nodes = np.array([450.0, nominal_lung, 750.0])
    range_mm = TEMPLATE_RANGE_VOX * DX_M * 1e3

    surface, dt = _template_surface(context, lung_nodes)
    group_costs = _existing_group_costs(
        surface, range_mm, lung_nodes, paths
    )
    offgrid = _offgrid_validation(
        context, surface, range_mm, lung_nodes, paths, dt
    )
    truth_traces, oracle_rows = _truth_sweep(
        context, surface, range_mm, lung_nodes
    )
    placement_rows, placement_matrices = _placement_results(
        context, surface, range_mm, lung_nodes, paths, truth_traces
    )
    _write_figures(oracle_rows, placement_rows, placement_matrices)
    _write_table(placement_rows)

    output = {
        "model": "theta = [dR, c_bone, c_lung]",
        "template_bone_speeds_m_s": TEMPLATE_BONE_SPEEDS,
        "template_lung_speeds_m_s": lung_nodes,
        "template_range_vox": TEMPLATE_RANGE_VOX,
        "truth_bone_speeds_m_s": TRUTH_BONE_SPEEDS,
        "truth_lung_speeds_m_s": TRUTH_LUNG_SPEEDS,
        "clinical_tolerance_mm": CLINICAL_TOLERANCE_MM,
        "fixed_reference": (
            "One a-priori waveform surface and nominal initial map are used for "
            "every truth; no template or placement is tuned per truth point."
        ),
        "joint_map_definition": (
            "Bone preserves the nominal density-dependent spatial curve and scales "
            "by reference speed; lung preserves the nominal density-dependent shape "
            "and scales to the requested median effective speed."
        ),
        "support_audit": support_audit,
        "existing_low_high_mixed_costs": group_costs,
        "existing_group_cost_summary": {
            "minimum": min(
                row["joint_marginalization_cost"] for row in group_costs
            ),
            "maximum": max(
                row["joint_marginalization_cost"] for row in group_costs
            ),
        },
        "offgrid_validation": {
            "true_bone_speed_m_s": OFFGRID_BONE_SPEED,
            "true_lung_speed_m_s": OFFGRID_LUNG_SPEED,
            "noise_seed": NOISE_SEED,
            "rows": offgrid,
            "all_finite_rank_three": bool(all(
                row["rank"] == 3 for row in offgrid
            )),
            "all_variances_within_factor_two": bool(all(
                row["variance_within_factor_two"] for row in offgrid
            )),
            "bias_summary": {
                "maximum_absolute_range_bias_mm": max(
                    abs(row["range_bias_mm"]) for row in offgrid
                ),
                "maximum_absolute_bone_bias_m_s": max(
                    abs(row["bone_bias_m_s"]) for row in offgrid
                ),
                "maximum_absolute_lung_bias_m_s": max(
                    abs(row["lung_bias_m_s"]) for row in offgrid
                ),
                "strictly_unbiased": False,
                "interpretation": (
                    "Range bias is negligible relative to one voxel; small tissue-"
                    "speed biases remain because a fixed quadratic waveform surface "
                    "approximates the independent real off-grid forward."
                ),
            },
        },
        "oracle_90_sensor_sweep": {
            "rows": oracle_rows,
            **_band_summary(_matrix_from_rows(oracle_rows)),
        },
        "placements": {
            "selection": (
                "Explicit hand-chosen sensor IDs fixed before the sweep; no search "
                "or optimization was performed."
            ),
            "definitions": {
                "clustered": "one superior/posterior neighborhood, all behind lung",
                "spread": "widely separated points across the accessible 3D arc",
                "diverse-path": (
                    "high-lung path, clean corridor, rib-crossing path, then "
                    "intermediate lung path"
                ),
            },
            "rows": placement_rows,
            **_geometry_conclusion(placement_rows),
        },
        "deferred_if_cost_remains_near_one": (
            "Add density, attenuation/absorption, and Gruneisen as simultaneous "
            "nuisances in a later slice; none are run here."
        ),
        "sensor_optimization_run": False,
    }
    destination = RESULTS / "joint_competing_nuisances.json"
    destination.write_text(
        json.dumps(output, indent=2, default=_json_default) + "\n"
    )
    print(f"Saved {destination}")
    return output


if __name__ == "__main__":
    run()
