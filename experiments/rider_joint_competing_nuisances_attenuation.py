"""Attenuation-only RIDER joint-nuisance and named-placement experiment."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import experiments.rider_joint_competing_nuisances as lossless
from experiments.rider_path_composition_unblocked import PML
from src.maps.rider_acoustic import build_rider_attenuation_map
from src.metric.rider_path_composition import (
    estimate_continuous_joint_two_nuisances,
    interpolate_joint_waveform_two_nuisances,
    select_path_groups,
    summarize_range_error_samples,
    waveform_fisher_crb_multi,
)
from src.pipeline.rider_uncertainty import run_kwave_forward_3d


RESULTS = REPO / "results" / "rider_joint_competing_nuisances_attenuation"
ATTENUATION_CFL = 0.15
TRACES = RESULTS / "traces_cfl_0p15"
FIXED_INPUTS = REPO / "results" / "rider_uncertainty" / "rider_fixed_inputs.npz"
COUNTS = (2, 3, 4, 6, 8, 90)
PLACEMENT_COUNTS = (2, 3, 4)
MONTE_CARLO_REPETITIONS = 80
REFERENCE_SNR_DB = 30.0
QUIET_SENSOR_SNR_DB = 6.0
CLINICAL_PASS_PROBABILITY = 0.95
NOISE_SEED = 20260715
OUT_OF_PLANE_DIVERSE = np.array([0, 85, 20, 88], dtype=int)
PLACEMENT_SENSOR_IDS = {
    **lossless.PLACEMENT_SENSOR_IDS,
    "out-of-plane-diverse": OUT_OF_PLANE_DIVERSE,
}


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _value_token(value):
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def _trace_path(bone_speed, lung_speed, range_vox):
    return TRACES / (
        f"bone_{_value_token(bone_speed)}_lung_{_value_token(lung_speed)}_"
        f"range_{_value_token(range_vox)}.npz"
    )


def _load_context():
    context = lossless._load_context()
    support_audit = lossless._support_corrected_maps(context)
    fixed = np.load(FIXED_INPUTS)
    context["density_physical"] = fixed["density_physical"]
    context["c_reference"] = lossless.C_REFERENCE_M_S
    return context, support_audit


def _attenuation_bundle(context):
    return build_rider_attenuation_map(
        context["density_physical"], context["labels"]
    )


def _ensure_attenuated_trace(context, attenuation, bone_speed, lung_speed,
                             range_vox):
    destination = _trace_path(bone_speed, lung_speed, range_vox)
    if not destination.exists():
        print(
            f"Attenuated forward: bone={bone_speed:g}, lung={lung_speed:g}, "
            f"dR={range_vox:+g} vox",
            flush=True,
        )
        sound_speed = lossless._joint_speed_map(
            context, bone_speed, lung_speed
        )
        source = lossless._shift_source_along_axis(
            context["p0"], context["axis"], range_vox
        )
        forward = run_kwave_forward_3d(
            sound_speed,
            context["density"],
            source,
            context["sensors"],
            lossless.DX_M,
            pml=PML,
            cfl=ATTENUATION_CFL,
            c_reference=context["c_reference"],
            t_end_s=context["t_end_s"],
            attenuation=attenuation.alpha_coeff,
            attenuation_power=attenuation.alpha_power,
            attenuation_mode=attenuation.alpha_mode,
        )
        if np.max(np.abs(forward.traces)) > 10.0 * np.max(np.abs(source)):
            raise FloatingPointError(
                "attenuated trace shows nonphysical amplitude growth"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            traces=forward.traces.astype(np.float32),
            dt=forward.dt,
            sensors=context["sensors"],
            runtime_s=forward.runtime_s,
        )
    saved = np.load(destination)
    traces = saved["traces"]
    dt = float(saved["dt"])
    if "analysis_dt" not in context:
        return traces, dt
    target_dt = float(context["analysis_dt"])
    target_nt = int(context["analysis_nt"])
    source_time = np.arange(traces.shape[1]) * dt
    target_time = np.arange(target_nt) * target_dt
    if target_time[-1] > source_time[-1] + 1e-15:
        raise RuntimeError("attenuated trace does not cover the analysis time grid")
    resampled = np.vstack([
        np.interp(target_time, source_time, trace) for trace in traces
    ])
    return resampled, target_dt


def _attenuated_template_surface(context, attenuation, lung_nodes):
    surface = []
    dt_values = []
    for bone_speed in lossless.TEMPLATE_BONE_SPEEDS:
        bone_rows = []
        for lung_speed in lung_nodes:
            range_rows = []
            for range_vox in lossless.TEMPLATE_RANGE_VOX:
                traces, dt = _ensure_attenuated_trace(
                    context, attenuation, bone_speed, lung_speed, range_vox
                )
                range_rows.append(traces)
                dt_values.append(dt)
            bone_rows.append(np.stack(range_rows))
        surface.append(np.stack(bone_rows))
    if not np.allclose(dt_values, dt_values[0], rtol=0.0, atol=1e-15):
        raise RuntimeError("attenuated traces do not share one time grid")
    return np.stack(surface), float(dt_values[0])


def _truth_traces(context, attenuation, lung_nodes, *, attenuated):
    traces = {}
    dt_values = []
    for bone_speed in lossless.TRUTH_BONE_SPEEDS:
        for lung_speed in lossless.TRUTH_LUNG_SPEEDS:
            if attenuated:
                observed, dt = _ensure_attenuated_trace(
                    context, attenuation, bone_speed, lung_speed, 0.0
                )
            else:
                kind = (
                    "template"
                    if bone_speed in lossless.TEMPLATE_BONE_SPEEDS
                    and lung_speed in lung_nodes
                    else "truth"
                )
                observed, dt = lossless._ensure_trace(
                    context, kind, bone_speed, lung_speed, 0.0
                )
            traces[(float(bone_speed), float(lung_speed))] = observed
            dt_values.append(dt)
    if not np.allclose(dt_values, dt_values[0], rtol=0.0, atol=1e-15):
        raise RuntimeError("truth traces do not share one time grid")
    return traces, float(dt_values[0])


def _estimate_subset(observed, surface, range_mm, lung_nodes, sensor_ids):
    sensor_ids = np.asarray(sensor_ids, dtype=int)
    return estimate_continuous_joint_two_nuisances(
        observed[sensor_ids],
        surface[:, :, :, sensor_ids],
        range_mm,
        lossless.TEMPLATE_BONE_SPEEDS,
        lung_nodes,
        initial_range_mm=0.0,
        initial_bone=2400.0,
        initial_lung=float(lung_nodes[1]),
    )


def _derivatives_subset(surface, range_mm, lung_nodes, bone_speed,
                        lung_speed, sensor_ids):
    sensor_ids = np.asarray(sensor_ids, dtype=int)
    return interpolate_joint_waveform_two_nuisances(
        surface[:, :, :, sensor_ids],
        range_mm,
        lossless.TEMPLATE_BONE_SPEEDS,
        lung_nodes,
        0.0,
        float(bone_speed),
        float(lung_speed),
    )


def _signal_rms(traces):
    return np.sqrt(np.mean(np.asarray(traces, dtype=float) ** 2, axis=1))


def _snr_audit(lossless_nominal, attenuated_nominal, paths):
    before_rms = _signal_rms(lossless_nominal)
    after_rms = _signal_rms(attenuated_nominal)
    positive = before_rms[before_rms > 0]
    noise_std = float(
        np.median(positive) / (10.0 ** (REFERENCE_SNR_DB / 20.0))
    )
    tiny = np.finfo(float).tiny
    before_snr = 20.0 * np.log10(np.maximum(before_rms, tiny) / noise_std)
    after_snr = 20.0 * np.log10(np.maximum(after_rms, tiny) / noise_std)
    rows = []
    for sensor_id in range(len(before_rms)):
        rows.append({
            "sensor_id": sensor_id,
            "lossless_rms_pa": before_rms[sensor_id],
            "attenuated_rms_pa": after_rms[sensor_id],
            "lossless_snr_db": before_snr[sensor_id],
            "attenuated_snr_db": after_snr[sensor_id],
            "snr_change_db": after_snr[sensor_id] - before_snr[sensor_id],
            "quiet_after_attenuation": bool(
                after_snr[sensor_id] < QUIET_SENSOR_SNR_DB
            ),
            "bone_path_mm": paths["L_bone_mm"][sensor_id],
            "lung_path_mm": paths["L_lung_mm"][sensor_id],
        })
    return noise_std, before_snr, after_snr, rows


def _group_costs(surface, range_mm, lung_nodes, paths, noise_std, dt,
                 snr_by_sensor, model):
    _, dr, db, dl = interpolate_joint_waveform_two_nuisances(
        surface,
        range_mm,
        lossless.TEMPLATE_BONE_SPEEDS,
        lung_nodes,
        0.0,
        2400.0,
        float(lung_nodes[1]),
    )
    rows = []
    for count in COUNTS:
        for group, sensor_ids in select_path_groups(
                paths["L_bone_mm"], count).items():
            crb = waveform_fisher_crb_multi(
                dr,
                np.stack([db, dl]),
                noise_std,
                dt,
                sensor_indices=sensor_ids,
            )
            rows.append({
                "model": model,
                "sensor_count": count,
                "group": group,
                "sensor_ids": sensor_ids,
                "joint_marginalization_cost": crb[
                    "marginalization_cost_ratio"
                ],
                "marginal_crb_std_mm": crb["marginal_std_mm"],
                "rank": crb["rank"],
                "condition_number_normalized": crb[
                    "condition_number_normalized"
                ],
                "weakest_sensor_snr_db": float(
                    np.min(snr_by_sensor[sensor_ids])
                ),
                "strongest_sensor_snr_db": float(
                    np.max(snr_by_sensor[sensor_ids])
                ),
                "bone_path_min_mm": float(
                    np.min(paths["L_bone_mm"][sensor_ids])
                ),
                "bone_path_max_mm": float(
                    np.max(paths["L_bone_mm"][sensor_ids])
                ),
                "lung_path_min_mm": float(
                    np.min(paths["L_lung_mm"][sensor_ids])
                ),
                "lung_path_max_mm": float(
                    np.max(paths["L_lung_mm"][sensor_ids])
                ),
            })
    return rows


def _cell_seed(count, placement_index, bone_index, lung_index):
    sequence = np.random.SeedSequence([
        NOISE_SEED, count, placement_index, bone_index, lung_index,
    ])
    return int(sequence.generate_state(1)[0])


def _bias_variance_cells(model, surface, truth_traces, range_mm, lung_nodes,
                         noise_std, dt, snr_by_sensor):
    rows = []
    placements = tuple(PLACEMENT_SENSOR_IDS)
    for count in PLACEMENT_COUNTS:
        for placement_index, placement in enumerate(placements):
            sensor_ids = PLACEMENT_SENSOR_IDS[placement][:count]
            for bone_index, bone_speed in enumerate(
                    lossless.TRUTH_BONE_SPEEDS):
                for lung_index, lung_speed in enumerate(
                        lossless.TRUTH_LUNG_SPEEDS):
                    observed = truth_traces[
                        (float(bone_speed), float(lung_speed))
                    ]
                    interpolated, dr, db, dl = _derivatives_subset(
                        surface, range_mm, lung_nodes, bone_speed,
                        lung_speed, sensor_ids,
                    )
                    self_estimate = estimate_continuous_joint_two_nuisances(
                        interpolated,
                        surface[:, :, :, sensor_ids],
                        range_mm,
                        lossless.TEMPLATE_BONE_SPEEDS,
                        lung_nodes,
                        initial_range_mm=0.0,
                        initial_bone=2400.0,
                        initial_lung=float(lung_nodes[1]),
                    )
                    noiseless = _estimate_subset(
                        observed, surface, range_mm, lung_nodes, sensor_ids
                    )
                    rng = np.random.default_rng(_cell_seed(
                        count, placement_index, bone_index, lung_index
                    ))
                    estimates = []
                    for _ in range(MONTE_CARLO_REPETITIONS):
                        noisy = observed[sensor_ids] + rng.normal(
                            0.0, noise_std,
                            (len(sensor_ids), observed.shape[1]),
                        )
                        estimate = estimate_continuous_joint_two_nuisances(
                            noisy,
                            surface[:, :, :, sensor_ids],
                            range_mm,
                            lossless.TEMPLATE_BONE_SPEEDS,
                            lung_nodes,
                            initial_range_mm=0.0,
                            initial_bone=2400.0,
                            initial_lung=float(lung_nodes[1]),
                        )
                        estimates.append(estimate["range_shift_mm"])
                    error_summary = summarize_range_error_samples(
                        estimates, lossless.CLINICAL_TOLERANCE_MM
                    )
                    crb = waveform_fisher_crb_multi(
                        dr,
                        np.stack([db, dl]),
                        noise_std,
                        dt,
                    )
                    observed_subset = observed[sensor_ids]
                    residual = observed_subset - interpolated
                    rows.append({
                        "model": model,
                        "sensor_count": count,
                        "placement": placement,
                        "sensor_ids": sensor_ids,
                        "true_bone_speed_m_s": bone_speed,
                        "true_lung_speed_m_s": lung_speed,
                        "repetitions": MONTE_CARLO_REPETITIONS,
                        **error_summary,
                        "cell_pass": bool(
                            error_summary["clinical_pass_probability"]
                            >= CLINICAL_PASS_PROBABILITY
                        ),
                        "noiseless_range_error_mm": noiseless[
                            "range_shift_mm"
                        ],
                        "surrogate_self_range_error_mm": self_estimate[
                            "range_shift_mm"
                        ],
                        "template_relative_residual": float(
                            np.linalg.norm(residual)
                            / max(np.linalg.norm(observed_subset), 1e-30)
                        ),
                        "joint_marginalization_cost": crb[
                            "marginalization_cost_ratio"
                        ],
                        "joint_crb_std_mm": crb["marginal_std_mm"],
                        "empirical_std_to_crb_ratio": (
                            error_summary["std_mm"]
                            / max(crb["marginal_std_mm"], 1e-30)
                        ),
                        "rank": crb["rank"],
                        "weakest_sensor_snr_db": float(
                            np.min(snr_by_sensor[sensor_ids])
                        ),
                        "strongest_sensor_snr_db": float(
                            np.max(snr_by_sensor[sensor_ids])
                        ),
                    })
    return rows


def _directional_spread_deg(context, sensor_ids):
    return lossless._directional_spread_deg(
        context["sensors"], context["ground_truth"], sensor_ids
    )


def _placement_summaries(model, cells, surface, range_mm, lung_nodes, paths,
                         noise_std, dt, snr_by_sensor, context):
    rows = []
    for count in PLACEMENT_COUNTS:
        for placement, ordered_ids in PLACEMENT_SENSOR_IDS.items():
            sensor_ids = ordered_ids[:count]
            selected = [
                row for row in cells
                if row["sensor_count"] == count
                and row["placement"] == placement
            ]
            _, dr, db, dl = _derivatives_subset(
                surface, range_mm, lung_nodes, 2400.0,
                float(lung_nodes[1]), sensor_ids,
            )
            nominal_crb = waveform_fisher_crb_multi(
                dr, np.stack([db, dl]), noise_std, dt
            )
            passing = [row for row in selected if row["cell_pass"]]
            if passing:
                bone_span = float(np.ptp([
                    row["true_bone_speed_m_s"] for row in passing
                ]))
                lung_span = float(np.ptp([
                    row["true_lung_speed_m_s"] for row in passing
                ]))
            else:
                bone_span = 0.0
                lung_span = 0.0
            ratios = np.array([
                row["empirical_std_to_crb_ratio"] for row in selected
            ])
            rows.append({
                "model": model,
                "sensor_count": count,
                "placement": placement,
                "sensor_ids": sensor_ids,
                "joint_marginalization_cost": nominal_crb[
                    "marginalization_cost_ratio"
                ],
                "nominal_joint_crb_std_mm": nominal_crb[
                    "marginal_std_mm"
                ],
                "maximum_absolute_bias_mm": float(max(
                    abs(row["bias_mm"]) for row in selected
                )),
                "maximum_std_mm": float(max(
                    row["std_mm"] for row in selected
                )),
                "maximum_crb_std_mm": float(max(
                    row["joint_crb_std_mm"] for row in selected
                )),
                "maximum_absolute_error_p95_mm": float(max(
                    row["absolute_error_p95_mm"] for row in selected
                )),
                "minimum_clinical_pass_probability": float(min(
                    row["clinical_pass_probability"] for row in selected
                )),
                "passing_grid_points": len(passing),
                "total_grid_points": len(selected),
                "passing_fraction": len(passing) / len(selected),
                "passing_bone_span_m_s": bone_span,
                "passing_lung_span_m_s": lung_span,
                "median_empirical_std_to_crb_ratio": float(
                    np.median(ratios[np.isfinite(ratios)])
                ),
                "weakest_sensor_snr_db": float(
                    np.min(snr_by_sensor[sensor_ids])
                ),
                "strongest_sensor_snr_db": float(
                    np.max(snr_by_sensor[sensor_ids])
                ),
                "quiet_sensor_count": int(np.count_nonzero(
                    snr_by_sensor[sensor_ids] < QUIET_SENSOR_SNR_DB
                )),
                "directional_spread_deg": _directional_spread_deg(
                    context, sensor_ids
                ),
                "bone_path_span_mm": float(np.ptp(
                    paths["L_bone_mm"][sensor_ids]
                )),
                "lung_path_span_mm": float(np.ptp(
                    paths["L_lung_mm"][sensor_ids]
                )),
            })
    return rows


def _rank_correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return None

    def average_ranks(values):
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(values), dtype=float)
        sorted_values = values[order]
        start = 0
        while start < len(values):
            stop = start + 1
            while stop < len(values) and sorted_values[stop] == sorted_values[start]:
                stop += 1
            ranks[order[start:stop]] = 0.5 * (start + stop - 1)
            start = stop
        return ranks

    x_rank = average_ranks(x)
    y_rank = average_ranks(y)
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def _mechanism_check(summaries):
    passing = np.array([row["passing_fraction"] for row in summaries])
    maximum_std = np.array([row["maximum_std_mm"] for row in summaries])
    correlations = {
        "weakest_snr_vs_passing_fraction_spearman": _rank_correlation(
            [row["weakest_sensor_snr_db"] for row in summaries], passing
        ),
        "strongest_snr_vs_passing_fraction_spearman": _rank_correlation(
            [row["strongest_sensor_snr_db"] for row in summaries], passing
        ),
        "weakest_snr_vs_maximum_std_spearman": _rank_correlation(
            [row["weakest_sensor_snr_db"] for row in summaries], maximum_std
        ),
        "strongest_snr_vs_maximum_std_spearman": _rank_correlation(
            [row["strongest_sensor_snr_db"] for row in summaries], maximum_std
        ),
        "bone_path_span_vs_passing_fraction_spearman": _rank_correlation(
            [row["bone_path_span_mm"] for row in summaries], passing
        ),
        "lung_path_span_vs_passing_fraction_spearman": _rank_correlation(
            [row["lung_path_span_mm"] for row in summaries], passing
        ),
        "angular_spread_vs_passing_fraction_spearman": _rank_correlation(
            [row["directional_spread_deg"] for row in summaries], passing
        ),
    }
    band_values = [value for key, value in correlations.items()
                   if "passing_fraction" in key and value is not None]
    if not band_values:
        return {
            "correlations": correlations,
            "interpretation": (
                "all named placements have the same passing band, so neither "
                "signal availability nor path diversity explains a band advantage"
            ),
        }
    snr_values = [abs(correlations[key]) for key in (
        "weakest_snr_vs_passing_fraction_spearman",
        "strongest_snr_vs_passing_fraction_spearman",
    ) if correlations[key] is not None]
    path_values = [abs(correlations[key]) for key in (
        "bone_path_span_vs_passing_fraction_spearman",
        "lung_path_span_vs_passing_fraction_spearman",
        "angular_spread_vs_passing_fraction_spearman",
    ) if correlations[key] is not None]
    snr_strength = max(snr_values, default=0.0)
    path_strength = max(path_values, default=0.0)
    if snr_strength > path_strength + 0.15:
        interpretation = "signal availability is the stronger descriptive mechanism"
    elif path_strength > snr_strength + 0.15:
        interpretation = "path or angular diversity is the stronger descriptive mechanism"
    else:
        interpretation = "signal availability and path diversity are not separable in these nine named placements"
    return {"correlations": correlations, "interpretation": interpretation}


def _bias_diagnosis(cells, model):
    selected = [
        row for row in cells
        if row["model"] == model
        and row["sensor_count"] == 3
        and row["placement"] == "spread"
    ]
    profile = []
    for lung_speed in lossless.TRUTH_LUNG_SPEEDS:
        rows = [
            row for row in selected
            if row["true_lung_speed_m_s"] == lung_speed
        ]
        profile.append({
            "lung_speed_m_s": lung_speed,
            "mean_noise_bias_mm": float(np.mean([
                row["bias_mm"] for row in rows
            ])),
            "mean_noiseless_error_mm": float(np.mean([
                row["noiseless_range_error_mm"] for row in rows
            ])),
            "mean_surrogate_self_error_mm": float(np.mean([
                row["surrogate_self_range_error_mm"] for row in rows
            ])),
            "mean_template_relative_residual": float(np.mean([
                row["template_relative_residual"] for row in rows
            ])),
        })
    stripe = max(profile, key=lambda row: abs(row["mean_noiseless_error_mm"]))
    self_error = abs(stripe["mean_surrogate_self_error_mm"])
    real_error = abs(stripe["mean_noiseless_error_mm"])
    if self_error < 0.1 * real_error and real_error > 0.05:
        cause = (
            "geometry-dependent template-surface approximation error: the "
            "estimator is unbiased on its own continuous surface, while the "
            "independent full-wave forwards leave a residual that projects onto range"
        )
        aliasing = False
    elif self_error > 0.05:
        cause = "parameter aliasing inside the estimator surface"
        aliasing = True
    else:
        cause = "noise-induced nonlinear estimator bias"
        aliasing = False
    return {
        "model": model,
        "placement": "N=3 spread",
        "lung_speed_profile": profile,
        "cause": cause,
        "genuine_geometric_aliasing": aliasing,
    }


def _decision_statement(summaries):
    by_count = {}
    for count in PLACEMENT_COUNTS:
        rows = [row for row in summaries if row["sensor_count"] == count]
        by_count[count] = {
            "minimum_passing_grid_points": min(
                row["passing_grid_points"] for row in rows
            ),
            "maximum_passing_grid_points": max(
                row["passing_grid_points"] for row in rows
            ),
        }
    all_pass = all(
        row["passing_grid_points"] == row["total_grid_points"]
        for row in summaries
    )
    band_differs = any(
        values["minimum_passing_grid_points"]
        < values["maximum_passing_grid_points"]
        for values in by_count.values()
    )
    if band_differs:
        outcome = "a"
        statement = (
            "attenuation makes geometry clinically decisive: named placements "
            "have different speed-region passing bands"
        )
    elif all_pass:
        outcome = "b"
        statement = (
            "attenuation changes precision but every named placement still passes "
            "the full speed band; geometry is not clinically decisive here"
        )
    else:
        outcome = "c"
        statement = (
            "attenuation produces a common signal-availability failure rather than "
            "a placement-specific advantage"
        )
    return {"outcome": outcome, "statement": statement, "by_count": by_count}


def _precision_advantage(cells):
    rows = []
    for count in PLACEMENT_COUNTS:
        clustered = {
            (row["true_bone_speed_m_s"], row["true_lung_speed_m_s"]): row
            for row in cells
            if row["sensor_count"] == count
            and row["placement"] == "clustered"
        }
        diverse = {
            (row["true_bone_speed_m_s"], row["true_lung_speed_m_s"]): row
            for row in cells
            if row["sensor_count"] == count
            and row["placement"] == "diverse-path"
        }
        keys = sorted(clustered.keys() & diverse.keys())
        ratios = np.array([
            clustered[key]["std_mm"] ** 2
            / max(diverse[key]["std_mm"] ** 2, np.finfo(float).tiny)
            for key in keys
        ])
        rows.append({
            "sensor_count": count,
            "paired_speed_cells": len(keys),
            "clustered_to_diverse_variance_ratio_median": float(
                np.median(ratios)
            ),
            "clustered_to_diverse_variance_ratio_min": float(ratios.min()),
            "clustered_to_diverse_variance_ratio_max": float(ratios.max()),
            "diverse_has_lower_variance_cells": int(np.count_nonzero(
                ratios > 1.0
            )),
            "diverse_has_lower_variance_fraction": float(np.mean(ratios > 1.0)),
        })
    return rows


def _matrix(rows, field, count, placement):
    matrix = np.empty((
        len(lossless.TRUTH_BONE_SPEEDS),
        len(lossless.TRUTH_LUNG_SPEEDS),
    ))
    selected = [
        row for row in rows
        if row["sensor_count"] == count and row["placement"] == placement
    ]
    for row in selected:
        bone_index = int(np.flatnonzero(
            lossless.TRUTH_BONE_SPEEDS == row["true_bone_speed_m_s"]
        )[0])
        lung_index = int(np.flatnonzero(
            lossless.TRUTH_LUNG_SPEEDS == row["true_lung_speed_m_s"]
        )[0])
        matrix[bone_index, lung_index] = row[field]
    return matrix


def _plot_matrix(axis, matrix, title, *, cmap, vmin, vmax, fmt):
    image = axis.imshow(
        matrix, origin="lower", aspect="auto", cmap=cmap,
        vmin=vmin, vmax=vmax,
    )
    axis.set_xticks(
        np.arange(len(lossless.TRUTH_LUNG_SPEEDS)),
        lossless.TRUTH_LUNG_SPEEDS.astype(int),
    )
    axis.set_yticks(
        np.arange(len(lossless.TRUTH_BONE_SPEEDS)),
        lossless.TRUTH_BONE_SPEEDS.astype(int),
    )
    axis.set_xlabel("true lung speed (m/s)")
    axis.set_ylabel("true bone speed (m/s)")
    axis.set_title(title)
    threshold = vmin + 0.58 * (vmax - vmin)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            axis.text(
                column, row, format(value, fmt), ha="center", va="center",
                fontsize=7,
                color=(
                    "white"
                    if (
                        (vmin < 0 and abs(value) > 0.58 * max(abs(vmin), abs(vmax)))
                        or (vmin >= 0 and value > threshold)
                    )
                    else "#1f2933"
                ),
            )
    return image


def _write_figures(attenuated_cells, summaries, snr_rows):
    """Static chart contract: 25-cell heatmaps show signed bias and STD separately;
    SNR scatter tests sensor availability; a labeled placement scatter compares
    availability with the 95th-percentile error. Blue and orange are the two
    non-neutral roots; labels preserve the signed distinction without color."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    signed_cmap = LinearSegmentedColormap.from_list(
        "blue_white_orange", ["#1d4ed8", "#f8fafc", "#d97706"]
    )

    bias_limit = max(
        0.1, max(abs(row["bias_mm"]) for row in attenuated_cells)
    )
    std_limit = max(0.02, max(row["std_mm"] for row in attenuated_cells))
    fig, axes = plt.subplots(
        3, len(PLACEMENT_SENSOR_IDS), figsize=(18, 12), constrained_layout=True
    )
    for row_index, count in enumerate(PLACEMENT_COUNTS):
        for column_index, placement in enumerate(
                PLACEMENT_SENSOR_IDS):
            matrix = _matrix(
                attenuated_cells, "bias_mm", count, placement
            )
            image = _plot_matrix(
                axes[row_index, column_index], matrix,
                f"N={count} {placement}", cmap=signed_cmap,
                vmin=-bias_limit, vmax=bias_limit, fmt=".2f",
            )
    fig.colorbar(image, ax=axes, label="mean signed range bias (mm)", shrink=0.76)
    fig.suptitle("Attenuated joint estimator: bias", fontsize=15)
    fig.savefig(
        RESULTS / "attenuated_bias_heatmaps.png", dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(
        3, len(PLACEMENT_SENSOR_IDS), figsize=(18, 12), constrained_layout=True
    )
    for row_index, count in enumerate(PLACEMENT_COUNTS):
        for column_index, placement in enumerate(
                PLACEMENT_SENSOR_IDS):
            matrix = _matrix(
                attenuated_cells, "std_mm", count, placement
            )
            image = _plot_matrix(
                axes[row_index, column_index], matrix,
                f"N={count} {placement}", cmap="Blues",
                vmin=0.0, vmax=std_limit, fmt=".2f",
            )
    fig.colorbar(image, ax=axes, label="range standard deviation (mm)", shrink=0.76)
    fig.suptitle("Attenuated joint estimator: variance", fontsize=15)
    fig.savefig(
        RESULTS / "attenuated_std_heatmaps.png", dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    before = np.array([row["lossless_snr_db"] for row in snr_rows])
    after = np.array([row["attenuated_snr_db"] for row in snr_rows])
    lower = float(min(before.min(), after.min())) - 2.0
    upper = float(max(before.max(), after.max())) + 2.0
    fig, axis = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    axis.scatter(before, after, s=28, color="#2563eb", alpha=0.8)
    axis.plot([lower, upper], [lower, upper], color="#374151", linestyle="--")
    axis.axhline(QUIET_SENSOR_SNR_DB, color="#d97706", linewidth=1.3)
    axis.set(xlim=(lower, upper), ylim=(lower, upper),
             xlabel="lossless per-sensor SNR (dB)",
             ylabel="attenuated per-sensor SNR (dB)",
             title="Per-sensor SNR before and after attenuation")
    axis.grid(color="#d1d5db", linewidth=0.6, alpha=0.7)
    fig.savefig(RESULTS / "sensor_snr_before_after.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.6), constrained_layout=True)
    markers = {2: "o", 3: "s", 4: "^"}
    ordered = sorted(
        summaries,
        key=lambda row: (row["sensor_count"], row["placement"]),
    )
    positions = np.arange(len(ordered))
    labels = [
        f"N={row['sensor_count']} {row['placement']}" for row in ordered
    ]
    for position, row in zip(positions, ordered):
        for axis, field, title in (
            (axes[0], "weakest_sensor_snr_db", "Weakest sensor"),
            (axes[1], "strongest_sensor_snr_db", "Strongest sensor"),
        ):
            axis.scatter(
                row[field], position,
                marker=markers[row["sensor_count"]], s=70,
                color="#2563eb", edgecolor="#1f2933",
            )
            axis.annotate(
                f"{row['passing_grid_points']}/{row['total_grid_points']} pass",
                (row[field], position),
                xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8,
            )
            axis.set(
                xlabel=f"{title.lower()} SNR in placement (dB)",
                yticks=positions,
                yticklabels=labels,
                title=f"{title} availability and passing band",
            )
            axis.invert_yaxis()
            axis.grid(color="#d1d5db", linewidth=0.6, alpha=0.7)
    fig.savefig(RESULTS / "placement_robustness_vs_snr.png", dpi=180)
    plt.close(fig)


def _write_csv(path, rows, columns):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            values = {name: row[name] for name in columns}
            if "sensor_ids" in values:
                values["sensor_ids"] = " ".join(
                    str(value) for value in values["sensor_ids"]
                )
            writer.writerow(values)


def run():
    started = time.monotonic()
    RESULTS.mkdir(parents=True, exist_ok=True)
    context, support_audit = _load_context()
    attenuation = _attenuation_bundle(context)
    paths = lossless._load_wave_paths("clinical")
    nominal_lung = lossless._nominal_lung_speed(context)
    lung_nodes = np.array([450.0, nominal_lung, 750.0])
    range_mm = lossless.TEMPLATE_RANGE_VOX * lossless.DX_M * 1e3

    lossless_surface, lossless_dt = lossless._template_surface(
        context, lung_nodes
    )
    context["analysis_dt"] = lossless_dt
    context["analysis_nt"] = lossless_surface.shape[-1]
    attenuated_surface, attenuated_dt = _attenuated_template_surface(
        context, attenuation, lung_nodes
    )
    if not np.isclose(lossless_dt, attenuated_dt, rtol=0.0, atol=1e-15):
        raise RuntimeError("attenuated traces were not resampled to the analysis grid")
    lossless_truth, _ = _truth_traces(
        context, attenuation, lung_nodes, attenuated=False
    )
    attenuated_truth, _ = _truth_traces(
        context, attenuation, lung_nodes, attenuated=True
    )

    nominal_key = (2400.0, float(nominal_lung))
    lossless_nominal, _ = lossless._ensure_trace(
        context, "template", nominal_key[0], nominal_key[1], 0.0
    )
    attenuated_nominal, _ = _ensure_attenuated_trace(
        context, attenuation, nominal_key[0], nominal_key[1], 0.0
    )
    noise_std, lossless_snr, attenuated_snr, snr_rows = _snr_audit(
        lossless_nominal, attenuated_nominal, paths
    )

    lossless_group_costs = _group_costs(
        lossless_surface, range_mm, lung_nodes, paths, noise_std,
        lossless_dt, lossless_snr, "lossless",
    )
    attenuated_group_costs = _group_costs(
        attenuated_surface, range_mm, lung_nodes, paths, noise_std,
        attenuated_dt, attenuated_snr, "attenuated",
    )
    lossless_cells = _bias_variance_cells(
        "lossless", lossless_surface, lossless_truth, range_mm, lung_nodes,
        noise_std, lossless_dt, lossless_snr,
    )
    attenuated_cells = _bias_variance_cells(
        "attenuated", attenuated_surface, attenuated_truth, range_mm,
        lung_nodes, noise_std, attenuated_dt, attenuated_snr,
    )
    lossless_summaries = _placement_summaries(
        "lossless", lossless_cells, lossless_surface, range_mm, lung_nodes,
        paths, noise_std, lossless_dt, lossless_snr, context,
    )
    attenuated_summaries = _placement_summaries(
        "attenuated", attenuated_cells, attenuated_surface, range_mm,
        lung_nodes, paths, noise_std, attenuated_dt, attenuated_snr, context,
    )

    _write_figures(attenuated_cells, attenuated_summaries, snr_rows)
    cell_columns = (
        "model", "sensor_count", "placement", "sensor_ids",
        "true_bone_speed_m_s", "true_lung_speed_m_s", "repetitions",
        "bias_mm", "std_mm", "absolute_error_p95_mm",
        "clinical_pass_probability", "cell_pass",
        "noiseless_range_error_mm", "surrogate_self_range_error_mm",
        "template_relative_residual", "joint_marginalization_cost",
        "joint_crb_std_mm", "empirical_std_to_crb_ratio", "rank",
        "weakest_sensor_snr_db", "strongest_sensor_snr_db",
    )
    summary_columns = (
        "model", "sensor_count", "placement", "sensor_ids",
        "joint_marginalization_cost", "nominal_joint_crb_std_mm",
        "maximum_absolute_bias_mm", "maximum_std_mm",
        "maximum_crb_std_mm", "maximum_absolute_error_p95_mm",
        "minimum_clinical_pass_probability", "passing_grid_points",
        "total_grid_points", "passing_fraction", "passing_bone_span_m_s",
        "passing_lung_span_m_s", "median_empirical_std_to_crb_ratio",
        "weakest_sensor_snr_db", "strongest_sensor_snr_db",
        "quiet_sensor_count", "directional_spread_deg",
        "bone_path_span_mm", "lung_path_span_mm",
    )
    group_columns = (
        "model", "sensor_count", "group", "sensor_ids",
        "joint_marginalization_cost", "marginal_crb_std_mm", "rank",
        "condition_number_normalized", "weakest_sensor_snr_db",
        "strongest_sensor_snr_db", "bone_path_min_mm",
        "bone_path_max_mm", "lung_path_min_mm", "lung_path_max_mm",
    )
    snr_columns = tuple(snr_rows[0])
    _write_csv(
        RESULTS / "bias_variance_cells.csv",
        [*lossless_cells, *attenuated_cells], cell_columns,
    )
    _write_csv(
        RESULTS / "make_or_break_bias_variance.csv",
        [*lossless_summaries, *attenuated_summaries], summary_columns,
    )
    _write_csv(
        RESULTS / "joint_group_costs.csv",
        [*lossless_group_costs, *attenuated_group_costs], group_columns,
    )
    _write_csv(RESULTS / "sensor_snr.csv", snr_rows, snr_columns)

    decision = _decision_statement(attenuated_summaries)
    output = {
        "slice": "attenuation only; bias and variance separated",
        "unchanged": [
            "sound-speed truth grid", "density", "p0", "source support",
            "sensor locations", "pulse", "noise floor", "3D grid",
        ],
        "not_run": [
            "density uncertainty", "Gruneisen uncertainty", "sensor optimization",
            "dimensionality change",
        ],
        "dimensionality_record": (
            "The solver and sensor surface were full 3D throughout. No "
            "dimensionality transition occurred in this study."
        ),
        "attenuation_model": {
            "config_hash": attenuation.config_hash,
            "alpha_power_y": attenuation.alpha_power,
            "alpha_mode": attenuation.alpha_mode,
            "alpha_coeff_min": float(attenuation.alpha_coeff.min()),
            "alpha_coeff_max": float(attenuation.alpha_coeff.max()),
            "chen_correction": (
                "Chen et al. 2025 supplies no attenuation coefficient and "
                "explicitly excluded absorption from its k-Wave simulation."
            ),
            "sources": {
                "bone": "Pichardo 2011, DOI 10.1088/0031-9155/56/1/014, human skull-to-rib proxy",
                "lung": "Dunn 1986, DOI 10.1121/1.393818, canine 1 MHz-to-low-frequency proxy",
                "soft_tissue": "Patterson/Miller 2020, DOI 10.1016/j.ultrasmedbio.2020.01.031, bulk chest-wall proxy",
            },
            "limitation": (
                "One global frequency power is required by k-Wave. The fast "
                "3D backend applies the associated causal dispersion together "
                "with absorption. "
                "Coefficients are measured anchors, but their low-frequency and "
                "cross-tissue transfer is a labeled placeholder."
            ),
        },
        "support_audit": support_audit,
        "noise_model": {
            "fixed_noise_std_pa": noise_std,
            "attenuated_forward_cfl": ATTENUATION_CFL,
            "analysis_time_grid": (
                "attenuated forwards use a stricter stability timestep and are "
                "downsampled to the unchanged lossless estimator grid"
            ),
            "reference": (
                "30 dB at the median lossless nominal per-sensor RMS; the same "
                "absolute noise floor is used before and after attenuation"
            ),
            "quiet_sensor_threshold_db": QUIET_SENSOR_SNR_DB,
            "monte_carlo_repetitions_per_cell": MONTE_CARLO_REPETITIONS,
            "clinical_cell_pass_rule": (
                "at least 95% of noise realizations have absolute range error < 1.5 mm"
            ),
        },
        "snr_rows": snr_rows,
        "group_costs": [*lossless_group_costs, *attenuated_group_costs],
        "bias_diagnosis": {
            "lossless": _bias_diagnosis(lossless_cells, "lossless"),
            "attenuated": _bias_diagnosis(attenuated_cells, "attenuated"),
        },
        "placement_summaries": [
            *lossless_summaries, *attenuated_summaries,
        ],
        "attenuated_precision_advantage": _precision_advantage(
            attenuated_cells
        ),
        "signal_availability_mechanism": _mechanism_check(
            attenuated_summaries
        ),
        "decision": decision,
        "full_speed_sweep_run": True,
        "analysis_runtime_s": time.monotonic() - started,
        "sensor_optimization_run": False,
    }
    destination = RESULTS / "attenuation_decision.json"
    destination.write_text(
        json.dumps(output, indent=2, default=_json_default) + "\n"
    )
    print(f"Saved {destination}")
    print(decision["statement"])
    return output


if __name__ == "__main__":
    run()
