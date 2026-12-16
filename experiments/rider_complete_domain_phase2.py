"""Phase-2 sensor placement comparison on the complete RIDER domain."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import yaml


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import experiments.rider_complete_domain as complete
import experiments.rider_phase_a1 as phase_a1
from src.metric.rider_path_composition import (
    sensor_path_composition,
    summarize_range_error_samples,
)
from src.metric.rider_range_estimators import estimate_toa_axis
from src.pipeline.rider_baseline import (
    baseline_sensor_surface,
    rib_shadowed_contrast_surface,
)
from src.pipeline.rider_uncertainty import run_kwave_forward_3d
from src.source.temporal_pulse import apply_temporal_pulse


CONFIG_PATH = REPO / "config" / "rider_complete_domain_phase2.yaml"
_WORKER_CONTEXTS = None
_WORKER_TRUTHS = None


def _hash_file(path, block_size=1024 * 1024):
    digest = sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _load_config(path=CONFIG_PATH):
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported Phase-2 configuration")
    base_path = REPO / config["base_config"]
    if _hash_file(base_path) != config["base_config_sha256"]:
        raise RuntimeError("complete-domain base configuration hash changed")
    base_config = complete._load_config(base_path)
    metadata_path = (
        REPO / base_config["artifact_root"] / "domains" / "complete"
        / "metadata.json"
    )
    if _hash_file(metadata_path) != config["complete_metadata_sha256"]:
        raise RuntimeError("complete-domain metadata hash changed")
    metadata = json.loads(metadata_path.read_text())
    if metadata["named_placements"] != config["task_a"]["placements"]:
        raise RuntimeError("Phase-2 placements differ from complete-domain metadata")
    return config, base_config, metadata


def _pressure_scale():
    scale = phase_a1._load_config()["signal_scale"]
    return (
        float(scale["clinical_pulse_charge_pc"]) * 1e-12
        / float(scale["elementary_charge_c"])
        / float(scale["simulated_histories"])
    )


def _placement_sets(config):
    task = config["task_a"]
    result = {}
    for name, ordered in task["placements"].items():
        ids = np.asarray(ordered, dtype=int)
        for count in task["counts"]:
            result[(name, int(count))] = ids[:int(count)]
    result[("oracle", int(task["oracle_count"]))] = np.arange(
        int(task["oracle_count"]), dtype=int
    )
    return result


def _task_a_context(config, base_config):
    base = complete._task2_context(base_config)
    task = config["task_a"]
    output = REPO / base_config["artifact_root"] / "task2_physical_range"
    truths = {
        row["id"]: row for row in base["truths"]
        if row["id"] in task["truth_ids"]
    }
    if set(truths) != set(task["truth_ids"]):
        raise RuntimeError("not all frozen Phase-2 truths are available")
    truth_waveforms = {}
    for truth_id in task["truth_ids"]:
        saved = np.load(output / "cases" / truth_id / "trace.npz")
        if not np.isclose(float(saved["dt"]), base["dt"]):
            raise RuntimeError("Phase-2 truth and template time grids differ")
        truth_waveforms[truth_id] = apply_temporal_pulse(
            saved["traces"], base["dt"],
            float(task["pulse_fwhm_us"]) * 1e-6,
        ) * _pressure_scale()
    contexts = {}
    placements = _placement_sets(config)
    for key, sensor_ids in placements.items():
        context = dict(base)
        context["width_surface"] = base["width_surface"][:, :, sensor_ids]
        contexts[key] = context
    return {
        "contexts": contexts,
        "truth_waveforms": truth_waveforms,
        "truths": truths,
        "placements": placements,
        "dt": base["dt"],
    }


def _initialize_worker(contexts, truths):
    global _WORKER_CONTEXTS, _WORKER_TRUTHS
    _WORKER_CONTEXTS = contexts
    _WORKER_TRUTHS = truths


def _placement_trial(task):
    placement, count, truth_id, seed, noise_std = task
    key = (placement, int(count))
    context = _WORKER_CONTEXTS[key]
    sensor_ids = np.arange(context["width_surface"].shape[2])
    truth = _WORKER_TRUTHS[(key, truth_id)]
    observed = truth + np.random.default_rng(int(seed)).normal(
        0.0, float(noise_std), truth.shape
    )
    fit = phase_a1._a1_4_fit(context, "pulse_nuisance", observed, noise_std)
    return (
        float(fit["parameters"][0]),
        bool(fit["success"]),
        bool(fit["bound_stuck"]),
        int(len(sensor_ids)),
    )


def _error_summary(errors, tolerance):
    summary = summarize_range_error_samples(errors, tolerance)
    errors = np.asarray(errors, dtype=float)
    variance = float(np.var(errors, ddof=1))
    return {
        **summary,
        "rmse_mm": float(np.sqrt(np.mean(errors ** 2))),
        "variance_mm2": variance,
        "total_error_mm": float(np.sqrt(summary["bias_mm"] ** 2 + variance)),
    }


def _write_task_a_csv(path, rows):
    columns = [
        "placement", "sensor_count", "sensor_ids", "sample_count",
        "bias_mm", "std_mm", "variance_mm2", "rmse_mm", "total_error_mm",
        "overall_error_std_mm", "between_truth_bias_std_mm",
        "absolute_error_p95_mm", "clinical_pass_probability",
        "nonconvergence_rate", "bound_sticking_rate",
        "total_error_rank", "variance_rank",
    ]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **{key: row[key] for key in columns if key != "sensor_ids"},
                "sensor_ids": " ".join(str(value) for value in row["sensor_ids"]),
            })


def _reaggregate_task_a_rows(rows, counts):
    for row in rows:
        per_truth = row["per_truth"]
        within_variance = float(np.mean([
            condition["variance_mm2"] for condition in per_truth
        ]))
        row.setdefault("overall_error_std_mm", row["std_mm"])
        row["between_truth_bias_std_mm"] = float(np.std(
            [condition["bias_mm"] for condition in per_truth], ddof=1
        ))
        row["variance_mm2"] = within_variance
        row["std_mm"] = float(np.sqrt(within_variance))
        row["total_error_mm"] = float(np.sqrt(
            row["bias_mm"] ** 2 + within_variance
        ))
    for count in counts:
        candidates = [row for row in rows if row["sensor_count"] == count]
        for rank, row in enumerate(
                sorted(candidates, key=lambda item: item["total_error_mm"]), 1):
            row["total_error_rank"] = rank
        for rank, row in enumerate(
                sorted(candidates, key=lambda item: item["variance_mm2"]), 1):
            row["variance_rank"] = rank
    oracle = next(row for row in rows if row["placement"] == "oracle")
    oracle["total_error_rank"] = 1
    oracle["variance_rank"] = 1
    return rows


def run_task_a(config, base_config):
    output = REPO / config["artifact_root"]
    result_path = output / "task_a_placement_results.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        _reaggregate_task_a_rows(
            result["rows"], config["task_a"]["counts"]
        )
        _write_json(result_path, result)
        _write_task_a_csv(
            output / "task_a_placement_results.csv", result["rows"]
        )
        return result
    context = _task_a_context(config, base_config)
    task = config["task_a"]
    repetitions = int(task["monte_carlo_repetitions"])
    noise_std = float(task["absolute_noise_rms_pa"])
    worker_truths = {
        (key, truth_id): context["truth_waveforms"][truth_id][sensor_ids]
        for key, sensor_ids in context["placements"].items()
        for truth_id in task["truth_ids"]
    }
    rows = []
    raw_estimates = {}
    with mp.get_context("spawn").Pool(
        processes=int(task["worker_processes"]),
        initializer=_initialize_worker,
        initargs=(context["contexts"], worker_truths),
    ) as pool:
        for placement_index, (key, sensor_ids) in enumerate(
                context["placements"].items()):
            placement, count = key
            pooled_errors = []
            condition_rows = []
            converged = []
            bound_stuck = []
            for truth_index, truth_id in enumerate(task["truth_ids"]):
                truth = context["truths"][truth_id]
                tasks = [
                    (
                        placement, count, truth_id,
                        int(task["noise_seed"])
                        + placement_index * 10_000_000
                        + truth_index * 100_000 + trial,
                        noise_std,
                    )
                    for trial in range(repetitions)
                ]
                trials = pool.map(_placement_trial, tasks, chunksize=4)
                estimates = np.asarray([row[0] for row in trials])
                errors = estimates - float(truth["range_shift_mm"])
                pooled_errors.extend(errors)
                converged.extend(row[1] for row in trials)
                bound_stuck.extend(row[2] for row in trials)
                condition_rows.append({
                    "truth_id": truth_id,
                    "truth_range_shift_mm": float(truth["range_shift_mm"]),
                    **_error_summary(
                        errors, float(task["clinical_tolerance_mm"])
                    ),
                })
                raw_estimates[
                    f"{placement}_n{count}_{truth_id}"
                ] = estimates.astype(np.float32)
            summary = _error_summary(
                pooled_errors, float(task["clinical_tolerance_mm"])
            )
            rows.append({
                "placement": placement,
                "sensor_count": int(count),
                "sensor_ids": sensor_ids,
                "sample_count": int(len(pooled_errors)),
                **summary,
                "nonconvergence_rate": float(
                    1.0 - np.mean(np.asarray(converged, dtype=float))
                ),
                "bound_sticking_rate": float(np.mean(bound_stuck)),
                "per_truth": condition_rows,
            })
            print(
                f"Task A {placement} N={count}: "
                f"bias={summary['bias_mm']:.4f} mm "
                f"STD={summary['std_mm']:.4f} mm "
                f"RMSE={summary['rmse_mm']:.4f} mm",
                flush=True,
            )
    _reaggregate_task_a_rows(rows, task["counts"])
    result = {
        "status": "complete",
        "pulse_fwhm_us": float(task["pulse_fwhm_us"]),
        "absolute_noise_rms_pa": noise_std,
        "monte_carlo_repetitions_per_truth": repetitions,
        "physical_truth_count": len(task["truth_ids"]),
        "confidence_interval_coverage_used_for_ranking": False,
        "rows": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_json(result_path, result)
    _write_task_a_csv(output / "task_a_placement_results.csv", rows)
    np.savez_compressed(output / "task_a_raw_estimates.npz", **raw_estimates)
    return result


def select_contrast_sensors(config, base_config, metadata):
    complete.prepare_domain(base_config, "complete")
    domain_root = (
        REPO / base_config["artifact_root"] / "domains" / "complete"
    )
    body = np.load(domain_root / "body_mask.npy").astype(bool)
    labels = np.load(domain_root / "material_labels.npy", mmap_mode="r")
    bone = (labels == complete.BONE_TRABECULAR) | (
        labels == complete.BONE_CORTICAL
    )
    source = np.asarray(metadata["source_argmax_kji"], dtype=int)
    task = config["task_b"]
    dx = float(base_config["domain"]["grid_spacing_mm"])
    z_half = int(round(float(task["z_half_width_mm"]) / dx))
    count = int(task["sensors_per_contrast_group"])
    far_side, _ = baseline_sensor_surface(
        body, bone, source,
        arc_center_deg=float(task["far_side_arc_center_deg"]),
        arc_deg=float(task["far_side_arc_deg"]),
        z_half=z_half,
        pml=int(base_config["domain"]["pml_cells"]),
        max_sensors=count,
    )
    rib_shadowed = rib_shadowed_contrast_surface(
        body, bone, source,
        arc_center_deg=float(task["near_side_arc_center_deg"]),
        arc_deg=float(task["near_side_arc_deg"]),
        z_half=z_half,
        pml=int(base_config["domain"]["pml_cells"]),
        max_sensors=count,
    )
    if len(far_side) != count or len(rib_shadowed) != count:
        raise RuntimeError(
            f"expected {count} sensors per contrast group, found "
            f"{len(far_side)} far-side and {len(rib_shadowed)} rib-shadowed"
        )
    return {
        "far_side": far_side,
        "rib_shadowed_near_side": rib_shadowed,
    }


def _entry_point(body, source):
    k, j = (int(source[0]), int(source[1]))
    indices = np.where(body[k, j])[0]
    if not len(indices):
        raise RuntimeError("beam-axis body entry cannot be derived")
    return np.array([k, j, int(indices.min())], dtype=int)


def _contrast_snr_rows(groups, traces, noise_std):
    rms = np.sqrt(np.mean(traces ** 2, axis=1))
    peak = np.max(np.abs(traces), axis=1)
    rows = []
    start = 0
    for group, sensors in groups.items():
        for local_id, sensor in enumerate(sensors):
            trace_id = start + local_id
            rows.append({
                "group": group,
                "local_sensor_id": local_id,
                "k": int(sensor[0]),
                "j": int(sensor[1]),
                "i": int(sensor[2]),
                "rms_signal_pa": float(rms[trace_id]),
                "peak_signal_pa": float(peak[trace_id]),
                "rms_snr_db": float(20.0 * np.log10(
                    max(rms[trace_id], np.finfo(float).tiny) / noise_std
                )),
                "peak_snr_db": float(20.0 * np.log10(
                    max(peak[trace_id], np.finfo(float).tiny) / noise_std
                )),
            })
        start += len(sensors)
    return rows


def run_task_b(config, base_config, metadata):
    output = REPO / config["artifact_root"]
    result_path = output / "task_b_contrast_results.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    domain_root = (
        REPO / base_config["artifact_root"] / "domains" / "complete"
    )
    groups = select_contrast_sensors(config, base_config, metadata)
    analysis = np.load(domain_root / "sensors_kji.npy").astype(int)
    all_groups = {"near_side_oracle": analysis, **groups}
    sensors = np.vstack(list(all_groups.values()))
    sound_speed = np.load(domain_root / "sound_speed.npy", mmap_mode="r")
    density = np.load(domain_root / "density_solver.npy", mmap_mode="r")
    attenuation = np.load(domain_root / "attenuation.npy", mmap_mode="r")
    p0 = np.load(domain_root / "p0_template_e89p25.npy", mmap_mode="r")
    forward = run_kwave_forward_3d(
        sound_speed, density, p0, sensors,
        float(base_config["domain"]["grid_spacing_mm"]) * 1e-3,
        pml=int(base_config["domain"]["pml_cells"]),
        cfl=float(base_config["forward"]["cfl"]),
        c_reference=float(base_config["forward"]["c_reference_m_s"]),
        t_end_s=float(base_config["forward"]["frozen_t_end_us"]) * 1e-6,
        attenuation=attenuation,
        attenuation_power=float(metadata["attenuation_power"]),
        attenuation_mode=metadata["attenuation_mode"],
    )
    pulse_us = float(config["task_a"]["pulse_fwhm_us"])
    pulsed = apply_temporal_pulse(
        forward.traces, forward.dt, pulse_us * 1e-6
    ) * _pressure_scale()
    noise_std = float(config["task_a"]["absolute_noise_rms_pa"])
    snr_rows = _contrast_snr_rows(all_groups, pulsed, noise_std)
    body = np.load(domain_root / "body_mask.npy").astype(bool)
    source = np.asarray(metadata["source_argmax_kji"], dtype=int)
    entry = _entry_point(body, source)
    t = np.arange(forward.nt) * forward.dt
    localization = []
    offset = 0
    for group, group_sensors in all_groups.items():
        group_traces = pulsed[offset:offset + len(group_sensors)]
        estimate = estimate_toa_axis(
            group_traces, t, group_sensors, sound_speed, entry, source,
            float(base_config["domain"]["grid_spacing_mm"]) * 1e-3,
            start_frac=float(config["task_b"]["toa_start_fraction"]),
            end_frac=float(config["task_b"]["toa_end_fraction"]),
            n_candidates=int(config["task_b"]["toa_candidates"]),
        )
        axis_length_mm = float(np.linalg.norm(source - entry)) * float(
            base_config["domain"]["grid_spacing_mm"]
        )
        localization.append({
            "group": group,
            "sensor_count": int(len(group_sensors)),
            "estimated_axis_fraction": float(estimate["fraction"]),
            "signed_range_error_mm": float(
                (estimate["fraction"] - 1.0) * axis_length_mm
            ),
            "absolute_range_error_mm": float(
                abs(estimate["fraction"] - 1.0) * axis_length_mm
            ),
            "median_absolute_timing_residual_us": float(
                estimate["median_absolute_timing_residual_s"] * 1e6
            ),
            "estimator": "nominal-map latest-arrival TOA axis diagnostic",
        })
        offset += len(group_sensors)
    labels = np.load(domain_root / "material_labels.npy", mmap_mode="r")
    path_rows = {}
    for group, group_sensors in groups.items():
        path_rows[group] = sensor_path_composition(
            labels, source, group_sensors,
            float(base_config["domain"]["grid_spacing_mm"]),
        )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "task_b_contrast_forward.npz",
        traces=forward.traces.astype(np.float32),
        pulsed_traces_pa=pulsed.astype(np.float32),
        sensors_kji=sensors.astype(np.int16),
        dt=forward.dt,
        nt=forward.nt,
        runtime_s=forward.runtime_s,
    )
    result = {
        "status": "complete",
        "forward_count": 1,
        "forward_runtime_s": forward.runtime_s,
        "pulse_fwhm_us": pulse_us,
        "absolute_noise_rms_pa": noise_std,
        "single_sensor_localization_identifiable_with_timing_nuisance": False,
        "localization_scope": (
            "Group-level nominal-map TOA diagnostic; a physical range-template "
            "fit for new sensors would require additional forwards."
        ),
        "groups": groups,
        "per_sensor_snr": snr_rows,
        "group_localization": localization,
        "path_composition": path_rows,
    }
    _write_json(result_path, result)
    with (output / "task_b_per_sensor_snr.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(snr_rows[0]))
        writer.writeheader()
        writer.writerows(snr_rows)
    return result


def run_task_c_preflight(config):
    task = config["task_c"]
    library_forwards = (
        int(task["range_template_count"])
        * len(task["bone_speed_nodes_m_s"])
        * len(task["lung_speed_nodes_m_s"])
    )
    total_forwards = library_forwards + int(
        task["independent_off_grid_truth_count"]
    )
    forward_s = float(task["measured_forward_wall_time_s"])
    hours = total_forwards * forward_s / 3600.0
    result = {
        "library_forwards": library_forwards,
        "independent_truth_forwards": int(
            task["independent_off_grid_truth_count"]
        ),
        "total_forwards": total_forwards,
        "measured_seconds_per_forward": forward_s,
        "estimated_solver_hours": hours,
        "budget_hours": float(task["budget_hours"]),
        "authorized_to_run": bool(hours <= float(task["budget_hours"])),
        "decision": (
            "authorized" if hours <= float(task["budget_hours"])
            else "stop-and-report"
        ),
    }
    output = REPO / config["artifact_root"]
    _write_json(output / "task_c_preflight.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=[
            "task-a", "contrast-preflight", "task-b", "task-c-preflight",
        ]
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    config, base_config, metadata = _load_config(args.config)
    if args.stage == "task-a":
        result = run_task_a(config, base_config)
    elif args.stage == "contrast-preflight":
        result = select_contrast_sensors(config, base_config, metadata)
    elif args.stage == "task-b":
        result = run_task_b(config, base_config, metadata)
    else:
        result = run_task_c_preflight(config)
    print(json.dumps(result, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
