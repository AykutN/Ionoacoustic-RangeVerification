"""Run RIDER range verification on an anatomically complete acoustic domain."""
from __future__ import annotations

import argparse
import multiprocessing as mp
from hashlib import sha256
import json
from pathlib import Path
import resource
import csv
import sys
import time

import numpy as np
import yaml
from scipy.signal import hilbert


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.rider_complete_domain import (
    acoustic_margin_mm,
    complete_domain_definition,
    domain_definition_from_bounds,
    expanded_domain_definition,
    extract_domain,
    isotropic_kji_to_lps,
    lps_to_isotropic_kji,
    thoracic_bone_cage,
)
from src.data.rider_loader import (
    RiderCase,
    body_mask,
    compute_crop,
    load_ct_volume,
    load_tumor_mask,
    lung_mask,
)
from src.maps.hu_to_acoustic import TISSUE_HU_MAX
from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    build_rider_acoustic_maps,
    build_rider_attenuation_map,
    regularize_density_for_solver,
)
from src.pipeline.rider_baseline import (
    baseline_sensor_surface,
    build_p0,
    resample_to_isotropic,
)
from src.pipeline.rider_uncertainty import (
    forward_result_from_input_traces,
    run_kwave_forward_3d,
    run_kwave_time_reversal_3d,
)
from src.source.temporal_pulse import apply_temporal_pulse
from src.metric.rider_phase_a1 import summarize_estimator_trials
from src.metric.rider_path_composition import sensor_path_composition

import experiments.rider_physical_range_templates as physical_range


CONFIG_PATH = REPO / "config" / "rider_complete_domain.yaml"
_TASK2_CONTEXT = None


def _load_config(path=CONFIG_PATH):
    config = yaml.safe_load(Path(path).read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported complete-domain configuration")
    return config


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


def _hash_file(path, block_size=1024 * 1024):
    digest = sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _rss_mb(usage):
    divisor = 1024.0 ** 2 if sys.platform == "darwin" else 1024.0
    return float(usage.ru_maxrss) / divisor


def _load_anatomy(config):
    case = RiderCase.load()
    ct = load_ct_volume(case.primary_ct_dir())
    tumor = load_tumor_mask(
        case.tumor_seg_dir(), ct,
        expect_ct_uid=case.cfg["tumor_seg"]["references_ct_uid"],
    )
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    spacing_zyx = (
        abs(float(ct.spacing_xyz_mm[2])),
        float(ct.spacing_xyz_mm[1]),
        float(ct.spacing_xyz_mm[0]),
    )
    cage = thoracic_bone_cage(
        ct.hu, body, lung, spacing_zyx,
        max_lung_distance_mm=config["domain"][
            "thoracic_bone_max_lung_distance_mm"
        ],
    )
    return case, ct, tumor, body, lung, cage


def _old_domain_definition(case, ct, tumor, body, grid_spacing_mm):
    crop = compute_crop(case, ct, tumor, body)
    bounds = tuple(
        (int(axis.start), int(axis.stop - 1)) for axis in crop.idx
    )
    return domain_definition_from_bounds(
        "old", ct, bounds, grid_spacing_mm=grid_spacing_mm
    )


def _domain_definitions(config, anatomy):
    case, ct, tumor, body, lung, cage = anatomy
    domain = config["domain"]
    dx = float(domain["grid_spacing_mm"])
    margin = acoustic_margin_mm(
        pml_cells=domain["pml_cells"],
        grid_spacing_mm=dx,
        wavelengths=domain["margin_wavelengths"],
        reference_speed_m_s=domain["margin_reference_speed_m_s"],
        reference_frequency_hz=domain["margin_reference_frequency_hz"],
    )
    complete = complete_domain_definition(
        ct, lung, cage, grid_spacing_mm=dx, margin_mm=margin
    )
    return {
        "old": _old_domain_definition(case, ct, tumor, body, dx),
        "complete": complete,
        "expanded_aligned_50pct": expanded_domain_definition(
            ct, complete, grid_spacing_mm=dx, volume_factor=1.5
        ),
    }


def _domain_dict(domain):
    return {
        "name": domain.name,
        "bounds_zyx": domain.bounds_zyx,
        "native_shape_zyx": domain.native_shape_zyx,
        "isotropic_shape_zyx": domain.isotropic_shape_zyx,
        "isotropic_voxels": int(np.prod(domain.isotropic_shape_zyx)),
        "origin_xyz_mm": domain.origin_xyz_mm,
        "extent_xyz_mm": domain.extent_xyz_mm,
        "margin_mm": domain.margin_mm,
        "padded_faces": domain.padded_faces,
        "lattice_parent": domain.lattice_parent,
    }


def run_preflight(config):
    anatomy = _load_anatomy(config)
    _, ct, _, body, lung, cage = anatomy
    domains = _domain_definitions(config, anatomy)
    complete_voxels = int(np.prod(domains["complete"].isotropic_shape_zyx))
    forward = config["forward"]
    old_bytes_per_voxel = (
        float(forward["old_measured_peak_rss_mb"]) * 1024.0 ** 2
        / int(forward["old_measured_voxels"])
    )
    estimate_bytes = complete_voxels * old_bytes_per_voxel
    conservative_bytes = estimate_bytes * float(forward["ram_safety_factor"])
    root = REPO / config["artifact_root"]
    previous_path = root / "preflight.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    result = {
        "subject": config["subject"],
        "ct_shape_zyx": ct.hu.shape,
        "ct_spacing_xyz_mm": ct.spacing_xyz_mm,
        "mask_voxels": {
            "body": int(body.sum()),
            "both_lungs": int(lung.sum()),
            "thoracic_bone_cage": int(cage.sum()),
            "all_hu_derived_bone": int((body & (ct.hu > TISSUE_HU_MAX)).sum()),
        },
        "thoracic_bone_retained_fraction": float(
            cage.sum() / max((body & (ct.hu > TISSUE_HU_MAX)).sum(), 1)
        ),
        "domains": {key: _domain_dict(value) for key, value in domains.items()},
        "ram_estimate": {
            "old_empirical_bytes_per_voxel": old_bytes_per_voxel,
            "linear_estimate_gib": estimate_bytes / 1024.0 ** 3,
            "conservative_estimate_gib": conservative_bytes / 1024.0 ** 3,
            "installed_ram_gib": 36.0,
        },
        "measured_nominal_forward_wall_time_s": previous.get(
            "measured_nominal_forward_wall_time_s"
        ),
        "dense_node_budget": previous.get("dense_node_budget"),
        "dense_node_count_chosen": previous.get("dense_node_count_chosen"),
    }
    _write_json(root / "preflight.json", result)
    print(json.dumps(result, indent=2, default=_json_default))
    return result


def _resample(array, spacing_zyx, dx, *, order, dtype):
    return resample_to_isotropic(array, spacing_zyx, dx, order=order).astype(dtype)


def _case_metrics(config, case_id):
    root = REPO / config["physical_range_root"]
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    return next(row for row in rows if row["id"] == case_id)


def _dose_path(config, case_id):
    return REPO / config["physical_range_root"] / "cases" / case_id / "dose.bin"


def _physical_config(config):
    physical = physical_range._load_config()
    known = {case["id"] for case in physical_range._all_cases(physical)}
    additions = [
        {
            "id": "a1_interp_truth_e89p00",
            "energy_mev": 89.0,
            "seed": 890541,
        },
        *config["task2"]["revealed_lockbox_truths"],
    ]
    physical["truth"] = [
        *physical["truth"],
        *(case for case in additions if case["id"] not in known),
    ]
    return physical


def _build_source(config, ct, body, maps_native, domain, case_id, destination):
    dose = np.memmap(
        _dose_path(config, case_id), dtype=np.float64, mode="r", shape=ct.hu.shape
    )
    dose_domain = extract_domain(dose, domain, fill_value=0.0)
    body_domain = extract_domain(body, domain, fill_value=False)
    p0_native = build_p0(
        dose_domain, maps_native.density, body_domain, gamma=0.20
    )
    spacing_zyx = (
        abs(float(ct.spacing_xyz_mm[2])),
        float(ct.spacing_xyz_mm[1]),
        float(ct.spacing_xyz_mm[0]),
    )
    dx = float(config["domain"]["grid_spacing_mm"])
    p0 = _resample(p0_native, spacing_zyx, dx, order=1, dtype=np.float32)
    np.save(destination, p0)
    return p0


def _complete_source_metrics(config, physical, ct, tumor, case_id):
    dose = np.memmap(
        _dose_path(config, case_id), dtype=np.float64, mode="r", shape=ct.hu.shape
    )
    metrics = physical_range._dose_metrics(
        dose, ct, tumor,
        int(physical["analysis"]["transverse_half_window_voxels"]),
    )
    return {
        key: value for key, value in metrics.items()
        if key not in {"x_mm", "integrated_depth_dose"}
    }


def prepare_task2_sources(config):
    physical = _physical_config(config)
    physical_root = REPO / config["physical_range_root"]
    physical_range.prepare(physical, physical_root)
    physical_range.run_topas(physical, physical_root)
    prepare_domain(config, "complete")
    anatomy = _load_anatomy(config)
    _, ct, tumor, body, lung, _ = anatomy
    domain = _domain_definitions(config, anatomy)["complete"]
    hu_domain = extract_domain(ct.hu, domain, fill_value=-1000.0)
    body_domain = extract_domain(body, domain, fill_value=False)
    lung_domain = extract_domain(lung, domain, fill_value=False)
    bone_domain = body_domain & (hu_domain > TISSUE_HU_MAX)
    maps = build_rider_acoustic_maps(
        hu_domain, body_domain, lung_domain, bone_mask=bone_domain,
        scenario_id="nominal",
    )
    output = REPO / config["artifact_root"] / "task2_physical_range"
    rows = []
    for case in physical_range._all_cases(physical):
        case_root = output / "cases" / case["id"]
        case_root.mkdir(parents=True, exist_ok=True)
        p0_path = case_root / "p0.npy"
        if not p0_path.exists():
            _build_source(
                config, ct, body, maps, domain, case["id"], p0_path
            )
        metrics = _complete_source_metrics(
            config, physical, ct, tumor, case["id"]
        )
        rows.append({
            "id": case["id"],
            "role": case["role"],
            "energy_mev": float(case["energy_mev"]),
            "seed": int(case["seed"]),
            **metrics,
        })
    nominal_x = next(
        row["bragg_x_mm"] for row in rows if row["id"] == "template_e89p25"
    )
    for row in rows:
        row["range_shift_mm"] = float(row["bragg_x_mm"] - nominal_x)
        _write_json(output / "cases" / row["id"] / "source_metrics.json", row)
    summary = {"cases": rows, "synthetic_source_shift_used": False}
    _write_json(output / "source_summary.json", summary)
    return summary


def run_task2_library(config):
    summary = prepare_task2_sources(config)
    output = REPO / config["artifact_root"] / "task2_physical_range"
    complete = REPO / config["artifact_root"] / "domains" / "complete"
    metadata = json.loads((complete / "metadata.json").read_text())
    sensors = np.load(complete / "sensors_kji.npy").astype(int)
    analysis_indices = np.load(complete / "analysis_trace_indices.npy").astype(int)
    arrays = {
        name: np.load(complete / f"{name}.npy", mmap_mode="r")
        for name in ("sound_speed", "density_solver", "attenuation")
    }
    for row in summary["cases"]:
        destination = output / "cases" / row["id"] / "trace.npz"
        if destination.exists():
            print(f"Complete-domain trace cached: {row['id']}", flush=True)
            continue
        if row["id"] == "template_e89p25":
            nominal = np.load(complete / "trace_template_e89p25.npz")
            np.savez_compressed(
                destination,
                traces=nominal["traces"][analysis_indices].astype(np.float32),
                dt=float(nominal["dt"]), nt=int(nominal["nt"]),
                sensors=sensors, runtime_s=float(nominal["runtime_s"]),
                reused_nominal_union=True,
            )
            continue
        p0 = np.load(
            output / "cases" / row["id"] / "p0.npy", mmap_mode="r"
        )
        forward = run_kwave_forward_3d(
            arrays["sound_speed"], arrays["density_solver"], p0, sensors,
            float(config["domain"]["grid_spacing_mm"]) * 1e-3,
            pml=int(config["domain"]["pml_cells"]),
            cfl=float(config["forward"]["cfl"]),
            c_reference=float(config["forward"]["c_reference_m_s"]),
            t_end_s=float(config["forward"]["frozen_t_end_us"]) * 1e-6,
            attenuation=arrays["attenuation"],
            attenuation_power=float(metadata["attenuation_power"]),
            attenuation_mode=metadata["attenuation_mode"],
        )
        np.savez_compressed(
            destination, traces=forward.traces.astype(np.float32),
            dt=forward.dt, nt=forward.nt, sensors=sensors,
            runtime_s=forward.runtime_s, reused_nominal_union=False,
        )
        print(
            f"Complete-domain forward {row['id']}: {forward.runtime_s:.1f}s",
            flush=True,
        )
    return summary


def _task2_estimator_config(config):
    estimation = config["estimation"]
    return {
        "estimation": {
            "amplitude_bounds": estimation["amplitude_bounds"],
            "max_function_evaluations": estimation["max_function_evaluations"],
        },
        "pulse_mismatch": {
            "timing_offset_bound_us": estimation["pulse_timing_bound_us"],
        },
    }


def _task2_context(config):
    import experiments.rider_phase_a1 as phase_a1

    output = REPO / config["artifact_root"] / "task2_physical_range"
    rows = json.loads((output / "source_summary.json").read_text())["cases"]
    by_id = {row["id"]: row for row in rows}
    templates = sorted(
        (by_id[case_id] for case_id in config["task2"]["templates"]),
        key=lambda row: row["range_shift_mm"],
    )
    truth_ids = [
        *config["task2"]["independent_truths"],
        *(row["id"] for row in config["task2"]["revealed_lockbox_truths"]),
    ]
    truths = [by_id[case_id] for case_id in truth_ids]
    raw_templates = []
    dt = None
    for row in templates:
        saved = np.load(output / "cases" / row["id"] / "trace.npz")
        raw_templates.append(np.asarray(saved["traces"], dtype=float))
        candidate_dt = float(saved["dt"])
        if dt is not None and not np.isclose(candidate_dt, dt):
            raise RuntimeError("complete-domain traces do not share one time grid")
        dt = candidate_dt
    raw_templates = np.stack(raw_templates)
    widths = np.asarray(config["estimation"]["pulse_width_grid_us"], dtype=float)
    padding = int(config["estimation"]["pulse_support_padding_samples"])
    padding_us = padding * dt * 1e6
    width_grid = np.unique(np.r_[
        widths[0] - padding_us, widths, widths[-1] + padding_us,
    ])
    phase_config = phase_a1._load_config()
    scale_config = phase_config["signal_scale"]
    scale = (
        float(scale_config["clinical_pulse_charge_pc"]) * 1e-12
        / float(scale_config["elementary_charge_c"])
        / float(scale_config["simulated_histories"])
    )
    width_surface = np.stack([
        np.stack([
            apply_temporal_pulse(trace, dt, width_us * 1e-6)
            for trace in raw_templates
        ])
        for width_us in width_grid
    ]) * scale
    truth_waveforms = {}
    for pulse in config["estimation"]["pulse_truths"]:
        for truth in truths:
            saved = np.load(output / "cases" / truth["id"] / "trace.npz")
            truth_waveforms[(pulse["id"], truth["id"])] = (
                apply_temporal_pulse(
                    saved["traces"], float(saved["dt"]),
                    float(pulse["fwhm_us"]) * 1e-6,
                ) * scale
            )
    ranges = np.asarray([row["range_shift_mm"] for row in templates])
    fractions = np.asarray(
        config["estimation"]["initial_range_fractions"], dtype=float
    )
    range_starts = ranges.min() + fractions * (ranges.max() - ranges.min())
    starts = np.column_stack([
        range_starts,
        np.asarray(config["estimation"]["nuisance_width_starts_us"]),
        np.asarray(config["estimation"]["nuisance_timing_starts_us"]),
    ])
    return {
        "config": _task2_estimator_config(config),
        "templates": templates,
        "truths": truths,
        "ranges": ranges,
        "width_grid_us": width_grid,
        "width_surface": width_surface,
        "truth_waveforms": truth_waveforms,
        "dt": dt,
        "nuisance_starts": starts,
        "range_starts": range_starts[:, None],
        "range_interpolation": "nearest_three_node_local_quadratic",
        "scale": scale,
    }


def _task2_trial(task):
    import experiments.rider_phase_a1 as phase_a1

    pulse_id, truth_id, averaging, trial, seed = task
    context = _TASK2_CONTEXT
    noise_std = 0.027 / np.sqrt(int(averaging))
    truth = context["truth_waveforms"][(pulse_id, truth_id)]
    observed = truth + np.random.default_rng(int(seed)).normal(
        0.0, noise_std, truth.shape
    )
    fit = phase_a1._a1_4_fit(context, "pulse_nuisance", observed, noise_std)
    return (
        float(fit["parameters"][0]), bool(fit["success"]),
        bool(fit["bound_stuck"]), np.asarray(fit["confidence_interval"][0]),
    )


def _initialize_task2_worker(context):
    global _TASK2_CONTEXT
    _TASK2_CONTEXT = context


def _task2_gates(config, summary):
    estimation = config["estimation"]
    coverage = float(summary["interval_empirical_coverage"])
    return {
        "clinical": (
            1.0 - float(summary["clinical_exceedance_rate"])
            >= float(estimation["clinical_probability_min"])
        ),
        "stability": (
            float(summary["nonconvergence_rate"])
            <= float(estimation["nonconvergence_rate_max"])
            and float(summary["bound_sticking_rate"])
            <= float(estimation["bound_sticking_rate_max"])
        ),
        "coverage": (
            float(estimation["coverage_bounds"][0]) <= coverage
            <= float(estimation["coverage_bounds"][1])
        ),
    }


def run_task2_estimation(config):
    global _TASK2_CONTEXT
    context = _task2_context(config)
    _TASK2_CONTEXT = context
    repetitions = int(config["estimation"]["monte_carlo_repetitions"])
    tolerance = float(config["estimation"]["clinical_tolerance_mm"])
    rows = []
    workers = int(config["estimation"]["worker_processes"])
    with mp.get_context("spawn").Pool(
        processes=workers,
        initializer=_initialize_task2_worker,
        initargs=(context,),
    ) as pool:
        for averaging in config["estimation"]["averaging_counts"]:
            condition_rows = []
            for pulse_index, pulse in enumerate(config["estimation"]["pulse_truths"]):
                for truth_index, truth in enumerate(context["truths"]):
                    tasks = [
                        (
                            pulse["id"], truth["id"], int(averaging), trial,
                            int(config["task2"]["noise_seed"])
                            + int(averaging) * 1_000_000
                            + pulse_index * 100_000
                            + truth_index * 10_000 + trial,
                        )
                        for trial in range(repetitions)
                    ]
                    trials = pool.map(_task2_trial, tasks, chunksize=4)
                    estimates = np.asarray([row[0] for row in trials])
                    summary = summarize_estimator_trials(
                        estimates, float(truth["range_shift_mm"]), tolerance,
                        converged=np.asarray([row[1] for row in trials]),
                        bound_stuck=np.asarray([row[2] for row in trials]),
                        confidence_intervals=np.asarray([row[3] for row in trials]),
                    )
                    gates = _task2_gates(config, summary)
                    condition_rows.append({
                        "pulse_id": pulse["id"],
                        "truth_id": truth["id"],
                        "truth_fwhm_us": float(pulse["fwhm_us"]),
                        "truth_range_shift_mm": float(truth["range_shift_mm"]),
                        **summary, "gates": gates,
                        "all_gates_pass": bool(all(gates.values())),
                    })
                    print(
                        f"Task2 A={averaging} {pulse['id']} {truth['id']}: "
                        f"bias={summary['bias_mm']:.3f} mm "
                        f"RMSE={summary['rmse_mm']:.3f} mm "
                        f"coverage={summary['interval_empirical_coverage']:.3f}",
                        flush=True,
                    )
            rows.append({
                "averaging_count": int(averaging),
                "conditions": condition_rows,
                "passes_every_condition": bool(all(
                    row["all_gates_pass"] for row in condition_rows
                )),
            })
    feasible = [row["averaging_count"] for row in rows if row["passes_every_condition"]]
    result = {
        "status": "pass" if feasible else "stop-and-report",
        "estimator": "physical-range local-quadratic pulse-width/timing nuisance",
        "absolute_noise_rms_pa": 0.027,
        "synthetic_range_shift_used": False,
        "feasible_averaging_counts": feasible,
        "frozen_A_star": max(feasible) if feasible else None,
        "curve": rows,
    }
    output = REPO / config["artifact_root"] / "task2_physical_range"
    _write_json(output / "estimation.json", result)
    np.savez_compressed(
        output / "waveform_examples.npz",
        template_ranges_mm=context["ranges"],
        template_width_surface=context["width_surface"].astype(np.float32),
        width_grid_us=context["width_grid_us"], dt=context["dt"],
    )
    return result


def package_figure_inputs(config):
    import experiments.rider_phase_a1 as phase_a1

    root = REPO / config["artifact_root"]
    task2_root = root / "task2_physical_range"
    estimation = json.loads((task2_root / "estimation.json").read_text())
    rows = []
    for averaging_row in estimation["curve"]:
        for condition in averaging_row["conditions"]:
            rows.append({
                "averaging_count": averaging_row["averaging_count"],
                **{
                    key: value for key, value in condition.items()
                    if key != "gates"
                },
                **{
                    f"gate_{key}": value
                    for key, value in condition["gates"].items()
                },
            })
    with (task2_root / "per_averaging_condition.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    domain_root = root / "domains" / "complete"
    metadata = json.loads((domain_root / "metadata.json").read_text())
    labels = np.load(domain_root / "material_labels.npy", mmap_mode="r")
    sensors = np.load(domain_root / "sensors_kji.npy").astype(int)
    source = np.asarray(metadata["source_argmax_kji"], dtype=float)
    paths = sensor_path_composition(
        labels, source, sensors, float(config["domain"]["grid_spacing_mm"])
    )
    np.savez_compressed(task2_root / "per_sensor_path_composition.npz", **paths)
    np.savez_compressed(
        task2_root / "sensor_placement_geometry.npz",
        sensors_kji=sensors,
        sensors_lps_xyz_mm=np.load(domain_root / "sensors_lps_xyz_mm.npy"),
        source_kji=source,
        source_lps_xyz_mm=np.asarray(metadata["source_argmax_lps_xyz_mm"]),
        **{
            f"placement_{name.replace('-', '_')}": np.asarray(indices, dtype=int)
            for name, indices in config["sensor_geometry"]["named_placements"].items()
        },
    )

    context = _task2_context(config)
    examples = {}
    for pulse_index, pulse in enumerate(config["estimation"]["pulse_truths"]):
        truth = context["truths"][1]
        noise = np.random.default_rng(
            int(config["task2"]["noise_seed"]) + pulse_index * 100_000
        ).normal(0.0, 0.027, context["truth_waveforms"][(pulse["id"], truth["id"])].shape)
        observed = context["truth_waveforms"][(pulse["id"], truth["id"])] + noise
        fit = phase_a1._a1_4_fit(context, "pulse_nuisance", observed, 0.027)
        fitted = phase_a1._pulse_nuisance_model(context, fit["parameters"])[0]
        prefix = pulse["id"]
        examples[f"{prefix}_observed"] = observed.astype(np.float32)
        examples[f"{prefix}_fitted"] = (fit["amplitude"] * fitted).astype(np.float32)
        examples[f"{prefix}_parameters"] = np.asarray(fit["parameters"], dtype=float)
    np.savez_compressed(
        task2_root / "observed_vs_fitted_examples.npz", dt=context["dt"], **examples
    )
    result = {
        "per_averaging_table": "per_averaging_condition.csv",
        "path_composition": "per_sensor_path_composition.npz",
        "sensor_geometry": "sensor_placement_geometry.npz",
        "waveform_examples": "observed_vs_fitted_examples.npz",
    }
    _write_json(task2_root / "figure_inputs.json", result)
    return result


def run_representative_time_reversal(config):
    import experiments.rider_phase_a1 as phase_a1

    root = REPO / config["artifact_root"]
    domain_root = root / "domains" / "complete"
    output = root / "task2_physical_range" / "time_reversal_slice.npz"
    if output.exists():
        return {"output": str(output.relative_to(REPO)), "cached": True}
    metadata = json.loads((domain_root / "metadata.json").read_text())
    saved = np.load(domain_root / "trace_template_e89p25.npz")
    trace_indices = np.load(domain_root / "analysis_trace_indices.npy").astype(int)
    sensors = np.load(domain_root / "sensors_kji.npy").astype(int)
    sound_speed = np.load(domain_root / "sound_speed.npy", mmap_mode="r")
    density = np.load(domain_root / "density_solver.npy", mmap_mode="r")
    dt = float(saved["dt"])
    phase_config = phase_a1._load_config()
    scale_config = phase_config["signal_scale"]
    pressure_scale = (
        float(scale_config["clinical_pulse_charge_pc"]) * 1e-12
        / float(scale_config["elementary_charge_c"])
        / float(scale_config["simulated_histories"])
    )
    pulse_fwhm_us = 3.7
    pulsed_traces = apply_temporal_pulse(
        np.asarray(saved["traces"])[trace_indices], dt, pulse_fwhm_us * 1e-6
    ) * pressure_scale
    forward = forward_result_from_input_traces(
        pulsed_traces, sensors, sound_speed.shape, dt,
        cfl_reference_m_s=float(config["forward"]["c_reference_m_s"]),
    )
    reconstruction = run_kwave_time_reversal_3d(
        forward, sound_speed, density,
        float(config["domain"]["grid_spacing_mm"]) * 1e-3,
        pml=int(config["domain"]["pml_cells"]),
    )
    source = np.asarray(metadata["source_argmax_kji"], dtype=int)
    np.savez_compressed(
        output,
        axial_slice=reconstruction.field[source[0]].astype(np.float32),
        source_kji=source,
        sensors_kji=sensors,
        runtime_s=reconstruction.runtime_s,
        pulse_fwhm_us=pulse_fwhm_us,
        pressure_scale=pressure_scale,
        forward_attenuation_enabled=bool(config["forward"]["attenuation_enabled"]),
        reconstruction_attenuation_enabled=False,
    )
    return {
        "output": str(output.relative_to(REPO)),
        "runtime_s": reconstruction.runtime_s,
        "cached": False,
    }


def _old_reference_sensor_lps(config, domains):
    path = (
        REPO / "scratchpad" / "rider_maincase" / "baseline_527944e"
        / "rider_baseline_arrays.npz"
    )
    sensors = np.load(path)["sensors"].astype(float)
    old = domains["old"]
    dx = float(config["domain"]["grid_spacing_mm"])
    return np.stack([
        isotropic_kji_to_lps(sensor, old, dx) for sensor in sensors
    ])


def _map_lps_sensors(points_lps, domain, dx, pml):
    mapped = np.rint(np.stack([
        lps_to_isotropic_kji(point, domain, dx) for point in points_lps
    ])).astype(int)
    shape = np.asarray(domain.isotropic_shape_zyx)
    valid = np.all((mapped >= pml) & (mapped < shape - pml), axis=1)
    return mapped, valid


def prepare_domain(config, domain_name="complete"):
    root = REPO / config["artifact_root"] / "domains" / domain_name
    metadata_path = root / "metadata.json"
    required = [metadata_path, root / "sound_speed.npy", root / "p0_template_e89p25.npy"]
    if domain_name == "complete":
        required.extend([
            root / "forward_sensors_kji.npy",
            root / "analysis_trace_indices.npy",
            root / "comparison_trace_indices.npy",
        ])
    if all(path.exists() for path in required):
        return json.loads(metadata_path.read_text())
    if domain_name == "expanded_aligned_50pct":
        return _prepare_aligned_expanded_domain(config, root, metadata_path)
    anatomy = _load_anatomy(config)
    _, ct, tumor, body, lung, _ = anatomy
    domain = _domain_definitions(config, anatomy)[domain_name]
    hu_domain = extract_domain(ct.hu, domain, fill_value=-1000.0)
    body_domain = extract_domain(body, domain, fill_value=False)
    lung_domain = extract_domain(lung, domain, fill_value=False)
    tumor_domain = extract_domain(tumor, domain, fill_value=False)
    bone_native = body_domain & (hu_domain > TISSUE_HU_MAX)
    maps = build_rider_acoustic_maps(
        hu_domain, body_domain, lung_domain, bone_mask=bone_native,
        scenario_id="nominal",
    )
    attenuation = build_rider_attenuation_map(maps.density, maps.material_labels)
    spacing_zyx = (
        abs(float(ct.spacing_xyz_mm[2])),
        float(ct.spacing_xyz_mm[1]),
        float(ct.spacing_xyz_mm[0]),
    )
    dx = float(config["domain"]["grid_spacing_mm"])
    root.mkdir(parents=True, exist_ok=True)
    sound_speed = _resample(
        maps.sound_speed, spacing_zyx, dx, order=1, dtype=np.float32
    )
    density_physical = _resample(
        maps.density, spacing_zyx, dx, order=1, dtype=np.float32
    )
    density_solver, regularized = regularize_density_for_solver(
        density_physical, config["forward"]["density_floor_kg_m3"]
    )
    labels = _resample(
        maps.material_labels, spacing_zyx, dx, order=0, dtype=np.uint8
    )
    alpha = _resample(
        attenuation.alpha_coeff, spacing_zyx, dx, order=1, dtype=np.float32
    )
    body_iso = _resample(
        body_domain, spacing_zyx, dx, order=0, dtype=np.uint8
    ).astype(bool)
    tumor_iso = _resample(
        tumor_domain, spacing_zyx, dx, order=0, dtype=np.uint8
    ).astype(bool)
    arrays = {
        "sound_speed": sound_speed,
        "density_physical": density_physical,
        "density_solver": density_solver.astype(np.float32),
        "material_labels": labels,
        "attenuation": alpha,
        "body_mask": body_iso,
        "tumor_mask": tumor_iso,
        "regularized_density_mask": regularized.astype(np.uint8),
    }
    for name, array in arrays.items():
        np.save(root / f"{name}.npy", array)
    nominal_id = "template_e89p25"
    p0_path = root / f"p0_{nominal_id}.npy"
    p0 = _build_source(config, ct, body, maps, domain, nominal_id, p0_path)
    source_kji = np.array(np.unravel_index(int(np.argmax(p0)), p0.shape))
    bone_iso = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    geometry = config["sensor_geometry"]
    sensors, dropped = baseline_sensor_surface(
        body_iso, bone_iso, tuple(int(value) for value in source_kji),
        arc_center_deg=float(geometry["arc_center_deg"]),
        arc_deg=float(geometry["arc_deg"]),
        z_half=int(round(float(geometry["z_half_width_mm"]) / dx)),
        pml=int(config["domain"]["pml_cells"]),
        max_sensors=int(geometry["count"]),
    )
    if len(sensors) != int(geometry["count"]):
        raise RuntimeError(f"expected 90 sensors, generated {len(sensors)}")
    sensor_lps = np.stack([
        isotropic_kji_to_lps(sensor, domain, dx) for sensor in sensors
    ])
    np.save(root / "sensors_kji.npy", sensors.astype(np.int16))
    np.save(root / "sensors_lps_xyz_mm.npy", sensor_lps.astype(np.float64))
    domains = _domain_definitions(config, anatomy)
    old_lps = _old_reference_sensor_lps(config, domains)
    comparison_sensors, comparison_valid = _map_lps_sensors(
        old_lps, domain, dx, int(config["domain"]["pml_cells"])
    )
    np.save(root / "comparison_sensors_kji.npy", comparison_sensors.astype(np.int16))
    np.save(root / "comparison_sensors_lps_xyz_mm.npy", old_lps.astype(np.float64))
    combined = np.vstack([sensors, comparison_sensors])
    forward_sensors, inverse = np.unique(combined, axis=0, return_inverse=True)
    analysis_trace_indices = inverse[:len(sensors)]
    comparison_trace_indices = inverse[len(sensors):]
    np.save(root / "forward_sensors_kji.npy", forward_sensors.astype(np.int16))
    np.save(root / "analysis_trace_indices.npy", analysis_trace_indices.astype(np.int16))
    np.save(root / "comparison_trace_indices.npy", comparison_trace_indices.astype(np.int16))
    metadata = {
        "domain": _domain_dict(domain),
        "case_id_used_for_sensor_target": nominal_id,
        "source_argmax_kji": source_kji,
        "source_argmax_lps_xyz_mm": isotropic_kji_to_lps(source_kji, domain, dx),
        "sensor_count": int(len(sensors)),
        "comparison_sensor_count": int(len(comparison_sensors)),
        "comparison_sensors_valid": bool(comparison_valid.all()),
        "comparison_sensors_outside_safe_domain": int(
            np.count_nonzero(~comparison_valid)
        ),
        "forward_union_sensor_count": int(len(forward_sensors)),
        "rib_shadowed_candidates_dropped": int(dropped),
        "named_placements": geometry["named_placements"],
        "regularized_density_voxels": int(regularized.sum()),
        "sound_speed_min_max_m_s": [float(sound_speed.min()), float(sound_speed.max())],
        "density_physical_min_max_kg_m3": [
            float(density_physical.min()), float(density_physical.max())
        ],
        "attenuation_config_hash": attenuation.config_hash,
        "attenuation_power": float(attenuation.alpha_power),
        "attenuation_mode": attenuation.alpha_mode,
        "acoustic_map_config_hash": maps.config_hash,
        "array_files": {name: f"{name}.npy" for name in arrays},
        "p0_files": {nominal_id: p0_path.name},
    }
    _write_json(metadata_path, metadata)
    return metadata


def _prepare_aligned_expanded_domain(config, root, metadata_path):
    complete_root = REPO / config["artifact_root"] / "domains" / "complete"
    prepare_domain(config, "complete")
    anatomy = _load_anatomy(config)
    domains = _domain_definitions(config, anatomy)
    complete = domains["complete"]
    expanded = domains["expanded_aligned_50pct"]
    before = tuple(
        (target - size) // 2
        for target, size in zip(
            expanded.isotropic_shape_zyx, complete.isotropic_shape_zyx
        )
    )
    after = tuple(
        target - size - lower
        for target, size, lower in zip(
            expanded.isotropic_shape_zyx,
            complete.isotropic_shape_zyx,
            before,
        )
    )
    pad = tuple(zip(before, after))
    fill_values = {
        "sound_speed": 1500.0,
        "density_physical": 1000.0,
        "density_solver": 1000.0,
        "material_labels": 0,
        "attenuation": 0.0,
        "body_mask": False,
        "tumor_mask": False,
        "regularized_density_mask": 0,
    }
    root.mkdir(parents=True, exist_ok=True)
    for name, fill in fill_values.items():
        array = np.load(complete_root / f"{name}.npy", mmap_mode="r")
        np.save(root / f"{name}.npy", np.pad(array, pad, constant_values=fill))
    p0 = np.load(
        complete_root / "p0_template_e89p25.npy", mmap_mode="r"
    )
    np.save(root / "p0_template_e89p25.npy", np.pad(p0, pad))
    sensors = _map_comparison_sensors(
        config, "expanded_aligned_50pct", expanded
    )
    np.save(root / "sensors_kji.npy", sensors.astype(np.int16))
    complete_metadata = json.loads((complete_root / "metadata.json").read_text())
    source = np.asarray(complete_metadata["source_argmax_kji"], dtype=int)
    source += np.asarray(before, dtype=int)
    metadata = {
        **complete_metadata,
        "domain": _domain_dict(expanded),
        "source_argmax_kji": source,
        "source_argmax_lps_xyz_mm": isotropic_kji_to_lps(
            source, expanded, float(config["domain"]["grid_spacing_mm"])
        ),
        "comparison_sensor_count": int(len(sensors)),
        "forward_union_sensor_count": int(len(sensors)),
        "construction": "exact isotropic padding of complete domain",
        "padding_kji_before": before,
        "padding_kji_after": after,
    }
    _write_json(metadata_path, metadata)
    return metadata


def _map_comparison_sensors(config, domain_name, domain):
    anatomy = _load_anatomy(config)
    domains = _domain_definitions(config, anatomy)
    reference = _old_reference_sensor_lps(config, domains)
    dx = float(config["domain"]["grid_spacing_mm"])
    pml = int(config["domain"]["pml_cells"])
    mapped, valid = _map_lps_sensors(reference, domain, dx, pml)
    if not valid.all():
        raise RuntimeError(
            f"{np.count_nonzero(~valid)} reference sensors fall outside {domain_name}"
        )
    return mapped


def run_nominal_forward(config, domain_name="complete"):
    metadata = prepare_domain(config, domain_name)
    root = REPO / config["artifact_root"] / "domains" / domain_name
    trace_path = root / "trace_template_e89p25.npz"
    if trace_path.exists():
        saved = np.load(trace_path)
        if domain_name == "complete":
            _update_preflight_runtime(
                config, float(saved["measured_wall_time_s"])
            )
        return {
            "runtime_s": float(saved["runtime_s"]),
            "dt_s": float(saved["dt"]),
            "nt": int(saved["nt"]),
            "cached": True,
        }
    anatomy = _load_anatomy(config)
    domain = _domain_definitions(config, anatomy)[domain_name]
    if domain_name == "complete":
        sensors = np.load(root / "forward_sensors_kji.npy").astype(int)
    else:
        sensors = _map_comparison_sensors(config, domain_name, domain)
        np.save(root / "sensors_kji.npy", sensors.astype(np.int16))
    arrays = {
        name: np.load(root / f"{name}.npy", mmap_mode="r")
        for name in ("sound_speed", "density_solver", "attenuation")
    }
    p0 = np.load(root / "p0_template_e89p25.npy", mmap_mode="r")
    started = time.monotonic()
    forward = run_kwave_forward_3d(
        arrays["sound_speed"], arrays["density_solver"], p0, sensors,
        float(config["domain"]["grid_spacing_mm"]) * 1e-3,
        pml=int(config["domain"]["pml_cells"]),
        cfl=float(config["forward"]["cfl"]),
        c_reference=float(config["forward"]["c_reference_m_s"]),
        t_end_s=float(config["forward"]["frozen_t_end_us"]) * 1e-6,
        attenuation=arrays["attenuation"],
        attenuation_power=float(metadata["attenuation_power"]),
        attenuation_mode=metadata["attenuation_mode"],
    )
    wall = time.monotonic() - started
    child_peak_rss = _rss_mb(resource.getrusage(resource.RUSAGE_CHILDREN))
    self_peak_rss = _rss_mb(resource.getrusage(resource.RUSAGE_SELF))
    np.savez_compressed(
        trace_path,
        traces=forward.traces.astype(np.float32),
        dt=forward.dt,
        nt=forward.nt,
        sensors=sensors,
        runtime_s=forward.runtime_s,
        measured_wall_time_s=wall,
        child_peak_rss_mb=child_peak_rss,
        self_peak_rss_mb=self_peak_rss,
    )
    result = {
        "runtime_s": float(forward.runtime_s),
        "measured_wall_time_s": float(wall),
        "dt_s": float(forward.dt),
        "nt": int(forward.nt),
        "child_peak_rss_mb": child_peak_rss,
        "self_peak_rss_mb": self_peak_rss,
        "cached": False,
        "metadata": metadata,
    }
    if domain_name == "complete":
        _update_preflight_runtime(config, wall)
    return result


def _update_preflight_runtime(config, wall):
    preflight_path = REPO / config["artifact_root"] / "preflight.json"
    preflight = json.loads(preflight_path.read_text())
    preflight["measured_nominal_forward_wall_time_s"] = float(wall)
    known_topas_s = 300.0
    capacity = int(
        float(config["forward"]["overnight_budget_hours"]) * 3600.0
        // (float(wall) + known_topas_s)
    )
    candidates = config["forward"]["candidate_dense_node_counts"]
    chosen = next((int(value) for value in candidates if value <= capacity), None)
    preflight["dense_node_budget"] = {
        "assumed_topas_wall_time_s_per_node": known_topas_s,
        "measured_forward_wall_time_s_per_node": float(wall),
        "estimated_nodes_within_budget": capacity,
    }
    preflight["dense_node_count_chosen"] = chosen
    _write_json(preflight_path, preflight)


def _trace_similarity(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if reference.shape != candidate.shape:
        raise ValueError("trace arrays must share one shape")
    rows = []
    for sensor_id, (left, right) in enumerate(zip(reference, candidate)):
        denominator = max(float(np.linalg.norm(left)), np.finfo(float).tiny)
        correlation = float(np.corrcoef(left, right)[0, 1])
        rows.append({
            "sensor_id": sensor_id,
            "relative_l2": float(np.linalg.norm(right - left) / denominator),
            "correlation": correlation,
        })
    return rows


def _distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "minimum": float(values.min()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
        "maximum": float(values.max()),
    }


def _old_library_apparent_range(config, traces, dt):
    import experiments.rider_phase_a1 as phase_a1

    phase_config = phase_a1._load_config()
    physical_root = REPO / config["physical_range_root"]
    context = phase_a1._build_a1_4_context(phase_config, physical_root)
    scale_config = phase_config["signal_scale"]
    scale = (
        float(scale_config["clinical_pulse_charge_pc"]) * 1e-12
        / float(scale_config["elementary_charge_c"])
        / float(scale_config["simulated_histories"])
    )
    observed = apply_temporal_pulse(traces, dt, 3.7e-6) * scale
    fit = phase_a1._a1_4_fit(context, "pulse_nuisance", observed, 0.027)
    return {
        "range_shift_mm": float(fit["parameters"][0]),
        "pulse_width_us": float(fit["parameters"][1]),
        "pulse_timing_us": float(fit["parameters"][2]),
        "profiled_amplitude": float(fit["amplitude"]),
        "residual_rms_pa": float(fit["residual_rms"]),
        "success": bool(fit["success"]),
        "bound_stuck": bool(fit["bound_stuck"]),
    }


def run_faithfulness(config):
    root = REPO / config["artifact_root"]
    comparison_name = "expanded_aligned_50pct"
    prepare_domain(config, comparison_name)
    run_nominal_forward(config, comparison_name)
    old_saved = np.load(
        REPO / config["physical_range_root"] / "cases" / "template_e89p25"
        / "nominal_trace.npz"
    )
    complete_root = root / "domains" / "complete"
    complete_saved = np.load(complete_root / "trace_template_e89p25.npz")
    comparison_ids = np.load(complete_root / "comparison_trace_indices.npy").astype(int)
    expanded_saved = np.load(
        root / "domains" / comparison_name / "trace_template_e89p25.npz"
    )
    traces = {
        "old": np.asarray(old_saved["traces"], dtype=float),
        "complete": np.asarray(complete_saved["traces"][comparison_ids], dtype=float),
        comparison_name: np.asarray(expanded_saved["traces"], dtype=float),
    }
    dts = {
        "old": float(old_saved["dt"]),
        "complete": float(complete_saved["dt"]),
        comparison_name: float(expanded_saved["dt"]),
    }
    if not np.allclose(list(dts.values()), dts["old"], rtol=0.0, atol=1e-15):
        raise RuntimeError("three-domain traces do not share one time grid")
    comparisons = {}
    csv_rows = []
    for left, right in (
        ("old", "complete"),
        ("complete", comparison_name),
        ("old", comparison_name),
    ):
        rows = _trace_similarity(traces[left], traces[right])
        for row in rows:
            csv_rows.append({"comparison": f"{left}_vs_{right}", **row})
        comparisons[f"{left}_vs_{right}"] = {
            "relative_l2": _distribution([row["relative_l2"] for row in rows]),
            "correlation": _distribution([row["correlation"] for row in rows]),
        }
    output = root / "task1_faithfulness"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "three_domain_traces.npz",
        old=traces["old"].astype(np.float32),
        complete=traces["complete"].astype(np.float32),
        expanded_aligned_50pct=traces[comparison_name].astype(np.float32),
        dt=dts["old"],
    )
    with (output / "per_sensor_similarity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    anatomy = _load_anatomy(config)
    domains = _domain_definitions(config, anatomy)
    old_lps = _old_reference_sensor_lps(config, domains)
    mapping = {}
    for name in ("old", "complete", comparison_name):
        mapped, valid = _map_lps_sensors(
            old_lps, domains[name], float(config["domain"]["grid_spacing_mm"]),
            int(config["domain"]["pml_cells"]),
        )
        actual = np.stack([
            isotropic_kji_to_lps(
                sensor, domains[name], float(config["domain"]["grid_spacing_mm"])
            ) for sensor in mapped
        ])
        mapping[name] = {
            "all_valid": bool(valid.all()),
            "rounding_displacement_mm": _distribution(
                np.linalg.norm(actual - old_lps, axis=1)
            ),
        }
    range_estimates = {
        name: _old_library_apparent_range(config, trace, dts[name])
        for name, trace in traces.items()
    }
    complete_expanded_l2 = comparisons[
        "complete_vs_expanded_aligned_50pct"
    ]["relative_l2"]["median"]
    old_complete_l2 = comparisons["old_vs_complete"]["relative_l2"]["median"]
    if complete_expanded_l2 < old_complete_l2:
        verdict = "old_crop_differs_more_than_complete_vs_expanded_aligned_50pct"
    else:
        verdict = "no_complete_domain_convergence_advantage"
    result = {
        "sensor_control": (
            "Original 90 physical sensor locations mapped into every domain; "
            "the new re-derived array is reserved for Task 2."
        ),
        "comparisons": comparisons,
        "sensor_mapping": mapping,
        "frozen_old_library_apparent_range_estimates": range_estimates,
        "range_estimate_scope": (
            "Diagnostic domain-induced apparent shift using the frozen old-domain "
            "physical library; not the Task 2 complete-domain matched estimate."
        ),
        "verdict": verdict,
    }
    _write_json(output / "faithfulness.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=[
            "preflight", "prepare", "nominal-forward", "faithfulness",
            "task2-library", "task2-estimation", "package-figure-inputs",
            "time-reversal",
        ]
    )
    parser.add_argument(
        "--domain", choices=["old", "complete", "expanded_aligned_50pct"],
        default="complete"
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    config = _load_config(args.config)
    if args.stage == "preflight":
        result = run_preflight(config)
    elif args.stage == "prepare":
        result = prepare_domain(config, args.domain)
    elif args.stage == "nominal-forward":
        result = run_nominal_forward(config, args.domain)
    elif args.stage == "faithfulness":
        result = run_faithfulness(config)
    elif args.stage == "task2-library":
        result = run_task2_library(config)
    elif args.stage == "task2-estimation":
        result = run_task2_estimation(config)
    elif args.stage == "package-figure-inputs":
        result = package_figure_inputs(config)
    else:
        result = run_representative_time_reversal(config)
    print(json.dumps(result, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
