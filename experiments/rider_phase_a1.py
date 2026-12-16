"""Execute preregistered RIDER Phase A1 slices until a frozen gate fails."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from scipy.signal import hilbert
import yaml


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import experiments.rider_physical_range_templates as physical_range
from src.metric.rider_path_composition import (
    interpolate_range_waveform,
    interpolate_range_waveform_local_quadratic,
)
from src.metric.rider_phase_a1 import (
    bounded_multistart_profiled_estimate,
    profile_amplitude,
    summarize_estimator_trials,
)
from src.source.temporal_pulse import apply_temporal_pulse


CONFIG_PATH = REPO / "config" / "rider_phase_a1.yaml"
_A1_4_CONTEXT = None
_INTERPOLATION_CONTEXT = None


def _load_config(path=CONFIG_PATH):
    config = yaml.safe_load(Path(path).read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported Phase A1 configuration")
    return config


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _pulse_path(root, case_id, fwhm_us=3.7):
    token = f"{float(fwhm_us):g}".replace(".", "p")
    return root / "honest_physics_v1" / "pulsed_traces" / (
        f"{case_id}_attenuated_gaussian_{token}us.npz"
    )


def _range_data(config, root):
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    templates = sorted(
        (row for row in rows if row["role"] == "template"),
        key=lambda row: row["range_shift_mm"],
    )
    truths_by_id = {row["id"]: row for row in rows if row["role"] == "truth"}
    truths = [truths_by_id[case_id] for case_id in config["development"]["truth_case_ids"]]
    ranges = np.asarray([row["range_shift_mm"] for row in templates], dtype=float)
    library = np.stack([
        np.load(_pulse_path(root, row["id"]))["traces"] for row in templates
    ]).astype(float)
    observations = {
        row["id"]: np.load(_pulse_path(root, row["id"]))["traces"].astype(float)
        for row in truths
    }
    scale_config = config["signal_scale"]
    protons = (
        float(scale_config["clinical_pulse_charge_pc"]) * 1e-12
        / float(scale_config["elementary_charge_c"])
    )
    scale = protons / float(scale_config["simulated_histories"])
    return templates, truths, ranges, library * scale, {
        key: value * scale for key, value in observations.items()
    }, scale


def _starts(config, ranges):
    fractions = np.asarray(config["estimation"]["initial_range_fractions"], dtype=float)
    if len(fractions) != int(config["estimation"]["multistart_count"]):
        raise ValueError("multistart_count must match the frozen start fractions")
    return (ranges.min() + fractions * np.ptp(ranges))[:, None]


def _fit_range(config, observed, library, ranges, starts, noise_std):
    def model_and_jacobian(parameters):
        waveform, derivative = interpolate_range_waveform(
            library, ranges, float(parameters[0])
        )
        return waveform, derivative[None]

    return bounded_multistart_profiled_estimate(
        observed,
        model_and_jacobian,
        ([float(ranges.min())], [float(ranges.max())]),
        starts,
        amplitude_bounds=tuple(config["estimation"]["amplitude_bounds"]),
        noise_std=float(noise_std),
        max_nfev=int(config["estimation"]["max_function_evaluations"]),
    )


def _gate_status(config, summary):
    gates = config["gates"]
    clinical = 1.0 - float(summary["clinical_exceedance_rate"])
    coverage = float(summary["interval_empirical_coverage"])
    return {
        "clinical": clinical >= float(gates["clinical_probability_min"]),
        "stability": (
            float(summary["nonconvergence_rate"])
            <= float(gates["nonconvergence_rate_max"])
            and float(summary["bound_sticking_rate"])
            <= float(gates["bound_sticking_rate_max"])
        ),
        "coverage": (
            float(gates["interval_empirical_coverage_bounds"][0])
            <= coverage
            <= float(gates["interval_empirical_coverage_bounds"][1])
        ),
    }


def run_a1_3(config, root):
    templates, truths, ranges, library, observations, scale = _range_data(config, root)
    starts = _starts(config, ranges)
    repetitions = int(config["estimation"]["monte_carlo_repetitions"])
    tolerance = float(config["gates"]["clinical_tolerance_mm"])
    rows = []
    for averaging in config["estimation"]["averaging_counts"]:
        noise_std = (
            float(config["evidence_freeze"]["detector"]["absolute_output_rms_pa"]["primary"])
            / np.sqrt(int(averaging))
        )
        all_estimates = []
        all_converged = []
        all_bounds = []
        all_intervals = []
        truth_rows = []
        for truth, seed in zip(truths, config["development"]["noise_seeds"]):
            rng = np.random.default_rng(int(seed) + int(averaging))
            estimates = np.empty(repetitions)
            converged = np.empty(repetitions, dtype=bool)
            bound_stuck = np.empty(repetitions, dtype=bool)
            intervals = np.empty((repetitions, 2))
            noiseless = observations[truth["id"]]
            for trial in range(repetitions):
                observed = noiseless + rng.normal(0.0, noise_std, noiseless.shape)
                fit = _fit_range(config, observed, library, ranges, starts, noise_std)
                estimates[trial] = fit["parameters"][0]
                converged[trial] = fit["success"]
                bound_stuck[trial] = fit["bound_stuck"]
                intervals[trial] = fit["confidence_interval"][0]
            summary = summarize_estimator_trials(
                estimates,
                float(truth["range_shift_mm"]),
                tolerance,
                converged=converged,
                bound_stuck=bound_stuck,
                confidence_intervals=intervals,
            )
            truth_rows.append({
                "truth_id": truth["id"],
                "truth_energy_mev": float(truth["energy_mev"]),
                "truth_range_shift_mm": float(truth["range_shift_mm"]),
                **summary,
                "gates": _gate_status(config, summary),
            })
            all_estimates.extend(estimates - float(truth["range_shift_mm"]))
            all_converged.extend(converged)
            all_bounds.extend(bound_stuck)
            all_intervals.extend(intervals - float(truth["range_shift_mm"]))
        combined = summarize_estimator_trials(
            np.asarray(all_estimates),
            0.0,
            tolerance,
            converged=np.asarray(all_converged),
            bound_stuck=np.asarray(all_bounds),
            confidence_intervals=np.asarray(all_intervals),
        )
        gates = _gate_status(config, combined)
        rows.append({
            "averaging_count": int(averaging),
            "noise_std_pa": float(noise_std),
            "truths": truth_rows,
            "combined": combined,
            "gates": gates,
            "all_gates_pass": bool(all(gates.values()) and all(
                all(row["gates"].values()) for row in truth_rows
            )),
        })
        print(
            f"A={averaging}: RMSE={combined['rmse_mm']:.4f} mm, "
            f"P(|e|<=1.5)={1-combined['clinical_exceedance_rate']:.3f}, "
            f"coverage={combined['interval_empirical_coverage']:.3f}, "
            f"nonconv={combined['nonconvergence_rate']:.3f}, "
            f"bound={combined['bound_sticking_rate']:.3f}",
            flush=True,
        )
    first_rmse = {
        f"{threshold:g}_mm": next(
            (row["averaging_count"] for row in rows
             if row["combined"]["rmse_mm"] <= threshold),
            None,
        )
        for threshold in (1.0, 2.0, 3.0)
    }
    first_all_gates = next(
        (row["averaging_count"] for row in rows if row["all_gates_pass"]), None
    )
    result = {
        "slice": "A1.3",
        "status": "pass" if first_all_gates is not None else "stop-and-report",
        "physical_range_templates": True,
        "synthetic_shift_used": False,
        "template_case_ids": [row["id"] for row in templates],
        "development_truth_case_ids": [row["id"] for row in truths],
        "clinical_pressure_scale": float(scale),
        "primary_noise_rms_pa": 0.027,
        "first_averaging_meeting_rmse": first_rmse,
        "first_averaging_meeting_all_gates": first_all_gates,
        "curve": rows,
        "stop_reason": (
            None if first_all_gates is not None
            else "No averaging count through 256 passed clinical, stability, and coverage gates for every development truth."
        ),
    }
    destination = root / "phase_a1" / "a1_3_absolute_noise.json"
    _write_json(destination, result)
    return result


def _build_a1_4_context(config, root):
    templates, truths, ranges, fixed_library, _, scale = _range_data(config, root)
    raw_templates = []
    dt = None
    for row in templates:
        saved = np.load(root / "cases" / row["id"] / "nominal_trace.npz")
        raw_templates.append(np.asarray(saved["traces"], dtype=float))
        candidate_dt = float(saved["dt"])
        if dt is not None and not np.isclose(candidate_dt, dt):
            raise RuntimeError("physical range traces do not share one time grid")
        dt = candidate_dt
    raw_templates = np.stack(raw_templates)
    mismatch = config["pulse_mismatch"]
    padding_us = int(mismatch["truth_support_padding_samples"]) * dt * 1e6
    width_grid = np.unique(np.r_[
        float(mismatch["nuisance_width_grid_us"][0]) - padding_us,
        np.asarray(mismatch["nuisance_width_grid_us"], dtype=float),
        float(mismatch["nuisance_width_grid_us"][-1]) + padding_us,
    ])
    width_surface = np.stack([
        np.stack([
            apply_temporal_pulse(trace, dt, width_us * 1e-6)
            for trace in raw_templates
        ])
        for width_us in width_grid
    ]) * scale
    truth_waveforms = {}
    for pulse in config["evidence_freeze"]["pulse"]["truth_cases"]:
        for truth in truths:
            saved = np.load(root / "cases" / truth["id"] / "nominal_trace.npz")
            truth_waveforms[(pulse["id"], truth["id"])] = (
                apply_temporal_pulse(
                    saved["traces"], float(saved["dt"]),
                    float(pulse["fwhm_us"]) * 1e-6,
                ) * scale
            )
    range_starts = _starts(config, ranges)[:, 0]
    nuisance_widths = np.asarray(mismatch["nuisance_starts"]["width_us"], dtype=float)
    nuisance_times = np.asarray(mismatch["nuisance_starts"]["timing_us"], dtype=float)
    if not (len(range_starts) == len(nuisance_widths) == len(nuisance_times)):
        raise ValueError("pulse nuisance starts must match the multistart count")
    return {
        "config": config,
        "templates": templates,
        "truths": truths,
        "ranges": ranges,
        "fixed_library": fixed_library,
        "envelope_library": np.abs(hilbert(fixed_library, axis=-1)),
        "width_grid_us": width_grid,
        "width_surface": width_surface,
        "truth_waveforms": truth_waveforms,
        "dt": dt,
        "range_starts": range_starts[:, None],
        "nuisance_starts": np.column_stack([
            range_starts, nuisance_widths, nuisance_times
        ]),
        "range_interpolation": "global_five_node_lagrange",
    }


def _range_interpolate(context, templates, range_mm):
    if context.get("range_interpolation") == "nearest_three_node_local_quadratic":
        return interpolate_range_waveform_local_quadratic(
            templates, context["ranges"], range_mm
        )
    return interpolate_range_waveform(templates, context["ranges"], range_mm)


def _width_range_waveform(context, width_us, range_mm):
    widths = context["width_grid_us"]
    index = int(np.clip(np.searchsorted(widths, width_us) - 1, 0, len(widths) - 2))
    fraction = (float(width_us) - widths[index]) / (widths[index + 1] - widths[index])
    lower, lower_range = _range_interpolate(
        context, context["width_surface"][index], range_mm
    )
    upper, upper_range = _range_interpolate(
        context, context["width_surface"][index + 1], range_mm
    )
    waveform = (1.0 - fraction) * lower + fraction * upper
    range_derivative = (1.0 - fraction) * lower_range + fraction * upper_range
    width_derivative = (upper - lower) / (widths[index + 1] - widths[index])
    return waveform, range_derivative, width_derivative


def _pulse_nuisance_model(context, parameters):
    range_mm, width_us, timing_us = map(float, parameters)
    waveform, range_derivative, width_derivative = _width_range_waveform(
        context, width_us, range_mm
    )
    dt = float(context["dt"])
    timing_derivative = -np.gradient(waveform, dt, axis=-1) * 1e-6
    shifted = waveform + timing_us * timing_derivative
    shifted_range = range_derivative + timing_us * (
        -np.gradient(range_derivative, dt, axis=-1) * 1e-6
    )
    shifted_width = width_derivative + timing_us * (
        -np.gradient(width_derivative, dt, axis=-1) * 1e-6
    )
    return shifted, np.stack([
        shifted_range, shifted_width, timing_derivative
    ])


def _a1_4_fit(context, estimator_id, observed, noise_std):
    config = context["config"]
    ranges = context["ranges"]
    common = {
        "amplitude_bounds": tuple(config["estimation"]["amplitude_bounds"]),
        "noise_std": float(noise_std),
        "max_nfev": int(config["estimation"]["max_function_evaluations"]),
    }
    if estimator_id in ("fixed_nominal", "envelope_robust"):
        library = (
            context["fixed_library"]
            if estimator_id == "fixed_nominal" else context["envelope_library"]
        )
        fit_observed = (
            observed if estimator_id == "fixed_nominal"
            else np.abs(hilbert(observed, axis=-1))
        )

        def model(parameters):
            waveform, derivative = interpolate_range_waveform(
                library, ranges, float(parameters[0])
            )
            return waveform, derivative[None]

        return bounded_multistart_profiled_estimate(
            fit_observed, model,
            ([float(ranges.min())], [float(ranges.max())]),
            context["range_starts"], **common,
        )
    if estimator_id != "pulse_nuisance":
        raise KeyError(estimator_id)
    mismatch = config["pulse_mismatch"]
    timing_bound = float(mismatch["timing_offset_bound_us"])
    return bounded_multistart_profiled_estimate(
        observed,
        lambda parameters: _pulse_nuisance_model(context, parameters),
        (
            [float(ranges.min()), float(context["width_grid_us"].min()), -timing_bound],
            [float(ranges.max()), float(context["width_grid_us"].max()), timing_bound],
        ),
        context["nuisance_starts"], **common,
    )


def _a1_4_trial(task):
    estimator_id, pulse_id, truth_id, averaging, trial, seed = task
    context = _A1_4_CONTEXT
    noise_std = (
        float(context["config"]["evidence_freeze"]["detector"]
              ["absolute_output_rms_pa"]["primary"])
        / np.sqrt(int(averaging))
    )
    truth = context["truth_waveforms"][(pulse_id, truth_id)]
    observed = truth + np.random.default_rng(int(seed)).normal(
        0.0, noise_std, truth.shape
    )
    fit = _a1_4_fit(context, estimator_id, observed, noise_std)
    return (
        float(fit["parameters"][0]), bool(fit["success"]),
        bool(fit["bound_stuck"]), np.asarray(fit["confidence_interval"][0]),
    )


def _condition_seed(config, pulse_index, truth_index, averaging, trial):
    return (
        int(config["estimation"]["random_seed"])
        + int(averaging) * 1_000_000
        + int(pulse_index) * 100_000
        + int(truth_index) * 10_000
        + int(trial)
    )


def run_a1_4(config, root):
    global _A1_4_CONTEXT
    context = _build_a1_4_context(config, root)
    _A1_4_CONTEXT = context
    repetitions = int(config["estimation"]["monte_carlo_repetitions"])
    tolerance = float(config["gates"]["clinical_tolerance_mm"])
    estimator_ids = ["fixed_nominal", "pulse_nuisance", "envelope_robust"]
    pulse_cases = config["evidence_freeze"]["pulse"]["truth_cases"]
    curve = []
    decision = None
    selected_estimator = None
    workers = int(config["estimation"]["worker_processes"])
    with mp.get_context("fork").Pool(processes=workers) as pool:
        for averaging in config["estimation"]["averaging_counts"]:
            estimator_rows = []
            for estimator_id in estimator_ids:
                condition_rows = []
                for pulse_index, pulse in enumerate(pulse_cases):
                    for truth_index, truth in enumerate(context["truths"]):
                        tasks = [
                            (
                                estimator_id, pulse["id"], truth["id"],
                                int(averaging), trial,
                                _condition_seed(
                                    config, pulse_index, truth_index,
                                    averaging, trial,
                                ),
                            )
                            for trial in range(repetitions)
                        ]
                        trials = pool.map(_a1_4_trial, tasks, chunksize=4)
                        estimates = np.asarray([row[0] for row in trials])
                        converged = np.asarray([row[1] for row in trials])
                        bound_stuck = np.asarray([row[2] for row in trials])
                        intervals = np.asarray([row[3] for row in trials])
                        summary = summarize_estimator_trials(
                            estimates, float(truth["range_shift_mm"]), tolerance,
                            converged=converged,
                            bound_stuck=bound_stuck,
                            confidence_intervals=intervals,
                        )
                        gates = _gate_status(config, summary)
                        condition_rows.append({
                            "pulse_id": pulse["id"],
                            "truth_id": truth["id"],
                            "truth_fwhm_us": float(pulse["fwhm_us"]),
                            "truth_range_shift_mm": float(truth["range_shift_mm"]),
                            **summary,
                            "gates": gates,
                            "all_gates_pass": bool(all(gates.values())),
                        })
                        print(
                            f"A1.4 A={averaging} {estimator_id} {pulse['id']} "
                            f"{truth['id']}: RMSE={summary['rmse_mm']:.3f} mm, "
                            f"clinical={1-summary['clinical_exceedance_rate']:.3f}, "
                            f"coverage={summary['interval_empirical_coverage']:.3f}",
                            flush=True,
                        )
                estimator_rows.append({
                    "estimator_id": estimator_id,
                    "conditions": condition_rows,
                    "passes_every_condition": bool(all(
                        row["all_gates_pass"] for row in condition_rows
                    )),
                })
            curve.append({
                "averaging_count": int(averaging),
                "estimators": estimator_rows,
            })
            passed = {
                row["estimator_id"] for row in estimator_rows
                if row["passes_every_condition"]
            }
            if "fixed_nominal" in passed:
                decision = "continue"
                selected_estimator = "fixed_nominal"
                break
            alternatives = passed & {"pulse_nuisance", "envelope_robust"}
            if alternatives:
                decision = "stop-fixed-failed-alternative-passed"
                selected_estimator = sorted(alternatives)[0]
                break
    if decision is None:
        decision = "stop-all-estimators-failed"
    result = {
        "slice": "A1.4",
        "status": "pass" if decision == "continue" else "stop-and-report",
        "decision": decision,
        "selected_estimator": selected_estimator,
        "truth_pulse_differs_from_fixed_estimator": True,
        "curve": curve,
        "stop_reason": {
            "stop-fixed-failed-alternative-passed": (
                "The fixed 3.7 us pulse estimator failed while a preregistered pulse-aware alternative passed; pulse parameters must enter Phase B."
            ),
            "stop-all-estimators-failed": (
                "No preregistered pulse estimator passed every pulse/truth gate through A=256."
            ),
        }.get(decision),
    }
    _write_json(root / "phase_a1" / "a1_4_pulse_mismatch.json", result)
    return result


def _phase_a1_physical_config(config):
    base_path = REPO / config["base_physical_range_config"]
    physical = yaml.safe_load(base_path.read_text())
    case = dict(config["interpolation_bias"]["independent_truth"])
    existing = {row["id"] for row in physical["truth"]}
    if case["id"] not in existing:
        physical["truth"].append(case)
    return physical


def _ensure_interpolation_truth(config, root):
    physical = _phase_a1_physical_config(config)
    case_id = config["interpolation_bias"]["independent_truth"]["id"]
    destination = root / "cases" / case_id / "nominal_trace.npz"
    if destination.exists():
        return
    physical_range.prepare(physical, root)
    physical_range.run_topas(physical, root)
    physical_range.build_sources(physical, root)
    physical_range.run_nominal_forwards(physical, root)


def _interpolation_bias_metrics(config, root):
    context = _build_a1_4_context(config, root)
    case_id = config["interpolation_bias"]["independent_truth"]["id"]
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    truth = next(row for row in rows if row["id"] == case_id)
    saved = np.load(root / "cases" / case_id / "nominal_trace.npz")
    truth_waveform = apply_temporal_pulse(
        saved["traces"], float(saved["dt"]),
        float(config["evidence_freeze"]["pulse"]["estimator"]["fwhm_us"]) * 1e-6,
    )
    raw_templates = np.stack([
        np.load(root / "cases" / row["id"] / "nominal_trace.npz")["traces"]
        for row in context["templates"]
    ])
    template_waveforms = np.stack([
        apply_temporal_pulse(
            trace, float(saved["dt"]),
            float(config["evidence_freeze"]["pulse"]["estimator"]["fwhm_us"]) * 1e-6,
        )
        for trace in raw_templates
    ])
    metrics = []
    for method, interpolator in (
        ("global_five_node_lagrange", interpolate_range_waveform),
        ("nearest_three_node_local_quadratic", interpolate_range_waveform_local_quadratic),
    ):
        predicted, _ = interpolator(
            template_waveforms, context["ranges"], float(truth["range_shift_mm"])
        )
        amplitude, _ = profile_amplitude(truth_waveform, predicted)
        residual = truth_waveform - amplitude * predicted

        def model(parameters):
            waveform, derivative = interpolator(
                template_waveforms, context["ranges"], float(parameters[0])
            )
            return waveform, derivative[None]

        fit = bounded_multistart_profiled_estimate(
            truth_waveform, model,
            ([float(context["ranges"].min())], [float(context["ranges"].max())]),
            context["range_starts"], amplitude_bounds=(0.0, 10.0),
        )
        metrics.append({
            "method": method,
            "truth_range_shift_mm": float(truth["range_shift_mm"]),
            "estimated_range_shift_mm": float(fit["parameters"][0]),
            "noiseless_range_bias_mm": float(
                fit["parameters"][0] - truth["range_shift_mm"]
            ),
            "profiled_amplitude": float(amplitude),
            "waveform_residual_rms_pa_per_simulated_history": float(
                np.sqrt(np.mean(residual ** 2))
            ),
            "waveform_relative_residual": float(
                np.linalg.norm(residual) / np.linalg.norm(truth_waveform)
            ),
            "waveform_correlation": float(np.corrcoef(
                truth_waveform.ravel(), predicted.ravel()
            )[0, 1]),
        })
    return truth, metrics


def _build_interpolation_coverage_context(config, root):
    context = _build_a1_4_context(config, root)
    requested = config["interpolation_bias"]["coverage_truth_case_ids"]
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    by_id = {row["id"]: row for row in rows}
    context["truths"] = [by_id[case_id] for case_id in requested]
    context["range_interpolation"] = "nearest_three_node_local_quadratic"
    truth_waveforms = {}
    for pulse in config["evidence_freeze"]["pulse"]["truth_cases"]:
        for truth in context["truths"]:
            saved = np.load(root / "cases" / truth["id"] / "nominal_trace.npz")
            truth_waveforms[(pulse["id"], truth["id"])] = (
                apply_temporal_pulse(
                    saved["traces"], float(saved["dt"]),
                    float(pulse["fwhm_us"]) * 1e-6,
                ) * (
                    float(config["signal_scale"]["clinical_pulse_charge_pc"]) * 1e-12
                    / float(config["signal_scale"]["elementary_charge_c"])
                    / float(config["signal_scale"]["simulated_histories"])
                )
            )
    context["truth_waveforms"] = truth_waveforms
    return context


def _interpolation_trial(task):
    pulse_id, truth_id, averaging, trial, seed = task
    context = _INTERPOLATION_CONTEXT
    noise_std = (
        float(context["config"]["evidence_freeze"]["detector"]
              ["absolute_output_rms_pa"]["primary"])
        / np.sqrt(int(averaging))
    )
    noiseless = context["truth_waveforms"][(pulse_id, truth_id)]
    observed = noiseless + np.random.default_rng(int(seed)).normal(
        0.0, noise_std, noiseless.shape
    )
    fit = _a1_4_fit(context, "pulse_nuisance", observed, noise_std)
    return (
        float(fit["parameters"][0]), bool(fit["success"]),
        bool(fit["bound_stuck"]), np.asarray(fit["confidence_interval"][0]),
    )


def _initialize_interpolation_worker(config, root, method):
    global _INTERPOLATION_CONTEXT
    _INTERPOLATION_CONTEXT = _build_interpolation_coverage_context(
        config, Path(root)
    )
    _INTERPOLATION_CONTEXT["range_interpolation"] = method


def run_interpolation_bias(config, root):
    global _INTERPOLATION_CONTEXT
    _ensure_interpolation_truth(config, root)
    truth, bias_metrics = _interpolation_bias_metrics(config, root)
    context = _build_interpolation_coverage_context(config, root)
    repetitions = int(config["estimation"]["monte_carlo_repetitions"])
    tolerance = float(config["gates"]["clinical_tolerance_mm"])
    pulse_cases = config["evidence_freeze"]["pulse"]["truth_cases"]
    seeds = config["interpolation_bias"]["coverage_noise_seeds"]
    workers = int(config["estimation"]["worker_processes"])
    method_curves = []
    checkpoint = root / "phase_a1" / "interpolation_bias_checkpoint.json"
    methods = [
        config["interpolation_bias"]["baseline_method"],
        config["interpolation_bias"]["candidate_method"],
    ]
    for method in methods:
        curve = []
        with mp.get_context("spawn").Pool(
                processes=workers,
                initializer=_initialize_interpolation_worker,
                initargs=(config, str(root), method)) as pool:
            for averaging in config["estimation"]["averaging_counts"]:
                conditions = []
                for pulse_index, pulse in enumerate(pulse_cases):
                    for truth_index, truth_row in enumerate(context["truths"]):
                        tasks = [
                            (
                                pulse["id"], truth_row["id"], int(averaging), trial,
                                int(seeds[truth_index]) + pulse_index * 100_000
                                + int(averaging) * 1_000_000 + trial,
                            )
                            for trial in range(repetitions)
                        ]
                        trials = pool.map(_interpolation_trial, tasks, chunksize=4)
                        estimates = np.asarray([row[0] for row in trials])
                        converged = np.asarray([row[1] for row in trials])
                        bound_stuck = np.asarray([row[2] for row in trials])
                        intervals = np.asarray([row[3] for row in trials])
                        summary = summarize_estimator_trials(
                            estimates, float(truth_row["range_shift_mm"]), tolerance,
                            converged=converged, bound_stuck=bound_stuck,
                            confidence_intervals=intervals,
                        )
                        gates = _gate_status(config, summary)
                        conditions.append({
                            "pulse_id": pulse["id"],
                            "truth_id": truth_row["id"],
                            "truth_range_shift_mm": float(truth_row["range_shift_mm"]),
                            **summary,
                            "bias_to_std_ratio": float(
                                abs(summary["bias_mm"]) / max(summary["std_mm"], 1e-30)
                            ),
                            "gates": gates,
                            "all_gates_pass": bool(all(gates.values())),
                        })
                all_pass = bool(all(row["all_gates_pass"] for row in conditions))
                curve.append({
                    "averaging_count": int(averaging),
                    "noise_std_pa": float(
                        config["evidence_freeze"]["detector"]
                        ["absolute_output_rms_pa"]["primary"] / np.sqrt(int(averaging))
                    ),
                    "conditions": conditions,
                    "all_gates_pass": all_pass,
                })
                _write_json(checkpoint, {
                    "bias_comparison": bias_metrics,
                    "completed_methods": method_curves,
                    "active_method": method,
                    "active_curve": curve,
                })
                print(
                    f"Task0 {method} A={averaging}: pass={all_pass}; "
                    f"coverage={[round(row['interval_empirical_coverage'], 3) for row in conditions]}",
                    flush=True,
                )
                if (
                    not all_pass
                    and config["interpolation_bias"]["stop_after_first_coverage_failure"]
                ):
                    break
        valid = [row["averaging_count"] for row in curve if row["all_gates_pass"]]
        method_curves.append({
            "method": method,
            "curve": curve,
            "maximum_contiguous_valid_averaging_count": max(valid) if valid else None,
        })
    bias_by_method = {row["method"]: row for row in bias_metrics}
    eligible = [
        row for row in method_curves
        if row["maximum_contiguous_valid_averaging_count"] is not None
    ]
    adopted = min(
        eligible,
        key=lambda row: abs(
            bias_by_method[row["method"]]["noiseless_range_bias_mm"]
        ),
        default=None,
    )
    frozen = (
        adopted["maximum_contiguous_valid_averaging_count"]
        if adopted is not None else None
    )
    result = {
        "slice": "A1.interpolation_bias",
        "status": "pass" if frozen is not None else "stop-and-report",
        "independent_truth": truth,
        "bias_comparison": bias_metrics,
        "adopted_interpolation": adopted["method"] if adopted else None,
        "method_coverage_curves": method_curves,
        "frozen_averaging_count_a_star": frozen,
        "stop_reason": (
            None if frozen is not None else
            "No averaging count passed clinical, stability, and 90-98% coverage gates in every pulse/truth condition."
        ),
    }
    _write_json(root / "phase_a1" / "interpolation_bias_and_coverage.json", result)
    return result


def run_bias_limiting_coverage_curve(config, root):
    result_path = root / "phase_a1" / "interpolation_bias_and_coverage.json"
    result = json.loads(result_path.read_text())
    case_id = config["interpolation_bias"]["independent_truth"]["id"]
    pulse_id = config["evidence_freeze"]["pulse"]["truth_cases"][0]["id"]
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    truth = next(row for row in rows if row["id"] == case_id)
    repetitions = int(config["estimation"]["monte_carlo_repetitions"])
    tolerance = float(config["gates"]["clinical_tolerance_mm"])
    seed = int(config["interpolation_bias"]["coverage_noise_seeds"][1])
    workers = int(config["estimation"]["worker_processes"])
    method_curves = []
    checkpoint = root / "phase_a1" / "bias_limiting_curve_checkpoint.json"
    for method in (
            config["interpolation_bias"]["baseline_method"],
            config["interpolation_bias"]["candidate_method"]):
        curve = []
        with mp.get_context("spawn").Pool(
                processes=workers,
                initializer=_initialize_interpolation_worker,
                initargs=(config, str(root), method)) as pool:
            for averaging in config["estimation"]["averaging_counts"]:
                tasks = [
                    (
                        pulse_id, case_id, int(averaging), trial,
                        seed + int(averaging) * 1_000_000 + trial,
                    )
                    for trial in range(repetitions)
                ]
                trials = pool.map(_interpolation_trial, tasks, chunksize=4)
                estimates = np.asarray([row[0] for row in trials])
                converged = np.asarray([row[1] for row in trials])
                bound_stuck = np.asarray([row[2] for row in trials])
                intervals = np.asarray([row[3] for row in trials])
                summary = summarize_estimator_trials(
                    estimates, float(truth["range_shift_mm"]), tolerance,
                    converged=converged, bound_stuck=bound_stuck,
                    confidence_intervals=intervals,
                )
                curve.append({
                    "averaging_count": int(averaging),
                    "noise_std_pa": float(
                        config["evidence_freeze"]["detector"]
                        ["absolute_output_rms_pa"]["primary"]
                        / np.sqrt(int(averaging))
                    ),
                    **summary,
                    "bias_to_std_ratio": float(
                        abs(summary["bias_mm"]) / max(summary["std_mm"], 1e-30)
                    ),
                    "gates": _gate_status(config, summary),
                })
                _write_json(checkpoint, {
                    "completed_methods": method_curves,
                    "active_method": method,
                    "active_curve": curve,
                })
                print(
                    f"Bias curve {method} A={averaging}: "
                    f"bias={summary['bias_mm']:.5f} mm, "
                    f"STD={summary['std_mm']:.5f} mm, "
                    f"coverage={summary['interval_empirical_coverage']:.3f}",
                    flush=True,
                )
        method_curves.append({"method": method, "curve": curve})
    result["bias_limiting_condition"] = {
        "pulse_id": pulse_id,
        "truth_id": case_id,
        "truth_range_shift_mm": float(truth["range_shift_mm"]),
        "method_curves": method_curves,
    }
    _write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["a1.3", "a1.4", "interpolation", "bias-curve"]
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    config = _load_config(args.config)
    root = REPO / config["artifact_root"]
    if args.stage == "a1.3":
        result = run_a1_3(config, root)
    elif args.stage == "a1.4":
        result = run_a1_4(config, root)
    elif args.stage == "interpolation":
        result = run_interpolation_bias(config, root)
    else:
        result = run_bias_limiting_coverage_curve(config, root)
    summary = {
        "status": result["status"],
        "stop_reason": result["stop_reason"],
    }
    if args.stage == "a1.3":
        summary["first_averaging_meeting_all_gates"] = result[
            "first_averaging_meeting_all_gates"
        ]
    elif args.stage == "a1.4":
        summary["decision"] = result["decision"]
        summary["selected_estimator"] = result["selected_estimator"]
    elif args.stage == "interpolation":
        summary["frozen_averaging_count_a_star"] = result[
            "frozen_averaging_count_a_star"
        ]
    else:
        summary["frozen_averaging_count_a_star"] = result[
            "frozen_averaging_count_a_star"
        ]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
