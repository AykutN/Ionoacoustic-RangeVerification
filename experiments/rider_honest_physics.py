"""Add finite proton-pulse physics to the RIDER physical range library."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import experiments.rider_physical_range_templates as physical
from src.metric.rider_path_composition import dominant_frequency_hz
from src.metric.rider_path_composition import (
    estimate_continuous_range,
    finite_difference_derivative,
    interpolate_joint_waveform_two_nuisances,
    interpolate_range_waveform,
)
from src.maps.rider_acoustic import BONE_CORTICAL, BONE_TRABECULAR
from src.pipeline.rider_uncertainty import run_kwave_forward_3d
from src.source.temporal_pulse import apply_temporal_pulse


CONFIG_PATH = REPO / "config" / "rider_honest_physics.yaml"
DEFAULT_ROOT = REPO / "scratchpad" / "rider_physical_range_v1"
PML = 10


def _load_config(path=CONFIG_PATH):
    config = yaml.safe_load(Path(path).read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported honest-physics configuration")
    return config


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=physical._json_default) + "\n")


def _width_token(fwhm_us):
    return f"{float(fwhm_us):g}".replace(".", "p")


def _pulsed_trace_path(root, case_id, fwhm_us, propagation):
    return root / "honest_physics_v1" / "pulsed_traces" / (
        f"{case_id}_{propagation}_gaussian_{_width_token(fwhm_us)}us.npz"
    )


def run_lossless_forwards(root):
    cases = physical._all_cases(physical._load_config())
    pending = [
        case for case in cases
        if not (root / "cases" / case["id"] / "lossless_trace.npz").exists()
    ]
    if not pending:
        return
    context, _, _ = physical._load_model_context()
    for case in pending:
        case_dir = root / "cases" / case["id"]
        destination = case_dir / "lossless_trace.npz"
        source = np.load(case_dir / "source.npz")["p0"]
        forward = run_kwave_forward_3d(
            context["maps"]["nominal"], context["density"], source,
            context["sensors"], physical.joint_model.DX_M,
            pml=PML, cfl=physical.attenuated_model.ATTENUATION_CFL,
            c_reference=context["c_reference"], t_end_s=context["t_end_s"],
        )
        np.savez_compressed(
            destination,
            traces=forward.traces.astype(np.float32),
            dt=forward.dt,
            sensors=context["sensors"],
            runtime_s=forward.runtime_s,
        )
        print(f"Lossless physical forward {case['id']}: {forward.runtime_s:.1f}s", flush=True)


def build_pulsed_traces(config, root):
    pulse = config["temporal_pulse"]
    base_config = physical._load_config()
    for case in physical._all_cases(base_config):
        for propagation, filename in (
            ("attenuated", "nominal_trace.npz"),
            ("lossless", "lossless_trace.npz"),
        ):
            saved = np.load(root / "cases" / case["id"] / filename)
            for fwhm_us in pulse["sensitivity_fwhm_us"]:
                destination = _pulsed_trace_path(
                    root, case["id"], fwhm_us, propagation
                )
                if destination.exists():
                    continue
                pulsed = apply_temporal_pulse(
                    saved["traces"], float(saved["dt"]), float(fwhm_us) * 1e-6,
                    truncate_sigma=pulse["truncate_sigma"],
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    destination,
                    traces=pulsed.astype(np.float32),
                    dt=float(saved["dt"]),
                    fwhm_us=float(fwhm_us),
                    propagation=propagation,
                )


def _range_library(root, rows, fwhm_us, propagation):
    templates = sorted(
        (row for row in rows if row["role"] == "template"),
        key=lambda row: row["range_shift_mm"],
    )
    library = np.stack([
        np.load(_pulsed_trace_path(root, row["id"], fwhm_us, propagation))[
            "traces"
        ]
        for row in templates
    ])
    ranges = np.asarray([row["range_shift_mm"] for row in templates], dtype=float)
    dt = float(np.load(
        _pulsed_trace_path(root, templates[0]["id"], fwhm_us, propagation)
    )["dt"])
    return templates, ranges, library, dt


def _validate_one(config, root, rows, fwhm_us, propagation):
    _, ranges, library, dt = _range_library(
        root, rows, fwhm_us, propagation
    )
    truths = [row for row in rows if row["role"] == "truth"]
    analysis = config["m1_analysis"]
    rng = np.random.default_rng(
        int(analysis["random_seed"]) + int(round(10 * fwhm_us))
        + (0 if propagation == "attenuated" else 10000)
    )
    truth_results = []
    for truth in truths:
        observed = np.load(
            _pulsed_trace_path(root, truth["id"], fwhm_us, propagation)
        )["traces"]
        estimate = estimate_continuous_range(
            observed, library, ranges, initial_range_mm=0.0
        )
        truth_range = float(truth["range_shift_mm"])
        _, derivative = interpolate_range_waveform(library, ranges, truth_range)
        derivative_power = float(np.sum(derivative ** 2))
        signal_rms = float(np.sqrt(np.mean(observed ** 2)))
        monte_carlo = []
        for snr_db in analysis["snr_db"]:
            noise_std = signal_rms / 10.0 ** (float(snr_db) / 20.0)
            estimates = np.empty(int(analysis["monte_carlo_repetitions"]))
            for index in range(len(estimates)):
                noisy = observed + rng.normal(0.0, noise_std, observed.shape)
                estimates[index] = estimate_continuous_range(
                    noisy, library, ranges, initial_range_mm=0.0
                )["range_shift_mm"]
            empirical = float(np.var(estimates, ddof=1))
            predicted = float(noise_std ** 2 / derivative_power)
            interval = physical._bootstrap_variance_ratio(
                estimates, predicted, analysis["bootstrap_repetitions"], rng
            )
            monte_carlo.append({
                "snr_db": float(snr_db),
                "bias_mm": float(np.mean(estimates) - truth_range),
                "std_mm": float(np.std(estimates, ddof=1)),
                "physical_crb_std_mm": float(np.sqrt(predicted)),
                "empirical_to_crb_variance_ratio": empirical / predicted,
                "bootstrap_95_ci_ratio": interval,
            })
        truth_results.append({
            "truth_id": truth["id"],
            "truth_range_shift_mm": truth_range,
            "estimated_range_shift_mm": float(estimate["range_shift_mm"]),
            "signed_range_error_mm": float(estimate["range_shift_mm"] - truth_range),
            "bias_limited_at_30db": bool(
                abs(monte_carlo[1]["bias_mm"]) > monte_carlo[1]["std_mm"]
            ),
            "monte_carlo": monte_carlo,
        })
    nominal_trace = np.load(
        _pulsed_trace_path(root, "template_e89p25", fwhm_us, propagation)
    )["traces"]
    return {
        "fwhm_us": float(fwhm_us),
        "propagation": propagation,
        "dominant_frequency_hz": dominant_frequency_hz(nominal_trace, dt),
        "truths": truth_results,
    }


def _attenuation_effect(root, fwhm_us):
    attenuated = np.load(
        _pulsed_trace_path(root, "template_e89p25", fwhm_us, "attenuated")
    )
    lossless = np.load(
        _pulsed_trace_path(root, "template_e89p25", fwhm_us, "lossless")
    )
    att_rms = np.sqrt(np.mean(attenuated["traces"] ** 2, axis=1))
    loss_rms = np.sqrt(np.mean(lossless["traces"] ** 2, axis=1))
    change_db = 20.0 * np.log10(np.maximum(att_rms, 1e-30) / np.maximum(loss_rms, 1e-30))
    return {
        "fwhm_us": float(fwhm_us),
        "median_sensor_rms_change_db": float(np.median(change_db)),
        "worst_sensor_rms_change_db": float(np.min(change_db)),
        "best_sensor_rms_change_db": float(np.max(change_db)),
        "attenuated_dominant_frequency_hz": dominant_frequency_hz(
            attenuated["traces"], float(attenuated["dt"])
        ),
        "lossless_dominant_frequency_hz": dominant_frequency_hz(
            lossless["traces"], float(lossless["dt"])
        ),
    }


def _m2_trace_path(root, axis, value):
    token = f"{float(value):.10g}".replace(".", "p")
    return root / "honest_physics_v1" / "m2_traces" / f"{axis}_{token}.npz"


def _ensure_m2_trace(config, root, axis, value):
    destination = _m2_trace_path(root, axis, value)
    if destination.exists():
        return np.load(destination)["traces"], float(np.load(destination)["dt"])
    context, attenuation, _ = physical._load_model_context()
    source = np.load(root / "cases" / "template_e89p25" / "source.npz")["p0"].astype(float)
    density = context["density"].copy()
    alpha = attenuation.alpha_coeff.copy()
    power = float(attenuation.alpha_power)
    alpha_mode = attenuation.alpha_mode
    labels = context["labels"]
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    if axis == "bone_density_scale":
        density[bone] *= float(value)
        source[bone] *= float(value)
    elif axis == "bone_gamma_scale":
        source[bone] *= float(value)
    elif axis == "attenuation_alpha_scale":
        alpha *= float(value)
    elif axis == "attenuation_power_y":
        power = float(value)
        if np.isclose(power, 1.0):
            alpha_mode = "no_dispersion"
    else:
        raise KeyError(f"unknown M2 axis {axis!r}")
    forward = run_kwave_forward_3d(
        context["maps"]["nominal"], density, source, context["sensors"],
        physical.joint_model.DX_M, pml=PML,
        cfl=physical.attenuated_model.ATTENUATION_CFL,
        c_reference=context["c_reference"], t_end_s=context["t_end_s"],
        attenuation=alpha, attenuation_power=power,
        attenuation_mode=alpha_mode,
    )
    pulsed = apply_temporal_pulse(
        forward.traces, forward.dt,
        float(config["temporal_pulse"]["nominal_fwhm_us"]) * 1e-6,
        truncate_sigma=config["temporal_pulse"]["truncate_sigma"],
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination, traces=pulsed.astype(np.float32), dt=forward.dt,
        axis=axis, value=float(value), runtime_s=forward.runtime_s,
    )
    print(f"M2 forward {axis}={value:g}: {forward.runtime_s:.1f}s", flush=True)
    return pulsed, float(forward.dt)


def _nominal_pulsed_trace(root, case_id="template_e89p25"):
    saved = np.load(_pulsed_trace_path(root, case_id, 3.7, "attenuated"))
    return saved["traces"], float(saved["dt"])


def _physical_joint_derivatives(config, root):
    surface, ranges, bones, lungs, dt = physical._load_cached_joint_surface(
        physical._load_config(), root
    )
    shape = surface.shape
    pulsed = apply_temporal_pulse(
        surface.reshape((-1, shape[-1])), dt,
        float(config["temporal_pulse"]["nominal_fwhm_us"]) * 1e-6,
        truncate_sigma=config["temporal_pulse"]["truncate_sigma"],
    ).reshape(shape)
    waveform, dr, db, dl = interpolate_joint_waveform_two_nuisances(
        pulsed, ranges, bones, lungs, 0.0, 2400.0, float(lungs[1])
    )
    return waveform, dr, db, dl, dt


def _axis_derivative(config, root, axis_config):
    axis = axis_config["parameter"]
    values = np.asarray(axis_config["values"], dtype=float)
    nominal, dt = _nominal_pulsed_trace(root)
    traces = []
    for value in values:
        if np.isclose(value, 1.0) and axis != "attenuation_power_y":
            traces.append(nominal)
        elif axis == "attenuation_power_y" and np.isclose(value, 1.45):
            traces.append(nominal)
        else:
            trace, candidate_dt = _ensure_m2_trace(config, root, axis, value)
            if not np.isclose(candidate_dt, dt):
                raise RuntimeError("M2 traces do not share one time grid")
            traces.append(trace)
    nominal_coordinate = 1.45 if axis == "attenuation_power_y" else 1.0
    return finite_difference_derivative(
        np.stack(traces), values, nominal_coordinate
    )


def _profile_amplitude(design, waveform):
    direction = np.asarray(waveform, dtype=float).ravel()
    direction /= np.linalg.norm(direction)
    return design - np.outer(direction, direction @ design)


def _svd_audit(derivatives, waveform, sensor_ids, tolerance):
    ids = np.asarray(sensor_ids, dtype=int)
    design = np.column_stack([
        derivative[ids].ravel() for derivative in derivatives
    ])
    raw_norms = np.linalg.norm(design, axis=0)
    profiled = _profile_amplitude(design, waveform[ids])
    profiled_norms = np.linalg.norm(profiled, axis=0)
    nonzero = profiled_norms > np.finfo(float).eps * max(profiled_norms.max(), 1.0)
    normalized = profiled[:, nonzero] / profiled_norms[nonzero]
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.count_nonzero(singular > float(tolerance) * singular[0]))
    return {
        "sensor_count": int(len(ids)),
        "raw_derivative_norms": raw_norms,
        "profiled_derivative_norms": profiled_norms,
        "active_columns": np.flatnonzero(nonzero),
        "normalized_singular_values": singular,
        "rank": rank,
        "column_count_after_amplitude_profile": int(nonzero.sum()),
        "condition_number": (
            float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
        ),
    }


def run_m2(config, root):
    mapping = config["mapping_uncertainty"]
    waveform, dr, db, dl, dt = _physical_joint_derivatives(config, root)
    density = _axis_derivative(config, root, mapping["density_axis"])
    gamma = _axis_derivative(config, root, mapping["gamma_axis"])
    alpha = _axis_derivative(config, root, mapping["attenuation_scale_axis"])
    names = [
        "dR_mm", "c_bone_m_s", "c_lung_m_s", "bone_density_scale",
        "bone_gamma_scale", "attenuation_alpha_scale",
    ]
    derivatives = [dr, db, dl, density, gamma, alpha]
    tolerance = mapping["fim"]["singular_value_relative_tolerance"]
    audits = {
        "all_90": _svd_audit(derivatives, waveform, np.arange(90), tolerance)
    }
    placements = physical._load_config()["joint_representative"]["placements"]
    for placement, ids in placements.items():
        ids = np.asarray(ids, dtype=int)
        for count in (3, 4):
            audits[f"{placement}_n{count}"] = _svd_audit(
                derivatives, waveform, ids[:count], tolerance
            )
    result = {
        "parameter_names": names,
        "global_amplitude_profiled": True,
        "density_affects_propagation_and_p0": True,
        "gamma_scope": "bone-only measured phantom contrast; lung/soft remain provisional nominal",
        "attenuation_power_check": {
            "status": "blocked",
            "cause": (
                "k-Wave C++ 3D backend cannot represent y=1 absorption without "
                "also applying an invalid dispersion term, and cannot honor "
                "alpha_mode=no_dispersion"
            ),
            "action": "excluded rather than replaced by an uncited exponent",
        },
        "dt_s": dt,
        "audits": audits,
    }
    _write_json(root / "honest_physics_v1" / "m2_fim_audit.json", result)
    return result


def _required_averages(signal_rms_pa, noise_std_pa, target_snr_db):
    required = (
        float(noise_std_pa)
        * 10.0 ** (float(target_snr_db) / 20.0)
        / float(signal_rms_pa)
    ) ** 2
    return max(1, int(np.ceil(required)))


def _noise_summary(signal, noise_levels, targets):
    peak = np.max(np.abs(signal), axis=1)
    rms = np.sqrt(np.mean(signal ** 2, axis=1))
    summaries = []
    for noise in noise_levels:
        summaries.append({
            "noise_std_pa": float(noise),
            "single_pulse_peak_snr_db": 20.0 * np.log10(peak / float(noise)),
            "single_pulse_trace_rms_snr_db": 20.0 * np.log10(rms / float(noise)),
            "averages_for_trace_rms_snr": {
                f"{float(target):g}_db": np.asarray([
                    _required_averages(value, noise, target) for value in rms
                ])
                for target in targets
            },
        })
    return summaries


def _distribution_summary(values):
    array = np.asarray(values, dtype=float)
    return {
        "minimum": float(np.min(array)),
        "median": float(np.median(array)),
        "maximum": float(np.max(array)),
    }


def run_m3(config, root):
    noise = config["absolute_noise"]
    saved = np.load(
        _pulsed_trace_path(root, "template_e89p25", 3.7, "attenuated")
    )
    source = np.load(root / "cases" / "template_e89p25" / "source.npz")["p0"]
    protons_per_pulse = (
        float(noise["clinical_pulse_charge_pc"]) * 1e-12
        / float(noise["elementary_charge_c"])
    )
    scale = protons_per_pulse / float(noise["simulated_histories"])
    pulse_signal = np.asarray(saved["traces"], dtype=float) * scale
    sensor_metrics = _noise_summary(
        pulse_signal,
        noise["detector_noise_amplitude_pa"],
        noise["averaging_target_snr_db"],
    )
    placements = physical._load_config()["joint_representative"]["placements"]
    placement_results = {}
    for name, sensor_ids in placements.items():
        ids = np.asarray(sensor_ids, dtype=int)
        placement_results[name] = {}
        for count in (3, 4):
            subset = pulse_signal[ids[:count]]
            entries = _noise_summary(
                subset,
                noise["detector_noise_amplitude_pa"],
                noise["averaging_target_snr_db"],
            )
            placement_results[name][f"n{count}"] = [
                {
                    "noise_std_pa": row["noise_std_pa"],
                    "peak_snr_db": _distribution_summary(
                        row["single_pulse_peak_snr_db"]
                    ),
                    "trace_rms_snr_db": _distribution_summary(
                        row["single_pulse_trace_rms_snr_db"]
                    ),
                    "averages_for_trace_rms_snr": {
                        target: _distribution_summary(values)
                        for target, values in row[
                            "averages_for_trace_rms_snr"
                        ].items()
                    },
                }
                for row in entries
            ]
    result = {
        "source_batch_protons": int(noise["simulated_histories"]),
        "clinical_pulse_charge_pc": float(noise["clinical_pulse_charge_pc"]),
        "clinical_protons_per_pulse": protons_per_pulse,
        "linear_pressure_scale": scale,
        "expected_source_p0_peak_pa": float(np.max(source) * scale),
        "all_90_sensor_peak_pa": _distribution_summary(
            np.max(np.abs(pulse_signal), axis=1)
        ),
        "all_90_sensor_trace_rms_pa": _distribution_summary(
            np.sqrt(np.mean(pulse_signal ** 2, axis=1))
        ),
        "noise_evidence": noise["evidence"],
        "calculation_caveat": noise["calculation_caveat"],
        "all_90_sensor_noise_results": [
            {
                "noise_std_pa": row["noise_std_pa"],
                "peak_snr_db": _distribution_summary(
                    row["single_pulse_peak_snr_db"]
                ),
                "trace_rms_snr_db": _distribution_summary(
                    row["single_pulse_trace_rms_snr_db"]
                ),
                "averages_for_trace_rms_snr": {
                    target: _distribution_summary(values)
                    for target, values in row[
                        "averages_for_trace_rms_snr"
                    ].items()
                },
            }
            for row in sensor_metrics
        ],
        "named_placements": placement_results,
    }
    _write_json(root / "honest_physics_v1" / "m3_absolute_noise.json", result)
    return result


def run_m4(config, root):
    scope = config["delivery_scope"]
    result = {
        "delivery_scope": scope,
        "motion_simulation_run": False,
        "claim_allowed": (
            "static-phase, respiratory-gated range verification with coherent "
            "averaging restricted to pulses delivered inside one gate"
        ),
        "claim_not_allowed": scope["excluded_claim"],
    }
    _write_json(root / "honest_physics_v1" / "m4_delivery_scope.json", result)
    return result


def write_manifest(root):
    artifact_root = root / "honest_physics_v1"
    files = []
    for path in sorted(artifact_root.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        files.append({
            "path": str(path.relative_to(artifact_root)),
            "bytes": path.stat().st_size,
            "sha256": physical._hash_file(path),
        })
    physical_manifest = root / "artifact_manifest.json"
    result = {
        "schema_version": 1,
        "subject": "RIDER-1346917136",
        "artifact_root": "scratchpad/rider_physical_range_v1/honest_physics_v1",
        "config_sha256": physical._hash_file(CONFIG_PATH),
        "base_physical_manifest_sha256": (
            physical._hash_file(physical_manifest)
            if physical_manifest.exists() else None
        ),
        "patient_derived_artifacts_gitignored": True,
        "files": files,
    }
    _write_json(artifact_root / "artifact_manifest.json", result)
    return result


def run_m1(config, root):
    run_lossless_forwards(root)
    build_pulsed_traces(config, root)
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    validations = []
    attenuation = []
    for fwhm_us in config["temporal_pulse"]["sensitivity_fwhm_us"]:
        for propagation in ("lossless", "attenuated"):
            validations.append(
                _validate_one(config, root, rows, fwhm_us, propagation)
            )
        attenuation.append(_attenuation_effect(root, fwhm_us))
    result = {
        "pulse_model": config["temporal_pulse"],
        "physical_topas_range_sources": True,
        "independent_truths": True,
        "convolution_equivalence": (
            "linear time-invariant propagation: temporal convolution of each "
            "impulse response with the normalized energy-deposition pulse"
        ),
        "validations": validations,
        "attenuation_effect": attenuation,
    }
    output = root / "honest_physics_v1" / "m1_pulse_results.json"
    _write_json(output, result)
    _plot_m1(result, output.with_name("m1_pulse_results.png"))
    return result


def _plot_m1(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attenuated = [
        row for row in result["validations"]
        if row["propagation"] == "attenuated"
    ]
    widths = np.asarray([row["fwhm_us"] for row in attenuated])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for truth_index, label in enumerate(("88.75 MeV", "89.75 MeV")):
        errors = [
            row["truths"][truth_index]["signed_range_error_mm"]
            for row in attenuated
        ]
        axes[0].plot(widths, errors, "o-", label=label)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("signed range error (mm)")
    axes[0].legend(fontsize=8)
    axes[1].plot(
        widths,
        [row["dominant_frequency_hz"] / 1e3 for row in attenuated],
        "o-",
    )
    axes[1].set_ylabel("dominant frequency (kHz)")
    axes[2].plot(
        widths,
        [row["median_sensor_rms_change_db"] for row in result["attenuation_effect"]],
        "o-",
    )
    axes[2].set_ylabel("median attenuation effect (dB)")
    for axis in axes:
        axis.set_xlabel("Gaussian pulse FWHM (us)")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("lossless", "pulse", "m1", "m2", "m3", "m4", "manifest"),
        default="m1"
    )
    parser.add_argument("--artifact-root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()
    config = _load_config()
    root = Path(args.artifact_root).resolve()
    if args.stage == "lossless":
        run_lossless_forwards(root)
    elif args.stage == "pulse":
        build_pulsed_traces(config, root)
    elif args.stage == "m1":
        run_m1(config, root)
    elif args.stage == "m2":
        run_m2(config, root)
    elif args.stage == "m3":
        run_m3(config, root)
    elif args.stage == "m4":
        run_m4(config, root)
    else:
        write_manifest(root)


if __name__ == "__main__":
    main()
