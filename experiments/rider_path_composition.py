"""Blocking diagnostics for the RIDER path-composition characterization slice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.metric.rider_range_estimators import (
    derive_highpass_cutoff,
    estimate_axis_local_peak,
    estimate_differential_tof_position,
    highpass_filter_traces,
    track_feature_delays,
)
from src.pipeline.rider_uncertainty import (
    bragg_only_diagnostic_source,
    forward_result_from_input_traces,
    run_kwave_forward_3d,
    run_kwave_time_reversal_3d,
)


BASELINE = REPO / "scratchpad" / "rider_maincase" / "baseline_527944e"
UNCERTAINTY = REPO / "results" / "rider_uncertainty"
RESULTS = REPO / "results" / "rider_path_composition"
DX_M = 1.25e-3
PML = 10
ORIGINAL_SCENARIOS = ("nominal", "bone_c_3000", "bone_c_3170", "lung_c_low", "lung_c_high")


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
    arrays = np.load(BASELINE / "rider_baseline_arrays.npz")
    metrics = json.loads((BASELINE / "rider_baseline_metrics.json").read_text())
    phase = metrics["phaseF"]
    return {
        "p0": arrays["p0_iso"],
        "sound_speed": arrays["c_iso"],
        "density": arrays["rho_iso"],
        "sensors": arrays["sensors"],
        "entry": np.asarray(phase["planned_entry_kji"], dtype=float),
        "target": np.asarray(phase["planned_target_kji"], dtype=float),
        "ground_truth": np.asarray(phase["gt_kji"], dtype=float),
    }


def _shift_i(volume, cells):
    shifted = np.zeros_like(volume)
    if cells > 0:
        shifted[:, :, cells:] = volume[:, :, :-cells]
    elif cells < 0:
        shifted[:, :, :cells] = volume[:, :, -cells:]
    else:
        shifted[:] = volume
    return shifted


def generate_traces(force=False):
    RESULTS.mkdir(parents=True, exist_ok=True)
    paths = {
        "full": RESULTS / "full_source_traces.npz",
        "bragg": RESULTS / "bragg_only_traces.npz",
        "shifted": RESULTS / "bragg_shifted_2vox_traces.npz",
    }
    if not force and all(path.exists() for path in paths.values()):
        return paths

    context = _load_context()
    bragg, _ = bragg_only_diagnostic_source(
        context["p0"], context["entry"], context["target"]
    )
    sources = {
        "full": context["p0"],
        "bragg": bragg,
        "shifted": _shift_i(bragg, 2),
    }
    for name, source in sources.items():
        print(f"Generating {name} diagnostic traces")
        forward = run_kwave_forward_3d(
            context["sound_speed"], context["density"], source, context["sensors"],
            DX_M, pml=PML,
        )
        np.savez_compressed(
            paths[name], traces=forward.traces, dt=forward.dt, sensors=context["sensors"]
        )
    return paths


def _task1_acceptance():
    results = json.loads((UNCERTAINTY / "uncertainty_results.json").read_text())
    errors = []
    by_scenario = {}
    for scenario in ORIGINAL_SCENARIOS:
        scenario_errors = {
            "chest_wall_matched_mm": results["scenarios"][scenario]["chest_wall"]["matched"]["beam_axis_error_mm"],
            "chest_wall_mismatched_mm": results["scenarios"][scenario]["chest_wall"]["mismatched"]["beam_axis_error_mm"],
            "ideal_shell_matched_mm": results["scenarios"][scenario]["ideal_shell"]["matched"]["beam_axis_error_mm"],
        }
        by_scenario[scenario] = scenario_errors
        errors.extend(scenario_errors.values())
    unique = sorted(set(round(float(value), 6) for value in errors))
    return {
        "scenarios": by_scenario,
        "unique_errors_mm": unique,
        "previous_discrete_alphabet_mm": [0.645006, 0.912282, 1.266587],
        "pass": len(unique) > 3,
    }


def _forward_from_saved(traces, dt, context):
    return forward_result_from_input_traces(
        traces, context["sensors"], context["p0"].shape, dt,
        cfl_reference_m_s=float(np.max(context["sound_speed"])),
    )


def analyze(force_traces=False):
    paths = generate_traces(force=force_traces)
    context = _load_context()
    loaded = {name: np.load(path) for name, path in paths.items()}
    dt = float(loaded["bragg"]["dt"])
    traces = {name: value["traces"] for name, value in loaded.items()}

    task1 = _task1_acceptance()

    nominal_delays, nominal_correlations = track_feature_delays(
        traces["bragg"], traces["bragg"], dt
    )
    nominal_tof = estimate_differential_tof_position(
        nominal_delays, context["sound_speed"], context["sensors"], context["target"],
        context["entry"], DX_M,
    )
    nominal_tof_metrics = _point_metrics(
        nominal_tof["kji"], context["ground_truth"], context["entry"], context["target"]
    )

    bragg_forward = _forward_from_saved(traces["bragg"], dt, context)
    bragg_reconstruction = run_kwave_time_reversal_3d(
        bragg_forward, context["sound_speed"], context["density"], DX_M, pml=PML
    )
    bragg_tr = estimate_axis_local_peak(
        bragg_reconstruction.field, context["entry"], context["target"]
    )
    bragg_tr_metrics = _point_metrics(
        bragg_tr["kji"], context["ground_truth"], context["entry"], context["target"]
    )

    shifted_delays, shifted_correlations = track_feature_delays(
        traces["bragg"], traces["shifted"], dt
    )
    shifted_tof = estimate_differential_tof_position(
        shifted_delays, context["sound_speed"], context["sensors"], context["target"],
        context["entry"], DX_M,
    )
    shifted_truth = context["target"] + np.array([0.0, 0.0, 2.0])
    shifted_metrics = _point_metrics(
        shifted_tof["kji"], shifted_truth, context["entry"], context["target"]
    )
    task2 = {
        "estimator": "differential Bragg-feature cross-correlation plus 2D least-squares multilateration",
        "nominal": {
            **nominal_tof_metrics,
            "median_feature_correlation": float(np.median(nominal_correlations)),
        },
        "bragg_only_tr_secondary": bragg_tr_metrics,
        "known_2voxel_shift_validation": {
            **shifted_metrics,
            "estimated_range_shift_vox": shifted_tof["delta_range_vox"],
            "estimated_transverse_shift_vox": shifted_tof["delta_transverse_vox"],
            "median_feature_correlation": float(np.median(shifted_correlations)),
            "residual_rms_us": shifted_tof["residual_rms_s"] * 1e6,
        },
    }
    task2["comparable_tolerance_mm"] = 1.25
    task2["pass"] = (
        abs(nominal_tof_metrics["beam_axis_error_mm"] - bragg_tr_metrics["beam_axis_error_mm"])
        <= task2["comparable_tolerance_mm"]
        and shifted_metrics["beam_axis_error_mm"] <= task2["comparable_tolerance_mm"]
    )

    spectrum = derive_highpass_cutoff(traces["full"], traces["bragg"], dt)
    cutoff = spectrum["cutoff_hz"]
    filtered_full = highpass_filter_traces(traces["full"], dt, cutoff)
    filtered_bragg = highpass_filter_traces(traces["bragg"], dt, cutoff)
    filtered_delays, filtered_correlations = track_feature_delays(
        filtered_bragg, filtered_full, dt, max_shift_s=20e-6
    )
    filtered_tof = estimate_differential_tof_position(
        filtered_delays, context["sound_speed"], context["sensors"], context["target"],
        context["entry"], DX_M,
    )
    filtered_tof_metrics = _point_metrics(
        filtered_tof["kji"], context["ground_truth"], context["entry"], context["target"]
    )

    filtered_forward = _forward_from_saved(filtered_full, dt, context)
    filtered_reconstruction = run_kwave_time_reversal_3d(
        filtered_forward, context["sound_speed"], context["density"], DX_M, pml=PML
    )
    filtered_tr = estimate_axis_local_peak(
        filtered_reconstruction.field, context["entry"], context["target"]
    )
    filtered_tr_metrics = _point_metrics(
        filtered_tr["kji"], context["ground_truth"], context["entry"], context["target"]
    )
    cutoff_index = int(spectrum["selected_index"])
    task3 = {
        "cutoff_selection": "maximum retained Bragg-to-entrance energy ratio with at least 15% Bragg energy retained",
        "cutoff_hz": cutoff,
        "bragg_retained_fraction": float(spectrum["bragg_retained_fraction"][cutoff_index]),
        "entrance_retained_fraction": float(spectrum["entrance_retained_fraction"][cutoff_index]),
        "separation_ratio": float(spectrum["separation_ratio"][cutoff_index]),
        "filtered_full_source_tof": {
            **filtered_tof_metrics,
            "median_feature_correlation": float(np.median(filtered_correlations)),
            "residual_rms_us": filtered_tof["residual_rms_s"] * 1e6,
        },
        "filtered_full_source_tr_secondary": filtered_tr_metrics,
        "allowed_degradation_from_bragg_only_mm": 1.5,
    }
    task3["acceptance_limit_mm"] = (
        nominal_tof_metrics["beam_axis_error_mm"] + task3["allowed_degradation_from_bragg_only_mm"]
    )
    task3["pass"] = filtered_tof_metrics["beam_axis_error_mm"] <= task3["acceptance_limit_mm"]

    output = {
        "scope": "RIDER path-composition slice blocking gates",
        "task1_subvoxel": task1,
        "task2_tof": task2,
        "task3_filter": task3,
        "task4_bone_2400": {
            "implemented": True,
            "note": "Explicit control is numerically identical to nominal because nominal already uses the 2400 m/s reference.",
        },
        "stop_after_task": None if task3["pass"] else 3,
        "tasks_5_to_9_run": False,
        "stop_reason": None if task3["pass"] else (
            "Spectrum-derived high-pass filtering did not bring full-source TOF localization within 1.5 mm of the Bragg-only value."
        ),
    }
    _write_json(RESULTS / "blocking_results.json", output)
    _plot_spectrum(spectrum)
    print(
        f"Task 1 pass={task1['pass']}; Task 2 pass={task2['pass']}; "
        f"Task 3 pass={task3['pass']} (filtered TOF error "
        f"{filtered_tof_metrics['beam_axis_error_mm']:.2f} mm)"
    )
    if not task3["pass"]:
        print("STOP: Tasks 5-9 were not run, as required by the slice gate.")
    return output


def _plot_spectrum(spectrum):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frequency_khz = spectrum["frequencies_hz"] / 1e3
    selected = int(spectrum["selected_index"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].semilogy(frequency_khz, spectrum["bragg_power_fraction"], label="Bragg-only")
    axes[0].semilogy(frequency_khz, spectrum["entrance_power_fraction"], label="entrance component")
    axes[0].axvline(frequency_khz[selected], color="black", linestyle="--")
    axes[0].set(xlabel="frequency (kHz)", ylabel="normalized median power", xlim=(0, 800))
    axes[0].legend()
    axes[1].plot(frequency_khz, spectrum["bragg_retained_fraction"], label="Bragg retained")
    axes[1].plot(frequency_khz, spectrum["entrance_retained_fraction"], label="entrance retained")
    axes[1].axvline(frequency_khz[selected], color="black", linestyle="--")
    axes[1].set(xlabel="high-pass cutoff (kHz)", ylabel="retained spectral energy", xlim=(0, 800))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fft_filter_justification.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-traces", action="store_true")
    args = parser.parse_args()
    analyze(force_traces=args.force_traces)


if __name__ == "__main__":
    main()
