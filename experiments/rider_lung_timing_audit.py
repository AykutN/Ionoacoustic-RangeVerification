"""Audit simple causes of the weak RIDER lung timing regression."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.rider_joint_nuisance import (
    DX_M,
    _bragg_trace_path,
    _load_context,
    _support_corrected_maps,
)
from src.maps.rider_acoustic import LUNG_PARENCHYMA
from src.metric.rider_path_composition import (
    dominant_frequency_hz,
    sensor_mask_path_length,
    sensor_path_composition,
    sensor_slowness_shift,
)
from src.metric.rider_range_estimators import (
    straight_ray_travel_time,
    track_feature_delays,
    track_windowed_feature_delays,
)


RESULTS = REPO / "results" / "rider_lung_timing_audit"
LUNG_SCENARIOS = ("lung_c_low", "lung_c_high")
BONE_SCENARIOS = ("bone_c_3000", "bone_c_3170")
WINDOW_HALF_CYCLES = 1.0
R2_DECISION_THRESHOLD = 0.5


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _regress(measured_s, predictor):
    measured = np.asarray(measured_s, dtype=float)
    predictor = np.asarray(predictor, dtype=float)
    design = np.column_stack([predictor, np.ones_like(predictor)])
    slope, intercept = np.linalg.lstsq(design, measured, rcond=None)[0]
    fitted = slope * predictor + intercept
    residual = measured - fitted
    total = float(np.sum((measured - measured.mean()) ** 2))
    return {
        "slope": float(slope),
        "intercept_s": float(intercept),
        "r_squared": 1.0 - float(np.sum(residual ** 2)) / total if total > 0 else 1.0,
        "residual_rms_us": float(np.sqrt(np.mean(residual ** 2)) * 1e6),
    }


def _summary(values):
    values = np.asarray(values, dtype=float)
    return {
        "minimum": float(values.min()),
        "median": float(np.median(values)),
        "maximum": float(values.max()),
    }


def run():
    context = _load_context()
    support_audit = _support_corrected_maps(context)
    saved = {
        scenario: np.load(_bragg_trace_path("clinical", scenario))
        for scenario in ("nominal", *LUNG_SCENARIOS, *BONE_SCENARIOS)
    }
    nominal_traces = saved["nominal"]["traces"]
    sensors = saved["nominal"]["sensors"]
    dt = float(saved["nominal"]["dt"])
    frequency_hz = dominant_frequency_hz(nominal_traces, dt)
    half_width_s = WINDOW_HALF_CYCLES / frequency_hz
    expected_arrivals_s = np.array([
        straight_ray_travel_time(
            context["maps"]["nominal"], sensor, context["ground_truth"], DX_M
        )
        for sensor in sensors
    ])

    total_paths = sensor_path_composition(
        context["labels"], context["ground_truth"], sensors, DX_M * 1e3
    )
    total_lung_mm = total_paths["L_lung_mm"]
    collapsed_sensors = sensors.copy()
    collapsed_sensors[:, 0] = int(round(context["ground_truth"][0]))
    collapsed_lung_mm = sensor_path_composition(
        context["labels"], context["ground_truth"], collapsed_sensors, DX_M * 1e3
    )["L_lung_mm"]
    out_of_plane_mm = np.abs(sensors[:, 0] - context["ground_truth"][0]) * DX_M * 1e3

    output = {
        "source": "Bragg-only diagnostic source; no entrance-dose component",
        "dominant_frequency_hz": frequency_hz,
        "window_half_width_us": half_width_s * 1e6,
        "window_definition": "expected nominal 3D ray arrival plus/minus one measured dominant period",
        "decision_threshold_r_squared": R2_DECISION_THRESHOLD,
        "map_support_audit": support_audit,
        "a4_dimensionality": {
            "ray_implementation": "true 3D [k,j,i] source-to-sensor sampling",
            "source_coordinates_kji": context["ground_truth"],
            "sensor_out_of_plane_displacement_mm": _summary(out_of_plane_mm),
            "sensors_with_nonzero_out_of_plane_displacement": int(np.count_nonzero(out_of_plane_mm)),
            "true_3d_lung_path_mm": _summary(total_lung_mm),
            "diagnostic_collapsed_plane_lung_path_mm": _summary(collapsed_lung_mm),
            "absolute_3d_minus_collapsed_path_mm": _summary(
                np.abs(total_lung_mm - collapsed_lung_mm)
            ),
        },
        "scenarios": {},
        "c1_bone_window_integrity": {},
    }

    for scenario in BONE_SCENARIOS:
        whole_delays, whole_correlations = track_feature_delays(
            nominal_traces, saved[scenario]["traces"], dt, max_shift_s=12e-6
        )
        windowed_delays, windowed_correlations = track_windowed_feature_delays(
            nominal_traces,
            saved[scenario]["traces"],
            dt,
            expected_arrivals_s,
            half_width_s,
            max_shift_s=12e-6,
        )
        output["c1_bone_window_integrity"][scenario] = {
            "whole_trace_median_correlation": float(np.median(whole_correlations)),
            "windowed_median_correlation": float(np.median(windowed_correlations)),
            "windowed_timing_integrity_pass": float(np.median(windowed_correlations)) >= 0.95,
            "whole_trace_shift_us": _summary(whole_delays * 1e6),
            "windowed_shift_us": _summary(windowed_delays * 1e6),
        }

    best_r_squared = -np.inf
    for scenario in LUNG_SCENARIOS:
        traces = saved[scenario]["traces"]
        whole_delays, whole_correlations = track_feature_delays(
            nominal_traces, traces, dt, max_shift_s=12e-6
        )
        windowed_delays, windowed_correlations = track_windowed_feature_delays(
            nominal_traces,
            traces,
            dt,
            expected_arrivals_s,
            half_width_s,
            max_shift_s=12e-6,
        )
        changed = np.abs(
            context["maps"][scenario] - context["maps"]["nominal"]
        ) > 1e-6
        changed_lung_mm = sensor_mask_path_length(
            changed, context["ground_truth"], sensors, DX_M * 1e3
        )
        slowness_shift_s = sensor_slowness_shift(
            context["maps"]["nominal"],
            context["maps"][scenario],
            context["ground_truth"],
            sensors,
            DX_M,
            support_mask=changed,
        )
        collapsed_fit = _regress(windowed_delays, collapsed_lung_mm)
        fits = {
            "baseline_whole_trace_total_lung_length": _regress(
                whole_delays, total_lung_mm
            ),
            "a1_windowed_bragg_packet_total_lung_length": _regress(
                windowed_delays, total_lung_mm
            ),
            "a2_windowed_bragg_packet_slowness_integral": _regress(
                windowed_delays, slowness_shift_s
            ),
            "a3_windowed_bragg_packet_changed_support_length": _regress(
                windowed_delays, changed_lung_mm
            ),
            "a4_true_3d_total_lung_length": _regress(
                windowed_delays, total_lung_mm
            ),
            "a4_diagnostic_collapsed_plane_length": collapsed_fit,
        }
        candidate_keys = (
            "a1_windowed_bragg_packet_total_lung_length",
            "a2_windowed_bragg_packet_slowness_integral",
            "a3_windowed_bragg_packet_changed_support_length",
            "a4_true_3d_total_lung_length",
        )
        best_r_squared = max(best_r_squared, *(fits[key]["r_squared"] for key in candidate_keys))
        output["scenarios"][scenario] = {
            "whole_trace_median_correlation": float(np.median(whole_correlations)),
            "windowed_median_correlation": float(np.median(windowed_correlations)),
            "changed_support_voxels": int(np.count_nonzero(changed)),
            "changed_support_outside_lung": int(np.count_nonzero(
                changed & (context["labels"] != LUNG_PARENCHYMA)
            )),
            "changed_support_path_mm": _summary(changed_lung_mm),
            "slowness_integral_us": _summary(slowness_shift_s * 1e6),
            "fits": fits,
        }

    output["best_corrected_r_squared"] = float(best_r_squared)
    output["branch"] = "B1" if best_r_squared > R2_DECISION_THRESHOLD else "B2"
    output["branch_reason"] = (
        "At least one corrected simple model exceeds the declared R2 threshold."
        if output["branch"] == "B1"
        else "All corrected simple models remain below the declared R2 threshold."
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    destination = RESULTS / "lung_timing_audit.json"
    destination.write_text(json.dumps(output, indent=2, default=_json_default) + "\n")

    print("scenario,baseline_R2,A1_window_R2,A2_slowness_R2,A3_changed_R2,A4_3D_R2")
    for scenario, result in output["scenarios"].items():
        fits = result["fits"]
        print(
            scenario,
            *(f"{fits[key]['r_squared']:.4f}" for key in (
                "baseline_whole_trace_total_lung_length",
                "a1_windowed_bragg_packet_total_lung_length",
                "a2_windowed_bragg_packet_slowness_integral",
                "a3_windowed_bragg_packet_changed_support_length",
                "a4_true_3d_total_lung_length",
            )),
            sep=",",
        )
    print(f"Decision: {output['branch']} ({output['branch_reason']})")
    return output


if __name__ == "__main__":
    run()
