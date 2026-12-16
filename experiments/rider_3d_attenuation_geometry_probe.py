"""Cheap 3D geometry gate for the attenuated RIDER joint estimator.

The preceding attenuation study already used a full 3D wave solver and a 3D
chest-wall surface. This experiment audits that fact, adds one explicitly
elevation-diverse named placement, and evaluates only the requested off-grid
truth before deciding whether a larger sweep is justified.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import experiments.rider_joint_competing_nuisances as joint
import experiments.rider_joint_competing_nuisances_attenuation as attenuated
from src.metric.rider_path_composition import (
    estimate_continuous_joint_two_nuisances,
    sensor_path_composition,
    summarize_range_error_samples,
    waveform_fisher_crb_multi,
)


RESULTS = REPO / "results" / "rider_3d_attenuation_geometry_probe"
ATTENUATION_RESULTS = (
    REPO / "results" / "rider_joint_competing_nuisances_attenuation"
)
LOSSLESS_OFFGRID = (
    REPO / "results" / "rider_joint_competing_nuisances" / "traces"
    / "offgrid_bone_3085_lung_588_range_0.npz"
)
OFFGRID_BONE_SPEED_M_S = 3085.0
OFFGRID_LUNG_SPEED_M_S = 588.0
OUT_OF_PLANE_DIVERSE = np.array([0, 85, 20, 88], dtype=int)
COUNTS = (2, 3, 4)
MONTE_CARLO_REPETITIONS = 80
CLINICAL_TOLERANCE_MM = 1.5
CLINICAL_PASS_PROBABILITY = 0.95
NOISE_SEED = 20260716
DX_MM = joint.DX_M * 1e3


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _placements():
    return {
        **joint.PLACEMENT_SENSOR_IDS,
        "out-of-plane-diverse": OUT_OF_PLANE_DIVERSE,
    }


def _geometry_row(name, sensor_ids, sensors, source, labels):
    points = sensors[sensor_ids]
    distances = np.linalg.norm((points - source) * DX_MM, axis=1)
    paths = sensor_path_composition(labels, source, points, DX_MM)
    return {
        "placement": name,
        "sensor_ids": sensor_ids,
        "sensor_kji": points,
        "elevation_offsets_vox": points[:, 0] - source[0],
        "elevation_span_mm": float(np.ptp(points[:, 0]) * DX_MM),
        "distance_min_mm": float(distances.min()),
        "distance_max_mm": float(distances.max()),
        "bone_path_mm": paths["L_bone_mm"],
        "lung_path_mm": paths["L_lung_mm"],
    }


def _estimate(observed, surface, range_mm, lung_nodes, sensor_ids):
    sensor_ids = np.asarray(sensor_ids, dtype=int)
    return estimate_continuous_joint_two_nuisances(
        observed[sensor_ids],
        surface[:, :, :, sensor_ids],
        range_mm,
        joint.TEMPLATE_BONE_SPEEDS,
        lung_nodes,
        initial_range_mm=0.0,
        initial_bone=2400.0,
        initial_lung=float(lung_nodes[1]),
    )


def _placement_probe(observed, surface, range_mm, lung_nodes, noise_std, dt):
    rows = []
    for placement_index, (name, ordered_ids) in enumerate(_placements().items()):
        for count in COUNTS:
            sensor_ids = ordered_ids[:count]
            _, dr, db, dl = attenuated._derivatives_subset(
                surface,
                range_mm,
                lung_nodes,
                OFFGRID_BONE_SPEED_M_S,
                OFFGRID_LUNG_SPEED_M_S,
                sensor_ids,
            )
            noiseless = _estimate(
                observed, surface, range_mm, lung_nodes, sensor_ids
            )
            rng = np.random.default_rng(
                np.random.SeedSequence([
                    NOISE_SEED, placement_index, count,
                ])
            )
            estimates = []
            for _ in range(MONTE_CARLO_REPETITIONS):
                noisy = observed[sensor_ids] + rng.normal(
                    0.0, noise_std, (count, observed.shape[1])
                )
                estimate = estimate_continuous_joint_two_nuisances(
                    noisy,
                    surface[:, :, :, sensor_ids],
                    range_mm,
                    joint.TEMPLATE_BONE_SPEEDS,
                    lung_nodes,
                    initial_range_mm=0.0,
                    initial_bone=2400.0,
                    initial_lung=float(lung_nodes[1]),
                )
                estimates.append(estimate["range_shift_mm"])
            summary = summarize_range_error_samples(
                estimates, CLINICAL_TOLERANCE_MM
            )
            crb = waveform_fisher_crb_multi(
                dr, np.stack([db, dl]), noise_std, dt
            )
            rows.append({
                "sensor_count": count,
                "placement": name,
                "sensor_ids": sensor_ids,
                "noiseless_range_error_mm": noiseless["range_shift_mm"],
                **summary,
                "joint_marginalization_cost": crb[
                    "marginalization_cost_ratio"
                ],
                "joint_crb_std_mm": crb["marginal_std_mm"],
                "empirical_std_to_crb_ratio": (
                    summary["std_mm"]
                    / max(crb["marginal_std_mm"], np.finfo(float).tiny)
                ),
                "cell_pass": bool(
                    summary["clinical_pass_probability"]
                    >= CLINICAL_PASS_PROBABILITY
                ),
            })
    return rows


def _nominal_sanity(surface, nominal, range_mm, lung_nodes):
    rows = []
    for name, ordered_ids in _placements().items():
        for count in COUNTS:
            estimate = _estimate(
                nominal, surface, range_mm, lung_nodes, ordered_ids[:count]
            )
            rows.append({
                "sensor_count": count,
                "placement": name,
                "range_error_mm": estimate["range_shift_mm"],
                "pass": bool(
                    abs(estimate["range_shift_mm"])
                    < CLINICAL_TOLERANCE_MM
                ),
            })
    return rows


def _snr_rows(lossless, with_attenuation, noise_std, sensors):
    lossless_rms = attenuated._signal_rms(lossless)
    attenuated_rms = attenuated._signal_rms(with_attenuation)
    tiny = np.finfo(float).tiny
    lossless_snr = 20.0 * np.log10(
        np.maximum(lossless_rms, tiny) / noise_std
    )
    attenuated_snr = 20.0 * np.log10(
        np.maximum(attenuated_rms, tiny) / noise_std
    )
    return [{
        "sensor_id": sensor_id,
        "k": int(sensors[sensor_id, 0]),
        "j": int(sensors[sensor_id, 1]),
        "i": int(sensors[sensor_id, 2]),
        "lossless_3d_snr_db": lossless_snr[sensor_id],
        "attenuated_3d_snr_db": attenuated_snr[sensor_id],
        "attenuation_snr_change_db": (
            attenuated_snr[sensor_id] - lossless_snr[sensor_id]
        ),
    } for sensor_id in range(len(sensors))]


def _write_csv(path, rows, columns):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            serialized = {name: row[name] for name in columns}
            if "sensor_ids" in serialized:
                serialized["sensor_ids"] = " ".join(
                    str(value) for value in serialized["sensor_ids"]
                )
            writer.writerow(serialized)


def _write_figure(rows, snr_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = tuple(_placements())
    colors = {
        "clustered": "#b45309",
        "spread": "#2563eb",
        "diverse-path": "#15803d",
        "out-of-plane-diverse": "#7e22ce",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    width = 0.18
    x = np.arange(len(COUNTS), dtype=float)
    for index, name in enumerate(names):
        selected = [row for row in rows if row["placement"] == name]
        offset = (index - 1.5) * width
        axes[0].bar(
            x + offset, [row["bias_mm"] for row in selected], width,
            label=name, color=colors[name],
        )
        axes[1].bar(
            x + offset, [row["std_mm"] for row in selected], width,
            color=colors[name],
        )
        axes[2].plot(
            COUNTS,
            [row["joint_marginalization_cost"] for row in selected],
            marker="o", color=colors[name], label=name,
        )
    axes[0].axhline(0.0, color="#374151", linewidth=0.8)
    axes[0].set_title("Signed range bias")
    axes[0].set_ylabel("bias (mm)")
    axes[1].set_title("Monte Carlo spread")
    axes[1].set_ylabel("STD (mm)")
    axes[2].set_title("Joint nuisance cost")
    axes[2].set_ylabel("marginalized / known-speed CRB")
    axes[2].set_xticks(COUNTS)
    for axis in axes[:2]:
        axis.set_xticks(x, COUNTS)
    for axis in axes:
        axis.set_xlabel("sensor count")
        axis.grid(axis="y", color="#d1d5db", linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(
        "RIDER attenuated 3D off-grid probe: bone 3085 m/s, lung 588 m/s"
    )
    fig.savefig(RESULTS / "offgrid_3d_geometry_probe.png", dpi=180)
    plt.close(fig)

    before = np.array([row["lossless_3d_snr_db"] for row in snr_rows])
    after = np.array([row["attenuated_3d_snr_db"] for row in snr_rows])
    low = min(before.min(), after.min()) - 1.0
    high = max(before.max(), after.max()) + 1.0
    fig, axis = plt.subplots(figsize=(6.8, 6.0), constrained_layout=True)
    axis.scatter(before, after, s=28, color="#2563eb", alpha=0.8)
    axis.plot([low, high], [low, high], "--", color="#374151")
    axis.set(
        xlim=(low, high), ylim=(low, high),
        xlabel="lossless 3D SNR (dB)",
        ylabel="attenuated 3D SNR (dB)",
        title="Same 3D geometry: attenuation effect",
    )
    axis.grid(color="#d1d5db", linewidth=0.6)
    fig.savefig(RESULTS / "offgrid_3d_snr.png", dpi=180)
    plt.close(fig)


def _write_geometry_figure(context):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sensors = context["sensors"].astype(float)
    source = context["ground_truth"].astype(float)
    relative = (sensors - source) * DX_MM
    colors = {
        "clustered": "#b45309",
        "spread": "#2563eb",
        "diverse-path": "#15803d",
        "out-of-plane-diverse": "#7e22ce",
    }
    fig = plt.figure(figsize=(9.2, 7.2), constrained_layout=True)
    axis = fig.add_subplot(111, projection="3d")
    axis.scatter(
        relative[:, 2], relative[:, 1], relative[:, 0],
        s=15, color="#9ca3af", alpha=0.35, label="90-sensor surface",
    )
    axis.scatter(0.0, 0.0, 0.0, marker="*", s=180, color="#111827",
                 label="Bragg source")
    for name, sensor_ids in _placements().items():
        selected = relative[sensor_ids]
        axis.plot(
            selected[:, 2], selected[:, 1], selected[:, 0],
            marker="o", markersize=6, linewidth=1.5,
            color=colors[name], label=name,
        )
    axis.set(
        xlabel="i offset (mm)",
        ylabel="j offset (mm)",
        zlabel="k / elevation offset (mm)",
        title="Existing RIDER sensor surface is already three-dimensional",
    )
    axis.legend(loc="upper left", frameon=False)
    fig.savefig(RESULTS / "sensor_geometry_3d.png", dpi=180)
    plt.close(fig)


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    context, support_audit = attenuated._load_context()
    attenuation = attenuated._attenuation_bundle(context)
    nominal_lung = joint._nominal_lung_speed(context)
    lung_nodes = np.array([450.0, nominal_lung, 750.0])
    range_mm = joint.TEMPLATE_RANGE_VOX * joint.DX_M * 1e3

    lossless_surface, analysis_dt = joint._template_surface(
        context, lung_nodes
    )
    context["analysis_dt"] = analysis_dt
    context["analysis_nt"] = lossless_surface.shape[-1]
    surface, dt = attenuated._attenuated_template_surface(
        context, attenuation, lung_nodes
    )
    observed, observed_dt = attenuated._ensure_attenuated_trace(
        context,
        attenuation,
        OFFGRID_BONE_SPEED_M_S,
        OFFGRID_LUNG_SPEED_M_S,
        0.0,
    )
    if not np.isclose(observed_dt, dt, rtol=0.0, atol=1e-15):
        raise RuntimeError("off-grid forward and template time grids differ")
    nominal, _ = attenuated._ensure_attenuated_trace(
        context, attenuation, 2400.0, nominal_lung, 0.0
    )

    prior = json.loads(
        (ATTENUATION_RESULTS / "attenuation_decision.json").read_text()
    )
    noise_std = float(prior["noise_model"]["fixed_noise_std_pa"])
    probe_rows = _placement_probe(
        observed, surface, range_mm, lung_nodes, noise_std, dt
    )
    nominal_rows = _nominal_sanity(
        surface, nominal, range_mm, lung_nodes
    )

    lossless_saved = np.load(LOSSLESS_OFFGRID)
    lossless = lossless_saved["traces"]
    snr_rows = _snr_rows(
        lossless, observed, noise_std, context["sensors"]
    )
    geometry_rows = [
        _geometry_row(
            name, sensor_ids, context["sensors"], context["ground_truth"],
            context["labels"],
        )
        for name, sensor_ids in _placements().items()
    ]
    attenuated_snr = np.array([
        row["attenuated_3d_snr_db"] for row in snr_rows
    ])
    for row in probe_rows:
        row["weakest_sensor_snr_db"] = float(
            attenuated_snr[row["sensor_ids"]].min()
        )
        row["strongest_sensor_snr_db"] = float(
            attenuated_snr[row["sensor_ids"]].max()
        )

    pass_rows = [row for row in probe_rows if row["cell_pass"]]
    fail_rows = [row for row in probe_rows if not row["cell_pass"]]
    clinically_separated = any(
        any(row["cell_pass"] for row in probe_rows
            if row["sensor_count"] == count)
        and any(not row["cell_pass"] for row in probe_rows
                if row["sensor_count"] == count)
        for count in COUNTS
    )
    decision = {
        "outcome": "a" if clinically_separated else "b",
        "full_3d_sweep_run": False,
        "reason": (
            "the single-point gate shows a placement-specific clinical failure"
            if clinically_separated else
            "all named placements pass the single-point gate; stop before the sweep"
        ),
        "passing_configurations": len(pass_rows),
        "failing_configurations": len(fail_rows),
    }

    trace_file = attenuated._trace_path(
        OFFGRID_BONE_SPEED_M_S, OFFGRID_LUNG_SPEED_M_S, 0.0
    )
    trace_metadata = np.load(trace_file)
    snr_change = np.array([
        row["attenuation_snr_change_db"] for row in snr_rows
    ])
    output = {
        "premise_audit": {
            "prior_solver_dimensionality": "full 3D k-Wave",
            "volume_shape_zyx": context["p0"].shape,
            "volume_extent_mm_zyx": np.asarray(context["p0"].shape) * DX_MM,
            "sensor_axis_ranges": [
                {
                    "min": int(context["sensors"][:, axis].min()),
                    "max": int(context["sensors"][:, axis].max()),
                    "unique": int(len(np.unique(context["sensors"][:, axis]))),
                }
                for axis in range(3)
            ],
            "dimensionality_transition": "none",
            "explanation": (
                "The solver and sensor surface were full 3D throughout. The "
                "attenuation result is a property of this geometry, frequency "
                "content, and path-length distribution."
            ),
        },
        "fixed": [
            "TOPAS dose", "full p0 source", "support-corrected maps",
            "density", "attenuation", "noise floor", "3D grid",
        ],
        "offgrid_truth": {
            "bone_speed_m_s": OFFGRID_BONE_SPEED_M_S,
            "lung_speed_m_s": OFFGRID_LUNG_SPEED_M_S,
        },
        "support_audit": support_audit,
        "geometry": geometry_rows,
        "nominal_sanity": nominal_rows,
        "probe_rows": probe_rows,
        "snr": {
            "minimum_attenuated_3d_snr_db": float(min(
                row["attenuated_3d_snr_db"] for row in snr_rows
            )),
            "median_attenuation_change_db": float(np.median(snr_change)),
            "worst_attenuation_change_db": float(snr_change.min()),
            "comparison": "lossless 3D versus attenuated 3D",
        },
        "new_forward_runtime_s": float(trace_metadata["runtime_s"]),
        "decision": decision,
        "sensor_optimization_run": False,
        "density_or_gruneisen_added": False,
    }
    (RESULTS / "geometry_probe.json").write_text(
        json.dumps(output, indent=2, default=_json_default) + "\n"
    )
    _write_csv(
        RESULTS / "geometry_probe.csv",
        probe_rows,
        (
            "sensor_count", "placement", "sensor_ids",
            "noiseless_range_error_mm", "bias_mm", "std_mm",
            "absolute_error_p95_mm", "clinical_pass_probability",
            "joint_marginalization_cost", "joint_crb_std_mm",
            "empirical_std_to_crb_ratio", "weakest_sensor_snr_db",
            "strongest_sensor_snr_db", "cell_pass",
        ),
    )
    _write_csv(
        RESULTS / "sensor_snr.csv",
        snr_rows,
        tuple(snr_rows[0]),
    )
    _write_figure(probe_rows, snr_rows)
    _write_geometry_figure(context)
    print(f"Saved {RESULTS / 'geometry_probe.json'}")
    print(decision["reason"])
    return output


if __name__ == "__main__":
    run()
