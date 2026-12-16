"""Create a diagnostic RIDER 3D lung-wavefield plane visualization."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.rider_continuous_joint_estimator import (
    _interpolate_true_map,
    _trace_path,
)
from experiments.rider_joint_nuisance import (
    DX_M,
    PML,
    _load_context,
    _run_forward,
    _support_corrected_maps,
    ensure_joint_library,
)
from src.maps.rider_acoustic import LUNG_PARENCHYMA
from src.metric.rider_path_composition import dominant_frequency_hz, sensor_path_composition
from src.metric.rider_range_estimators import straight_ray_travel_time


RESULTS = REPO / "results" / "rider_continuous_joint"
TRACE_PATH = RESULTS / "lung_wavefield_plane_full_source.npz"
FIGURE_PATH = RESULTS / "lung_wavefield_diagnostic.png"
METADATA_PATH = RESULTS / "lung_wavefield_diagnostic.json"
TRUE_LUNG_SPEED_M_S = 588.0
SNAPSHOT_TIMES_US = (20.0, 40.0, 60.0)


def _plane_sensors(shape, k_index):
    jj, ii = np.meshgrid(
        np.arange(PML, shape[1] - PML),
        np.arange(PML, shape[2] - PML),
        indexing="ij",
    )
    return np.column_stack([
        np.full(jj.size, int(k_index)),
        jj.ravel(),
        ii.ravel(),
    ])


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    context = _load_context()
    _support_corrected_maps(context)
    library = ensure_joint_library(context, context["sensors"], "clinical", "lung")
    sound_speed, interpolation = _interpolate_true_map(
        context, library, TRUE_LUNG_SPEED_M_S
    )
    k_index = int(round(context["ground_truth"][0]))
    sensors = _plane_sensors(sound_speed.shape, k_index)
    if not TRACE_PATH.exists():
        forward = _run_forward(
            context, sound_speed, context["p0"], sensors=sensors
        )
        np.savez_compressed(
            TRACE_PATH,
            traces=forward.traces.astype(np.float32),
            sensors=sensors,
            dt=forward.dt,
        )
    saved = np.load(TRACE_PATH)
    traces = saved["traces"]
    dt = float(saved["dt"])
    sample_indices = [
        int(np.clip(round(time_us * 1e-6 / dt), 0, traces.shape[1] - 1))
        for time_us in SNAPSHOT_TIMES_US
    ]
    snapshots = []
    for sample in sample_indices:
        plane = np.full(sound_speed.shape[1:], np.nan)
        plane[tuple(sensors[:, 1:].T)] = traces[:, sample]
        snapshots.append(plane)
    pressure_limit = float(np.nanpercentile(np.abs(snapshots), 99.5))

    estimator_saved = np.load(_trace_path("lung", TRUE_LUNG_SPEED_M_S, 0.0))
    estimator_traces = estimator_saved["traces"]
    estimator_sensors = estimator_saved["sensors"]
    estimator_dt = float(estimator_saved["dt"])
    direct_transit_s = np.array([
        straight_ray_travel_time(
            sound_speed, sensor, context["ground_truth"], DX_M
        )
        for sensor in estimator_sensors
    ])
    lung_paths = sensor_path_composition(
        context["labels"], context["ground_truth"], estimator_sensors,
        DX_M * 1e3,
    )["L_lung_mm"]
    lung_crossing = lung_paths > 0
    estimator_time_s = np.arange(estimator_traces.shape[1]) * estimator_dt
    energy = estimator_traces ** 2 * estimator_dt
    post_direct = estimator_time_s[None, :] > direct_transit_s[:, None]
    frequency_hz = dominant_frequency_hz(estimator_traces, estimator_dt)
    post_direct_cycle = (
        estimator_time_s[None, :]
        > direct_transit_s[:, None] + 1.0 / frequency_hz
    )
    lung_energy = float(energy[lung_crossing].sum())
    post_direct_fraction = float(
        energy[lung_crossing][post_direct[lung_crossing]].sum() / lung_energy
    )
    post_direct_cycle_fraction = float(
        energy[lung_crossing][post_direct_cycle[lung_crossing]].sum() / lung_energy
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), constrained_layout=True)
    medium = axes[0].imshow(sound_speed[k_index], cmap="turbo", origin="lower")
    lung = context["labels"][k_index] == LUNG_PARENCHYMA
    axes[0].contour(lung, levels=[0.5], colors="white", linewidths=0.7)
    axes[0].plot(context["ground_truth"][2], context["ground_truth"][1], "kx", ms=8)
    axes[0].set_title("sound speed and lung boundary")
    fig.colorbar(medium, ax=axes[0], label="m/s", shrink=0.8)
    for axis, plane, time_us in zip(axes[1:], snapshots, SNAPSHOT_TIMES_US):
        image = axis.imshow(
            plane,
            cmap="seismic",
            origin="lower",
            vmin=-pressure_limit,
            vmax=pressure_limit,
        )
        axis.contour(lung, levels=[0.5], colors="black", linewidths=0.5)
        axis.plot(context["ground_truth"][2], context["ground_truth"][1], "kx", ms=7)
        axis.set_title(f"pressure at {time_us:.0f} us")
    fig.colorbar(image, ax=axes[1:], label="pressure (Pa, common clipped scale)", shrink=0.8)
    for axis in axes:
        axis.set_xlabel("i voxel")
        axis.set_ylabel("j voxel")
    fig.suptitle(
        "RIDER full-source 3D wavefield diagnostic, off-grid lung c=588 m/s"
    )
    fig.savefig(FIGURE_PATH, dpi=170)
    plt.close(fig)

    metadata = {
        "role": "diagnostic only; not estimator evidence",
        "solver": "3D k-Wave with an axial plane of recording points",
        "source": "actual full TOPAS-derived p0 consumed by the estimator",
        "field_equivalence": (
            "The recording plane changes only sampled locations; it does not alter "
            "the source, support-corrected map, or forward wavefield."
        ),
        "true_lung_speed_m_s": TRUE_LUNG_SPEED_M_S,
        "interpolation": interpolation,
        "axial_k_index": k_index,
        "n_plane_sensors": int(len(sensors)),
        "dt_s": dt,
        "snapshot_times_us": SNAPSHOT_TIMES_US,
        "pressure_clip_pa": pressure_limit,
        "arriving_energy_metric": {
            "definition": (
                "sum(p^2 dt) on the 84 clinical lung-crossing sensors; "
                "post-direct means samples later than the true-map 3D direct transit "
                "from the TOPAS Bragg coordinate"
            ),
            "n_lung_crossing_sensors": int(np.count_nonzero(lung_crossing)),
            "estimator_dt_s": estimator_dt,
            "post_direct_energy_fraction": post_direct_fraction,
            "post_direct_plus_one_cycle_energy_fraction": post_direct_cycle_fraction,
            "dominant_frequency_hz": frequency_hz,
            "interpretation_limit": (
                "late-energy proxy only; the full source includes entrance dose and "
                "lossless propagation prevents assigning all late energy uniquely to lung dwell"
            ),
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {FIGURE_PATH}")
    return metadata


if __name__ == "__main__":
    run()
