"""Reusable 3D k-Wave operations for RIDER diagnostics and map uncertainty."""
from __future__ import annotations

from dataclasses import dataclass
import os
import time

import numpy as np

from src.pipeline.rider_baseline import beam_axis_distal_roi_3d


@dataclass
class Forward3DResult:
    traces: np.ndarray
    mask_order_traces: np.ndarray
    dt: float
    nt: int
    runtime_s: float
    sensor_mask: np.ndarray
    cfl_reference_m_s: float


@dataclass
class Reconstruction3DResult:
    field: np.ndarray
    runtime_s: float


def bragg_only_diagnostic_source(p0, entry_kji, target_kji, *, half_width_vox=8,
                                 start_frac=0.75, end_frac=1.15):
    roi = beam_axis_distal_roi_3d(
        np.asarray(p0).shape, entry_kji, target_kji, half_width_vox=half_width_vox,
        start_frac=start_frac, end_frac=end_frac,
    )
    return np.where(roi, p0, 0.0), roi


def fibonacci_shell_sensors(center_kji, shape, *, n=300, radius_vox=28, pml=10):
    center = np.asarray(center_kji, dtype=float)
    shape = np.asarray(shape, dtype=int)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    points = []
    for index in range(int(n)):
        z = 1.0 - 2.0 * (index + 0.5) / n
        radial = np.sqrt(max(1.0 - z * z, 0.0))
        theta = golden * index
        points.append(center + radius_vox * np.array([np.cos(theta) * radial, np.sin(theta) * radial, z]))
    lower = np.full(3, int(pml) + 1)
    upper = shape - int(pml) - 2
    return np.unique(np.clip(np.rint(points).astype(int), lower, upper), axis=0)


def _kwave_components(shape, dx_m, *, c_reference, cfl, t_end_s):
    from kwave.kgrid import kWaveGrid
    from kwave.data import Vector

    grid = kWaveGrid(Vector(list(shape)), Vector([dx_m] * len(shape)))
    if t_end_s is None:
        grid.makeTime(float(c_reference), float(cfl))
    else:
        grid.makeTime(float(c_reference), float(cfl), float(t_end_s))
    return grid


def _options(pml, threads, *, gpu=False):
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions

    simulation = SimulationOptions(
        save_to_disk=True, pml_inside=True, smooth_p0=False, pml_size=int(pml)
    )
    execution = SimulationExecutionOptions(
        is_gpu_simulation=bool(gpu), num_threads=int(threads or os.cpu_count() or 8)
    )
    return simulation, execution


def _input_order_traces(mask_order_traces, sensors_kji, shape):
    sensors = np.asarray(sensors_kji, dtype=int)
    fortran_order = np.argsort(
        np.ravel_multi_index(tuple(sensors[:, axis] for axis in range(sensors.shape[1])), shape, order="F"),
        kind="stable",
    )
    inverse = np.empty(len(sensors), dtype=int)
    inverse[fortran_order] = np.arange(len(sensors))
    return mask_order_traces[inverse]


def forward_result_from_input_traces(traces, sensors_kji, shape, dt, *, cfl_reference_m_s):
    """Rebuild forward metadata for processing saved or filtered input-order traces."""
    traces = np.asarray(traces, dtype=float)
    sensors = np.asarray(sensors_kji, dtype=int)
    shape = tuple(int(value) for value in shape)
    if traces.ndim != 2 or sensors.shape != (traces.shape[0], 3):
        raise ValueError("traces and sensors must have matching sensor counts")
    mask = np.zeros(shape, dtype=float)
    mask[tuple(sensors.T)] = 1.0
    fortran_order = np.argsort(
        np.ravel_multi_index(tuple(sensors[:, axis] for axis in range(3)), shape, order="F"),
        kind="stable",
    )
    return Forward3DResult(
        traces=traces.copy(),
        mask_order_traces=traces[fortran_order].copy(),
        dt=float(dt),
        nt=int(traces.shape[1]),
        runtime_s=0.0,
        sensor_mask=mask,
        cfl_reference_m_s=float(cfl_reference_m_s),
    )


def run_kwave_forward_3d(sound_speed, density, p0, sensors_kji, dx_m, *,
                         pml=10, cfl=0.3, t_end_s=None, c_reference=None,
                         threads=None, attenuation=None,
                         attenuation_power=None, attenuation_mode=None, gpu=False):
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D

    sound_speed = np.asarray(sound_speed, dtype=float)
    density = np.asarray(density, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    sensors = np.asarray(sensors_kji, dtype=int)
    if not (sound_speed.shape == density.shape == p0.shape):
        raise ValueError("sound_speed, density and p0 must share a shape")
    if sensors.ndim != 2 or sensors.shape[1] != 3:
        raise ValueError("sensors_kji must be (n, 3)")
    if attenuation is not None and attenuation_power is None:
        raise ValueError("attenuation_power is required when attenuation is given")
    alpha = None
    if attenuation is not None:
        alpha = np.broadcast_to(
            np.asarray(attenuation, dtype=float), sound_speed.shape
        ).copy()
        if not np.isfinite(alpha).all() or np.any(alpha < 0):
            raise ValueError("attenuation must be finite and non-negative")
    reference = float(np.max(sound_speed) if c_reference is None else c_reference)
    grid = _kwave_components(sound_speed.shape, dx_m, c_reference=reference, cfl=cfl, t_end_s=t_end_s)
    mask = np.zeros(sound_speed.shape, dtype=float)
    mask[tuple(sensors.T)] = 1.0
    source = kSource()
    source.p0 = p0.copy()
    simulation, execution = _options(pml, threads, gpu=gpu)
    started = time.monotonic()
    medium = kWaveMedium(
        sound_speed=sound_speed.copy(),
        density=density.copy(),
        alpha_coeff=alpha,
        alpha_power=(float(attenuation_power) if alpha is not None else None),
        alpha_mode=(attenuation_mode if alpha is not None else None),
    )
    output = kspaceFirstOrder3D(
        kgrid=grid,
        source=source,
        sensor=kSensor(mask=mask.copy()),
        medium=medium,
        simulation_options=simulation,
        execution_options=execution,
    )
    runtime = time.monotonic() - started
    raw = np.atleast_2d(np.asarray(output["p"]))
    raw = raw if raw.shape[0] == len(sensors) else raw.T
    if not np.isfinite(raw).all():
        raise FloatingPointError("k-Wave forward output contains non-finite values")
    return Forward3DResult(
        traces=_input_order_traces(raw, sensors, sound_speed.shape),
        mask_order_traces=raw,
        dt=float(grid.dt),
        nt=int(grid.Nt),
        runtime_s=runtime,
        sensor_mask=mask,
        cfl_reference_m_s=reference,
    )


def run_kwave_forward_2d(sound_speed, density, p0, sensors_ij, dx_m, *,
                         pml=20, cfl=0.3, t_end_s=None, c_reference=None,
                         threads=None, attenuation=None, attenuation_power=None):
    """2D counterpart of run_kwave_forward_3d (same solver options, traces in input order)."""
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D

    sound_speed = np.asarray(sound_speed, dtype=float)
    density = np.asarray(density, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    sensors = np.asarray(sensors_ij, dtype=int)
    if not (sound_speed.ndim == 2 and sound_speed.shape == density.shape == p0.shape):
        raise ValueError("sound_speed, density and p0 must share one 2D shape")
    if sensors.ndim != 2 or sensors.shape[1] != 2:
        raise ValueError("sensors_ij must be (n, 2)")
    if attenuation is not None and attenuation_power is None:
        raise ValueError("attenuation_power is required when attenuation is given")
    reference = float(np.max(sound_speed) if c_reference is None else c_reference)
    grid = _kwave_components(sound_speed.shape, dx_m, c_reference=reference, cfl=cfl, t_end_s=t_end_s)
    mask = np.zeros(sound_speed.shape, dtype=float)
    mask[tuple(sensors.T)] = 1.0
    source = kSource()
    source.p0 = p0.copy()
    simulation, execution = _options(pml, threads)
    alpha = None if attenuation is None else np.broadcast_to(
        np.asarray(attenuation, dtype=float), sound_speed.shape).copy()
    started = time.monotonic()
    output = kspaceFirstOrder2D(
        kgrid=grid,
        source=source,
        sensor=kSensor(mask=mask.copy()),
        medium=kWaveMedium(
            sound_speed=sound_speed.copy(), density=density.copy(), alpha_coeff=alpha,
            alpha_power=(float(attenuation_power) if alpha is not None else None),
        ),
        simulation_options=simulation,
        execution_options=execution,
    )
    runtime = time.monotonic() - started
    raw = np.atleast_2d(np.asarray(output["p"]))
    raw = raw if raw.shape[0] == len(sensors) else raw.T
    if not np.isfinite(raw).all():
        raise FloatingPointError("k-Wave forward output contains non-finite values")
    return Forward3DResult(
        traces=_input_order_traces(raw, sensors, sound_speed.shape),
        mask_order_traces=raw,
        dt=float(grid.dt),
        nt=int(grid.Nt),
        runtime_s=runtime,
        sensor_mask=mask,
        cfl_reference_m_s=reference,
    )


def run_kwave_time_reversal_3d(forward: Forward3DResult, assumed_sound_speed,
                               assumed_density, dx_m, *, pml=10, threads=None):
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
    from kwave.reconstruction import TimeReversal
    from kwave.data import Vector

    sound_speed = np.asarray(assumed_sound_speed, dtype=float)
    density = np.asarray(assumed_density, dtype=float)
    if sound_speed.shape != density.shape or sound_speed.shape != forward.sensor_mask.shape:
        raise ValueError("assumed maps must match the forward grid")
    grid = kWaveGrid(Vector(list(sound_speed.shape)), Vector([dx_m, dx_m, dx_m]))
    grid.setTime(int(forward.nt), float(forward.dt))
    sensor = kSensor(mask=forward.sensor_mask.copy())
    # TimeReversal reverses and rescales recorded_pressure in place.  Each
    # reconstruction must therefore receive an independent copy, otherwise a
    # matched run contaminates the following mismatched run.
    sensor.recorded_pressure = forward.mask_order_traces.copy()
    simulation, execution = _options(pml, threads)
    started = time.monotonic()
    field = TimeReversal(
        grid,
        kWaveMedium(sound_speed=sound_speed.copy(), density=density.copy()),
        sensor,
    )(kspaceFirstOrder3D, simulation, execution)
    field = np.asarray(field)
    if not np.isfinite(field).all():
        raise FloatingPointError("k-Wave reconstruction contains non-finite values")
    return Reconstruction3DResult(field=field, runtime_s=time.monotonic() - started)
