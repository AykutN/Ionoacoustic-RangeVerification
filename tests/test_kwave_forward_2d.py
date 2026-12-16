import subprocess

import numpy as np
import pytest

from src.pipeline.rider_uncertainty import run_kwave_forward_2d


def _run(sensors):
    n, dx, c = 128, 0.5e-3, 1500.0
    p0 = np.zeros((n, n))
    yy, xx = np.indices((n, n))
    p0[(yy - 64) ** 2 + (xx - 64) ** 2 <= 4] = 1.0
    try:
        return run_kwave_forward_2d(
            np.full((n, n), c), np.full((n, n), 1000.0), p0, sensors, dx,
            pml=10, cfl=0.3, t_end_s=40e-6, threads=2,
        ), dx, c
    except (subprocess.CalledProcessError, OSError) as error:
        pytest.skip(f"k-Wave C++ binary unavailable: {error}")


def test_arrival_times_follow_input_sensor_order():
    sensors = np.array([[64, 110], [64, 90], [20, 64]])
    result, dx, c = _run(sensors)
    distance = np.linalg.norm((sensors - 64) * dx, axis=1)
    peak_time = np.argmax(result.traces, axis=1) * result.dt
    assert result.traces.shape[0] == 3
    assert np.all(np.abs(peak_time - distance / c) < 2.0 * dx / c)
    assert np.argsort(peak_time).tolist() == np.argsort(distance).tolist()
