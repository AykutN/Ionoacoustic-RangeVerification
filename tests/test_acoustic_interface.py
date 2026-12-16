"""Tests for the solver-neutral acoustic forward interface."""
import numpy as np
import pytest
from src.forward.acoustic_interface import run_acoustic_forward, ForwardResult

N, DX = 96, 1e-3


def _gaussian(cx, cz, sigma=3.0):
    yy, xx = np.mgrid[0:N, 0:N]
    return np.exp(-((xx - cz) ** 2 + (yy - cx) ** 2) / (2 * sigma ** 2))


def _homog():
    return _gaussian(48, 30), np.full((N, N), 1000.0), np.full((N, N), 1500.0)


def _kwave_ok():
    try:
        p0, rho, c = _homog()
        run_acoustic_forward(p0, rho, c, np.array([[48, 70]]), DX, solver="kwave")
        return True
    except Exception:
        return False


def test_jwave_backend_standardized_output():
    p0, rho, c = _homog()
    sensors = np.array([[48, 70], [30, 60], [70, 60]])
    res = run_acoustic_forward(p0, rho, c, sensors, DX, solver="jwave")
    assert isinstance(res, ForwardResult)
    assert res.traces.shape[0] == len(sensors) and res.traces.ndim == 2
    assert res.t.shape == (res.traces.shape[1],)
    assert res.solver_name == "jwave" and res.sensor_order == "input"
    assert res.grid["N"] == N and res.dt > 0 and res.attenuation_convention == ""


def test_jwave_rejects_attenuation():
    p0, rho, c = _homog()
    with pytest.raises(NotImplementedError, match="lossless"):
        run_acoustic_forward(p0, rho, c, np.array([[48, 70]]), DX,
                             solver="jwave", attenuation=5.0, attenuation_power=1.5)


def test_sensor_order_is_input_order_jwave():
    """Traces must be returned in INPUT order: the sensor nearest the source (by input
    index) has the earliest arrival, regardless of grid column-major ordering."""
    p0, rho, c = _homog()                       # source at (48, 30)
    sensors = np.array([[48, 80], [48, 45], [48, 65]])   # near = index 1 (col 45)
    res = run_acoustic_forward(p0, rho, c, sensors, DX, solver="jwave")
    arrivals = [int(np.argmax(np.abs(res.traces[i]))) for i in range(len(sensors))]
    assert np.argmin(arrivals) == 1             # index 1 (closest) arrives first


@pytest.mark.skipif(not _kwave_ok(), reason="k-Wave binary/libs unavailable")
def test_kwave_backend_applies_attenuation():
    p0, rho, c = _homog()
    sensors = np.array([[48, 60], [48, 80]])
    loss = run_acoustic_forward(p0, rho, c, sensors, DX, solver="kwave")
    att = run_acoustic_forward(p0, rho, c, sensors, DX, solver="kwave",
                               attenuation=10.0, attenuation_power=1.5)
    assert loss.solver_name == "kwave" and att.attenuation_convention != ""
    # attenuation reduces amplitude, more so at the farther sensor
    assert np.max(np.abs(att.traces[1])) < np.max(np.abs(loss.traces[1]))


@pytest.mark.skipif(not _kwave_ok(), reason="k-Wave binary/libs unavailable")
def test_sensor_order_is_input_order_kwave():
    p0, rho, c = _homog()
    sensors = np.array([[48, 80], [48, 45], [48, 65]])   # near = index 1
    res = run_acoustic_forward(p0, rho, c, sensors, DX, solver="kwave")
    arrivals = [int(np.argmax(np.abs(res.traces[i]))) for i in range(len(sensors))]
    assert np.argmin(arrivals) == 1


# --------------------------- 3D readiness (no hard-coded axes) ---------------------------
def test_jwave_3d_backend_shapes():
    M = 32
    zz, yy, xx = np.mgrid[0:M, 0:M, 0:M]
    p0 = np.exp(-((xx-8)**2+(yy-16)**2+(zz-16)**2)/(2*2.0**2))
    rho = np.full((M, M, M), 1000.0); c = np.full((M, M, M), 1500.0)
    sensors = np.array([[16, 24, 16], [16, 8, 16]])
    res = run_acoustic_forward(p0, rho, c, sensors, DX, solver="jwave")
    assert res.grid["ndim"] == 3 and res.grid["shape"] == (M, M, M)
    assert res.traces.shape[0] == 2 and res.solver_name == "jwave"


def test_sensors_idx_ndim_must_match_grid():
    M = 24
    p0 = np.zeros((M, M, M)); rho = np.full((M, M, M), 1000.0); c = np.full((M, M, M), 1500.0)
    with pytest.raises(ValueError, match="sensors_idx"):
        run_acoustic_forward(p0, rho, c, np.array([[12, 12]]), DX, solver="jwave")  # 2 cols for 3D
