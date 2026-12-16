import numpy as np

from src.metric.rider_range_estimators import (
    estimate_axis_local_peak,
    estimate_differential_tof_position,
    estimate_profile_correlation,
    estimate_toa_axis,
    pick_trace_arrival,
    derive_highpass_cutoff,
    highpass_filter_traces,
    refine_peak_3d,
    straight_ray_travel_time,
    track_feature_delays,
    track_windowed_feature_delays,
    tof_position_jacobian_2d,
)


def _gaussian_field(peak_i, shape=(20, 20, 64), sigma=1.5):
    kk, jj, ii = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    return np.exp(-((kk - 10) ** 2 + (jj - 10) ** 2 + (ii - peak_i) ** 2) / (2 * sigma ** 2))


def test_axis_local_peak_ignores_stronger_entrance_peak():
    field = 3.0 * _gaussian_field(10) + _gaussian_field(45)
    result = estimate_axis_local_peak(field, (10, 10, 5), (10, 10, 45), start_frac=0.55)
    assert abs(result["kji"][2] - 45) < 1.0


def test_axis_local_peak_refines_fractional_peak():
    field = _gaussian_field(45.3)
    result = estimate_axis_local_peak(field, (10, 10, 5), (10, 10, 45), start_frac=0.55)
    assert abs(result["kji"][2] - 45.3) < 0.15
    assert 0.0 < abs(result["subsample_offset"]) < 1.0


def test_refine_peak_3d_recovers_fractional_gaussian_center():
    shape = (25, 25, 40)
    center = np.array([11.25, 12.4, 21.3])
    kk, jj, ii = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    field = np.exp(-((kk - center[0]) ** 2 + (jj - center[1]) ** 2 + (ii - center[2]) ** 2) / 4.0)
    discrete = np.array(np.unravel_index(np.argmax(field), shape))
    refined = refine_peak_3d(field, discrete)
    assert np.allclose(refined, center, atol=0.08)


def test_profile_correlation_recovers_template_shift():
    template = _gaussian_field(45)
    reconstruction = _gaussian_field(39)
    result = estimate_profile_correlation(
        reconstruction, template, (10, 10, 5), (10, 10, 45), start_frac=0.55
    )
    assert abs(result["kji"][2] - 39) < 1.5
    assert result["correlation"] > 0.9


def test_latest_arrival_picker_selects_later_significant_pulse():
    t = np.linspace(0.0, 50e-6, 1001)
    trace = np.exp(-((t - 10e-6) / 0.5e-6) ** 2) + 0.6 * np.exp(-((t - 35e-6) / 0.5e-6) ** 2)
    assert abs(pick_trace_arrival(trace, t, mode="latest") - 35e-6) < 0.2e-6
    assert abs(pick_trace_arrival(trace, t, mode="strongest") - 10e-6) < 0.2e-6


def test_feature_delay_tracking_is_subsample_accurate():
    from scipy.ndimage import shift

    dt = 0.1e-6
    t = np.arange(600) * dt
    reference = np.exp(-((t - 25e-6) / 0.8e-6) ** 2)[None]
    observed = shift(reference, (0, 3.4), order=3, mode="constant")
    delays, correlations = track_feature_delays(reference, observed, dt)
    assert abs(delays[0] - 0.34e-6) < 0.02e-6
    assert correlations[0] > 0.99


def test_windowed_delay_ignores_later_reflection():
    from scipy.ndimage import shift

    dt = 0.1e-6
    t = np.arange(1000) * dt
    direct = np.exp(-((t - 25e-6) / 0.8e-6) ** 2)
    reflected = 3.0 * np.exp(-((t - 65e-6) / 0.8e-6) ** 2)
    reference = (direct + reflected)[None]
    observed = (
        shift(direct, 3.0, order=3, mode="constant")
        + shift(reflected, -8.0, order=3, mode="constant")
    )[None]
    delays, correlations = track_windowed_feature_delays(
        reference, observed, dt, np.array([25e-6]), 4e-6,
    )
    assert abs(delays[0] - 0.3e-6) < 0.02e-6
    assert correlations[0] > 0.98


def test_spectrum_derived_highpass_prefers_bragg_dominant_band():
    dt = 0.25e-6
    t = np.arange(2048) * dt
    entrance = np.sin(2 * np.pi * 60e3 * t)
    bragg = 0.5 * np.sin(2 * np.pi * 300e3 * t)
    full = np.tile(entrance + bragg, (4, 1))
    bragg_traces = np.tile(bragg, (4, 1))
    spectrum = derive_highpass_cutoff(full, bragg_traces, dt)
    filtered = highpass_filter_traces(full, dt, spectrum["cutoff_hz"])
    assert 100e3 < spectrum["cutoff_hz"] < 300e3
    assert np.std(filtered) < np.std(full)


def test_straight_ray_time_in_uniform_medium():
    c = np.full((24, 24, 64), 1500.0)
    result = straight_ray_travel_time(c, (12, 12, 5), (12, 12, 50), 1e-3)
    assert np.isclose(result, 45e-3 / 1500.0, rtol=1e-6)


def test_toa_axis_estimator_recovers_candidate_with_common_time_offset():
    c = np.full((24, 24, 64), 1500.0)
    sensors = np.array([[2, 12, 5], [21, 12, 10], [12, 2, 20], [12, 21, 30]])
    entry = np.array([12, 12, 5])
    target = np.array([12, 12, 45])
    true_fraction = 0.9
    source = entry + true_fraction * (target - entry)
    t = np.linspace(0.0, 80e-6, 1601)
    traces = []
    for sensor in sensors:
        arrival = straight_ray_travel_time(c, sensor, source, 1e-3) + 4e-6
        traces.append(np.exp(-((t - arrival) / 0.4e-6) ** 2))
    result = estimate_toa_axis(
        np.asarray(traces), t, sensors, c, entry, target, 1e-3,
        start_frac=0.6, end_frac=1.1, n_candidates=101,
    )
    assert abs(result["fraction"] - true_fraction) <= 0.02


def test_differential_tof_multilateration_recovers_2d_shift():
    c = np.full((32, 32, 64), 1500.0)
    sensors = np.array([
        [4, 4, 5], [27, 5, 8], [6, 27, 12], [25, 26, 18], [16, 3, 25], [16, 28, 30]
    ])
    entry = np.array([16.0, 16.0, 5.0])
    reference = np.array([16.0, 16.0, 45.0])
    jacobian, _ = tof_position_jacobian_2d(c, sensors, reference, entry, 1e-3)
    expected_delta = np.array([1.2, -0.7])
    result = estimate_differential_tof_position(
        jacobian @ expected_delta, c, sensors, reference, entry, 1e-3
    )
    assert np.allclose(
        [result["delta_range_vox"], result["delta_transverse_vox"]],
        expected_delta,
        atol=1e-8,
    )
    assert result["rank"] == 2
