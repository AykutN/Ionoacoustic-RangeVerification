import numpy as np
import yaml

from src.metric.rider_phase_a1 import (
    bounded_multistart_profiled_estimate,
    finite_difference_profiled_jacobian,
    profile_amplitude,
    profiled_residual_jacobian,
    summarize_estimator_trials,
)


def _gaussian_model(parameters):
    center, width = parameters
    time = np.linspace(-5.0, 5.0, 201)
    waveform = np.exp(-0.5 * ((time - center) / width) ** 2)
    center_derivative = waveform * (time - center) / width ** 2
    width_derivative = waveform * (time - center) ** 2 / width ** 3
    return waveform, np.stack([center_derivative, width_derivative])


def test_phase_a1_config_freezes_sourced_blocking_inputs():
    config = yaml.safe_load(open("config/rider_phase_a1.yaml"))
    freeze = config["evidence_freeze"]
    assert freeze["pulse"]["estimator"]["doi"]
    assert freeze["detector"]["aperture"]["doi"] == "10.1118/1.4929939"
    assert freeze["detector"]["noise_spectrum"]["doi"] == "10.1118/1.4929939"
    assert freeze["detector"]["absolute_output_rms_pa"]["primary"] == 0.027
    assert freeze["trigger_jitter"]["status"] == "evidence-blocked"
    interpolation = config["interpolation_bias"]
    assert interpolation["independent_truth"]["energy_mev"] == 89.0
    assert interpolation["independent_truth"]["seed"] == 890541
    assert interpolation["stop_after_first_coverage_failure"] is True
    assert {case["energy_mev"] for case in config["heldout_lockbox"]["cases"]} == {
        87.75, 90.75,
    }


def test_profile_amplitude_recovers_scale_and_honors_bounds():
    waveform = np.linspace(-1.0, 1.0, 41)
    amplitude, at_bound = profile_amplitude(2.5 * waveform, waveform, (0.0, 4.0))
    assert np.isclose(amplitude, 2.5)
    assert not at_bound
    amplitude, at_bound = profile_amplitude(8.0 * waveform, waveform, (0.0, 4.0))
    assert amplitude == 4.0
    assert at_bound


def test_profiled_analytic_jacobian_matches_finite_difference():
    truth = np.array([0.35, 1.2])
    waveform, derivative = _gaussian_model(truth)
    observed = 1.7 * waveform + 0.01 * np.sin(np.arange(len(waveform)))
    _, analytic, _, _ = profiled_residual_jacobian(
        observed, waveform, derivative, (0.0, 4.0)
    )
    finite = finite_difference_profiled_jacobian(
        observed, lambda values: _gaussian_model(values)[0], truth, (0.0, 4.0)
    )
    assert np.allclose(analytic, finite, rtol=2e-5, atol=2e-7)


def test_profiled_jacobian_accepts_sensor_by_time_waveforms():
    waveform, derivative = _gaussian_model(np.array([0.25, 1.1]))
    waveform = np.stack([waveform, 0.7 * waveform])
    derivative = np.stack([derivative, 0.7 * derivative], axis=1)
    residual, jacobian, amplitude, _ = profiled_residual_jacobian(
        1.4 * waveform, waveform, derivative, (0.0, 4.0)
    )
    assert residual.shape == (waveform.size,)
    assert jacobian.shape == (waveform.size, 2)
    assert np.isclose(amplitude, 1.4)


def test_bounded_multistart_estimator_recovers_parameters_and_reports_bounds():
    truth = np.array([0.65, 1.35])
    observed = 2.2 * _gaussian_model(truth)[0]
    result = bounded_multistart_profiled_estimate(
        observed,
        _gaussian_model,
        ([-2.0, 0.5], [2.0, 2.0]),
        [[-1.5, 0.7], [0.0, 1.0], [1.5, 1.8]],
        amplitude_bounds=(0.0, 4.0),
        noise_std=0.01,
    )
    assert result["success"]
    assert np.allclose(result["parameters"], truth, atol=1e-5)
    assert np.isclose(result["amplitude"], 2.2, atol=1e-5)
    assert not result["bound_stuck"]
    assert result["starts_evaluated"] == 3
    assert result["covariance"].shape == (2, 2)
    assert np.allclose(np.diag(result["correlation"]), 1.0)
    assert result["candidate_parameters"].shape == (3, 2)


def test_trial_summary_keeps_bias_variance_and_coverage_separate():
    estimates = np.array([0.5, 1.5, 0.5, 1.5])
    intervals = np.array([
        [0.0, 1.0], [1.0, 2.0], [0.4, 0.8], [1.2, 1.8]
    ])
    summary = summarize_estimator_trials(
        estimates, 1.0, 0.75,
        converged=[True, True, False, True],
        bound_stuck=[False, True, False, False],
        confidence_intervals=intervals,
    )
    assert summary["bias_mm"] == 0.0
    assert np.isclose(summary["rmse_mm"], 0.5)
    assert np.isclose(summary["std_mm"], np.std(estimates - 1.0, ddof=1))
    assert summary["nonconvergence_rate"] == 0.25
    assert summary["bound_sticking_rate"] == 0.25
    assert summary["clinical_exceedance_rate"] == 0.0
    assert summary["interval_empirical_coverage"] == 0.5
