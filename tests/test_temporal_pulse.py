import numpy as np

from src.source.temporal_pulse import apply_temporal_pulse, gaussian_pulse_kernel


def test_gaussian_pulse_kernel_is_centered_normalized_and_has_requested_fwhm():
    dt_s = 0.05e-6
    requested_fwhm_s = 3.7e-6
    time_s, kernel = gaussian_pulse_kernel(dt_s, requested_fwhm_s)
    support = np.flatnonzero(kernel >= 0.5 * kernel.max())
    measured_fwhm_s = (support[-1] - support[0]) * dt_s

    assert len(kernel) % 2 == 1
    assert time_s[len(time_s) // 2] == 0.0
    assert np.isclose(kernel.sum(), 1.0)
    assert np.isclose(measured_fwhm_s, requested_fwhm_s, atol=2 * dt_s)


def test_temporal_pulse_broadens_and_reduces_an_impulse_without_shifting_it():
    traces = np.zeros((2, 301))
    traces[:, 150] = [1.0, 2.0]
    pulsed = apply_temporal_pulse(traces, 0.05e-6, 3.7e-6)

    assert np.array_equal(np.argmax(pulsed, axis=1), [150, 150])
    assert np.all(pulsed.max(axis=1) < traces.max(axis=1))
    assert np.allclose(pulsed.sum(axis=1), traces.sum(axis=1))
