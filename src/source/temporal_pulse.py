"""Temporal energy-deposition pulses for linear thermoacoustic waveforms."""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def gaussian_pulse_kernel(dt_s, fwhm_s, *, truncate_sigma=4.0):
    """Return a centered, unit-area discrete Gaussian energy-deposition pulse."""
    dt_s = float(dt_s)
    fwhm_s = float(fwhm_s)
    truncate_sigma = float(truncate_sigma)
    if dt_s <= 0 or fwhm_s <= 0 or truncate_sigma <= 0:
        raise ValueError("dt_s, fwhm_s, and truncate_sigma must be positive")
    sigma_s = fwhm_s / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    half_samples = max(1, int(np.ceil(truncate_sigma * sigma_s / dt_s)))
    time_s = np.arange(-half_samples, half_samples + 1, dtype=float) * dt_s
    kernel = np.exp(-0.5 * (time_s / sigma_s) ** 2)
    kernel /= kernel.sum()
    return time_s, kernel


def apply_temporal_pulse(traces, dt_s, fwhm_s, *, truncate_sigma=4.0):
    """Convolve sensor impulse responses with a centered Gaussian pulse."""
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2:
        raise ValueError("traces must be a sensor-by-time array")
    _, kernel = gaussian_pulse_kernel(
        dt_s, fwhm_s, truncate_sigma=truncate_sigma
    )
    pulsed = fftconvolve(traces, kernel[None, :], mode="same", axes=-1)
    if not np.isfinite(pulsed).all():
        raise FloatingPointError("pulsed traces contain non-finite values")
    return pulsed
