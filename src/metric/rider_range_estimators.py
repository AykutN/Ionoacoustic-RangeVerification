"""Range estimators used to diagnose the RIDER limited-aperture reconstruction."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import butter, correlate, correlation_lags, find_peaks, hilbert, sosfiltfilt


def axis_coordinates(entry_kji, target_kji, *, end_frac=1.2, samples_per_voxel=2):
    entry = np.asarray(entry_kji, dtype=float)
    target = np.asarray(target_kji, dtype=float)
    axis = target - entry
    length = float(np.linalg.norm(axis))
    if length <= 0:
        raise ValueError("entry and target must differ")
    n = max(int(np.ceil(length * end_frac * samples_per_voxel)) + 1, 2)
    fractions = np.linspace(0.0, end_frac, n)
    return entry[:, None] + axis[:, None] * fractions, fractions


def beam_axis_profile(field, entry_kji, target_kji, *, end_frac=1.2,
                      samples_per_voxel=2, smooth_sigma=1.0):
    coords, fractions = axis_coordinates(
        entry_kji, target_kji, end_frac=end_frac, samples_per_voxel=samples_per_voxel
    )
    profile = map_coordinates(np.abs(np.asarray(field, dtype=float)), coords, order=1, mode="nearest")
    if smooth_sigma > 0:
        profile = gaussian_filter1d(profile, smooth_sigma)
    return profile, coords, fractions


def masked_argmax(field, mask):
    field = np.abs(np.asarray(field, dtype=float))
    mask = np.asarray(mask, dtype=bool)
    if field.shape != mask.shape or not mask.any():
        raise ValueError("mask must be non-empty and match the field")
    return np.array(np.unravel_index(int(np.argmax(np.where(mask, field, -np.inf))), field.shape))


def _parabolic_offset(left, center, right):
    denominator = float(left) - 2.0 * float(center) + float(right)
    if denominator >= 0.0 or abs(denominator) < np.finfo(float).eps:
        return 0.0
    return float(np.clip(0.5 * (float(left) - float(right)) / denominator, -1.0, 1.0))


def refine_peak_3d(field, peak_kji, mask=None):
    """Refine a discrete 3D maximum with separable local quadratic fits."""
    values = np.abs(np.asarray(field, dtype=float))
    peak = np.asarray(peak_kji, dtype=int)
    if values.ndim != 3 or peak.shape != (3,):
        raise ValueError("field must be 3D and peak_kji must have three coordinates")
    allowed = None if mask is None else np.asarray(mask, dtype=bool)
    if allowed is not None and allowed.shape != values.shape:
        raise ValueError("mask must match field")
    refined = peak.astype(float)
    center = float(values[tuple(peak)])
    for axis in range(3):
        if peak[axis] <= 0 or peak[axis] >= values.shape[axis] - 1:
            continue
        before = peak.copy()
        after = peak.copy()
        before[axis] -= 1
        after[axis] += 1
        if allowed is not None and not (allowed[tuple(before)] and allowed[tuple(after)]):
            continue
        refined[axis] += _parabolic_offset(values[tuple(before)], center, values[tuple(after)])
    return refined


def estimate_axis_local_peak(field, entry_kji, target_kji, *, start_frac=0.55,
                             end_frac=1.15, prominence_fraction=0.02):
    profile, coords, fractions = beam_axis_profile(field, entry_kji, target_kji, end_frac=end_frac)
    allowed = fractions >= start_frac
    local = profile[allowed]
    offset = int(np.flatnonzero(allowed)[0])
    prominence = float(local.max()) * float(prominence_fraction)
    peaks, props = find_peaks(local, prominence=prominence)
    if peaks.size:
        selected = int(peaks[np.argmax(local[peaks])]) + offset
        first = int(peaks[0]) + offset
    else:
        selected = int(np.argmax(local)) + offset
        first = selected
    offset_fraction = 0.0
    if 0 < selected < len(profile) - 1:
        offset_fraction = _parabolic_offset(
            profile[selected - 1], profile[selected], profile[selected + 1]
        )
    step = float(fractions[1] - fractions[0])
    refined_fraction = float(fractions[selected] + offset_fraction * step)
    refined_kji = np.asarray(entry_kji, dtype=float) + refined_fraction * (
        np.asarray(target_kji, dtype=float) - np.asarray(entry_kji, dtype=float)
    )
    return {
        "kji": refined_kji,
        "fraction": refined_fraction,
        "amplitude": float(profile[selected]),
        "first_peak_kji": coords[:, first],
        "first_peak_fraction": float(fractions[first]),
        "discrete_sample_index": selected,
        "subsample_offset": offset_fraction,
        "profile": profile,
        "fractions": fractions,
    }


def estimate_profile_correlation(reconstruction, source_template, entry_kji, target_kji, *,
                                 start_frac=0.55, end_frac=1.15):
    recon, coords, fractions = beam_axis_profile(
        reconstruction, entry_kji, target_kji, end_frac=end_frac
    )
    template, _, _ = beam_axis_profile(source_template, entry_kji, target_kji, end_frac=end_frac)
    allowed = fractions >= start_frac
    r = recon[allowed] - recon[allowed].mean()
    q = template[allowed] - template[allowed].mean()
    if np.linalg.norm(r) == 0 or np.linalg.norm(q) == 0:
        raise ValueError("profiles must contain non-constant signal")
    corr = correlate(r / np.linalg.norm(r), q / np.linalg.norm(q), mode="full")
    lag = int(np.argmax(corr) - (len(q) - 1))
    template_peak = int(np.argmax(template[allowed]))
    estimate_local = int(np.clip(template_peak + lag, 0, allowed.sum() - 1))
    estimate = int(np.flatnonzero(allowed)[0]) + estimate_local
    return {
        "kji": coords[:, estimate],
        "fraction": float(fractions[estimate]),
        "correlation": float(corr.max()),
        "lag_samples": lag,
        "profile": recon,
        "template_profile": template,
        "fractions": fractions,
    }


def pick_trace_arrival(trace, t, *, mode="latest", threshold_fraction=0.15):
    trace = np.asarray(trace, dtype=float)
    t = np.asarray(t, dtype=float)
    if trace.shape != t.shape or trace.size < 3:
        raise ValueError("trace and t must be matching one-dimensional arrays")
    envelope = np.abs(hilbert(trace))
    peaks, _ = find_peaks(envelope, height=envelope.max() * float(threshold_fraction))
    if not peaks.size:
        index = int(np.argmax(envelope))
    elif mode == "latest":
        index = int(peaks[-1])
    elif mode == "strongest":
        index = int(peaks[np.argmax(envelope[peaks])])
    else:
        raise ValueError("mode must be 'latest' or 'strongest'")
    return float(t[index])


def track_feature_delays(reference_traces, traces, dt, *, max_shift_s=12e-6):
    """Track per-sensor waveform delay relative to a nominal reference."""
    reference = np.asarray(reference_traces, dtype=float)
    observed = np.asarray(traces, dtype=float)
    if reference.shape != observed.shape or reference.ndim != 2:
        raise ValueError("reference_traces and traces must be matching 2D arrays")
    max_lag = int(np.ceil(float(max_shift_s) / float(dt)))
    delays = np.empty(reference.shape[0], dtype=float)
    correlations = np.empty(reference.shape[0], dtype=float)
    for sensor_id, (ref_trace, trace) in enumerate(zip(reference, observed)):
        ref_trace = ref_trace - ref_trace.mean()
        trace = trace - trace.mean()
        values = correlate(trace, ref_trace, mode="full", method="fft")
        lags = correlation_lags(trace.size, ref_trace.size, mode="full")
        allowed = np.abs(lags) <= max_lag
        local_values = values[allowed]
        local_lags = lags[allowed]
        best = int(np.argmax(local_values))
        offset = 0.0
        if 0 < best < len(local_values) - 1:
            offset = _parabolic_offset(
                local_values[best - 1], local_values[best], local_values[best + 1]
            )
        delays[sensor_id] = (float(local_lags[best]) + offset) * float(dt)
        denominator = np.linalg.norm(ref_trace) * np.linalg.norm(trace)
        correlations[sensor_id] = float(local_values[best] / max(denominator, 1e-30))
    return delays, correlations


def track_windowed_feature_delays(reference_traces, traces, dt, center_times_s,
                                  half_width_s, *, max_shift_s=12e-6):
    """Track delays inside sensor-specific windows around expected arrivals."""
    reference = np.asarray(reference_traces, dtype=float)
    observed = np.asarray(traces, dtype=float)
    centers = np.asarray(center_times_s, dtype=float)
    if reference.shape != observed.shape or reference.ndim != 2:
        raise ValueError("reference_traces and traces must be matching 2D arrays")
    if centers.shape != (reference.shape[0],):
        raise ValueError("center_times_s must contain one value per sensor")
    half_samples = int(np.ceil(float(half_width_s) / float(dt)))
    if half_samples < 2:
        raise ValueError("half_width_s must span at least two samples")

    delays = np.empty(reference.shape[0], dtype=float)
    correlations = np.empty(reference.shape[0], dtype=float)
    for sensor_id, center in enumerate(centers):
        center_sample = int(round(center / float(dt)))
        start = max(center_sample - half_samples, 0)
        stop = min(center_sample + half_samples + 1, reference.shape[1])
        if stop - start < 5:
            raise ValueError("arrival window does not contain enough samples")
        sensor_delays, sensor_correlations = track_feature_delays(
            reference[sensor_id:sensor_id + 1, start:stop],
            observed[sensor_id:sensor_id + 1, start:stop],
            dt,
            max_shift_s=min(float(max_shift_s), (stop - start - 2) * float(dt)),
        )
        delays[sensor_id] = sensor_delays[0]
        correlations[sensor_id] = sensor_correlations[0]
    return delays, correlations


def derive_highpass_cutoff(full_traces, bragg_traces, dt, *,
                           minimum_bragg_retention=0.15, minimum_frequency_hz=50e3):
    """Select a high-pass cutoff from measured Bragg/entrance spectral separation."""
    full = np.asarray(full_traces, dtype=float)
    bragg = np.asarray(bragg_traces, dtype=float)
    if full.shape != bragg.shape or full.ndim != 2:
        raise ValueError("full_traces and bragg_traces must be matching 2D arrays")
    entrance = full - bragg
    frequencies = np.fft.rfftfreq(full.shape[1], float(dt))

    def aggregate(values):
        power = np.median(np.abs(np.fft.rfft(values, axis=1)) ** 2, axis=0)
        power = gaussian_filter1d(power, 1.5)
        return power / max(float(power.sum()), 1e-30)

    bragg_power = aggregate(bragg)
    entrance_power = aggregate(entrance)
    bragg_retained = np.cumsum(bragg_power[::-1])[::-1]
    entrance_retained = np.cumsum(entrance_power[::-1])[::-1]
    separation = bragg_retained / np.maximum(entrance_retained, 1e-30)
    allowed = (
        (bragg_retained >= float(minimum_bragg_retention))
        & (frequencies >= float(minimum_frequency_hz))
    )
    if not allowed.any():
        raise ValueError("no FFT bin satisfies the requested Bragg-retention constraint")
    selected = int(np.argmax(np.where(allowed, separation, -np.inf)))
    return {
        "cutoff_hz": float(frequencies[selected]),
        "frequencies_hz": frequencies,
        "bragg_power_fraction": bragg_power,
        "entrance_power_fraction": entrance_power,
        "bragg_retained_fraction": bragg_retained,
        "entrance_retained_fraction": entrance_retained,
        "separation_ratio": separation,
        "selected_index": selected,
    }


def highpass_filter_traces(traces, dt, cutoff_hz, *, order=4):
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2:
        raise ValueError("traces must be a 2D sensor-by-time array")
    sos = butter(int(order), float(cutoff_hz), btype="highpass", fs=1.0 / float(dt), output="sos")
    return sosfiltfilt(sos, traces, axis=1)


def tof_position_jacobian_2d(sound_speed, sensors_kji, reference_kji, entry_kji, dx_m, *,
                             step_vox=0.25):
    """Finite-difference TOF Jacobian for range and in-plane transverse position."""
    sensors = np.asarray(sensors_kji, dtype=float)
    reference = np.asarray(reference_kji, dtype=float)
    beam = reference - np.asarray(entry_kji, dtype=float)
    beam /= np.linalg.norm(beam)
    transverse_seed = np.array([0.0, 1.0, 0.0])
    transverse = transverse_seed - np.dot(transverse_seed, beam) * beam
    transverse /= np.linalg.norm(transverse)
    basis = np.column_stack([beam, transverse])
    jacobian = np.empty((len(sensors), 2), dtype=float)
    for column in range(2):
        delta = basis[:, column] * float(step_vox)
        plus = np.array([
            straight_ray_travel_time(sound_speed, sensor, reference + delta, dx_m)
            for sensor in sensors
        ])
        minus = np.array([
            straight_ray_travel_time(sound_speed, sensor, reference - delta, dx_m)
            for sensor in sensors
        ])
        jacobian[:, column] = (plus - minus) / (2.0 * float(step_vox))
    return jacobian, basis


def estimate_differential_tof_position(delays_s, sound_speed, sensors_kji, reference_kji,
                                       entry_kji, dx_m):
    """Estimate a 2D position change from differential per-sensor TOF."""
    delays = np.asarray(delays_s, dtype=float)
    sensors = np.asarray(sensors_kji, dtype=float)
    if delays.shape != (len(sensors),):
        raise ValueError("delays_s must contain one value per sensor")
    jacobian, basis = tof_position_jacobian_2d(
        sound_speed, sensors, reference_kji, entry_kji, dx_m
    )
    delta, residuals, rank, singular = np.linalg.lstsq(jacobian, delays, rcond=None)
    estimate = np.asarray(reference_kji, dtype=float) + basis @ delta
    fitted = jacobian @ delta
    return {
        "kji": estimate,
        "delta_range_vox": float(delta[0]),
        "delta_transverse_vox": float(delta[1]),
        "residual_rms_s": float(np.sqrt(np.mean((delays - fitted) ** 2))),
        "rank": int(rank),
        "condition_number": float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf,
        "jacobian_s_per_vox": jacobian,
        "basis_kji": basis,
    }


def straight_ray_travel_time(sound_speed, sensor_kji, point_kji, dx_m):
    sensor = np.asarray(sensor_kji, dtype=float)
    point = np.asarray(point_kji, dtype=float)
    length_vox = float(np.linalg.norm(point - sensor))
    n = max(int(np.ceil(length_vox * 2)) + 1, 2)
    coords = sensor[:, None] + (point - sensor)[:, None] * np.linspace(0.0, 1.0, n)
    speeds = map_coordinates(np.asarray(sound_speed, dtype=float), coords, order=1, mode="nearest")
    segment_m = length_vox * float(dx_m) / (n - 1)
    return float(np.sum(segment_m / speeds[:-1]))


def estimate_toa_axis(traces, t, sensors_kji, sound_speed, entry_kji, target_kji, dx_m, *,
                      start_frac=0.55, end_frac=1.15, arrival_mode="latest",
                      n_candidates=48):
    traces = np.asarray(traces, dtype=float)
    sensors = np.asarray(sensors_kji, dtype=float)
    if traces.ndim != 2 or traces.shape[0] != sensors.shape[0]:
        raise ValueError("traces and sensors must have matching sensor count")
    observed = np.array([pick_trace_arrival(row, t, mode=arrival_mode) for row in traces])
    fractions = np.linspace(start_frac, end_frac, int(n_candidates))
    entry = np.asarray(entry_kji, dtype=float)
    axis = np.asarray(target_kji, dtype=float) - entry
    candidates = entry[None] + fractions[:, None] * axis[None]
    scores = np.empty(len(candidates))
    for index, candidate in enumerate(candidates):
        predicted = np.array([
            straight_ray_travel_time(sound_speed, sensor, candidate, dx_m) for sensor in sensors
        ])
        residual = observed - predicted
        residual -= np.median(residual)
        scores[index] = np.median(np.abs(residual))
    best = int(np.argmin(scores))
    return {
        "kji": candidates[best],
        "fraction": float(fractions[best]),
        "median_absolute_timing_residual_s": float(scores[best]),
        "observed_arrival_s": observed,
        "candidate_scores_s": scores,
        "candidate_fractions": fractions,
    }
