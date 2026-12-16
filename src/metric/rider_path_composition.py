"""Path-composition and model-template metrics for the RIDER case."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    COUPLING,
    FREE_AIR,
    LUNG_PARENCHYMA,
    SOFT_TISSUE,
)


def _line_samples(source_kji, sensor_kji, samples_per_voxel):
    source = np.asarray(source_kji, dtype=float)
    sensor = np.asarray(sensor_kji, dtype=float)
    length_vox = float(np.linalg.norm(sensor - source))
    n_segments = max(int(np.ceil(length_vox * int(samples_per_voxel))), 1)
    fractions = (np.arange(n_segments, dtype=float) + 0.5) / n_segments
    midpoints = source[:, None] + (sensor - source)[:, None] * fractions
    return midpoints, length_vox / n_segments


def sensor_path_composition(material_labels, source_kji, sensors_kji, dx_mm, *,
                            samples_per_voxel=4):
    labels = np.asarray(material_labels, dtype=np.uint8)
    sensors = np.asarray(sensors_kji, dtype=float)
    result = {
        "L_bone_mm": np.zeros(len(sensors)),
        "L_lung_mm": np.zeros(len(sensors)),
        "L_air_mm": np.zeros(len(sensors)),
        "L_soft_mm": np.zeros(len(sensors)),
        "L_coupling_mm": np.zeros(len(sensors)),
        "L_total_mm": np.zeros(len(sensors)),
    }
    for sensor_id, sensor in enumerate(sensors):
        coords, segment_vox = _line_samples(source_kji, sensor, samples_per_voxel)
        sampled = map_coordinates(labels, coords, order=0, mode="nearest").astype(np.uint8)
        segment_mm = segment_vox * float(dx_mm)
        result["L_bone_mm"][sensor_id] = segment_mm * np.count_nonzero(
            (sampled == BONE_TRABECULAR) | (sampled == BONE_CORTICAL)
        )
        result["L_lung_mm"][sensor_id] = segment_mm * np.count_nonzero(sampled == LUNG_PARENCHYMA)
        result["L_air_mm"][sensor_id] = segment_mm * np.count_nonzero(sampled == FREE_AIR)
        result["L_soft_mm"][sensor_id] = segment_mm * np.count_nonzero(sampled == SOFT_TISSUE)
        result["L_coupling_mm"][sensor_id] = segment_mm * np.count_nonzero(sampled == COUPLING)
        result["L_total_mm"][sensor_id] = segment_mm * len(sampled)
    return result


def sensor_mask_path_length(mask, source_kji, sensors_kji, dx_mm, *,
                            samples_per_voxel=4):
    """Physical length of each 3D source-sensor line inside a Boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    sensors = np.asarray(sensors_kji, dtype=float)
    lengths = np.zeros(len(sensors), dtype=float)
    for sensor_id, sensor in enumerate(sensors):
        coords, segment_vox = _line_samples(source_kji, sensor, samples_per_voxel)
        sampled = map_coordinates(mask, coords, order=0, mode="nearest") > 0.5
        lengths[sensor_id] = (
            np.count_nonzero(sampled) * segment_vox * float(dx_mm)
        )
    return lengths


def dominant_frequency_hz(traces, dt):
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2 or traces.shape[1] < 4:
        raise ValueError("traces must be a sensor-by-time array")
    centered = traces - traces.mean(axis=1, keepdims=True)
    power = np.median(np.abs(np.fft.rfft(centered, axis=1)) ** 2, axis=0)
    frequencies = np.fft.rfftfreq(traces.shape[1], float(dt))
    power[0] = 0.0
    if not np.isfinite(power).all() or float(power.max()) <= 0.0:
        raise ValueError("traces do not contain a finite non-constant spectrum")
    return float(frequencies[int(np.argmax(power))])


def fresnel_weighted_path_composition(material_labels, source_kji, sensors_kji,
                                      dx_mm, frequency_hz, *,
                                      reference_speed_m_s=1540.0):
    labels = np.asarray(material_labels, dtype=np.uint8)
    source = np.asarray(source_kji, dtype=float)
    sensors = np.asarray(sensors_kji, dtype=float)
    dx_mm = float(dx_mm)
    wavelength_mm = float(reference_speed_m_s) * 1e3 / float(frequency_hz)
    if wavelength_mm <= 0 or source.shape != (3,) or sensors.ndim != 2 or sensors.shape[1] != 3:
        raise ValueError("invalid source, sensors, or frequency")

    result = {
        "L_bone_eff_mm": np.zeros(len(sensors)),
        "L_lung_eff_mm": np.zeros(len(sensors)),
        "L_air_eff_mm": np.zeros(len(sensors)),
        "L_soft_eff_mm": np.zeros(len(sensors)),
        "L_coupling_eff_mm": np.zeros(len(sensors)),
        "L_total_eff_mm": np.zeros(len(sensors)),
        "fresnel_radius_max_mm": np.zeros(len(sensors)),
        "bone_voxels_in_fresnel_zone": np.zeros(len(sensors), dtype=int),
    }
    material_masks = {
        "L_bone_eff_mm": (BONE_TRABECULAR, BONE_CORTICAL),
        "L_lung_eff_mm": (LUNG_PARENCHYMA,),
        "L_air_eff_mm": (FREE_AIR,),
        "L_soft_eff_mm": (SOFT_TISSUE,),
        "L_coupling_eff_mm": (COUPLING,),
    }
    for sensor_id, sensor in enumerate(sensors):
        vector = sensor - source
        length_vox = float(np.linalg.norm(vector))
        if length_vox <= 0:
            raise ValueError("source and sensor must differ")
        direction = vector / length_vox
        length_mm = length_vox * dx_mm
        radius_max_mm = float(np.sqrt(wavelength_mm * length_mm / 4.0))
        margin_vox = int(np.ceil(radius_max_mm / dx_mm)) + 1
        lower = np.maximum(np.floor(np.minimum(source, sensor)).astype(int) - margin_vox, 0)
        upper = np.minimum(
            np.ceil(np.maximum(source, sensor)).astype(int) + margin_vox + 1,
            np.asarray(labels.shape),
        )
        grids = np.meshgrid(
            *(np.arange(lower[axis], upper[axis]) for axis in range(3)), indexing="ij"
        )
        coordinates = np.stack(grids, axis=-1).astype(float)
        relative = coordinates - source
        along_vox = np.sum(relative * direction, axis=-1)
        perpendicular_vox = np.linalg.norm(
            relative - along_vox[..., None] * direction, axis=-1
        )
        inside = (along_vox >= 0.0) & (along_vox <= length_vox)
        along_mm = np.clip(along_vox, 0.0, length_vox) * dx_mm
        radius_mm = np.sqrt(
            np.maximum(wavelength_mm * along_mm * (length_mm - along_mm) / length_mm, 0.0)
        )
        radius_mm = np.maximum(radius_mm, 0.5 * dx_mm)
        perpendicular_mm = perpendicular_vox * dx_mm
        corridor = inside & (perpendicular_mm <= radius_mm)
        sigma_mm = np.maximum(0.5 * radius_mm, 0.5 * dx_mm)
        weights = np.where(
            corridor, np.exp(-0.5 * (perpendicular_mm / sigma_mm) ** 2), 0.0
        )
        weight_sum = float(weights.sum())
        if weight_sum <= 0:
            raise RuntimeError("Fresnel corridor does not contain any grid voxels")
        local_labels = labels[tuple(grids)]
        for key, codes in material_masks.items():
            fraction = float(weights[np.isin(local_labels, codes)].sum()) / weight_sum
            result[key][sensor_id] = length_mm * fraction
        result["L_total_eff_mm"][sensor_id] = length_mm
        result["fresnel_radius_max_mm"][sensor_id] = radius_max_mm
        bone = (local_labels == BONE_TRABECULAR) | (local_labels == BONE_CORTICAL)
        result["bone_voxels_in_fresnel_zone"][sensor_id] = int(np.count_nonzero(corridor & bone))
    return result


def sensor_slowness_shift(nominal_sound_speed, varied_sound_speed, source_kji, sensors_kji,
                          dx_m, *, samples_per_voxel=4, support_mask=None):
    nominal = np.asarray(nominal_sound_speed, dtype=float)
    varied = np.asarray(varied_sound_speed, dtype=float)
    if nominal.shape != varied.shape:
        raise ValueError("sound-speed maps must have matching shapes")
    support = None if support_mask is None else np.asarray(support_mask, dtype=bool)
    if support is not None and support.shape != nominal.shape:
        raise ValueError("support_mask must match the sound-speed maps")
    shifts = np.zeros(len(sensors_kji), dtype=float)
    for sensor_id, sensor in enumerate(np.asarray(sensors_kji, dtype=float)):
        coords, segment_vox = _line_samples(source_kji, sensor, samples_per_voxel)
        nominal_c = map_coordinates(nominal, coords, order=1, mode="nearest")
        varied_c = map_coordinates(varied, coords, order=1, mode="nearest")
        if support is not None:
            active = map_coordinates(support, coords, order=0, mode="nearest") > 0.5
        else:
            active = np.ones(nominal_c.shape, dtype=bool)
        segment_m = segment_vox * float(dx_m)
        shifts[sensor_id] = np.sum(
            segment_m * (1.0 / varied_c[active] - 1.0 / nominal_c[active])
        )
    return shifts


def regress_shift_on_path(path_mm, shifts_s):
    x = np.asarray(path_mm, dtype=float)
    y = np.asarray(shifts_s, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("path and shift vectors must be matching one-dimensional arrays")
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = slope * x + intercept
    residuals = y - fitted
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(residuals ** 2)) / total if total > 0 else 1.0
    return {
        "slope_s_per_mm": float(slope),
        "intercept_s": float(intercept),
        "r_squared": r_squared,
        "fitted_s": fitted,
        "residuals_s": residuals,
        "residual_rms_s": float(np.sqrt(np.mean(residuals ** 2))),
    }


def project_shift_onto_position_subspace(shifts_s, position_jacobian):
    shifts = np.asarray(shifts_s, dtype=float)
    jacobian = np.asarray(position_jacobian, dtype=float)
    if jacobian.ndim != 2 or jacobian.shape[0] != len(shifts):
        raise ValueError("position Jacobian rows must match the shift vector")
    inside = jacobian @ (np.linalg.pinv(jacobian) @ shifts)
    orthogonal = shifts - inside
    total_norm = float(np.linalg.norm(shifts))
    inside_norm = float(np.linalg.norm(inside))
    orthogonal_norm = float(np.linalg.norm(orthogonal))
    angle = 0.0 if total_norm == 0 else float(
        np.degrees(np.arccos(np.clip(inside_norm / total_norm, 0.0, 1.0)))
    )
    return {
        "inside_s": inside,
        "orthogonal_s": orthogonal,
        "inside_norm_s": inside_norm,
        "orthogonal_norm_s": orthogonal_norm,
        "inside_fraction": inside_norm / total_norm if total_norm else 0.0,
        "orthogonal_fraction": orthogonal_norm / total_norm if total_norm else 0.0,
        "angle_to_position_subspace_deg": angle,
    }


def select_path_groups(bone_path_mm, count):
    paths = np.asarray(bone_path_mm, dtype=float)
    count = int(count)
    if not 1 <= count <= len(paths):
        raise ValueError("count must be between one and the available sensor count")
    order = np.argsort(paths, kind="stable")
    if count == len(paths):
        selected = order.copy()
        return {"low": selected, "high": selected, "mixed": selected}
    mixed_positions = np.rint(np.linspace(0, len(paths) - 1, count)).astype(int)
    return {
        "low": order[:count],
        "high": order[-count:],
        "mixed": order[mixed_positions],
    }


def template_match_range(observed_traces, template_traces, shifts_vox, sensor_indices=None):
    observed = np.asarray(observed_traces, dtype=float)
    templates = np.asarray(template_traces, dtype=float)
    shifts = np.asarray(shifts_vox, dtype=float)
    if templates.ndim != 3 or observed.shape != templates.shape[1:]:
        raise ValueError("templates must be shift-by-sensor-by-time and match observed traces")
    if shifts.shape != (templates.shape[0],):
        raise ValueError("shifts_vox must contain one value per template")
    indices = np.arange(observed.shape[0]) if sensor_indices is None else np.asarray(sensor_indices, int)
    observed_flat = observed[indices].ravel()
    residuals = np.empty(len(shifts))
    correlations = np.empty(len(shifts))
    scales = np.empty(len(shifts))
    observed_centered = observed_flat - observed_flat.mean()
    for index, template in enumerate(templates[:, indices]):
        template_flat = template.ravel()
        denominator = float(np.dot(template_flat, template_flat))
        scale = float(np.dot(observed_flat, template_flat) / max(denominator, 1e-30))
        scales[index] = scale
        residuals[index] = float(np.mean((observed_flat - scale * template_flat) ** 2))
        centered = template_flat - template_flat.mean()
        correlations[index] = float(
            np.dot(observed_centered, centered)
            / max(np.linalg.norm(observed_centered) * np.linalg.norm(centered), 1e-30)
        )
    best = int(np.argmin(residuals))
    refined = float(shifts[best])
    observed_power = float(np.mean(observed_flat ** 2))
    exact_match = residuals[best] <= max(observed_power, 1e-30) * 1e-12
    if not exact_match and 0 < best < len(shifts) - 1:
        denominator = residuals[best - 1] - 2.0 * residuals[best] + residuals[best + 1]
        if denominator > 0:
            offset = 0.5 * (residuals[best - 1] - residuals[best + 1]) / denominator
            step = 0.5 * (shifts[best + 1] - shifts[best - 1])
            refined += float(np.clip(offset, -1.0, 1.0) * step)
    return {
        "estimated_shift_vox": refined,
        "best_template_index": best,
        "best_template_shift_vox": float(shifts[best]),
        "residual_mse": residuals,
        "correlation": correlations,
        "amplitude_scale": scales,
    }


def _joint_residual_surface(observed_traces, template_traces, sensor_indices=None):
    observed = np.asarray(observed_traces, dtype=float)
    templates = np.asarray(template_traces, dtype=float)
    if templates.ndim != 4 or observed.shape != templates.shape[2:]:
        raise ValueError(
            "templates must be nuisance-by-range-by-sensor-by-time and match observed traces"
        )
    indices = np.arange(observed.shape[0]) if sensor_indices is None else np.asarray(sensor_indices, int)
    observed_flat = observed[indices].ravel()
    template_flat = templates[:, :, indices].reshape(templates.shape[0] * templates.shape[1], -1)
    template_power = np.einsum("ij,ij->i", template_flat, template_flat)
    dot = template_flat @ observed_flat
    scales = dot / np.maximum(template_power, 1e-30)
    observed_power = float(np.dot(observed_flat, observed_flat))
    residual_sum = np.maximum(observed_power - dot * dot / np.maximum(template_power, 1e-30), 0.0)
    shape = templates.shape[:2]
    return residual_sum.reshape(shape) / max(observed_flat.size, 1), scales.reshape(shape)


def _quadratic_vertex(x, values, center_index):
    if center_index <= 0 or center_index >= len(x) - 1:
        return float(x[center_index])
    local_x = np.asarray(x[center_index - 1:center_index + 2], dtype=float)
    local_y = np.asarray(values[center_index - 1:center_index + 2], dtype=float)
    a, b, _ = np.polyfit(local_x, local_y, 2)
    if a <= 0:
        return float(x[center_index])
    vertex = -b / (2.0 * a)
    if local_x.min() <= vertex <= local_x.max():
        return float(vertex)
    return float(x[center_index])


def _refine_joint_surface(residuals, range_shifts_vox, nuisance_values, best_nuisance,
                          best_range, *, exact_match):
    ranges = np.asarray(range_shifts_vox, dtype=float)
    nuisances = np.asarray(nuisance_values, dtype=float)
    range_value = float(ranges[best_range])
    nuisance_value = float(nuisances[best_nuisance])
    if exact_match:
        return range_value, nuisance_value
    if not (0 < best_nuisance < len(nuisances) - 1 and 0 < best_range < len(ranges) - 1):
        range_value = _quadratic_vertex(ranges, residuals[best_nuisance], best_range)
        nuisance_value = _quadratic_vertex(
            nuisances, residuals[:, best_range], best_nuisance
        )
        return range_value, nuisance_value

    local_ranges = ranges[best_range - 1:best_range + 2]
    nuisance_scale = max(float(np.ptp(nuisances)), 1.0)
    local_nuisances = (
        nuisances[best_nuisance - 1:best_nuisance + 2] - nuisances[best_nuisance]
    ) / nuisance_scale
    rows = []
    values = []
    for nuisance_offset, nuisance in enumerate(local_nuisances):
        for range_offset, range_value_local in enumerate(local_ranges):
            rows.append([
                1.0,
                range_value_local,
                nuisance,
                range_value_local ** 2,
                range_value_local * nuisance,
                nuisance ** 2,
            ])
            values.append(residuals[best_nuisance - 1 + nuisance_offset,
                                    best_range - 1 + range_offset])
    coefficients = np.linalg.lstsq(np.asarray(rows), np.asarray(values), rcond=None)[0]
    gradient = coefficients[[1, 2]]
    hessian = np.array([
        [2.0 * coefficients[3], coefficients[4]],
        [coefficients[4], 2.0 * coefficients[5]],
    ])
    if np.min(np.linalg.eigvalsh(hessian)) <= 0:
        return range_value, nuisance_value
    stationary = -np.linalg.solve(hessian, gradient)
    if not (
        local_ranges.min() <= stationary[0] <= local_ranges.max()
        and local_nuisances.min() <= stationary[1] <= local_nuisances.max()
    ):
        return range_value, nuisance_value
    return float(stationary[0]), float(
        nuisances[best_nuisance] + stationary[1] * nuisance_scale
    )


def template_match_joint(observed_traces, template_traces, range_shifts_vox,
                         nuisance_values, sensor_indices=None):
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_shifts_vox, dtype=float)
    nuisances = np.asarray(nuisance_values, dtype=float)
    if templates.shape[:2] != (len(nuisances), len(ranges)):
        raise ValueError("template grid must match nuisance and range coordinates")
    residuals, scales = _joint_residual_surface(
        observed_traces, templates, sensor_indices=sensor_indices
    )
    best_nuisance, best_range = np.unravel_index(int(np.argmin(residuals)), residuals.shape)
    observed = np.asarray(observed_traces, dtype=float)
    indices = np.arange(observed.shape[0]) if sensor_indices is None else np.asarray(sensor_indices, int)
    observed_power = float(np.mean(observed[indices] ** 2))
    exact_match = residuals[best_nuisance, best_range] <= max(observed_power, 1e-30) * 1e-12
    estimated_range, estimated_nuisance = _refine_joint_surface(
        residuals, ranges, nuisances, best_nuisance, best_range, exact_match=exact_match
    )
    return {
        "estimated_shift_vox": estimated_range,
        "estimated_nuisance": estimated_nuisance,
        "best_range_index": int(best_range),
        "best_nuisance_index": int(best_nuisance),
        "best_template_shift_vox": float(ranges[best_range]),
        "best_template_nuisance": float(nuisances[best_nuisance]),
        "residual_mse": residuals,
        "amplitude_scale": scales,
    }


def estimate_linearized_joint(observed_traces, reference_traces,
                              range_derivative_per_mm, nuisance_derivative,
                              sensor_indices=None):
    """Continuously estimate local range and nuisance changes from waveforms."""
    observed = np.asarray(observed_traces, dtype=float)
    reference = np.asarray(reference_traces, dtype=float)
    range_derivative = np.asarray(range_derivative_per_mm, dtype=float)
    nuisance = np.asarray(nuisance_derivative, dtype=float)
    if not (
        observed.shape == reference.shape == range_derivative.shape == nuisance.shape
        and observed.ndim == 2
    ):
        raise ValueError("waveforms and derivatives must be matching sensor-by-time arrays")
    indices = (
        np.arange(observed.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, dtype=int)
    )
    residual = (observed[indices] - reference[indices]).ravel()
    design = np.column_stack([
        range_derivative[indices].ravel(),
        nuisance[indices].ravel(),
    ])
    scales = np.linalg.norm(design, axis=0)
    if np.any(scales <= 0):
        raise ValueError("both waveform derivatives must contain nonzero information")
    normalized_design = design / scales
    scaled_estimate, _, rank, singular = np.linalg.lstsq(
        normalized_design, residual, rcond=None
    )
    estimate = scaled_estimate / scales
    fitted = design @ estimate
    return {
        "range_shift_mm": float(estimate[0]),
        "nuisance_shift": float(estimate[1]),
        "residual_rms": float(np.sqrt(np.mean((residual - fitted) ** 2))),
        "rank": int(rank),
        "condition_number_normalized": (
            float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
        ),
    }


def _lagrange_weights_and_derivatives(coordinates, value):
    coordinates = np.asarray(coordinates, dtype=float)
    weights = np.ones(len(coordinates), dtype=float)
    derivatives = np.zeros(len(coordinates), dtype=float)
    for index, coordinate in enumerate(coordinates):
        others = np.delete(coordinates, index)
        denominator = np.prod(coordinate - others)
        weights[index] = np.prod(float(value) - others) / denominator
        derivative_sum = 0.0
        for omitted in range(len(others)):
            derivative_sum += np.prod(
                np.delete(float(value) - others, omitted)
            )
        derivatives[index] = derivative_sum / denominator
    return weights, derivatives


def _local_range_indices(coordinates, value):
    coordinates = np.asarray(coordinates, dtype=float)
    if len(coordinates) < 3:
        return np.arange(len(coordinates))
    if len(coordinates) == 5:
        return np.arange(len(coordinates))
    center = int(np.argmin(np.abs(coordinates - float(value))))
    start = int(np.clip(center - 1, 0, len(coordinates) - 3))
    return np.arange(start, start + 3)


def interpolate_range_waveform(template_traces, range_coordinates_mm,
                               range_value_mm):
    """Interpolate a physical range-template waveform and its range derivative."""
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    if templates.ndim != 3 or templates.shape[0] != len(ranges):
        raise ValueError("templates must be range-by-sensor-by-time")
    if len(ranges) < 2 or np.any(np.diff(ranges) <= 0):
        raise ValueError("range coordinates must be strictly increasing")
    indices = _local_range_indices(ranges, range_value_mm)
    weights, derivatives = _lagrange_weights_and_derivatives(
        ranges[indices], range_value_mm
    )
    local = templates[indices]
    waveform = np.einsum("r,rst->st", weights, local, optimize=True)
    derivative = np.einsum("r,rst->st", derivatives, local, optimize=True)
    return waveform, derivative


def interpolate_range_waveform_local_quadratic(
        template_traces, range_coordinates_mm, range_value_mm):
    """Interpolate from the three nearest physical range-template waveforms."""
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    if templates.ndim != 3 or templates.shape[0] != len(ranges):
        raise ValueError("templates must be range-by-sensor-by-time")
    if len(ranges) < 3 or np.any(np.diff(ranges) <= 0):
        raise ValueError("local quadratic interpolation requires three ordered ranges")
    center = int(np.argmin(np.abs(ranges - float(range_value_mm))))
    start = int(np.clip(center - 1, 0, len(ranges) - 3))
    indices = np.arange(start, start + 3)
    weights, derivatives = _lagrange_weights_and_derivatives(
        ranges[indices], range_value_mm
    )
    local = templates[indices]
    waveform = np.einsum("r,rst->st", weights, local, optimize=True)
    derivative = np.einsum("r,rst->st", derivatives, local, optimize=True)
    return waveform, derivative


def estimate_continuous_range(observed_traces, template_traces,
                              range_coordinates_mm, *, initial_range_mm=0.0,
                              sensor_indices=None, max_iterations=8,
                              extrapolation_margin_mm=0.0):
    """Gauss-Newton range solve on a physical TOPAS-energy waveform library.

    The solve is CONSTRAINED to ``[ranges.min() - margin, ranges.max() + margin]``
    because ``interpolate_range_waveform`` builds a degree-(n-1) Lagrange polynomial
    through every template, which diverges rapidly outside their span. With the default
    ``extrapolation_margin_mm=0`` the estimate is confined to the template span exactly.

    That constraint makes this a BOUNDED, and therefore BIASED, estimator: when the data
    are uninformative the iterate is pinned to a bound, its error is hard-capped at the
    truth-to-far-bound distance, and its mean is pulled toward the span centre. Both
    effects are artefacts of the bound, not of the physics or the sensor geometry, and
    they can push measured RMSE BELOW a Cramer-Rao bound (which only lower-bounds
    unbiased estimators). ``saturated`` is returned so callers can detect and exclude
    those trials rather than absorbing the artefact silently; a bias or RMSE computed
    over trials with ``saturated=True`` is not a measurement of estimator performance.
    Raise ``extrapolation_margin_mm`` to let the estimate express errors beyond the
    library, at the cost of extrapolating the Lagrange polynomial.
    """
    observed = np.asarray(observed_traces, dtype=float)
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    if observed.shape != templates.shape[1:]:
        raise ValueError("observed traces must match template sensor/time shape")
    if float(extrapolation_margin_mm) < 0:
        raise ValueError("extrapolation_margin_mm must be non-negative")
    indices = (
        np.arange(observed.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, dtype=int)
    )
    margin = float(extrapolation_margin_mm)
    lower_bound = float(ranges.min()) - margin
    upper_bound = float(ranges.max()) + margin
    estimate = float(np.clip(initial_range_mm, lower_bound, upper_bound))
    final_mse = np.inf
    derivative_norm = 0.0
    iteration = 0
    for iteration in range(int(max_iterations)):
        waveform, derivative = interpolate_range_waveform(
            templates, ranges, estimate
        )
        residual = (observed[indices] - waveform[indices]).ravel()
        direction = derivative[indices].ravel()
        derivative_norm = float(np.dot(direction, direction))
        if derivative_norm <= 0:
            raise ValueError("physical range derivative must be nonzero")
        current_mse = float(np.mean(residual ** 2))
        final_mse = current_mse
        step = float(np.dot(direction, residual) / derivative_norm)
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.1):
            candidate = float(np.clip(
                estimate + fraction * step, lower_bound, upper_bound
            ))
            candidate_waveform, _ = interpolate_range_waveform(
                templates, ranges, candidate
            )
            candidate_mse = float(np.mean(
                (observed[indices] - candidate_waveform[indices]) ** 2
            ))
            if candidate_mse <= current_mse:
                estimate = candidate
                final_mse = candidate_mse
                accepted = True
                break
        if not accepted or abs(step) < 1e-6:
            break
    tolerance = 1e-9 * max(abs(upper_bound - lower_bound), 1.0)
    return {
        "range_shift_mm": estimate,
        "residual_rms": float(np.sqrt(final_mse)),
        "iterations": int(iteration + 1),
        "range_derivative_norm": float(np.sqrt(derivative_norm)),
        "saturated": bool(
            abs(estimate - lower_bound) < tolerance
            or abs(estimate - upper_bound) < tolerance
        ),
        "bounds_mm": (lower_bound, upper_bound),
    }


def interpolate_joint_waveform(template_traces, range_coordinates_mm,
                               nuisance_values, range_value_mm, nuisance_value):
    """Evaluate a continuous local polynomial waveform surface and derivatives."""
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    nuisances = np.asarray(nuisance_values, dtype=float)
    if templates.ndim != 4 or templates.shape[:2] != (len(nuisances), len(ranges)):
        raise ValueError("templates must be nuisance-by-range-by-sensor-by-time")
    if len(nuisances) < 2 or len(ranges) < 2:
        raise ValueError("both template axes require at least two coordinates")
    range_indices = _local_range_indices(ranges, range_value_mm)
    range_weights, range_derivatives = _lagrange_weights_and_derivatives(
        ranges[range_indices], range_value_mm
    )
    nuisance_weights, nuisance_derivatives = _lagrange_weights_and_derivatives(
        nuisances, nuisance_value
    )
    local = templates[:, range_indices]
    waveform = np.einsum(
        "c,r,crst->st", nuisance_weights, range_weights, local, optimize=True
    )
    range_derivative = np.einsum(
        "c,r,crst->st", nuisance_weights, range_derivatives, local, optimize=True
    )
    nuisance_derivative = np.einsum(
        "c,r,crst->st", nuisance_derivatives, range_weights, local, optimize=True
    )
    return waveform, range_derivative, nuisance_derivative


def estimate_continuous_joint(observed_traces, template_traces,
                              range_coordinates_mm, nuisance_values, *,
                              initial_range_mm=0.0, initial_nuisance=None,
                              sensor_indices=None, max_iterations=8):
    """Gauss-Newton range/nuisance solve on a continuous waveform surface."""
    observed = np.asarray(observed_traces, dtype=float)
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    nuisances = np.asarray(nuisance_values, dtype=float)
    if observed.shape != templates.shape[2:]:
        raise ValueError("observed traces must match the template sensor/time shape")
    indices = (
        np.arange(observed.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, dtype=int)
    )
    estimate = np.array([
        float(initial_range_mm),
        float(np.median(nuisances) if initial_nuisance is None else initial_nuisance),
    ])
    lower = np.array([ranges.min(), nuisances.min()])
    upper = np.array([ranges.max(), nuisances.max()])
    final_mse = np.inf

    for iteration in range(int(max_iterations)):
        waveform, range_derivative, nuisance_derivative = interpolate_joint_waveform(
            templates, ranges, nuisances, estimate[0], estimate[1]
        )
        residual = (observed[indices] - waveform[indices]).ravel()
        current_mse = float(np.mean(residual ** 2))
        final_mse = current_mse
        design = np.column_stack([
            range_derivative[indices].ravel(),
            nuisance_derivative[indices].ravel(),
        ])
        scales = np.linalg.norm(design, axis=0)
        if np.any(scales <= 0):
            raise ValueError("both continuous waveform derivatives must be nonzero")
        scaled_step, _, rank, singular = np.linalg.lstsq(
            design / scales, residual, rcond=None
        )
        step = scaled_step / scales
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.1):
            candidate = np.clip(estimate + fraction * step, lower, upper)
            candidate_waveform, _, _ = interpolate_joint_waveform(
                templates, ranges, nuisances, candidate[0], candidate[1]
            )
            candidate_residual = observed[indices] - candidate_waveform[indices]
            candidate_mse = float(np.mean(candidate_residual ** 2))
            if candidate_mse <= current_mse:
                estimate = candidate
                final_mse = candidate_mse
                accepted = True
                break
        if not accepted or np.linalg.norm(step / np.array([1.0, max(np.ptp(nuisances), 1.0)])) < 1e-6:
            break

    return {
        "range_shift_mm": float(estimate[0]),
        "nuisance_value": float(estimate[1]),
        "residual_rms": float(np.sqrt(final_mse)),
        "iterations": int(iteration + 1),
        "rank": int(rank),
        "condition_number_normalized": (
            float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
        ),
    }


def interpolate_joint_waveform_two_nuisances(
        template_traces, range_coordinates_mm, bone_values, lung_values,
        range_value_mm, bone_value, lung_value):
    """Evaluate a continuous waveform surface for range and two nuisances."""
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    bones = np.asarray(bone_values, dtype=float)
    lungs = np.asarray(lung_values, dtype=float)
    expected = (len(bones), len(lungs), len(ranges))
    if templates.ndim != 5 or templates.shape[:3] != expected:
        raise ValueError(
            "templates must be bone-by-lung-by-range-by-sensor-by-time"
        )
    if min(len(bones), len(lungs), len(ranges)) < 2:
        raise ValueError("all template axes require at least two coordinates")

    range_indices = _local_range_indices(ranges, range_value_mm)
    range_weights, range_derivatives = _lagrange_weights_and_derivatives(
        ranges[range_indices], range_value_mm
    )
    bone_weights, bone_derivatives = _lagrange_weights_and_derivatives(
        bones, bone_value
    )
    lung_weights, lung_derivatives = _lagrange_weights_and_derivatives(
        lungs, lung_value
    )
    local = templates[:, :, range_indices]
    waveform = np.einsum(
        "b,l,r,blrst->st", bone_weights, lung_weights, range_weights,
        local, optimize=True,
    )
    range_derivative = np.einsum(
        "b,l,r,blrst->st", bone_weights, lung_weights, range_derivatives,
        local, optimize=True,
    )
    bone_derivative = np.einsum(
        "b,l,r,blrst->st", bone_derivatives, lung_weights, range_weights,
        local, optimize=True,
    )
    lung_derivative = np.einsum(
        "b,l,r,blrst->st", bone_weights, lung_derivatives, range_weights,
        local, optimize=True,
    )
    return waveform, range_derivative, bone_derivative, lung_derivative


def interpolate_joint_waveform_two_nuisances_local_quadratic(
        template_traces, range_coordinates_mm, bone_values, lung_values,
        range_value_mm, bone_value, lung_value):
    """Evaluate the joint surface with a three-node quadratic range axis."""
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    bones = np.asarray(bone_values, dtype=float)
    lungs = np.asarray(lung_values, dtype=float)
    expected = (len(bones), len(lungs), len(ranges))
    if templates.ndim != 5 or templates.shape[:3] != expected:
        raise ValueError(
            "templates must be bone-by-lung-by-range-by-sensor-by-time"
        )
    if min(len(bones), len(lungs), len(ranges)) < 3:
        raise ValueError("local quadratic interpolation requires three nodes per axis")

    center = int(np.argmin(np.abs(ranges - float(range_value_mm))))
    start = int(np.clip(center - 1, 0, len(ranges) - 3))
    range_indices = np.arange(start, start + 3)
    range_weights, range_derivatives = _lagrange_weights_and_derivatives(
        ranges[range_indices], range_value_mm
    )
    bone_weights, bone_derivatives = _lagrange_weights_and_derivatives(
        bones, bone_value
    )
    lung_weights, lung_derivatives = _lagrange_weights_and_derivatives(
        lungs, lung_value
    )
    local = templates[:, :, range_indices]
    waveform = np.einsum(
        "b,l,r,blrst->st", bone_weights, lung_weights, range_weights,
        local, optimize=True,
    )
    range_derivative = np.einsum(
        "b,l,r,blrst->st", bone_weights, lung_weights, range_derivatives,
        local, optimize=True,
    )
    bone_derivative = np.einsum(
        "b,l,r,blrst->st", bone_derivatives, lung_weights, range_weights,
        local, optimize=True,
    )
    lung_derivative = np.einsum(
        "b,l,r,blrst->st", bone_weights, lung_derivatives, range_weights,
        local, optimize=True,
    )
    return waveform, range_derivative, bone_derivative, lung_derivative


def estimate_continuous_joint_two_nuisances(
        observed_traces, template_traces, range_coordinates_mm,
        bone_values, lung_values, *, initial_range_mm=0.0,
        initial_bone=None, initial_lung=None, sensor_indices=None,
        max_iterations=10):
    """Gauss-Newton solve for range, bone speed, and lung speed."""
    observed = np.asarray(observed_traces, dtype=float)
    templates = np.asarray(template_traces, dtype=float)
    ranges = np.asarray(range_coordinates_mm, dtype=float)
    bones = np.asarray(bone_values, dtype=float)
    lungs = np.asarray(lung_values, dtype=float)
    if observed.shape != templates.shape[3:]:
        raise ValueError("observed traces must match template sensor/time shape")
    indices = (
        np.arange(observed.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, dtype=int)
    )
    estimate = np.array([
        float(initial_range_mm),
        float(np.median(bones) if initial_bone is None else initial_bone),
        float(np.median(lungs) if initial_lung is None else initial_lung),
    ])
    lower = np.array([ranges.min(), bones.min(), lungs.min()])
    upper = np.array([ranges.max(), bones.max(), lungs.max()])
    final_mse = np.inf
    rank = 0
    singular = np.array([np.inf, np.inf, 0.0])

    for iteration in range(int(max_iterations)):
        waveform, dr, db, dl = interpolate_joint_waveform_two_nuisances(
            templates, ranges, bones, lungs, *estimate
        )
        residual = (observed[indices] - waveform[indices]).ravel()
        current_mse = float(np.mean(residual ** 2))
        final_mse = current_mse
        design = np.column_stack([
            dr[indices].ravel(), db[indices].ravel(), dl[indices].ravel(),
        ])
        scales = np.linalg.norm(design, axis=0)
        if np.any(scales <= 0):
            raise ValueError("all continuous waveform derivatives must be nonzero")
        scaled_step, _, rank, singular = np.linalg.lstsq(
            design / scales, residual, rcond=None
        )
        step = scaled_step / scales
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.1):
            candidate = np.clip(estimate + fraction * step, lower, upper)
            candidate_waveform, _, _, _ = interpolate_joint_waveform_two_nuisances(
                templates, ranges, bones, lungs, *candidate
            )
            candidate_residual = observed[indices] - candidate_waveform[indices]
            candidate_mse = float(np.mean(candidate_residual ** 2))
            if candidate_mse <= current_mse:
                estimate = candidate
                final_mse = candidate_mse
                accepted = True
                break
        parameter_scales = np.array([
            1.0, max(np.ptp(bones), 1.0), max(np.ptp(lungs), 1.0),
        ])
        if not accepted or np.linalg.norm(step / parameter_scales) < 1e-6:
            break

    return {
        "range_shift_mm": float(estimate[0]),
        "bone_speed_m_s": float(estimate[1]),
        "lung_speed_m_s": float(estimate[2]),
        "residual_rms": float(np.sqrt(final_mse)),
        "iterations": int(iteration + 1),
        "rank": int(rank),
        "condition_number_normalized": (
            float(singular[0] / singular[-1])
            if singular[-1] > 0 else np.inf
        ),
    }


def finite_difference_derivative(samples, coordinates, at):
    samples = np.asarray(samples, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    if samples.shape[0] != len(coordinates) or len(coordinates) < 2:
        raise ValueError("samples must have one leading entry per coordinate")
    centered = coordinates - float(at)
    matrix = np.vstack([centered ** degree for degree in range(len(coordinates))])
    target = np.zeros(len(coordinates))
    target[1] = 1.0
    weights = np.linalg.solve(matrix, target)
    return np.tensordot(weights, samples, axes=(0, 0))


def waveform_fisher_crb(range_derivative_per_mm, nuisance_derivative,
                        noise_sample_std, dt, sensor_indices=None):
    range_derivative = np.asarray(range_derivative_per_mm, dtype=float)
    nuisance_derivative = np.asarray(nuisance_derivative, dtype=float)
    if range_derivative.shape != nuisance_derivative.shape or range_derivative.ndim != 2:
        raise ValueError("waveform derivatives must be matching sensor-by-time arrays")
    indices = (
        np.arange(range_derivative.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, int)
    )
    dr = range_derivative[indices].ravel()
    dc = nuisance_derivative[indices].ravel()
    noise_variance_density = float(noise_sample_std) ** 2 * float(dt)
    weight = float(dt) / max(noise_variance_density, 1e-300)
    j_rr = weight * float(np.dot(dr, dr))
    j_rc = weight * float(np.dot(dr, dc))
    j_cc = weight * float(np.dot(dc, dc))
    fixed_variance = 1.0 / j_rr if j_rr > 0 else np.inf
    schur = j_rr - j_rc * j_rc / j_cc if j_cc > 0 else 0.0
    marginal_variance = 1.0 / schur if schur > np.finfo(float).eps * max(j_rr, 1.0) else np.inf
    return {
        "fim": np.array([[j_rr, j_rc], [j_rc, j_cc]]),
        "fixed_c_variance_mm2": fixed_variance,
        "marginal_c_variance_mm2": marginal_variance,
        "fixed_c_std_mm": float(np.sqrt(fixed_variance)),
        "marginal_c_std_mm": float(np.sqrt(marginal_variance)),
        "marginalization_cost_ratio": marginal_variance / fixed_variance,
        "noise_variance_density_pa2_s": noise_variance_density,
    }


def marginalized_crb_cost(range_derivative_per_mm, nuisance_derivative,
                          sensor_indices=None):
    """Return the noise-independent range-variance penalty for one nuisance."""
    range_derivative = np.asarray(range_derivative_per_mm, dtype=float)
    nuisance_derivative = np.asarray(nuisance_derivative, dtype=float)
    if range_derivative.shape != nuisance_derivative.shape or range_derivative.ndim != 2:
        raise ValueError("waveform derivatives must be matching sensor-by-time arrays")
    indices = (
        np.arange(range_derivative.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, dtype=int)
    )
    dr = range_derivative[indices].ravel()
    dc = nuisance_derivative[indices].ravel()
    j_rr = float(np.dot(dr, dr))
    j_rc = float(np.dot(dr, dc))
    j_cc = float(np.dot(dc, dc))
    if j_rr <= 0 or j_cc <= 0:
        return np.inf
    schur = j_rr - j_rc * j_rc / j_cc
    if schur <= np.finfo(float).eps * max(j_rr, 1.0):
        return np.inf
    return float(j_rr / schur)


def waveform_fisher_crb_multi(
        range_derivative_per_mm, nuisance_derivatives, noise_sample_std, dt,
        sensor_indices=None):
    """Waveform CRB for range with one or more simultaneous nuisances."""
    dr = np.asarray(range_derivative_per_mm, dtype=float)
    nuisances = np.asarray(nuisance_derivatives, dtype=float)
    if dr.ndim != 2 or nuisances.ndim != 3 or nuisances.shape[1:] != dr.shape:
        raise ValueError(
            "nuisance_derivatives must be nuisance-by-sensor-by-time and match range"
        )
    if nuisances.shape[0] < 1:
        raise ValueError("at least one nuisance derivative is required")
    indices = (
        np.arange(dr.shape[0])
        if sensor_indices is None else np.asarray(sensor_indices, dtype=int)
    )
    design = np.column_stack([
        dr[indices].ravel(),
        *(derivative[indices].ravel() for derivative in nuisances),
    ])
    scales = np.linalg.norm(design, axis=0)
    noise_variance_density = float(noise_sample_std) ** 2 * float(dt)
    weight = float(dt) / max(noise_variance_density, 1e-300)
    fixed_variance = (
        1.0 / (weight * scales[0] ** 2) if scales[0] > 0 else np.inf
    )
    if np.any(scales <= 0):
        rank = int(np.count_nonzero(scales > 0))
        return {
            "fim": weight * design.T @ design,
            "rank": rank,
            "condition_number_normalized": np.inf,
            "fixed_nuisance_variance_mm2": fixed_variance,
            "marginal_variance_mm2": np.inf,
            "fixed_nuisance_std_mm": float(np.sqrt(fixed_variance)),
            "marginal_std_mm": np.inf,
            "marginalization_cost_ratio": np.inf,
            "noise_variance_density_pa2_s": noise_variance_density,
        }

    normalized = design / scales
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.linalg.matrix_rank(normalized))
    condition = (
        float(singular[0] / singular[-1])
        if singular[-1] > 0 else np.inf
    )
    fim = weight * design.T @ design
    if rank < design.shape[1]:
        marginal_variance = np.inf
    else:
        normalized_fim = weight * normalized.T @ normalized
        normalized_covariance = np.linalg.inv(normalized_fim)
        inverse_scales = np.diag(1.0 / scales)
        covariance = inverse_scales @ normalized_covariance @ inverse_scales
        marginal_variance = float(covariance[0, 0])
    return {
        "fim": fim,
        "rank": rank,
        "condition_number_normalized": condition,
        "fixed_nuisance_variance_mm2": fixed_variance,
        "marginal_variance_mm2": marginal_variance,
        "fixed_nuisance_std_mm": float(np.sqrt(fixed_variance)),
        "marginal_std_mm": float(np.sqrt(marginal_variance)),
        "marginalization_cost_ratio": marginal_variance / fixed_variance,
        "noise_variance_density_pa2_s": noise_variance_density,
    }


def marginalized_crb_cost_multi(
        range_derivative_per_mm, nuisance_derivatives, sensor_indices=None):
    """Return the range penalty from marginalizing simultaneous nuisances."""
    result = waveform_fisher_crb_multi(
        range_derivative_per_mm, nuisance_derivatives,
        noise_sample_std=1.0, dt=1.0, sensor_indices=sensor_indices,
    )
    return float(result["marginalization_cost_ratio"])


def summarize_range_error_samples(errors_mm, tolerance_mm):
    """Keep systematic bias, random spread, and clinical pass rate distinct."""
    errors = np.asarray(errors_mm, dtype=float)
    if errors.ndim != 1 or errors.size < 2 or not np.isfinite(errors).all():
        raise ValueError("errors_mm must be a finite one-dimensional sample")
    tolerance = float(tolerance_mm)
    if tolerance <= 0:
        raise ValueError("tolerance_mm must be positive")
    return {
        "bias_mm": float(np.mean(errors)),
        "std_mm": float(np.std(errors, ddof=1)),
        "absolute_error_p95_mm": float(np.quantile(np.abs(errors), 0.95)),
        "clinical_pass_probability": float(np.mean(np.abs(errors) < tolerance)),
    }


def subset_geometry_diagnostics(sensors_kji, target_kji, position_jacobian):
    sensors = np.asarray(sensors_kji, dtype=float)
    target = np.asarray(target_kji, dtype=float)
    jacobian = np.asarray(position_jacobian, dtype=float)
    if sensors.ndim != 2 or sensors.shape[1] != 3 or jacobian.shape != (len(sensors), 2):
        raise ValueError("sensors and position Jacobian must describe the same 3D points")
    angles = np.mod(np.degrees(np.arctan2(sensors[:, 1] - target[1],
                                          sensors[:, 2] - target[2])), 360.0)
    if len(angles) <= 1:
        angular_spread = 0.0
    else:
        ordered = np.sort(angles)
        gaps = np.diff(np.r_[ordered, ordered[0] + 360.0])
        angular_spread = 360.0 - float(gaps.max())
    singular = np.linalg.svd(jacobian, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
    return {
        "angular_spread_deg": angular_spread,
        "position_jacobian_condition_number": condition,
        "position_jacobian_rank": int(np.linalg.matrix_rank(jacobian)),
    }


def nuisance_design_diagnostics(position_jacobian, bone_path_mm, bone_speed_m_s=2400.0):
    jacobian = np.asarray(position_jacobian, dtype=float)
    bone_path_m = np.asarray(bone_path_mm, dtype=float) * 1e-3
    bone_sensitivity = -bone_path_m / float(bone_speed_m_s) ** 2
    design = np.column_stack([jacobian, bone_sensitivity])
    norms = np.linalg.norm(design, axis=0)
    normalized = design / np.maximum(norms, 1e-30)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.linalg.matrix_rank(normalized))
    projection = project_shift_onto_position_subspace(bone_sensitivity, jacobian)
    return {
        "rank": rank,
        "unknowns": 3,
        "residual_degrees_of_freedom": int(len(bone_path_m) - rank),
        "condition_number_column_normalized": float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf,
        "bone_signature_angle_deg": projection["angle_to_position_subspace_deg"],
        "bone_sensitivity_s_per_m_s": bone_sensitivity,
    }
