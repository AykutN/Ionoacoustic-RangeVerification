"""Bounded waveform estimation and reporting for RIDER Phase A1."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def profile_amplitude(observed, waveform, bounds=(0.0, np.inf)):
    """Return the least-squares waveform scale under fixed bounds."""
    observed = np.asarray(observed, dtype=float).ravel()
    waveform = np.asarray(waveform, dtype=float).ravel()
    if observed.shape != waveform.shape or not np.isfinite(observed).all():
        raise ValueError("observed and waveform must be matching finite arrays")
    power = float(np.dot(waveform, waveform))
    if power <= 0.0 or not np.isfinite(power):
        raise ValueError("waveform must contain finite nonzero energy")
    lower, upper = map(float, bounds)
    if lower < 0.0 or lower >= upper:
        raise ValueError("amplitude bounds must satisfy 0 <= lower < upper")
    unconstrained = float(np.dot(observed, waveform) / power)
    amplitude = float(np.clip(unconstrained, lower, upper))
    return amplitude, bool(amplitude == lower or amplitude == upper)


def profiled_residual_jacobian(observed, waveform, waveform_jacobian,
                               amplitude_bounds=(0.0, np.inf)):
    """Return residual and analytic Jacobian after profiling global amplitude."""
    observed_array = np.asarray(observed, dtype=float)
    waveform_array = np.asarray(waveform, dtype=float)
    derivative = np.asarray(waveform_jacobian, dtype=float)
    if derivative.ndim < 2 or derivative.shape[1:] != waveform_array.shape:
        raise ValueError("waveform_jacobian must be parameter-by-waveform-shape")
    if observed_array.shape != waveform_array.shape:
        raise ValueError("waveform and Jacobian must match the observation")
    observed = observed_array.ravel()
    waveform = waveform_array.ravel()
    derivative = derivative.reshape((derivative.shape[0], -1))
    if not np.isfinite(derivative).all():
        raise ValueError("waveform and Jacobian must match the observation")

    amplitude, amplitude_at_bound = profile_amplitude(
        observed, waveform, amplitude_bounds
    )
    residual = observed - amplitude * waveform
    if amplitude_at_bound:
        jacobian = -amplitude * derivative.T
    else:
        power = float(np.dot(waveform, waveform))
        numerator = float(np.dot(observed, waveform))
        observed_projection = derivative @ observed
        waveform_projection = derivative @ waveform
        amplitude_derivative = (
            observed_projection * power
            - numerator * 2.0 * waveform_projection
        ) / power ** 2
        jacobian = -(
            amplitude * derivative.T
            + waveform[:, None] * amplitude_derivative[None, :]
        )
    return residual, jacobian, amplitude, amplitude_at_bound


def finite_difference_profiled_jacobian(observed, model, parameters,
                                        amplitude_bounds=(0.0, np.inf),
                                        relative_step=1e-6):
    """Finite-difference reference for the profiled residual Jacobian."""
    parameters = np.asarray(parameters, dtype=float)
    columns = []
    for index, value in enumerate(parameters):
        step = float(relative_step * max(abs(value), 1.0))
        plus = parameters.copy()
        minus = parameters.copy()
        plus[index] += step
        minus[index] -= step
        waveform_plus = np.asarray(model(plus), dtype=float)
        waveform_minus = np.asarray(model(minus), dtype=float)
        amplitude_plus, _ = profile_amplitude(
            observed, waveform_plus, amplitude_bounds
        )
        amplitude_minus, _ = profile_amplitude(
            observed, waveform_minus, amplitude_bounds
        )
        residual_plus = np.asarray(observed).ravel() - amplitude_plus * waveform_plus.ravel()
        residual_minus = np.asarray(observed).ravel() - amplitude_minus * waveform_minus.ravel()
        columns.append((residual_plus - residual_minus) / (2.0 * step))
    return np.column_stack(columns)


def _bound_sticking(parameters, lower, upper, tolerance=1e-6):
    scale = np.maximum(upper - lower, 1.0)
    return bool(np.any(
        (parameters - lower <= tolerance * scale)
        | (upper - parameters <= tolerance * scale)
    ))


def bounded_multistart_profiled_estimate(
        observed, model_and_jacobian, bounds, starts, *,
        amplitude_bounds=(0.0, np.inf), noise_std=None, max_nfev=100):
    """Fit bounded waveform parameters from several frozen initial states."""
    observed = np.asarray(observed, dtype=float)
    lower = np.asarray(bounds[0], dtype=float)
    upper = np.asarray(bounds[1], dtype=float)
    starts = np.asarray(starts, dtype=float)
    if lower.shape != upper.shape or np.any(lower >= upper):
        raise ValueError("parameter bounds must be matching and strictly ordered")
    if starts.ndim != 2 or starts.shape[1:] != lower.shape:
        raise ValueError("starts must be start-by-parameter")
    if np.any(starts < lower) or np.any(starts > upper):
        raise ValueError("all initial states must lie inside the bounds")

    def evaluate(parameters):
        waveform, derivative = model_and_jacobian(np.asarray(parameters, dtype=float))
        return profiled_residual_jacobian(
            observed, waveform, derivative, amplitude_bounds
        )

    candidates = []
    x_scale = np.maximum(upper - lower, 1e-12)
    for start in starts:
        result = least_squares(
            lambda values: evaluate(values)[0],
            start,
            jac=lambda values: evaluate(values)[1],
            bounds=(lower, upper),
            x_scale=x_scale,
            max_nfev=int(max_nfev),
            method="trf",
        )
        residual, jacobian, amplitude, amplitude_at_bound = evaluate(result.x)
        candidates.append({
            "parameters": np.asarray(result.x, dtype=float),
            "amplitude": float(amplitude),
            "cost": float(0.5 * np.dot(residual, residual)),
            "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
            "success": bool(result.success and np.isfinite(result.cost)),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "jacobian": jacobian,
            "amplitude_at_bound": bool(amplitude_at_bound),
        })
    best = min(candidates, key=lambda item: item["cost"])
    parameter_at_bound = _bound_sticking(best["parameters"], lower, upper)
    standard_error = np.full(lower.shape, np.nan)
    confidence_interval = np.full((len(lower), 2), np.nan)
    covariance = np.full((len(lower), len(lower)), np.nan)
    correlation = np.full((len(lower), len(lower)), np.nan)
    if noise_std is not None and best["success"]:
        covariance = float(noise_std) ** 2 * np.linalg.pinv(
            best["jacobian"].T @ best["jacobian"]
        )
        standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        denominator = np.outer(standard_error, standard_error)
        correlation = np.divide(
            covariance, denominator,
            out=np.zeros_like(covariance), where=denominator > 0.0,
        )
        confidence_interval = np.column_stack([
            best["parameters"] - 1.959963984540054 * standard_error,
            best["parameters"] + 1.959963984540054 * standard_error,
        ])
    return {
        "parameters": best["parameters"],
        "amplitude": best["amplitude"],
        "residual_rms": best["residual_rms"],
        "success": best["success"],
        "message": best["message"],
        "nfev": best["nfev"],
        "parameter_at_bound": parameter_at_bound,
        "amplitude_at_bound": best["amplitude_at_bound"],
        "bound_stuck": bool(parameter_at_bound or best["amplitude_at_bound"]),
        "standard_error": standard_error,
        "confidence_interval": confidence_interval,
        "covariance": covariance,
        "correlation": correlation,
        "starts_evaluated": int(len(candidates)),
        "candidate_costs": np.asarray([item["cost"] for item in candidates]),
        "candidate_parameters": np.stack([
            item["parameters"] for item in candidates
        ]),
    }


def summarize_estimator_trials(estimates, truth, tolerance_mm, *,
                               converged=None, bound_stuck=None,
                               confidence_intervals=None):
    """Summarize signed range errors without mixing bias and variance."""
    estimates = np.asarray(estimates, dtype=float)
    if estimates.ndim != 1 or len(estimates) == 0:
        raise ValueError("estimates must be a nonempty one-dimensional array")
    errors = estimates - float(truth)
    absolute = np.abs(errors)
    converged = (
        np.ones(len(errors), dtype=bool)
        if converged is None else np.asarray(converged, dtype=bool)
    )
    bound_stuck = (
        np.zeros(len(errors), dtype=bool)
        if bound_stuck is None else np.asarray(bound_stuck, dtype=bool)
    )
    if converged.shape != errors.shape or bound_stuck.shape != errors.shape:
        raise ValueError("trial status arrays must match estimates")
    result = {
        "count": int(len(errors)),
        "bias_mm": float(np.mean(errors)),
        "std_mm": float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
        "rmse_mm": float(np.sqrt(np.mean(errors ** 2))),
        "median_abs_error_mm": float(np.median(absolute)),
        "p95_abs_error_mm": float(np.percentile(absolute, 95.0)),
        "worst_abs_error_mm": float(np.max(absolute)),
        "nonconvergence_rate": float(np.mean(~converged)),
        "bound_sticking_rate": float(np.mean(bound_stuck)),
        "clinical_exceedance_rate": float(np.mean(absolute > float(tolerance_mm))),
    }
    if confidence_intervals is not None:
        intervals = np.asarray(confidence_intervals, dtype=float)
        if intervals.shape != (len(errors), 2):
            raise ValueError("confidence_intervals must be trial-by-two")
        result["interval_empirical_coverage"] = float(np.mean(
            (intervals[:, 0] <= float(truth))
            & (float(truth) <= intervals[:, 1])
        ))
    return result
