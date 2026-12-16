import numpy as np

from src.maps.rider_acoustic import BONE_CORTICAL, LUNG_PARENCHYMA, SOFT_TISSUE
from src.metric.rider_path_composition import (
    dominant_frequency_hz,
    estimate_linearized_joint,
    estimate_continuous_range,
    estimate_continuous_joint,
    estimate_continuous_joint_two_nuisances,
    interpolate_joint_waveform,
    interpolate_joint_waveform_two_nuisances,
    interpolate_joint_waveform_two_nuisances_local_quadratic,
    interpolate_range_waveform,
    interpolate_range_waveform_local_quadratic,
    marginalized_crb_cost,
    marginalized_crb_cost_multi,
    finite_difference_derivative,
    fresnel_weighted_path_composition,
    nuisance_design_diagnostics,
    project_shift_onto_position_subspace,
    regress_shift_on_path,
    select_path_groups,
    sensor_path_composition,
    sensor_mask_path_length,
    sensor_slowness_shift,
    summarize_range_error_samples,
    subset_geometry_diagnostics,
    template_match_joint,
    template_match_range,
    waveform_fisher_crb,
    waveform_fisher_crb_multi,
)


def test_local_quadratic_range_interpolation_is_exact_for_quadratic_waveform():
    ranges = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    templates = np.stack([
        np.full((2, 3), 1.0 + 2.0 * value + 3.0 * value ** 2)
        for value in ranges
    ])
    waveform, derivative = interpolate_range_waveform_local_quadratic(
        templates, ranges, 0.35
    )
    assert np.allclose(waveform, 1.0 + 2.0 * 0.35 + 3.0 * 0.35 ** 2)
    assert np.allclose(derivative, 2.0 + 6.0 * 0.35)


def test_joint_local_quadratic_interpolation_is_exact_on_each_axis():
    ranges = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    bones = np.array([2400.0, 3000.0, 3200.0])
    lungs = np.array([450.0, 600.0, 750.0])
    surface = np.empty((3, 3, 5, 1, 2))
    for ib, bone in enumerate(bones):
        for il, lung in enumerate(lungs):
            for ir, range_mm in enumerate(ranges):
                value = range_mm ** 2 + 1e-6 * bone ** 2 + 2e-6 * lung ** 2
                surface[ib, il, ir] = value
    waveform, dr, db, dl = (
        interpolate_joint_waveform_two_nuisances_local_quadratic(
            surface, ranges, bones, lungs, 0.4, 2850.0, 575.0
        )
    )
    expected = 0.4 ** 2 + 1e-6 * 2850.0 ** 2 + 2e-6 * 575.0 ** 2
    assert np.allclose(waveform, expected)
    assert np.allclose(dr, 0.8)
    assert np.allclose(db, 2e-6 * 2850.0)
    assert np.allclose(dl, 4e-6 * 575.0)


def test_path_composition_partitions_straight_ray():
    labels = np.full((3, 3, 12), SOFT_TISSUE, dtype=np.uint8)
    labels[:, :, 4:7] = BONE_CORTICAL
    labels[:, :, 7:9] = LUNG_PARENCHYMA
    paths = sensor_path_composition(labels, (1, 1, 0), [(1, 1, 11)], 1.0, samples_per_voxel=8)
    assert np.isclose(paths["L_total_mm"][0], 11.0)
    assert paths["L_bone_mm"][0] > 2.0
    assert paths["L_lung_mm"][0] > 1.0
    accounted = sum(paths[key][0] for key in (
        "L_bone_mm", "L_lung_mm", "L_air_mm", "L_soft_mm", "L_coupling_mm"
    ))
    assert np.isclose(accounted, paths["L_total_mm"][0])


def test_slowness_shift_matches_uniform_analytic_result():
    nominal = np.full((4, 4, 20), 2000.0)
    varied = np.full_like(nominal, 2500.0)
    result = sensor_slowness_shift(nominal, varied, (2, 2, 1), [(2, 2, 11)], 1e-3)
    expected = 10e-3 * (1 / 2500.0 - 1 / 2000.0)
    assert np.isclose(result[0], expected)


def test_slowness_shift_respects_explicit_support():
    nominal = np.full((3, 3, 20), 2000.0)
    varied = np.full_like(nominal, 2500.0)
    support = np.zeros_like(nominal, dtype=bool)
    support[:, :, 5:10] = True
    result = sensor_slowness_shift(
        nominal, varied, (1, 1, 0), [(1, 1, 19)], 1e-3,
        samples_per_voxel=32, support_mask=support,
    )
    expected = 5e-3 * (1 / 2500.0 - 1 / 2000.0)
    assert np.isclose(result[0], expected, rtol=0.05)


def test_mask_path_length_uses_full_3d_line():
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[4:8, 4:8, 4:8] = True
    source = (1, 1, 1)
    sensor = (10, 10, 10)
    length = sensor_mask_path_length(
        mask, source, [sensor], 1.0, samples_per_voxel=32
    )[0]
    assert 5.0 < length < 8.0


def test_regression_and_subspace_projection():
    path = np.arange(1.0, 7.0)
    shifts = 2e-7 * path + 1e-8
    regression = regress_shift_on_path(path, shifts)
    assert np.isclose(regression["slope_s_per_mm"], 2e-7)
    assert regression["r_squared"] > 0.999999
    jacobian = np.column_stack([np.ones(6), np.linspace(-1, 1, 6)])
    projection = project_shift_onto_position_subspace(jacobian[:, 1], jacobian)
    assert projection["orthogonal_norm_s"] < 1e-12
    assert projection["angle_to_position_subspace_deg"] < 2e-6


def test_descriptive_groups_are_low_high_and_rank_spanning():
    paths = np.array([8, 2, 6, 1, 5, 9, 3, 7, 4], dtype=float)
    groups = select_path_groups(paths, 3)
    assert np.array_equal(np.sort(paths[groups["low"]]), [1, 2, 3])
    assert np.array_equal(np.sort(paths[groups["high"]]), [7, 8, 9])
    assert np.array_equal(np.sort(paths[groups["mixed"]]), [1, 5, 9])


def test_template_matching_recovers_interpolated_shift():
    shifts = np.array([-1.0, 0.0, 1.0, 2.0])
    time = np.linspace(-4, 4, 101)
    templates = np.array([
        np.tile(np.exp(-((time - shift) ** 2)), (4, 1)) for shift in shifts
    ])
    observed = np.tile(np.exp(-((time - 1.0) ** 2)), (4, 1))
    result = template_match_range(observed, templates, shifts)
    assert abs(result["estimated_shift_vox"] - 1.0) < 0.05
    assert result["correlation"][result["best_template_index"]] > 0.999


def test_nuisance_diagnostics_report_exact_and_redundant_counts():
    jacobian3 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    exact = nuisance_design_diagnostics(jacobian3, [1.0, 3.0, 8.0])
    assert exact["rank"] == 3 and exact["residual_degrees_of_freedom"] == 0
    jacobian4 = np.vstack([jacobian3, [1.0, -1.0]])
    redundant = nuisance_design_diagnostics(jacobian4, [1.0, 3.0, 8.0, 5.0])
    assert redundant["rank"] == 3 and redundant["residual_degrees_of_freedom"] == 1


def test_dominant_frequency_uses_simulated_trace_spectrum():
    dt = 1e-6
    time = np.arange(512) * dt
    traces = np.array([
        np.sin(2 * np.pi * 62500.0 * time),
        0.7 * np.sin(2 * np.pi * 62500.0 * time),
    ])
    assert abs(dominant_frequency_hz(traces, dt) - 62500.0) < 1.0 / (len(time) * dt)


def test_fresnel_corridor_detects_bone_outside_straight_ray():
    labels = np.full((25, 25, 25), SOFT_TISSUE, dtype=np.uint8)
    labels[12, 15, 10:15] = BONE_CORTICAL
    source = (12, 12, 2)
    sensors = [(12, 12, 22)]
    straight = sensor_path_composition(labels, source, sensors, 1.0)
    fresnel = fresnel_weighted_path_composition(
        labels, source, sensors, 1.0, 100e3, reference_speed_m_s=1500.0
    )
    assert straight["L_bone_mm"][0] == 0.0
    assert fresnel["L_bone_eff_mm"][0] > 0.0
    assert fresnel["bone_voxels_in_fresnel_zone"][0] > 0
    accounted = sum(fresnel[key][0] for key in (
        "L_bone_eff_mm", "L_lung_eff_mm", "L_air_eff_mm",
        "L_soft_eff_mm", "L_coupling_eff_mm",
    ))
    assert np.isclose(accounted, fresnel["L_total_eff_mm"][0])


def test_joint_template_matching_recovers_range_and_nuisance():
    ranges = np.array([-1.0, 0.0, 1.0])
    nuisance = np.array([2000.0, 2500.0, 3000.0])
    time = np.linspace(-4, 4, 101)
    templates = np.empty((3, 3, 2, len(time)))
    for c_index, c_value in enumerate(nuisance):
        for r_index, shift in enumerate(ranges):
            waveform = np.exp(-((time - shift - (c_value - 2500.0) / 1000.0) ** 2))
            templates[c_index, r_index] = np.tile(waveform, (2, 1))
    observed = templates[1, 2]
    result = template_match_joint(observed, templates, ranges, nuisance)
    assert result["estimated_shift_vox"] == 1.0
    assert result["estimated_nuisance"] == 2500.0


def test_linearized_joint_estimator_is_continuous_between_grid_nodes():
    reference = np.zeros((3, 20))
    range_derivative = np.zeros_like(reference)
    nuisance_derivative = np.zeros_like(reference)
    range_derivative[:, 2:8] = np.array([1.0, 0.5, -0.5])[:, None]
    nuisance_derivative[:, 12:18] = np.array([0.25, -0.75, 1.0])[:, None]
    observed = reference + 0.65 * range_derivative + 8.5 * nuisance_derivative
    result = estimate_linearized_joint(
        observed, reference, range_derivative, nuisance_derivative
    )
    assert np.isclose(result["range_shift_mm"], 0.65)
    assert np.isclose(result["nuisance_shift"], 8.5)
    assert result["rank"] == 2


def test_continuous_joint_estimator_recovers_offgrid_range_and_nuisance():
    ranges = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    nuisances = np.array([500.0, 600.0, 700.0])
    time = np.linspace(-6.0, 6.0, 151)
    templates = np.empty((len(nuisances), len(ranges), 3, len(time)))
    sensor_scale = np.array([1.0, 0.8, 1.2])[:, None]
    nuisance_scale = np.array([0.001, -0.0005, 0.0008])[:, None]
    for c_index, nuisance in enumerate(nuisances):
        for r_index, range_value in enumerate(ranges):
            center = range_value + 0.002 * (nuisance - 600.0)
            amplitude = sensor_scale + nuisance_scale * (nuisance - 600.0)
            templates[c_index, r_index] = amplitude * np.exp(
                -((time - center) / 1.2) ** 2
            )
    observed, _, _ = interpolate_joint_waveform(
        templates, ranges, nuisances, 1.6, 635.0
    )
    result = estimate_continuous_joint(
        observed, templates, ranges, nuisances,
        initial_range_mm=0.0, initial_nuisance=600.0,
    )
    assert np.isclose(result["range_shift_mm"], 1.6, atol=0.02)
    assert np.isclose(result["nuisance_value"], 635.0, atol=1.0)


def test_continuous_range_estimator_interpolates_physical_nodes():
    ranges = np.array([-2.4, -1.1, 0.0, 1.3, 2.6])
    time = np.linspace(-5.0, 5.0, 151)
    templates = np.array([
        np.tile(np.exp(-((time - value) / 1.1) ** 2), (3, 1))
        for value in ranges
    ])
    truth, derivative = interpolate_range_waveform(templates, ranges, 0.65)
    result = estimate_continuous_range(
        truth, templates, ranges, initial_range_mm=0.0
    )
    assert np.isclose(result["range_shift_mm"], 0.65, atol=0.01)
    assert np.linalg.norm(derivative) > 0.0


def test_continuous_estimator_recovers_two_competing_nuisances():
    ranges = np.array([-2.0, 0.0, 2.0])
    bones = np.array([2400.0, 2800.0, 3200.0])
    lungs = np.array([450.0, 600.0, 750.0])
    time = np.linspace(-6.0, 6.0, 121)
    templates = np.empty((3, 3, 3, 3, len(time)))
    sensor_scale = np.array([1.0, 0.8, 1.2])[:, None]
    bone_scale = np.array([0.0002, -0.0001, 0.0003])[:, None]
    lung_scale = np.array([-0.0003, 0.0004, 0.0001])[:, None]
    for b_index, bone in enumerate(bones):
        for l_index, lung in enumerate(lungs):
            for r_index, range_value in enumerate(ranges):
                center = (
                    range_value + 0.001 * (bone - 2800.0)
                    - 0.002 * (lung - 600.0)
                )
                amplitude = (
                    sensor_scale + bone_scale * (bone - 2800.0)
                    + lung_scale * (lung - 600.0)
                )
                templates[b_index, l_index, r_index] = amplitude * np.exp(
                    -((time - center) / 1.2) ** 2
                )
    observed, _, _, _ = interpolate_joint_waveform_two_nuisances(
        templates, ranges, bones, lungs, 1.1, 2910.0, 635.0
    )
    result = estimate_continuous_joint_two_nuisances(
        observed, templates, ranges, bones, lungs,
        initial_range_mm=0.0, initial_bone=2800.0, initial_lung=600.0,
    )
    assert np.isclose(result["range_shift_mm"], 1.1, atol=0.02)
    assert np.isclose(result["bone_speed_m_s"], 2910.0, atol=1.0)
    assert np.isclose(result["lung_speed_m_s"], 635.0, atol=1.0)
    assert result["rank"] == 3


def test_finite_difference_and_waveform_crb_marginalization():
    coordinates = np.array([-1.0, 0.0, 2.0])
    samples = coordinates[:, None] ** 2
    derivative = finite_difference_derivative(samples, coordinates, at=0.0)
    assert np.isclose(derivative[0], 0.0)

    dr = np.array([[1.0, 0.0, 1.0]])
    dc = np.array([[0.0, 1.0, 0.0]])
    orthogonal = waveform_fisher_crb(dr, dc, 0.1, 1e-6)
    assert np.isclose(
        orthogonal["fixed_c_variance_mm2"], orthogonal["marginal_c_variance_mm2"]
    )
    confounded = waveform_fisher_crb(dr, dr, 0.1, 1e-6)
    assert np.isinf(confounded["marginal_c_variance_mm2"])
    assert np.isclose(marginalized_crb_cost(dr, dc), 1.0)
    assert np.isinf(marginalized_crb_cost(dr, dr))

    dc_partial = np.array([[0.5, 1.0, 0.5]])
    partial = waveform_fisher_crb(dr, dc_partial, 0.1, 1e-6)
    assert np.isclose(
        marginalized_crb_cost(dr, dc_partial),
        partial["marginalization_cost_ratio"],
    )


def test_bias_variance_summary_keeps_signed_bias_and_spread_separate():
    errors = np.array([0.3, 0.4, 0.5, 0.4])
    summary = summarize_range_error_samples(errors, tolerance_mm=1.5)
    assert np.isclose(summary["bias_mm"], 0.4)
    assert np.isclose(summary["std_mm"], np.std(errors, ddof=1))
    assert summary["clinical_pass_probability"] == 1.0

    shifted = summarize_range_error_samples(errors + 2.0, tolerance_mm=1.5)
    assert np.isclose(shifted["std_mm"], summary["std_mm"])
    assert shifted["bias_mm"] > summary["bias_mm"]
    assert shifted["clinical_pass_probability"] == 0.0


def test_multi_nuisance_crb_includes_cross_terms_and_rank_failure():
    dr = np.array([[1.0, 0.0, 0.0, 1.0]])
    db = np.array([[0.4, 1.0, 0.0, 0.2]])
    dl = np.array([[0.2, 0.3, 1.0, 0.4]])
    result = waveform_fisher_crb_multi(
        dr, np.stack([db, dl]), 0.1, 1e-6
    )
    assert result["rank"] == 3
    assert result["fim"][1, 2] != 0.0
    assert result["marginalization_cost_ratio"] > 1.0
    assert np.isclose(
        marginalized_crb_cost_multi(dr, np.stack([db, dl])),
        result["marginalization_cost_ratio"],
    )

    failed = waveform_fisher_crb_multi(
        dr, np.stack([db, db]), 0.1, 1e-6
    )
    assert failed["rank"] == 2
    assert np.isinf(failed["marginal_variance_mm2"])


def test_subset_geometry_reports_spread_and_conditioning():
    sensors = np.array([[0, 0, -1], [0, 1, 0], [0, 0, 1]])
    target = np.zeros(3)
    jacobian = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    result = subset_geometry_diagnostics(sensors, target, jacobian)
    assert result["angular_spread_deg"] == 180.0
    assert result["position_jacobian_rank"] == 2
    assert np.isfinite(result["position_jacobian_condition_number"])
