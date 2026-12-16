import numpy as np
import pytest

from src.maps.rider_acoustic import (
    BONE_CORTICAL,
    BONE_TRABECULAR,
    COUPLING,
    FREE_AIR,
    LUNG_PARENCHYMA,
    SOFT_TISSUE,
    attenuation_config_hash,
    build_rider_attenuation_map,
    build_rider_acoustic_maps,
    load_scenario_config,
    regularize_density_for_solver,
    rider_material_labels,
    scenario_config_hash,
)
from src.pipeline.rider_uncertainty import run_kwave_forward_3d


def _synthetic_volume():
    hu = np.full((2, 3, 6), 40.0)
    body = np.ones_like(hu, dtype=bool)
    body[:, :, 0] = False
    lung = np.zeros_like(body)
    lung[:, 1, 2:4] = True
    hu[:, 1, 2] = -1000.0
    hu[:, 1, 3] = -650.0
    hu[:, 2, 1] = -700.0
    bone = np.zeros_like(body)
    bone[:, 0, 4] = True
    bone[:, 0, 5] = True
    hu[:, 0, 4] = 400.0
    hu[:, 0, 5] = 1250.0
    return hu, body, lung, bone


def test_anatomy_masks_override_hu_air_classification():
    hu, body, lung, bone = _synthetic_volume()
    labels = rider_material_labels(hu, body, lung, bone)
    assert np.all(labels[:, :, 0] == COUPLING)
    assert np.all(labels[:, 1, 2] == LUNG_PARENCHYMA)
    assert np.all(labels[:, 1, 3] == LUNG_PARENCHYMA)
    assert np.all(labels[:, 2, 1] == FREE_AIR)
    assert np.all(labels[:, 0, 4] == BONE_TRABECULAR)
    assert np.all(labels[:, 0, 5] == BONE_CORTICAL)


def test_sound_speed_scenarios_change_only_the_intended_material():
    hu, body, lung, bone = _synthetic_volume()
    nominal = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="nominal")
    bone_high = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="bone_c_3170")
    lung_high = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="lung_c_high")
    bone_mask = (nominal.material_labels == BONE_TRABECULAR) | (nominal.material_labels == BONE_CORTICAL)
    lung_mask = nominal.material_labels == LUNG_PARENCHYMA

    assert np.array_equal(nominal.density, bone_high.density)
    assert np.array_equal(nominal.density, lung_high.density)
    assert np.array_equal(nominal.material_labels, bone_high.material_labels)
    assert np.allclose(nominal.sound_speed[~bone_mask], bone_high.sound_speed[~bone_mask])
    assert np.any(nominal.sound_speed[bone_mask] != bone_high.sound_speed[bone_mask])
    assert np.allclose(nominal.sound_speed[~lung_mask], lung_high.sound_speed[~lung_mask])
    assert np.any(nominal.sound_speed[lung_mask] != lung_high.sound_speed[lung_mask])


def test_pichardo_density_curve_is_capped_at_scenario_reference_speed():
    hu = np.array([[[1462.5]]])
    body = np.ones_like(hu, dtype=bool)
    lung = np.zeros_like(body)
    bone = np.ones_like(body)
    nominal = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="nominal")
    high = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="bone_c_3170")
    assert np.isclose(nominal.density.item(), 2170.0)
    assert np.isclose(nominal.sound_speed.item(), 2400.0)
    assert np.isclose(high.sound_speed.item(), 3170.0)


def test_explicit_bone_2400_control_matches_nominal_by_construction():
    hu, body, lung, bone = _synthetic_volume()
    nominal = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="nominal")
    control = build_rider_acoustic_maps(hu, body, lung, bone, scenario_id="bone_c_2400")
    assert np.array_equal(nominal.sound_speed, control.sound_speed)
    assert np.array_equal(nominal.density, control.density)
    assert nominal.config_hash != control.config_hash


def test_solver_density_regularization_is_separate_from_physical_map():
    physical = np.array([1.14, 50.0, 300.0])
    solver, changed = regularize_density_for_solver(physical, 100.0)
    assert np.array_equal(physical, np.array([1.14, 50.0, 300.0]))
    assert np.allclose(solver, [100.0, 100.0, 300.0])
    assert np.array_equal(changed, [True, True, False])


def test_scenario_hash_is_stable_and_scenario_specific():
    config = load_scenario_config()
    a = scenario_config_hash(config, "nominal")
    b = scenario_config_hash(config, "nominal")
    c = scenario_config_hash(config, "bone_c_3000")
    assert a == b and a != c and len(a) == 64


def test_attenuation_map_uses_traceable_material_anchors():
    labels = np.array([
        COUPLING, FREE_AIR, SOFT_TISSUE, LUNG_PARENCHYMA,
        BONE_TRABECULAR, BONE_CORTICAL,
    ], dtype=np.uint8).reshape(1, 1, 6)
    density = np.array(
        [1000.0, 1.14, 1050.0, 350.0, 1900.0, 2170.0]
    ).reshape(labels.shape)
    result = build_rider_attenuation_map(density, labels)

    db_per_neper = 20.0 * np.log10(np.e)
    assert result.alpha_power == 1.45
    assert result.alpha_mode is None
    assert result.alpha_coeff[0, 0, COUPLING] == 0.0
    assert result.alpha_coeff[0, 0, FREE_AIR] == 0.0
    assert np.isclose(result.alpha_coeff[0, 0, 2], 0.83)
    assert np.isclose(
        result.alpha_coeff[0, 0, 3],
        4.8 * db_per_neper,
    )
    assert np.isclose(
        result.alpha_coeff[0, 0, BONE_TRABECULAR],
        17.3 * db_per_neper / 100.0 / 0.27 ** 1.45,
    )
    expected_cortical = np.interp(2170.0, [2100.0, 2200.0], [29.3, 45.2])
    assert np.isclose(
        result.alpha_coeff[0, 0, BONE_CORTICAL],
        expected_cortical * db_per_neper / 100.0 / 0.27 ** 1.45,
    )
    assert np.isfinite(result.alpha_coeff).all()
    assert np.all(result.alpha_coeff >= 0)


def test_attenuation_hash_is_stable():
    config = load_scenario_config()
    assert attenuation_config_hash(config) == attenuation_config_hash(config)
    assert len(attenuation_config_hash(config)) == 64


def test_3d_forward_requires_valid_attenuation_parameters():
    shape = (4, 4, 4)
    fields = np.ones(shape)
    sensors = np.array([[1, 1, 1]])
    with pytest.raises(ValueError, match="attenuation_power"):
        run_kwave_forward_3d(
            fields * 1500.0, fields * 1000.0, fields, sensors, 1e-3,
            attenuation=fields,
        )
    with pytest.raises(ValueError, match="non-negative"):
        run_kwave_forward_3d(
            fields * 1500.0, fields * 1000.0, fields, sensors, 1e-3,
            attenuation=-fields, attenuation_power=1.0,
        )
