"""Tests for the RIDER baseline pipeline helpers (pure/synthetic; always run)."""
import numpy as np
import pytest

from src.pipeline.rider_baseline import (
    build_p0, coupling_acoustic_maps, resample_to_isotropic, bone_shadowed,
    baseline_sensor_surface, beam_axis_distal_roi_3d, rib_shadowed_contrast_surface,
    COUPLING_C, COUPLING_RHO,
)
from src.maps.hu_to_acoustic import hu_to_acoustic
from src.pipeline.rider_uncertainty import (
    bragg_only_diagnostic_source, fibonacci_shell_sensors, forward_result_from_input_traces,
)


def test_build_p0_units_and_body_guard():
    dose = np.full((3, 3, 3), 2.0)          # Gy = J/kg
    rho = np.full((3, 3, 3), 1000.0)        # kg/m^3
    body = np.ones((3, 3, 3), bool); body[0] = False
    p0 = build_p0(dose, rho, body, gamma=0.2)
    # p0 = 0.2 * 1000 * 2 = 400 Pa inside body; 0 outside
    assert np.allclose(p0[1:], 400.0) and np.all(p0[0] == 0.0)
    assert p0.dtype == float


def test_build_p0_rejects_negative_and_mismatch():
    with pytest.raises(ValueError):
        build_p0(np.full((2, 2, 2), -1.0), np.ones((2, 2, 2)), np.ones((2, 2, 2), bool))
    with pytest.raises(ValueError):
        build_p0(np.ones((2, 2, 2)), np.ones((2, 2, 3)), np.ones((2, 2, 2), bool))


def test_coupling_maps_outside_is_water_inside_is_ct():
    hu = np.full((2, 4, 4), 40.0)           # soft tissue everywhere
    body = np.zeros((2, 4, 4), bool); body[:, 1:3, 1:3] = True
    c, rho, a0, ay = coupling_acoustic_maps(hu, body)
    assert np.allclose(c[~body], COUPLING_C) and np.allclose(rho[~body], COUPLING_RHO)
    props = hu_to_acoustic(hu)
    assert np.allclose(c[body], props.sound_speed[body])
    assert np.allclose(rho[body], props.density[body])


def test_resample_to_isotropic_shape():
    vol = np.random.rand(10, 20, 20)
    out = resample_to_isotropic(vol, spacing_zyx=(1.25, 0.625, 0.625), dx=1.25, order=1)
    # z factor 1.0 -> 10; y,x factor 0.5 -> 10
    assert out.shape == (10, 10, 10)


def test_beam_axis_distal_roi_excludes_entrance_keeps_bragg():
    # beam axis along i from entry (k,j,i)=(20,20,5) to target (20,20,80)
    shape = (40, 40, 100)
    entry = (20, 20, 5); target = (20, 20, 80)
    roi = beam_axis_distal_roi_3d(shape, entry, target, half_width_vox=4,
                                  start_frac=0.55, end_frac=1.15)
    # proximal entrance region (near i=5..40) must be excluded
    assert not roi[20, 20, 10] and not roi[20, 20, 35]
    # distal region near the target (Bragg) must be included
    assert roi[20, 20, 72] and roi[20, 20, 80]
    # off-axis (far perpendicular) excluded even at distal depth
    assert not roi[20, 30, 72]
    # band has finite width on-axis
    assert roi[20, 22, 72] and not roi[20, 26, 72]


def test_bone_shadowed_detects_blocking_voxel():
    bone = np.zeros((5, 5, 20), bool)
    # sensor at i=0, target at i=19 along k=2,j=2; bone wall at i=10
    bone[2, 2, 10] = True
    assert bone_shadowed((2, 2, 0), (2, 2, 19), bone) is True
    bone2 = np.zeros((5, 5, 20), bool)
    assert bone_shadowed((2, 2, 0), (2, 2, 19), bone2) is False


def test_baseline_sensors_arc_on_skin_and_drop_shadowed():
    # cylindrical body (disk per z-slice), target at the axis -> skin forms an arc
    nz, ny, nx = 30, 60, 60
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx]
    body = (xx - 30) ** 2 + (yy - 30) ** 2 <= 22 ** 2
    bone = np.zeros((nz, ny, nx), bool)
    target = (15, 30, 30)                              # disk centre
    sens, dropped = baseline_sensor_surface(body, bone, target, arc_center_deg=180.0,
                                            arc_deg=150.0, z_half=8, pml=3, max_sensors=60)
    assert sens.shape[0] > 0 and dropped == 0
    # all sensors on the skin (body & not-eroded), on the low-i (arc-centre) side
    from scipy.ndimage import binary_erosion
    skin = body & ~binary_erosion(body)
    assert all(skin[k, j, i] for k, j, i in sens)
    assert np.all(sens[:, 2] <= 30)                    # arc centred at 180 deg -> low-i half
    # a bone shell just inside the low-i skin shadows those sensors -> more dropped
    bone[:, :, 8:10] = True
    sens2, dropped2 = baseline_sensor_surface(body, bone, target, arc_center_deg=180.0,
                                             arc_deg=150.0, z_half=8, pml=3, max_sensors=60)
    assert dropped2 > dropped


def test_rib_shadowed_contrast_surface_keeps_only_shadowed_sites():
    nz, ny, nx = 12, 30, 30
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx]
    body = (xx - 15) ** 2 + (yy - 15) ** 2 <= 11 ** 2
    bone = np.zeros_like(body)
    bone[:, :, 8:10] = True
    target = (6, 15, 15)
    sensors = rib_shadowed_contrast_surface(
        body, bone, target, z_half=4, pml=2, max_sensors=20,
    )
    assert len(sensors) > 0
    assert all(bone_shadowed(tuple(sensor), target, bone) for sensor in sensors)


def test_bragg_only_source_removes_entrance_and_keeps_distal_source():
    p0 = np.ones((20, 20, 80))
    distal, roi = bragg_only_diagnostic_source(
        p0, (10, 10, 5), (10, 10, 60), half_width_vox=3,
    )
    assert distal[10, 10, 10] == 0.0
    assert distal[10, 10, 55] == 1.0
    assert not roi[10, 15, 55]


def test_fibonacci_shell_is_unique_and_inside_pml():
    shell = fibonacci_shell_sensors((30, 30, 30), (64, 64, 64), n=100, radius_vox=20, pml=5)
    assert shell.shape[1] == 3 and len(shell) == len(np.unique(shell, axis=0))
    assert np.all(shell >= 6) and np.all(shell <= 57)


def test_saved_input_order_traces_are_restored_to_mask_order():
    sensors = np.array([[2, 3, 4], [1, 1, 1], [3, 2, 5]])
    traces = np.arange(18, dtype=float).reshape(3, 6)
    result = forward_result_from_input_traces(
        traces, sensors, (6, 7, 8), 0.1e-6, cfl_reference_m_s=2000.0
    )
    linear = np.ravel_multi_index(tuple(sensors.T), (6, 7, 8), order="F")
    assert np.array_equal(result.mask_order_traces, traces[np.argsort(linear)])
    assert np.array_equal(result.traces, traces)
