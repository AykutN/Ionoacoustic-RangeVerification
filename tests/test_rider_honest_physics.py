from unittest.mock import patch

import numpy as np
import pytest

from experiments.rider_honest_physics import (
    _load_config,
    _profile_amplitude,
    _required_averages,
    _svd_audit,
    run_lossless_forwards,
)
from experiments.rider_joint_nuisance import _crb_derivatives


def test_mapping_axes_are_cited_and_density_affects_source_and_propagation():
    mapping = _load_config()["mapping_uncertainty"]
    density = mapping["density_axis"]

    assert density["affects"] == ["acoustic_propagation", "p0_source"]
    assert mapping["gamma_axis"]["doi"] == "10.1002/mp.17575"
    assert (
        mapping["attenuation_scale_axis"]["doi"]
        == "10.1016/j.ultrasmedbio.2020.01.031"
    )


def test_amplitude_profile_removes_global_scale_direction():
    waveform = np.arange(1.0, 7.0).reshape(2, 3)
    other = np.array([[1.0, -1.0, 2.0], [0.0, 1.0, -2.0]])
    design = np.column_stack([waveform.ravel(), other.ravel()])
    profiled = _profile_amplitude(design, waveform)

    assert np.linalg.norm(profiled[:, 0]) < 1e-12
    assert abs(np.dot(profiled[:, 1], waveform.ravel())) < 1e-12


def test_svd_audit_reports_rank_after_amplitude_profile():
    waveform = np.ones((3, 5))
    coordinates = np.arange(15, dtype=float).reshape(3, 5)
    derivatives = [coordinates, coordinates ** 2]
    audit = _svd_audit(derivatives, waveform, [0, 1, 2], 1e-10)

    assert audit["rank"] == 2
    assert audit["column_count_after_amplitude_profile"] == 2


def test_deprecated_crb_refuses_shifted_range_fallback():
    with pytest.raises(RuntimeError, match="physical TOPAS"):
        _crb_derivatives({"parameter": "bone"})


def test_absolute_noise_sources_and_gated_scope_are_explicit():
    config = _load_config()
    noise = config["absolute_noise"]

    assert noise["detector_noise_amplitude_pa"] == [0.012, 0.027, 0.028]
    assert {row["doi"] for row in noise["evidence"]} == {
        "10.1118/1.4961120",
        "10.1118/1.4929939",
        "10.1088/1361-6560/aa81f8",
    }
    assert config["delivery_scope"]["mode"] == "respiratory_gated_static_phase"


def test_required_averages_obeys_coherent_sqrt_n_gain():
    assert _required_averages(0.027, 0.027, 20.0) == 100
    assert _required_averages(0.27, 0.027, 20.0) == 1


def test_cached_lossless_forwards_do_not_require_patient_context(tmp_path):
    cases = [
        {"id": "template_a"},
        {"id": "truth_b"},
    ]
    for case in cases:
        case_dir = tmp_path / "cases" / case["id"]
        case_dir.mkdir(parents=True)
        np.savez_compressed(case_dir / "lossless_trace.npz", traces=np.zeros((1, 2)))

    with patch(
        "experiments.rider_honest_physics.physical._all_cases",
        return_value=cases,
    ), patch(
        "experiments.rider_honest_physics.physical._load_model_context",
        side_effect=AssertionError("patient context must not be loaded"),
    ):
        run_lossless_forwards(tmp_path)
