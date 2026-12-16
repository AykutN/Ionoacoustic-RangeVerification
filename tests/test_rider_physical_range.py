import json

import numpy as np

from experiments.rider_physical_range_templates import (
    _all_cases,
    _bootstrap_variance_ratio,
    _joint_trace_path,
    _load_cached_joint_surface,
    _load_config,
    _parabolic_peak,
    _topas_control,
)


def test_physical_range_cases_use_unique_energies_and_seeds():
    config = _load_config()
    cases = _all_cases(config)
    template_energies = {case["energy_mev"] for case in cases if case["role"] == "template"}
    truth_energies = {case["energy_mev"] for case in cases if case["role"] == "truth"}
    assert len(template_energies) == 5
    assert len(truth_energies) == 2
    assert template_energies.isdisjoint(truth_energies)
    assert len({case["seed"] for case in cases}) == len(cases)


def test_topas_control_encodes_independent_energy_seed_and_histories():
    config = _load_config()
    case = _all_cases(config)[0]
    control = _topas_control(config, case)
    assert f"BeamEnergy = {case['energy_mev']:.2f} MeV" in control
    assert f"i:Ts/Seed = {case['seed']}" in control
    assert f"NumberOfHistoriesInRun = {config['histories_per_case']}" in control
    assert "ndimage_shift" not in control


def test_parabolic_peak_recovers_subvoxel_maximum():
    coordinates = np.arange(11, dtype=float)
    profile = 10.0 - (coordinates - 5.25) ** 2
    assert np.isclose(_parabolic_peak(profile), 5.25)


def test_bootstrap_variance_ratio_interval_contains_observed_ratio():
    estimates = np.linspace(-0.2, 0.2, 101)
    predicted = float(np.var(estimates, ddof=1))
    interval = _bootstrap_variance_ratio(
        estimates, predicted, 1000, np.random.default_rng(4)
    )
    assert interval[0] < 1.0 < interval[1]


def test_complete_cached_joint_surface_loads_without_patient_context(tmp_path):
    cases = [
        {"id": "low", "role": "template", "range_shift_mm": -1.0},
        {"id": "high", "role": "template", "range_shift_mm": 1.0},
    ]
    (tmp_path / "source_summary.json").write_text(json.dumps({"cases": cases}))
    for case in cases:
        case_dir = tmp_path / "cases" / case["id"]
        case_dir.mkdir(parents=True)
        np.savez_compressed(
            case_dir / "nominal_trace.npz", traces=np.zeros((2, 3)), dt=0.5
        )
    config = {
        "joint_representative": {
            "template_bone_speeds_m_s": [2400.0, 3000.0],
            "template_lung_speeds_m_s": [500.0, 600.0],
        }
    }
    for bone in (2400.0, 3000.0):
        for lung in (500.0, 600.0):
            for case_index, case in enumerate(cases):
                path = _joint_trace_path(tmp_path, case["id"], bone, lung)
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(
                    path,
                    traces=np.full((2, 3), bone + lung + case_index),
                    dt=0.5,
                )

    surface, ranges, bones, lungs, dt = _load_cached_joint_surface(
        config, tmp_path
    )

    assert surface.shape == (2, 2, 2, 2, 3)
    assert np.array_equal(ranges, [-1.0, 1.0])
    assert np.array_equal(bones, [2400.0, 3000.0])
    assert np.array_equal(lungs, [500.0, 600.0])
    assert dt == 0.5
