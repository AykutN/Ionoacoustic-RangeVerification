import numpy as np

from experiments.rider_complete_domain_phase2 import (
    _error_summary,
    _placement_sets,
    _reaggregate_task_a_rows,
    run_task_c_preflight,
)


def test_placement_counts_are_frozen_prefixes():
    config = {
        "task_a": {
            "counts": [2, 3, 4],
            "oracle_count": 90,
            "placements": {
                "clustered": [4, 8, 15, 22],
                "spread": [0, 35, 69, 89],
            },
        }
    }
    sets = _placement_sets(config)
    assert np.array_equal(sets[("clustered", 2)], [4, 8])
    assert np.array_equal(sets[("clustered", 3)], [4, 8, 15])
    assert np.array_equal(sets[("spread", 4)], [0, 35, 69, 89])
    assert np.array_equal(sets[("oracle", 90)], np.arange(90))


def test_error_summary_separates_bias_and_variance():
    result = _error_summary(np.array([0.1, 0.2, 0.3]), tolerance=1.5)
    assert np.isclose(result["bias_mm"], 0.2)
    assert np.isclose(result["std_mm"], 0.1)
    assert np.isclose(result["variance_mm2"], 0.01)
    assert np.isclose(
        result["rmse_mm"], np.sqrt(np.mean(np.array([0.1, 0.2, 0.3]) ** 2))
    )
    assert result["clinical_pass_probability"] == 1.0


def test_reaggregation_uses_within_truth_variance():
    rows = [{
        "placement": "spread",
        "sensor_count": 2,
        "bias_mm": 0.2,
        "std_mm": 0.9,
        "variance_mm2": 0.81,
        "per_truth": [
            {"bias_mm": -0.2, "variance_mm2": 0.04},
            {"bias_mm": 0.6, "variance_mm2": 0.16},
        ],
    }, {
        "placement": "oracle",
        "sensor_count": 90,
        "bias_mm": 0.0,
        "std_mm": 0.1,
        "variance_mm2": 0.01,
        "per_truth": [
            {"bias_mm": 0.0, "variance_mm2": 0.01},
            {"bias_mm": 0.0, "variance_mm2": 0.01},
        ],
    }]
    _reaggregate_task_a_rows(rows, [2])
    assert np.isclose(rows[0]["variance_mm2"], 0.1)
    assert np.isclose(rows[0]["std_mm"], np.sqrt(0.1))
    assert rows[0]["overall_error_std_mm"] == 0.9


def test_task_c_preflight_blocks_over_budget(tmp_path):
    config = {
        "artifact_root": str(tmp_path),
        "task_c": {
            "range_template_count": 5,
            "bone_speed_nodes_m_s": [2400.0, 3000.0, 3200.0],
            "lung_speed_nodes_m_s": [450.0, 593.5, 750.0],
            "independent_off_grid_truth_count": 1,
            "measured_forward_wall_time_s": 1168.6,
            "budget_hours": 10.0,
        },
    }
    result = run_task_c_preflight(config)
    assert result["total_forwards"] == 46
    assert result["estimated_solver_hours"] > 10.0
    assert result["decision"] == "stop-and-report"
