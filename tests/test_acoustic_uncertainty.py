import yaml
from pathlib import Path

_UNCERTAINTY_PATH = Path(__file__).resolve().parents[1] / "config" / "acoustic_uncertainty.yaml"
_CONST_PATH = Path(__file__).resolve().parents[1] / "config" / "physical_constants.yaml"


def test_bone_cortical_ranges_bracket_the_disagreeing_measurements():
    bone = yaml.safe_load(_UNCERTAINTY_PATH.read_text())["bone_cortical"]

    for prop in ("sound_speed_m_s", "density_kg_m3"):
        lo, hi = bone[prop]["min"], bone[prop]["max"]
        assert lo < hi
        for sample in bone[prop]["samples"]:
            assert lo <= sample["value"] <= hi

    assert bone["attenuation"]["total_db_per_cm"] > 0
    assert 0.0 < bone["reflection_coefficient_cross_check"]["value"] < 1.0


def test_physical_constants_point_estimate_is_within_the_uncertainty_range():
    """The single deterministic point-estimate used by physical_constants.yaml
    (Chen et al. 2024, first-party) must not itself fall outside the
    cross-study range recorded in acoustic_uncertainty.yaml."""
    const_bone = yaml.safe_load(_CONST_PATH.read_text())["bone_cortical"]
    unc_bone = yaml.safe_load(_UNCERTAINTY_PATH.read_text())["bone_cortical"]

    assert unc_bone["sound_speed_m_s"]["min"] <= const_bone["sound_speed_m_s"] <= unc_bone["sound_speed_m_s"]["max"]
    assert unc_bone["density_kg_m3"]["min"] <= const_bone["density_kg_m3"] <= unc_bone["density_kg_m3"]["max"]
