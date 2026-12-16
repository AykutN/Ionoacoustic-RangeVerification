import yaml
from pathlib import Path

_CONST_PATH = Path(__file__).resolve().parents[1] / "config" / "physical_constants.yaml"


def test_bone_cortical_constants_present():
    const = yaml.safe_load(_CONST_PATH.read_text())
    bone = const["bone_cortical"]
    # Chen et al. 2024 (Med Phys 52(3):1893-1902), Table 1, first-party bone-plate
    # measurement: sound_speed_m_s=2400.0, density_kg_m3=1800.0, grueneisen=3.28.
    assert 2000 < bone["sound_speed_m_s"] < 2800
    assert 1500 < bone["density_kg_m3"] < 2200
    assert 2.0 < bone["grueneisen"] < 4.0
