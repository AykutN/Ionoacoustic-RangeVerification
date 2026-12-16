import yaml
from pathlib import Path
from src.maps.acoustic_impedance import reflection_coefficient, slab_transmission

_CONST = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config" / "physical_constants.yaml").read_text()
)


def test_reflection_coefficient_water_bone():
    z_water = _CONST["water"]["density_kg_m3"], _CONST["water"]["sound_speed_m_s"]
    z_bone = _CONST["bone_cortical"]["density_kg_m3"], _CONST["bone_cortical"]["sound_speed_m_s"]
    R = reflection_coefficient(*z_water, *z_bone)
    # Water->bone is a large impedance jump; expect a substantial reflection
    # coefficient, well above a "negligible interface" threshold.
    assert 0.4 < R < 0.9


def test_slab_transmission_is_meaningfully_below_one():
    z_water = _CONST["water"]["density_kg_m3"], _CONST["water"]["sound_speed_m_s"]
    z_bone = _CONST["bone_cortical"]["density_kg_m3"], _CONST["bone_cortical"]["sound_speed_m_s"]
    T = slab_transmission(*z_water, *z_bone)
    # Net pressure-amplitude transmission through water-bone-water, from the two
    # impedance-mismatch interfaces alone (no absorption yet) -- should be clearly
    # below 1 (meaningful loss) but well above 0 (not total blockage).
    assert 0.3 < T < 0.9
