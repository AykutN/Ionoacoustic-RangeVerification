import numpy as np
from src.maps.hu_to_acoustic import (
    classify_tissue, hu_to_density, hu_to_sound_speed, hu_to_attenuation,
    hu_to_acoustic, AIR, LUNG, SOFT_TISSUE, BONE,
    AIR_HU_MAX, LUNG_HU_MAX, TISSUE_HU_MAX, BONE_HU_FULL,
    BONE_SOUND_SPEED_FLOOR_M_S,
)


def test_classify_tissue_branches():
    hu = np.array([-1000, -700, -300, 40, 400, 1500])
    lab = classify_tissue(hu)
    assert list(lab) == [AIR, LUNG, LUNG, SOFT_TISSUE, BONE, BONE]
    # boundary inclusivity: value exactly at a threshold takes the lower branch
    assert classify_tissue(AIR_HU_MAX) == AIR
    assert classify_tissue(LUNG_HU_MAX) == LUNG
    assert classify_tissue(TISSUE_HU_MAX) == SOFT_TISSUE


def test_density_hits_branch_regimes_and_is_monotonic():
    hu = np.linspace(-1000, 1500, 200)
    rho = hu_to_density(hu)
    assert np.all(np.diff(rho) >= -1e-9)                 # non-decreasing in HU
    assert rho.min() >= 1.2 - 1e-9                       # clamped at air density
    assert np.isclose(hu_to_density(0.0), 1000.0)        # water at HU 0
    assert 300 <= hu_to_density(-700.0) <= 500           # aerated lung ~0.3-0.5 g/cm3
    assert 1700 <= hu_to_density(1000.0) <= 1900         # cortical bone ~1.8 g/cm3


def test_sound_speed_per_branch_and_bone_ramp():
    assert hu_to_sound_speed(-1000.0) == 343.0           # air
    assert hu_to_sound_speed(-700.0) == 650.0            # aerated lung (provisional)
    assert hu_to_sound_speed(40.0) == 1540.0             # soft tissue
    assert np.isclose(hu_to_sound_speed(BONE_HU_FULL), 2400.0)   # full cortical bone
    assert np.isclose(hu_to_sound_speed(5000.0), 2400.0)         # flat above BONE_HU_FULL
    # ramp (strictly in the bone region, HU > TISSUE_HU_MAX) is monotonic and
    # never drops below the bone floor -> classified bone is never tissue-like
    ramp = hu_to_sound_speed(np.linspace(TISSUE_HU_MAX + 1.0, BONE_HU_FULL, 50))
    assert np.all(np.diff(ramp) >= 0)
    assert ramp.min() >= BONE_SOUND_SPEED_FLOOR_M_S - 1e-6
    assert np.isclose(ramp[-1], 2400.0)


def test_bone_speed_floor_separates_bone_from_tissue():
    """A just-past-threshold bone voxel (e.g. thin/trabecular rib, HU 300) must be
    clearly faster than soft tissue -- the fix for bone rendering like tissue."""
    assert hu_to_sound_speed(40.0) == 1540.0                     # soft tissue
    assert hu_to_sound_speed(300.0) >= BONE_SOUND_SPEED_FLOOR_M_S  # low-HU bone still bone-like
    assert hu_to_sound_speed(300.0) - hu_to_sound_speed(40.0) >= 300.0


def test_attenuation_air_and_bone_zero_lung_highest():
    a_air, _ = hu_to_attenuation(-1000.0)
    a_lung, _ = hu_to_attenuation(-700.0)
    a_tis, _ = hu_to_attenuation(40.0)
    a_bone, _ = hu_to_attenuation(800.0)
    assert a_air == 0.0                                  # air handled as boundary
    assert a_bone == 0.0                                 # intentionally unmodelled
    assert a_lung > a_tis > 0.0                          # lung strongly attenuating


def test_acoustic_ordering_air_lung_tissue_bone():
    props = hu_to_acoustic(np.array([-1000, -700, 40, 900]))
    assert np.all(np.diff(props.density) > 0)            # rho increases across regimes
    # sound speed: lung is the odd one (very low); tissue and bone exceed it
    c = props.sound_speed
    assert c[0] == 343.0 and c[1] == 650.0
    assert c[2] > c[1] and c[3] > c[2]


def test_shape_preserved_on_2d_ct_slice():
    hu = np.random.default_rng(0).uniform(-1000, 1500, size=(32, 48))
    props = hu_to_acoustic(hu)
    for arr in props:
        assert arr.shape == hu.shape
    assert np.all(np.isfinite(props.density)) and np.all(props.sound_speed > 0)
