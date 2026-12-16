"""Voxel-wise HU -> (density, sound speed, attenuation) map for the 4D-lung site.

Four acoustic regimes, classified by Hounsfield Unit (standard CT segmentation
boundaries): air / gas, aerated lung foam, soft tissue, rib / cortical bone.
Branch constants and their provenance live in config/physical_constants.yaml
(air = standard; soft_tissue and lung_aerated = provisional_unverified; bone =
Chen 2024 first-party). See config/acoustic_uncertainty.yaml for the lung band.

Design (deliberate):
- DENSITY is continuous, piecewise-linear in HU (the standard CT density
  calibration): rho = 1000*(1+HU/1000) for HU<=0, rho = 1000*(1+0.0008*HU) for
  HU>0, clamped to >= air density. This hits the branch densities (lung ~0.3-0.4,
  tissue ~1.0, bone ~1.8 g/cm^3) without imposing artificial jumps in rho.
- SOUND SPEED is branch-wise (there is no smooth physical continuum from lung
  foam ~10^2 m/s to soft tissue ~1540 to bone ~2400): constant per branch, with
  a linear ramp across the bone region from soft-tissue speed up to cortical.
- ATTENUATION alpha = alpha0 * f^y (dB/cm), alpha0/y per branch. Air is modelled
  as a hard impedance boundary (alpha0=0; the reflection is carried by the huge
  rho*c mismatch, per plan section 9), and bone attenuation is intentionally
  left unmodelled (alpha0=0), consistent with the existing physical_constants
  decision not to synthesize a bone attenuation number.
"""
from collections import namedtuple
from pathlib import Path
import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_CONST = yaml.safe_load((_ROOT / "config/physical_constants.yaml").read_text())

_AIR = _CONST["air"]
_LUNG = _CONST["lung_aerated"]
_TISSUE = _CONST["soft_tissue"]
_BONE = _CONST["bone_cortical"]

# HU segmentation boundaries (standard CT ranges; see plan section 7).
AIR_HU_MAX = -900.0     # HU <= AIR_HU_MAX            -> air / gas
LUNG_HU_MAX = -250.0    # AIR_HU_MAX < HU <= LUNG_HU_MAX -> aerated lung
TISSUE_HU_MAX = 200.0   # LUNG_HU_MAX < HU <= TISSUE_HU_MAX -> soft tissue
BONE_HU_FULL = 700.0    # HU >= BONE_HU_FULL          -> full cortical bone speed

# Sound speed of the bone branch is a ramp, not a smooth extension of soft
# tissue: at the tissue/bone HU boundary the speed JUMPS to a floor (partial-
# volume / trabecular bone is already well above soft tissue), then ramps to the
# cortical value by BONE_HU_FULL. The floor is a MODELLING parameter (trabecular
# bone ~1.8-2.1 km/s in the literature), not a cited point measurement, and it
# keeps thin/partial-volume ribs from being rendered as soft tissue.
BONE_SOUND_SPEED_FLOOR_M_S = 1900.0

# Integer labels returned by classify_tissue.
AIR, LUNG, SOFT_TISSUE, BONE = 0, 1, 2, 3

AcousticProperties = namedtuple(
    "AcousticProperties", ["density", "sound_speed", "alpha0_db_cm_MHz", "alpha_power_y"]
)


def classify_tissue(hu):
    """Integer tissue label per voxel: AIR / LUNG / SOFT_TISSUE / BONE."""
    hu = np.asarray(hu, dtype=np.float64)
    label = np.full(hu.shape, BONE, dtype=np.int64)
    label = np.where(hu <= TISSUE_HU_MAX, SOFT_TISSUE, label)
    label = np.where(hu <= LUNG_HU_MAX, LUNG, label)
    label = np.where(hu <= AIR_HU_MAX, AIR, label)
    return label


def hu_to_density(hu):
    """Continuous piecewise-linear density (kg/m^3), clamped to >= air density."""
    hu = np.asarray(hu, dtype=np.float64)
    rho = np.where(hu <= 0.0, 1000.0 * (1.0 + hu / 1000.0),
                   1000.0 * (1.0 + 0.0008 * hu))
    return np.clip(rho, _AIR["density_kg_m3"], None)


def hu_to_sound_speed(hu):
    """Branch-wise sound speed (m/s); linear ramp across the bone region."""
    hu = np.asarray(hu, dtype=np.float64)
    c_tissue = _TISSUE["sound_speed_m_s"]
    c_bone = _BONE["sound_speed_m_s"]
    # bone ramp: JUMP to the floor at TISSUE_HU_MAX, then ramp floor -> c_bone at
    # BONE_HU_FULL, then flat (so classified bone never looks like soft tissue).
    frac = np.clip((hu - TISSUE_HU_MAX) / (BONE_HU_FULL - TISSUE_HU_MAX), 0.0, 1.0)
    c_bone_ramp = BONE_SOUND_SPEED_FLOOR_M_S + frac * (c_bone - BONE_SOUND_SPEED_FLOOR_M_S)
    c = np.select(
        [hu <= AIR_HU_MAX, hu <= LUNG_HU_MAX, hu <= TISSUE_HU_MAX],
        [_AIR["sound_speed_m_s"], _LUNG["sound_speed_m_s"], c_tissue],
        default=c_bone_ramp,
    )
    return c


def hu_to_attenuation(hu):
    """Per-voxel power-law attenuation (alpha0 in dB/cm/MHz, exponent y).

    Air -> 0 (modelled as an impedance boundary, not via attenuation).
    Bone -> 0 (intentionally unmodelled; no cited bone attenuation, see config).
    """
    hu = np.asarray(hu, dtype=np.float64)
    alpha0 = np.select(
        [hu <= AIR_HU_MAX, hu <= LUNG_HU_MAX, hu <= TISSUE_HU_MAX],
        [0.0, _LUNG["attenuation_db_cm_MHz"], _TISSUE["attenuation_db_cm_MHz"]],
        default=0.0,
    )
    y = np.select(
        [hu <= AIR_HU_MAX, hu <= LUNG_HU_MAX, hu <= TISSUE_HU_MAX],
        [1.0, _LUNG["attenuation_power_y"], _TISSUE["attenuation_power_y"]],
        default=1.0,
    )
    return alpha0, y


def hu_to_acoustic(hu):
    """Full voxel-wise map. Returns AcousticProperties of arrays shaped like `hu`."""
    alpha0, y = hu_to_attenuation(hu)
    return AcousticProperties(
        density=hu_to_density(hu),
        sound_speed=hu_to_sound_speed(hu),
        alpha0_db_cm_MHz=alpha0,
        alpha_power_y=y,
    )
