"""RIDER acoustic map builder with the lung / FREE_AIR threshold mismatch fixed (2D slice).

Copy of src/maps/rider_acoustic.build_rider_acoustic_maps; src/ is unchanged. In src the lung
mask (src/data/rider_loader.lung_mask) takes body voxels with HU < -400 in connected components
> 20000 voxels, while FREE_AIR takes every other body voxel with HU <= LUNG_HU_MAX (-250). So
-400 <= HU <= -250 voxels, and HU < -400 voxels in small components, became internal gas
(1.14 kg/m3, 353 m/s).

Fixed labelling of body voxels that are not bone, not in the lung mask and have HU <= -250:
- HU <= AIR_HU_MAX (-900): FREE_AIR (real internal gas), unchanged.
- within SKIN_EDGE_MM of the body boundary: skin/air partial volume -> SOFT_TISSUE with the
  nominal soft-tissue density and speed (config/physical_constants.yaml soft_tissue), not
  HU-derived density.
- otherwise: LUNG_PARENCHYMA (lung branch, density from HU).
Lung-mask voxels, bone and every other voxel keep the src rules.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

from src.maps.hu_to_acoustic import AIR_HU_MAX, hu_to_density
from src.maps.rider_acoustic import (
    COUPLING, FREE_AIR, LUNG_PARENCHYMA, SOFT_TISSUE, BONE_TRABECULAR, BONE_CORTICAL,
    RiderAcousticMaps, _lung_speed, _pichardo_bone_speed, load_scenario_config,
    provenance_codes_for_labels, rider_material_labels, scenario_config_hash,
)

REPO = Path(__file__).resolve().parents[1]
SOFT = yaml.safe_load((REPO / "config/physical_constants.yaml").read_text())["soft_tissue"]
SKIN_EDGE_MM = 1.5


def fixed_labels(hu, body_mask, lung_mask, dx_mm):
    """src labels with the FREE_AIR band split into gas / skin edge / lung. Returns (labels, skin_edge)."""
    hu = np.asarray(hu, dtype=float)
    body = np.asarray(body_mask, dtype=bool)
    labels = rider_material_labels(hu, body, lung_mask)
    band = labels == FREE_AIR
    edge = band & (distance_transform_edt(body) * dx_mm <= SKIN_EDGE_MM) & (hu > AIR_HU_MAX)
    lung_band = band & ~edge & (hu > AIR_HU_MAX)
    labels = labels.copy()
    labels[edge] = SOFT_TISSUE
    labels[lung_band] = LUNG_PARENCHYMA
    return labels, edge


def build_rider_acoustic_maps_fixed(hu, body_mask, lung_mask, dx_mm, *, scenario_id="nominal", config=None):
    config = load_scenario_config() if config is None else config
    scenario = config["scenarios"][scenario_id]
    hu = np.asarray(hu, dtype=float)
    labels, edge = fixed_labels(hu, body_mask, lung_mask, dx_mm)

    density = hu_to_density(hu).astype(np.float32)
    density[labels == COUPLING] = 1000.0
    density[labels == FREE_AIR] = 1.14
    density[edge] = float(SOFT["density_kg_m3"])

    sound_speed = np.full(hu.shape, 1540.0, dtype=np.float32)
    sound_speed[labels == COUPLING] = 1500.0
    sound_speed[labels == FREE_AIR] = 353.0
    sound_speed[edge] = float(SOFT["sound_speed_m_s"])
    lung = labels == LUNG_PARENCHYMA
    sound_speed[lung] = _lung_speed(density[lung], config, scenario["lung_branch"]).astype(np.float32)
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    sound_speed[bone] = _pichardo_bone_speed(
        density[bone], config, scenario["bone_reference_speed_m_s"]).astype(np.float32)

    maps = RiderAcousticMaps(sound_speed=sound_speed, density=density, material_labels=labels,
                             provenance_codes=provenance_codes_for_labels(labels), scenario_id=scenario_id,
                             config_hash=scenario_config_hash(config, scenario_id))
    return maps, edge
