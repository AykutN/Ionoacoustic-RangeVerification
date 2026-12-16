"""Anatomy-aware acoustic maps and sound-speed scenarios for the RIDER case."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import yaml

from src.maps.hu_to_acoustic import BONE_HU_FULL, LUNG_HU_MAX, TISSUE_HU_MAX, hu_to_density


_ROOT = Path(__file__).resolve().parents[2]
_SCENARIO_PATH = _ROOT / "config" / "rider_acoustic_scenarios.yaml"
_EVIDENCE_PATH = _ROOT / "config" / "acoustic_evidence.yaml"

COUPLING, FREE_AIR, LUNG_PARENCHYMA, SOFT_TISSUE, BONE_TRABECULAR, BONE_CORTICAL = range(6)
MATERIAL_NAMES = {
    COUPLING: "external_coupling",
    FREE_AIR: "internal_free_air",
    LUNG_PARENCHYMA: "lung_parenchyma",
    SOFT_TISSUE: "soft_tissue",
    BONE_TRABECULAR: "bone_trabecular_or_partial_volume",
    BONE_CORTICAL: "bone_cortical",
}

SIMULATION_CONSTRUCT, STANDARD_CONSTANT, LITERATURE_PROXY, PROVISIONAL = range(4)
PROVENANCE_NAMES = {
    SIMULATION_CONSTRUCT: "simulation_construct",
    STANDARD_CONSTANT: "standard_physical_constant",
    LITERATURE_PROXY: "literature_proxy",
    PROVISIONAL: "provisional_unverified",
}


@dataclass
class RiderAcousticMaps:
    sound_speed: np.ndarray
    density: np.ndarray
    material_labels: np.ndarray
    provenance_codes: np.ndarray
    scenario_id: str
    config_hash: str


@dataclass
class RiderAttenuationMap:
    alpha_coeff: np.ndarray
    alpha_power: float
    alpha_mode: str | None
    material_labels: np.ndarray
    config_hash: str


def load_scenario_config(path: str | Path = _SCENARIO_PATH) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    if config.get("schema_version") != 1 or not config.get("scenarios"):
        raise ValueError("invalid RIDER acoustic scenario configuration")
    return config


def scenario_config_hash(config: dict, scenario_id: str) -> str:
    if scenario_id not in config["scenarios"]:
        raise KeyError(f"unknown RIDER acoustic scenario {scenario_id!r}")
    payload = {
        "schema_version": config["schema_version"],
        "bone_model": config["bone_model"],
        "lung_model": config["lung_model"],
        "scenario_id": scenario_id,
        "scenario": config["scenarios"][scenario_id],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def attenuation_config_hash(config: dict) -> str:
    payload = {
        "schema_version": config["schema_version"],
        "attenuation_model": config["attenuation_model"],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def rider_material_labels(hu, body_mask, lung_mask, bone_mask=None) -> np.ndarray:
    """Classify RIDER voxels with anatomical masks taking precedence over HU."""
    hu = np.asarray(hu, dtype=float)
    body = np.asarray(body_mask, dtype=bool)
    lung = np.asarray(lung_mask, dtype=bool)
    if not (hu.shape == body.shape == lung.shape):
        raise ValueError("hu, body_mask and lung_mask must share the same shape")
    if bone_mask is None:
        bone = body & (hu > TISSUE_HU_MAX)
    else:
        bone = np.asarray(bone_mask, dtype=bool)
        if bone.shape != hu.shape:
            raise ValueError("bone_mask must share the CT shape")
        bone &= body

    labels = np.full(hu.shape, COUPLING, dtype=np.uint8)
    labels[body] = SOFT_TISSUE
    labels[body & (hu <= LUNG_HU_MAX) & ~lung] = FREE_AIR
    labels[body & lung] = LUNG_PARENCHYMA
    labels[bone & (hu < BONE_HU_FULL)] = BONE_TRABECULAR
    labels[bone & (hu >= BONE_HU_FULL)] = BONE_CORTICAL
    return labels


def _pichardo_bone_speed(density, config, reference_speed_m_s) -> np.ndarray:
    evidence = yaml.safe_load(_EVIDENCE_PATH.read_text())
    table = evidence["bone_cortical_soundspeed"]["table9_c_vs_density_m_s"]["270kHz"]
    table_rho = np.array(sorted(float(v) for v in table), dtype=float)
    table_c = np.array([float(table[int(v)]) for v in table_rho], dtype=float)
    lo, hi = config["bone_model"]["measured_density_support_kg_m3"]
    base = np.interp(np.clip(density, lo, hi), table_rho, table_c)
    reference = float(config["bone_model"]["reference_table_speed_m_s"])
    return base * (float(reference_speed_m_s) / reference)


def _interpolate_lung_branch(density, branch: dict) -> np.ndarray:
    rho = np.asarray(branch["density_kg_m3"], dtype=float)
    speed = np.asarray(branch["sound_speed_m_s"], dtype=float)
    return np.interp(np.clip(density, rho.min(), rho.max()), rho, speed)


def _lung_speed(density, config, branch_name: str) -> np.ndarray:
    lung = config["lung_model"]
    low = _interpolate_lung_branch(density, lung["low"])
    high = _interpolate_lung_branch(density, lung["high"])
    if branch_name == "low":
        return low
    if branch_name == "high":
        return high
    if branch_name == "midpoint":
        return 0.5 * (low + high)
    raise ValueError(f"unknown lung branch {branch_name!r}")


def provenance_codes_for_labels(labels) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.uint8)
    provenance = np.full(labels.shape, PROVISIONAL, dtype=np.uint8)
    provenance[labels == COUPLING] = SIMULATION_CONSTRUCT
    provenance[labels == FREE_AIR] = STANDARD_CONSTANT
    proxy = (labels == LUNG_PARENCHYMA) | (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    provenance[proxy] = LITERATURE_PROXY
    return provenance


def build_rider_acoustic_maps(hu, body_mask, lung_mask, bone_mask=None, *,
                              scenario_id="nominal", config=None) -> RiderAcousticMaps:
    """Build physical maps without applying any solver-specific density floor."""
    config = load_scenario_config() if config is None else config
    if scenario_id not in config["scenarios"]:
        raise KeyError(f"unknown RIDER acoustic scenario {scenario_id!r}")
    scenario = config["scenarios"][scenario_id]
    hu = np.asarray(hu, dtype=float)
    labels = rider_material_labels(hu, body_mask, lung_mask, bone_mask)

    density = hu_to_density(hu).astype(np.float32)
    density[labels == COUPLING] = 1000.0
    density[labels == FREE_AIR] = 1.14

    sound_speed = np.full(hu.shape, 1540.0, dtype=np.float32)
    sound_speed[labels == COUPLING] = 1500.0
    sound_speed[labels == FREE_AIR] = 353.0
    lung = labels == LUNG_PARENCHYMA
    sound_speed[lung] = _lung_speed(
        density[lung], config, scenario["lung_branch"]
    ).astype(np.float32)
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    sound_speed[bone] = _pichardo_bone_speed(
        density[bone], config, scenario["bone_reference_speed_m_s"]
    ).astype(np.float32)

    provenance = provenance_codes_for_labels(labels)
    return RiderAcousticMaps(
        sound_speed=sound_speed,
        density=density,
        material_labels=labels,
        provenance_codes=provenance,
        scenario_id=scenario_id,
        config_hash=scenario_config_hash(config, scenario_id),
    )


def build_rider_attenuation_map(density, material_labels, *,
                                config=None) -> RiderAttenuationMap:
    """Build the fixed absorption map for the attenuation-only RIDER ablation."""
    config = load_scenario_config() if config is None else config
    model = config["attenuation_model"]
    density = np.asarray(density, dtype=float)
    labels = np.asarray(material_labels, dtype=np.uint8)
    if density.shape != labels.shape:
        raise ValueError("density and material_labels must share the same shape")

    alpha = np.zeros(density.shape, dtype=np.float32)
    soft = labels == SOFT_TISSUE
    alpha[soft] = float(
        model["materials"]["soft_tissue"]["alpha_coeff_db_cm_mhz_y"]
    )

    evidence = yaml.safe_load(_EVIDENCE_PATH.read_text())
    lung_table = evidence["lung_attenuation"][
        "table1_amplitude_attenuation_np_cm"
    ]
    lung_rho = np.array(sorted(float(value) for value in lung_table), dtype=float)
    lung_np_cm = np.array(
        [float(lung_table[int(value)]["1MHz"]) for value in lung_rho],
        dtype=float,
    )
    lung = labels == LUNG_PARENCHYMA
    alpha[lung] = np.interp(
        np.clip(density[lung], lung_rho.min(), lung_rho.max()),
        lung_rho,
        lung_np_cm * (20.0 * np.log10(np.e)),
    ).astype(np.float32)

    bone_table = evidence["bone_cortical_attenuation"][
        "table10_alpha_vs_density_np_m"
    ]["270kHz"]
    bone_rho = np.array(sorted(float(value) for value in bone_table), dtype=float)
    bone_np_m = np.array(
        [float(bone_table[int(value)]) for value in bone_rho], dtype=float
    )
    bone_config = model["materials"]["bone"]
    lo, hi = bone_config["measured_density_support_kg_m3"]
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    bone_anchor_db_cm = np.interp(
        np.clip(density[bone], float(lo), float(hi)),
        bone_rho,
        bone_np_m * (20.0 * np.log10(np.e)) / 100.0,
    )
    anchor_mhz = float(bone_config["measured_frequency_mhz"])
    alpha[bone] = (
        bone_anchor_db_cm / anchor_mhz ** float(model["alpha_power_y"])
    ).astype(np.float32)

    if not np.isfinite(alpha).all() or np.any(alpha < 0):
        raise ValueError("attenuation map must be finite and non-negative")
    return RiderAttenuationMap(
        alpha_coeff=alpha,
        alpha_power=float(model["alpha_power_y"]),
        alpha_mode=model.get("alpha_mode"),
        material_labels=labels.copy(),
        config_hash=attenuation_config_hash(config),
    )


def regularize_density_for_solver(density, minimum_kg_m3=100.0):
    """Return a solver copy and mask; the physical map remains unchanged."""
    density = np.asarray(density, dtype=float)
    changed = density < float(minimum_kg_m3)
    return np.maximum(density, float(minimum_kg_m3)), changed


def material_statistics(bundle: RiderAcousticMaps) -> dict:
    result = {}
    for code, name in MATERIAL_NAMES.items():
        mask = bundle.material_labels == code
        if not mask.any():
            continue
        result[name] = {
            "n_voxels": int(mask.sum()),
            "sound_speed_min_m_s": float(bundle.sound_speed[mask].min()),
            "sound_speed_max_m_s": float(bundle.sound_speed[mask].max()),
            "density_min_kg_m3": float(bundle.density[mask].min()),
            "density_max_kg_m3": float(bundle.density[mask].max()),
            "provenance": PROVENANCE_NAMES[int(bundle.provenance_codes[mask][0])],
        }
    return result
