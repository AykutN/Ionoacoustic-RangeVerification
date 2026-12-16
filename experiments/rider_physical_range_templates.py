"""Build and validate physical RIDER range templates from independent TOPAS energies."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import experiments.rider_joint_competing_nuisances as joint_model
import experiments.rider_joint_competing_nuisances_attenuation as attenuated_model
from experiments.rider_path_composition_unblocked import PML
from src.data.rider_loader import (
    RiderCase,
    body_mask,
    compute_crop,
    load_ct_volume,
    load_tumor_mask,
    lung_mask,
)
from src.maps.rider_acoustic import build_rider_acoustic_maps
from src.metric.rider_path_composition import (
    estimate_continuous_joint_two_nuisances,
    estimate_continuous_range,
    interpolate_joint_waveform_two_nuisances,
    interpolate_range_waveform,
    summarize_range_error_samples,
    waveform_fisher_crb_multi,
)
from src.pipeline.rider_baseline import build_p0, resample_to_isotropic
from src.pipeline.rider_uncertainty import run_kwave_forward_3d


CONFIG_PATH = REPO / "config" / "rider_physical_range.yaml"
DEFAULT_ROOT = REPO / "scratchpad" / "rider_physical_range_v1"
HU_TABLE = Path("/Applications/TOPAS/OpenTOPAS-install/examples/Patient/HUtoMaterialSchneider.txt")
DEFAULT_TOPAS = "/Users/y.aykut/shellScripts/topas"


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _hash_file(path, block_size=1024 * 1024):
    digest = sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _load_config(path=CONFIG_PATH):
    config = yaml.safe_load(Path(path).read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported physical-range configuration")
    return config


def _all_cases(config):
    return [
        *(dict(case, role="template") for case in config["templates"]),
        *(dict(case, role="truth") for case in config["truth"]),
    ]


def _topas_control(config, case):
    topas = config["topas"]
    return f'''includeFile = HUtoMaterialSchneider.txt
d:Ge/GantryAngle = 90.0 deg
d:Ge/CouchAngle = 0.0 deg
s:Ge/World/Material = "G4_AIR"
d:Ge/World/HLX = 0.6 m
d:Ge/World/HLY = 0.6 m
d:Ge/World/HLZ = 0.6 m
b:Ge/World/Invisible = "TRUE"
s:Ge/IEC_G/Parent = "World"
s:Ge/IEC_G/Type = "Group"
d:Ge/IEC_G/RotY = Ge/GantryAngle deg
s:Ge/IEC_S/Parent = "World"
s:Ge/IEC_S/Type = "Group"
d:Ge/IEC_S/RotZ = Ge/CouchAngle deg
s:Ge/DICOM_to_IEC/Parent = "IEC_S"
s:Ge/DICOM_to_IEC/Type = "Group"
s:Ge/Patient/Parent = "DICOM_to_IEC"
s:Ge/Patient/Material = "G4_AIR"
s:Ge/Patient/Type = "TsDicomPatient"
s:Ge/Patient/DicomDirectory = "rider_standard_1p25"
d:Ge/Patient/TransX = 76.3 mm
d:Ge/Patient/TransY = -1.7 mm
d:Ge/Patient/TransZ = 2.5 mm
s:Ge/BeamPosition/Parent = "IEC_G"
d:Ge/BeamPosition/TransZ = 30. cm
s:Sc/Dose/Quantity = "DoseToMedium"
s:Sc/Dose/Component = "Patient"
s:Sc/Dose/IfOutputFileAlreadyExists = "Overwrite"
s:Sc/Dose/OutputType = "binary"
s:Sc/Dose/OutputFile = "dose"
s:So/Beam/Type = "Beam"
s:So/Beam/Component = "BeamPosition"
s:So/Beam/BeamParticle = "proton"
d:So/Beam/BeamEnergy = {float(case['energy_mev']):.2f} MeV
u:So/Beam/BeamEnergySpread = {float(topas['energy_spread']):g}
s:So/Beam/BeamPositionDistribution = "Flat"
s:So/Beam/BeamPositionCutoffShape = "Ellipse"
d:So/Beam/BeamPositionCutoffX = {float(topas['beam_cutoff_cm']):g} cm
d:So/Beam/BeamPositionCutoffY = {float(topas['beam_cutoff_cm']):g} cm
s:So/Beam/BeamAngularDistribution = "None"
i:So/Beam/NumberOfHistoriesInRun = {int(config['histories_per_case'])}
i:Ts/Seed = {int(case['seed'])}
i:Ts/NumberOfThreads = {int(topas['threads'])}
i:Ts/ShowHistoryCountAtInterval = 100000
b:Ts/PauseBeforeQuit = "False"
'''


def prepare(config, root):
    case_loader = RiderCase.load()
    dicom = case_loader.primary_ct_dir()
    if not HU_TABLE.exists() or not dicom.exists():
        raise FileNotFoundError("TOPAS material table or RIDER DICOM directory is missing")
    for case in _all_cases(config):
        directory = root / "cases" / case["id"]
        directory.mkdir(parents=True, exist_ok=True)
        links = {
            directory / "HUtoMaterialSchneider.txt": HU_TABLE,
            directory / "rider_standard_1p25": dicom,
        }
        for destination, source in links.items():
            if destination.exists() or destination.is_symlink():
                continue
            destination.symlink_to(source, target_is_directory=source.is_dir())
        (directory / "control.txt").write_text(_topas_control(config, case))
    print(f"Prepared {len(_all_cases(config))} independent TOPAS cases under {root}")


def run_topas(config, root):
    command = os.environ.get("TOPAS_EXECUTABLE", DEFAULT_TOPAS)
    for case in _all_cases(config):
        directory = root / "cases" / case["id"]
        dose = directory / "dose.bin"
        if dose.exists() and (directory / "dose.binheader").exists():
            print(f"TOPAS cached: {case['id']}", flush=True)
            continue
        started = time.monotonic()
        print(
            f"TOPAS {case['role']} {case['energy_mev']:.2f} MeV "
            f"seed={case['seed']}",
            flush=True,
        )
        result = subprocess.run(
            [command, "control.txt"], cwd=directory, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        (directory / "topas.log").write_text(result.stdout)
        if result.returncode or not dose.exists():
            raise RuntimeError(
                f"TOPAS failed for {case['id']} with code {result.returncode}"
            )
        _write_json(directory / "topas_runtime.json", {
            "runtime_s": time.monotonic() - started,
            "returncode": result.returncode,
        })
        print(f"Finished {case['id']} in {(time.monotonic() - started):.1f}s", flush=True)


def _parabolic_peak(profile):
    profile = np.asarray(profile, dtype=float)
    index = int(np.argmax(profile))
    offset = 0.0
    if 0 < index < len(profile) - 1:
        left, center, right = profile[index - 1:index + 2]
        denominator = left - 2.0 * center + right
        if denominator != 0:
            offset = float(np.clip(0.5 * (left - right) / denominator, -1.0, 1.0))
    return index + offset


def _fwhm(profile, spacing_mm):
    profile = np.asarray(profile, dtype=float)
    support = np.flatnonzero(profile >= 0.5 * profile.max())
    return float((support[-1] - support[0] + 1) * spacing_mm) if len(support) else np.nan


def _dose_metrics(dose, ct, tumor, half_window):
    zz, yy, xx = np.where(tumor)
    kc, jc = int(round(zz.mean())), int(round(yy.mean()))
    idd = np.asarray(dose[
        kc - half_window:kc + half_window + 1,
        jc - half_window:jc + half_window + 1,
        :,
    ]).sum(axis=(0, 1))
    peak = _parabolic_peak(idd)
    peak_index = int(round(peak))
    sx = float(ct.spacing_xyz_mm[0])
    x = float(ct.origin_xyz_mm[0]) + np.arange(len(idd)) * sx
    plateau_start = max(0, peak_index - int(round(45.0 / sx)))
    plateau_stop = max(plateau_start + 1, peak_index - int(round(20.0 / sx)))
    entrance = float(np.mean(idd[plateau_start:plateau_stop]))
    distal = np.flatnonzero(idd[peak_index:] < 0.8 * idd[peak_index])
    distal_index = peak_index + int(distal[0]) if len(distal) else peak_index
    return {
        "bragg_index": peak,
        "bragg_x_mm": float(ct.origin_xyz_mm[0] + peak * sx),
        "longitudinal_fwhm_mm": _fwhm(idd, sx),
        "distal_80_x_mm": float(x[distal_index]),
        "entrance_to_peak_ratio": entrance / max(float(idd.max()), 1e-30),
        "peak_value": float(idd.max()),
        "x_mm": x,
        "integrated_depth_dose": idd,
    }


def build_sources(config, root):
    case = RiderCase.load()
    ct = load_ct_volume(case.primary_ct_dir())
    tumor = load_tumor_mask(
        case.tumor_seg_dir(), ct,
        expect_ct_uid=case.cfg["tumor_seg"]["references_ct_uid"],
    )
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    crop = compute_crop(case, ct, tumor, body)
    kz, jy, ix = crop.idx
    nominal = build_rider_acoustic_maps(
        ct.hu[kz, jy, ix], body[kz, jy, ix], lung[kz, jy, ix],
        scenario_id="nominal",
    )
    spacing_zyx = (
        ct.spacing_xyz_mm[2], ct.spacing_xyz_mm[1], ct.spacing_xyz_mm[0]
    )
    half_window = int(config["analysis"]["transverse_half_window_voxels"])
    dx_mm = float(config["analysis"]["acoustic_dx_mm"])
    rows = []
    for case_config in _all_cases(config):
        directory = root / "cases" / case_config["id"]
        dose = np.memmap(
            directory / "dose.bin", dtype=np.float64, mode="r", shape=ct.hu.shape
        )
        metrics = _dose_metrics(dose, ct, tumor, half_window)
        dose_crop = np.asarray(dose[kz, jy, ix]).copy()
        p0_native = build_p0(
            dose_crop, nominal.density, body[kz, jy, ix], gamma=0.20
        )
        p0_iso = resample_to_isotropic(
            p0_native, spacing_zyx, dx_mm, order=1
        ).astype(np.float32)
        np.savez_compressed(
            directory / "source.npz",
            p0=p0_iso,
            x_mm=metrics.pop("x_mm"),
            integrated_depth_dose=metrics.pop("integrated_depth_dose"),
            energy_mev=float(case_config["energy_mev"]),
            seed=int(case_config["seed"]),
        )
        rows.append({
            "id": case_config["id"],
            "role": case_config["role"],
            "energy_mev": float(case_config["energy_mev"]),
            "seed": int(case_config["seed"]),
            **metrics,
        })
        _write_json(directory / "source_metrics.json", rows[-1])
        print(
            f"Source {case_config['id']}: Bragg x={metrics['bragg_x_mm']:.3f} mm, "
            f"FWHM={metrics['longitudinal_fwhm_mm']:.3f} mm",
            flush=True,
        )
    nominal_energy = float(config["nominal_energy_mev"])
    nominal_x = next(
        row["bragg_x_mm"] for row in rows
        if row["role"] == "template" and row["energy_mev"] == nominal_energy
    )
    for row in rows:
        row["range_shift_mm"] = row["bragg_x_mm"] - nominal_x
        _write_json(root / "cases" / row["id"] / "source_metrics.json", row)
    _write_json(root / "source_summary.json", {"cases": rows})
    legacy_dose_path = (
        REPO / "scratchpad" / "rider_maincase" / "baseline_527944e" / "final_dose.bin"
    )
    if legacy_dose_path.exists():
        legacy_dose = np.memmap(
            legacy_dose_path, dtype=np.float64, mode="r", shape=ct.hu.shape
        )
        legacy = _dose_metrics(legacy_dose, ct, tumor, half_window)
        np.savez_compressed(
            root / "legacy_89p25_replication_profile.npz",
            x_mm=legacy.pop("x_mm"),
            integrated_depth_dose=legacy.pop("integrated_depth_dose"),
        )
        _write_json(root / "legacy_89p25_replication_metrics.json", legacy)
    _source_shape_audit(config, root, rows)
    return rows


def _source_shape_audit(config, root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    templates = [row for row in rows if row["role"] == "template"]
    nominal = next(
        row for row in templates
        if row["energy_mev"] == float(config["nominal_energy_mev"])
    )
    nominal_data = np.load(root / "cases" / nominal["id"] / "source.npz")
    x = nominal_data["x_mm"]
    reference = nominal_data["integrated_depth_dose"].astype(float)
    reference /= reference.max()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for row in templates:
        saved = np.load(root / "cases" / row["id"] / "source.npz")
        profile = saved["integrated_depth_dose"].astype(float)
        profile /= profile.max()
        aligned = np.interp(x + row["range_shift_mm"], x, profile)
        row["aligned_profile_relative_residual"] = float(
            np.linalg.norm(aligned - reference) / np.linalg.norm(reference)
        )
        row["aligned_profile_correlation"] = float(np.corrcoef(aligned, reference)[0, 1])
        axes[0].plot(x, profile, label=f"{row['energy_mev']:.2f} MeV")
        axes[1].plot(x, aligned, label=f"{row['energy_mev']:.2f} MeV")
        _write_json(root / "cases" / row["id"] / "source_metrics.json", row)
    axes[0].set_title("Independent TOPAS depth-dose profiles")
    axes[1].set_title("Profiles aligned by measured Bragg position")
    for axis in axes:
        axis.set_xlabel("LPS x (mm)")
        axis.set_ylabel("normalized integrated dose")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "physical_source_shape_audit.png", dpi=160)
    plt.close(fig)
    residuals = [row["aligned_profile_relative_residual"] for row in templates]
    replication = None
    replication_path = root / "legacy_89p25_replication_profile.npz"
    if replication_path.exists():
        saved = np.load(replication_path)
        profile = saved["integrated_depth_dose"].astype(float)
        profile /= profile.max()
        metrics = json.loads(
            (root / "legacy_89p25_replication_metrics.json").read_text()
        )
        shift = metrics["bragg_x_mm"] - nominal["bragg_x_mm"]
        aligned = np.interp(x + shift, saved["x_mm"], profile)
        replication = {
            "relative_residual": float(
                np.linalg.norm(aligned - reference) / np.linalg.norm(reference)
            ),
            "correlation": float(np.corrcoef(aligned, reference)[0, 1]),
            "bragg_position_difference_mm": shift,
        }
    audit = {
        "templates": templates,
        "pure_translation_warning": bool(max(residuals) < 1e-3),
        "warning_threshold_relative_residual": 1e-3,
        "same_energy_monte_carlo_replication": replication,
        "minimum_cross_energy_to_replication_residual_ratio": (
            float(min(residuals[0:2] + residuals[3:]) / replication["relative_residual"])
            if replication is not None else None
        ),
    }
    _write_json(root / "source_shape_audit.json", audit)
    _write_json(root / "source_summary.json", {"cases": rows})


def _load_model_context():
    context, support_audit = attenuated_model._load_context()
    attenuation = attenuated_model._attenuation_bundle(context)
    return context, attenuation, support_audit


def _run_physical_forward(context, attenuation, source):
    return run_kwave_forward_3d(
        context["maps"]["nominal"], context["density"], source,
        context["sensors"], joint_model.DX_M, pml=PML,
        cfl=attenuated_model.ATTENUATION_CFL,
        c_reference=context["c_reference"], t_end_s=context["t_end_s"],
        attenuation=attenuation.alpha_coeff,
        attenuation_power=attenuation.alpha_power,
        attenuation_mode=attenuation.alpha_mode,
    )


def run_nominal_forwards(config, root):
    context, attenuation, _ = _load_model_context()
    for case in _all_cases(config):
        directory = root / "cases" / case["id"]
        destination = directory / "nominal_trace.npz"
        if destination.exists():
            print(f"Nominal trace cached: {case['id']}", flush=True)
            continue
        source = np.load(directory / "source.npz")["p0"]
        if source.shape != context["p0"].shape:
            raise ValueError("physical source does not match the verified acoustic grid")
        forward = _run_physical_forward(context, attenuation, source)
        np.savez_compressed(
            destination, traces=forward.traces.astype(np.float32), dt=forward.dt,
            sensors=context["sensors"], runtime_s=forward.runtime_s,
        )
        print(f"Nominal forward {case['id']}: {forward.runtime_s:.1f}s", flush=True)


def _physical_library(config, root):
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    templates = sorted(
        (row for row in rows if row["role"] == "template"),
        key=lambda row: row["range_shift_mm"],
    )
    traces = np.stack([
        np.load(root / "cases" / row["id"] / "nominal_trace.npz")["traces"]
        for row in templates
    ])
    dt = float(np.load(
        root / "cases" / templates[0]["id"] / "nominal_trace.npz"
    )["dt"])
    return templates, np.array([row["range_shift_mm"] for row in templates]), traces, dt


def _bootstrap_variance_ratio(estimates, predicted_variance, repetitions, rng):
    estimates = np.asarray(estimates, dtype=float)
    ratios = np.empty(int(repetitions), dtype=float)
    for index in range(len(ratios)):
        sample = rng.choice(estimates, size=len(estimates), replace=True)
        ratios[index] = np.var(sample, ddof=1) / predicted_variance
    return np.quantile(ratios, [0.025, 0.975])


def validate_range(config, root):
    templates, ranges, library, dt = _physical_library(config, root)
    rows = json.loads((root / "source_summary.json").read_text())["cases"]
    truths = [row for row in rows if row["role"] == "truth"]
    analysis = config["analysis"]
    rng = np.random.default_rng(int(analysis["random_seed"]))
    output = []
    for truth in truths:
        observed = np.load(root / "cases" / truth["id"] / "nominal_trace.npz")["traces"]
        estimate = estimate_continuous_range(
            observed, library, ranges, initial_range_mm=0.0
        )
        truth_range = float(truth["range_shift_mm"])
        row = {
            "truth_id": truth["id"],
            "truth_energy_mev": truth["energy_mev"],
            "truth_range_shift_mm": truth_range,
            "estimated_range_shift_mm": estimate["range_shift_mm"],
            "range_error_mm": estimate["range_shift_mm"] - truth_range,
            "template_residual_rms": estimate["residual_rms"],
            "monte_carlo": [],
        }
        _, derivative = interpolate_range_waveform(library, ranges, truth_range)
        derivative_power = float(np.sum(derivative ** 2))
        signal_rms = float(np.sqrt(np.mean(observed ** 2)))
        for snr_db in analysis["snr_db"]:
            noise_std = signal_rms / 10.0 ** (float(snr_db) / 20.0)
            estimates = []
            for _ in range(int(analysis["monte_carlo_repetitions"])):
                noisy = observed + rng.normal(0.0, noise_std, observed.shape)
                estimates.append(estimate_continuous_range(
                    noisy, library, ranges, initial_range_mm=0.0
                )["range_shift_mm"])
            empirical = float(np.var(estimates, ddof=1))
            bias = float(np.mean(estimates) - truth_range)
            std = float(np.sqrt(empirical))
            predicted = noise_std ** 2 / derivative_power
            interval = _bootstrap_variance_ratio(
                estimates, predicted, analysis["bootstrap_repetitions"], rng
            )
            row["monte_carlo"].append({
                "snr_db": float(snr_db),
                "repetitions": int(analysis["monte_carlo_repetitions"]),
                "bias_mm": bias,
                "std_mm": std,
                "absolute_bias_to_std_ratio": abs(bias) / max(std, 1e-30),
                "empirical_variance_mm2": empirical,
                "physical_crb_variance_mm2": predicted,
                "empirical_to_crb_ratio": empirical / predicted,
                "bootstrap_95_ci_ratio": interval,
            })
        output.append(row)
    result = {
        "range_axis": "measured TOPAS Bragg displacement relative to 89.25 MeV",
        "template_energies_mev": [row["energy_mev"] for row in templates],
        "template_range_coordinates_mm": ranges,
        "truths": output,
        "synthetic_shift_used": False,
        "crb_scope": "variance only; interpolation bias is reported separately",
        "estimator_optimality_claimed": False,
        "dt_s": dt,
    }
    _write_json(root / "physical_range_validation.json", result)
    return result


def _joint_trace_path(root, case_id, bone_speed, lung_speed):
    token = lambda value: f"{float(value):g}".replace(".", "p")
    return root / "joint_traces" / (
        f"{case_id}_bone_{token(bone_speed)}_lung_{token(lung_speed)}.npz"
    )


def _ensure_joint_trace(root, context, attenuation, case_id, bone_speed, lung_speed):
    destination = _joint_trace_path(root, case_id, bone_speed, lung_speed)
    if not destination.exists():
        nominal_lung = joint_model._nominal_lung_speed(context)
        nominal_trace = root / "cases" / case_id / "nominal_trace.npz"
        if (
            float(bone_speed) == 2400.0
            and float(lung_speed) == nominal_lung
            and nominal_trace.exists()
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(nominal_trace, destination)
            saved = np.load(destination)
            return saved["traces"], float(saved["dt"])
        source = np.load(root / "cases" / case_id / "source.npz")["p0"]
        sound_speed = joint_model._joint_speed_map(context, bone_speed, lung_speed)
        forward = run_kwave_forward_3d(
            sound_speed, context["density"], source, context["sensors"],
            joint_model.DX_M, pml=PML, cfl=attenuated_model.ATTENUATION_CFL,
            c_reference=context["c_reference"], t_end_s=context["t_end_s"],
            attenuation=attenuation.alpha_coeff,
            attenuation_power=attenuation.alpha_power,
            attenuation_mode=attenuation.alpha_mode,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination, traces=forward.traces.astype(np.float32), dt=forward.dt,
            sensors=context["sensors"], runtime_s=forward.runtime_s,
        )
        print(
            f"Joint forward {case_id}, bone={bone_speed:g}, lung={lung_speed:g}: "
            f"{forward.runtime_s:.1f}s",
            flush=True,
        )
    saved = np.load(destination)
    return saved["traces"], float(saved["dt"])


def _joint_surface(config, root, context, attenuation):
    templates, ranges, _, _ = _physical_library(config, root)
    joint = config["joint_representative"]
    bones = np.asarray(joint["template_bone_speeds_m_s"], dtype=float)
    lungs = np.asarray(joint["template_lung_speeds_m_s"], dtype=float)
    surface = []
    dts = []
    for bone in bones:
        bone_rows = []
        for lung in lungs:
            range_rows = []
            for template in templates:
                trace, dt = _ensure_joint_trace(
                    root, context, attenuation, template["id"], bone, lung
                )
                range_rows.append(trace)
                dts.append(dt)
            bone_rows.append(np.stack(range_rows))
        surface.append(np.stack(bone_rows))
    if not np.allclose(dts, dts[0], rtol=0.0, atol=1e-15):
        raise RuntimeError("physical joint traces do not share one time grid")
    return np.stack(surface), ranges, bones, lungs, float(dts[0])


def _load_cached_joint_surface(config, root):
    templates, ranges, _, _ = _physical_library(config, root)
    joint = config["joint_representative"]
    bones = np.asarray(joint["template_bone_speeds_m_s"], dtype=float)
    lungs = np.asarray(joint["template_lung_speeds_m_s"], dtype=float)
    paths = [
        _joint_trace_path(root, template["id"], bone, lung)
        for bone in bones
        for lung in lungs
        for template in templates
    ]
    if not all(path.exists() for path in paths):
        return None
    surface = []
    dts = []
    for bone in bones:
        bone_rows = []
        for lung in lungs:
            range_rows = []
            for template in templates:
                saved = np.load(
                    _joint_trace_path(root, template["id"], bone, lung)
                )
                range_rows.append(saved["traces"])
                dts.append(float(saved["dt"]))
            bone_rows.append(np.stack(range_rows))
        surface.append(np.stack(bone_rows))
    if not np.allclose(dts, dts[0], rtol=0.0, atol=1e-15):
        raise RuntimeError("cached physical joint traces do not share one time grid")
    return np.stack(surface), ranges, bones, lungs, float(dts[0])


def representative_cell(config, root):
    joint = config["joint_representative"]
    truth_case = next(
        case for case in config["truth"] if case["id"] == joint["truth_case"]
    )
    truth_rows = json.loads((root / "source_summary.json").read_text())["cases"]
    truth_metrics = next(row for row in truth_rows if row["id"] == truth_case["id"])
    true_range = float(truth_metrics["range_shift_mm"])
    true_bone = float(joint["truth_bone_speed_m_s"])
    true_lung = float(joint["truth_lung_speed_m_s"])
    truth_path = _joint_trace_path(
        root, truth_case["id"], true_bone, true_lung
    )
    cached_surface = _load_cached_joint_surface(config, root)
    if cached_surface is not None and truth_path.exists():
        surface, ranges, bones, lungs, dt = cached_surface
        saved_truth = np.load(truth_path)
        observed = saved_truth["traces"]
        observed_dt = float(saved_truth["dt"])
        previous_result = root / "representative_cell.json"
        support_audit = (
            json.loads(previous_result.read_text()).get("support_audit", {})
            if previous_result.exists()
            else {}
        )
    else:
        context, attenuation, support_audit = _load_model_context()
        surface, ranges, bones, lungs, dt = _joint_surface(
            config, root, context, attenuation
        )
        observed, observed_dt = _ensure_joint_trace(
            root, context, attenuation, truth_case["id"], true_bone, true_lung
        )
    if not np.isclose(observed_dt, dt):
        raise RuntimeError("truth and physical template time grids differ")
    _, dr, db, dl = interpolate_joint_waveform_two_nuisances(
        surface, ranges, bones, lungs, true_range, true_bone, true_lung
    )
    signal_rms = float(np.sqrt(np.mean(observed ** 2)))
    snr_db = float(joint["snr_db"])
    noise_std = signal_rms / 10.0 ** (snr_db / 20.0)
    rng = np.random.default_rng(int(config["analysis"]["random_seed"]))
    rows = []
    for placement, ids in joint["placements"].items():
        ids = np.asarray(ids, dtype=int)
        for count in (3, 4):
            sensor_ids = ids[:count]
            noiseless = estimate_continuous_joint_two_nuisances(
                observed, surface, ranges, bones, lungs,
                initial_range_mm=0.0, initial_bone=2400.0,
                initial_lung=float(lungs[1]), sensor_indices=sensor_ids,
            )
            crb = waveform_fisher_crb_multi(
                dr, np.stack([db, dl]), noise_std, dt,
                sensor_indices=sensor_ids,
            )
            errors = []
            for _ in range(int(joint["monte_carlo_repetitions"])):
                noisy = observed.copy()
                noisy[sensor_ids] += rng.normal(
                    0.0, noise_std, noisy[sensor_ids].shape
                )
                estimate = estimate_continuous_joint_two_nuisances(
                    noisy, surface, ranges, bones, lungs,
                    initial_range_mm=0.0, initial_bone=2400.0,
                    initial_lung=float(lungs[1]), sensor_indices=sensor_ids,
                )
                errors.append(estimate["range_shift_mm"] - true_range)
            summary = summarize_range_error_samples(
                errors, config["analysis"]["clinical_tolerance_mm"]
            )
            empirical_variance = float(np.var(errors, ddof=1))
            rows.append({
                "placement": placement,
                "sensor_count": count,
                "sensor_ids": sensor_ids,
                "truth_range_shift_mm": true_range,
                "noiseless_range_error_mm": noiseless["range_shift_mm"] - true_range,
                "noiseless_bone_error_m_s": noiseless["bone_speed_m_s"] - true_bone,
                "noiseless_lung_error_m_s": noiseless["lung_speed_m_s"] - true_lung,
                **summary,
                "absolute_bias_to_std_ratio": (
                    abs(summary["bias_mm"]) / max(summary["std_mm"], 1e-30)
                ),
                "empirical_variance_mm2": empirical_variance,
                "physical_joint_crb_variance_mm2": crb["marginal_variance_mm2"],
                "empirical_to_crb_ratio": float(
                    empirical_variance / crb["marginal_variance_mm2"]
                ),
                "marginalization_cost": crb["marginalization_cost_ratio"],
                "rank": crb["rank"],
                "clinical_pass": bool(summary["clinical_pass_probability"] >= 0.95),
            })
    clustered = {
        row["sensor_count"]: row for row in rows if row["placement"] == "clustered"
    }
    diverse = {
        row["sensor_count"]: row for row in rows if row["placement"] == "diverse-path"
    }
    result = {
        "truth": {
            "case": truth_case["id"],
            "energy_mev": truth_case["energy_mev"],
            "range_shift_mm": true_range,
            "bone_speed_m_s": true_bone,
            "lung_speed_m_s": true_lung,
        },
        "physical_range_templates": True,
        "synthetic_shift_used": False,
        "attenuation_enabled": True,
        "crb_scope": "variance only; systematic interpolation bias is separate",
        "estimator_interpretation": "bias-limited in cells where absolute bias exceeds STD",
        "support_audit": support_audit,
        "rows": rows,
        "clustered_to_diverse_variance_ratio": {
            str(count): clustered[count]["empirical_variance_mm2"]
            / diverse[count]["empirical_variance_mm2"]
            for count in (3, 4)
        },
        "all_clinical_pass": all(row["clinical_pass"] for row in rows),
    }
    _write_json(root / "representative_cell.json", result)
    _write_representative_csv(root / "representative_cell.csv", rows)
    return result


def _write_representative_csv(path, rows):
    serial = []
    for row in rows:
        converted = dict(row)
        converted["sensor_ids"] = " ".join(str(value) for value in row["sensor_ids"])
        serial.append(converted)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(serial[0]))
        writer.writeheader()
        writer.writerows(serial)


def write_manifest(config, root):
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        if "honest_physics_v1" in path.relative_to(root).parts:
            continue
        files.append({
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": _hash_file(path),
        })
    manifest = {
        "schema_version": 1,
        "subject": config["subject"],
        "artifact_root": str(root),
        "config_sha256": _hash_file(CONFIG_PATH),
        "source_model": "independent TOPAS dose -> Gamma * density * dose -> 1.25 mm p0",
        "synthetic_range_shift_used": False,
        "files": files,
    }
    _write_json(root / "artifact_manifest.json", manifest)
    return manifest


def run_stage(stage, config, root):
    if stage in ("prepare", "all"):
        prepare(config, root)
    if stage in ("topas", "all"):
        run_topas(config, root)
    if stage in ("sources", "all"):
        build_sources(config, root)
    if stage in ("nominal", "all"):
        run_nominal_forwards(config, root)
    if stage in ("validate", "all"):
        validate_range(config, root)
    if stage in ("joint", "representative", "all"):
        representative_cell(config, root)
    if stage in ("manifest", "all"):
        write_manifest(config, root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", default="all",
        choices=("prepare", "topas", "sources", "nominal", "validate", "joint", "representative", "manifest", "all"),
    )
    parser.add_argument(
        "--artifact-root",
        default=os.environ.get("RIDER_PHYSICAL_RANGE_ROOT", str(DEFAULT_ROOT)),
    )
    args = parser.parse_args()
    config = _load_config()
    root = Path(args.artifact_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_stage(args.stage, config, root)


if __name__ == "__main__":
    main()
