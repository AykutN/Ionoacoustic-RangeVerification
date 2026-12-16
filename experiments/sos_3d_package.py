"""Build the Colab package for the 3D SoS-mismatch check (main case RIDER-1346917136).

Everything is put on the k-Wave grid locally (dx = 1.25 mm isotropic, Phase B complete domain,
padded to 2/3/5/7-smooth sizes), so the notebook only loads arrays and runs forwards.

Maps: experiments/rider_acoustic_fixed.py (v3 rule), built on the isotropic grid from HU, body and
lung masks resampled to 1.25 mm. True maps change sound speed only (G-1): S1 fat = 1445 m/s,
S3 bone x 0.72, R1 draws 0-4 of the v1/v3 generator (seed 20261011, same class sigmas).
Sensors: every skin voxel within +/- 80 mm in z of the target and within the 150 deg arc of
Phase B (arc centred on the body-centre -> target direction), outside the PML; rib shadowing is
flagged, not removed.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v2 as v2  # noqa: E402
from experiments.multi_patient_placement_foundation import _next_smooth_size  # noqa: E402
from rider_acoustic_fixed import build_rider_acoustic_maps_fixed  # noqa: E402
from sos_3d_check import DX_MM, OUT as CHECK_OUT, PML_CELLS  # noqa: E402
from src.data.rider_complete_domain import (  # noqa: E402
    acoustic_margin_mm, complete_domain_definition, extract_domain, thoracic_bone_cage,
)
from src.data.rider_loader import body_mask, load_primary, lung_mask  # noqa: E402
from src.maps.rider_acoustic import (  # noqa: E402
    BONE_CORTICAL, BONE_TRABECULAR, FREE_AIR, LUNG_PARENCHYMA, SOFT_TISSUE, build_rider_attenuation_map,
)
from src.pipeline.rider_baseline import bone_shadowed, resample_to_isotropic  # noqa: E402

PKG = REPO / "scratchpad/colab_3d_package"
ARC_DEG = 150.0
Z_HALF_MM = 80.0
R1_DRAWS = 5
TRUE_MAPS = ["S1_fat_1445", "S3_bone_minus28"] + [f"R1_d{d:02d}" for d in range(R1_DRAWS)]


def iso(volume, spacing, order, dtype):
    return resample_to_isotropic(volume, spacing, DX_MM, order=order).astype(dtype)


def pad(volume, shape):
    return np.pad(volume, [(0, t - s) for s, t in zip(volume.shape, shape)], mode="edge")


def classes_from_labels(labels, hu):
    classes = np.full(labels.shape, -1, np.int8)
    classes[(labels == FREE_AIR) | (labels == LUNG_PARENCHYMA)] = 0
    lo, hi = exp.CONFIG["tissue_classes_hu"]["fat_hu"]
    soft = labels == SOFT_TISSUE
    fat = (hu >= lo) & (hu <= hi)
    classes[soft & fat] = 1
    classes[soft & ~fat] = 2
    classes[(labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)] = 3
    return classes


def true_sound_speed(c_nom, classes, labels):
    """S1, S3 and R1 draws 0..R1_DRAWS-1, with the generator and draw order of sos_mismatch_2d.true_maps
    (the first draws of a 30-draw sequence are the same draws)."""
    masks = v1.class_masks({"classes": classes, "labels": labels})
    rng = np.random.default_rng(v1.R1_SEED)
    for d in range(R1_DRAWS):
        e = {cls: float(rng.normal(0.0, sigma)) for cls, sigma in v1.R1_SIGMA.items()}
        c = c_nom.copy()
        for cls, value in e.items():
            c[masks[cls]] *= np.float32(1.0 + value)
        yield f"R1_d{d:02d}", c, {"e": e}
    c = c_nom.copy()
    c[masks["fat"]] = np.float32(1445.0)
    yield "S1_fat_1445", c, {"kind": "fat_absolute", "value": 1445.0}
    c = c_nom.copy()
    c[masks["bone_cortical"] | masks["bone_trabecular"]] *= np.float32(0.72)
    yield "S3_bone_minus28", c, {"kind": "bone_scale", "value": 0.72}


def skin_sensors(body, bone, target_kji):
    skin = body & ~binary_erosion(body, iterations=1)
    k, j, i = np.where(skin)
    kt, jt, it = target_kji
    zh = int(round(Z_HALF_MM / DX_MM))
    by, bx = np.where(body[kt])
    arc_center = float(np.degrees(np.arctan2(jt - by.mean(), it - bx.mean())) % 360.0)
    theta = np.degrees(np.arctan2(j - jt, i - it)) % 360.0
    delta = (theta - arc_center + 180.0) % 360.0 - 180.0
    nz, ny, nx = body.shape
    ok = ((k >= max(PML_CELLS, kt - zh)) & (k < min(nz - PML_CELLS, kt + zh + 1))
          & (j >= PML_CELLS) & (j < ny - PML_CELLS) & (i >= PML_CELLS) & (i < nx - PML_CELLS)
          & (np.abs(delta) <= ARC_DEG / 2.0))
    sensors = np.stack([k[ok], j[ok], i[ok]], 1)
    order = np.lexsort((sensors[:, 0], theta[ok]))
    sensors = sensors[order]
    shadow = np.array([bone_shadowed(tuple(s), target_kji, bone) for s in sensors], bool)
    return sensors, theta[ok][order], shadow, arc_center

SETUP_CELLS = [
    ("markdown", """# 3D k-Wave check of the SoS-mismatch result (RIDER-1346917136)

Runs one k-Wave CUDA forward per cell and saves each sensor-trace file to Drive immediately.
Forwards already on Drive are skipped, so after a disconnect just re-run all cells.
Inputs are prepared locally by `code/experiments/sos_3d_package.py`; nothing here changes them.
Runtime: GPU (T4 is enough per the local estimate; the notebook prints the measured peak)."""),
    ("code", """from google.colab import drive
drive.mount('/content/drive')
import os, sys, json, time, shutil, threading, subprocess
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/ionoacoustic_3d_check')
INPUTS, TRACES = ROOT / 'data' / 'inputs', ROOT / 'traces'
TRACES.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'code'))
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)"""),
    ("code", """# Same k-wave-python as the local runs (0.6.2). Importing kwave downloads the Linux CUDA binary
# (kspaceFirstOrder-CUDA, release v1.4.1); ldd shows whether its CUDA libraries resolve.
!pip -q install k-wave-python==0.6.2 h5py pyyaml
import kwave
from kwave import BINARY_PATH
cuda_bin = Path(BINARY_PATH) / 'kspaceFirstOrder-CUDA'
print('binary:', cuda_bin, cuda_bin.exists())
print(subprocess.run(['ldd', str(cuda_bin)], capture_output=True, text=True).stdout)"""),
    ("code", """import numpy as np
from src.pipeline.rider_uncertainty import run_kwave_forward_3d
from src.pipeline.rider_baseline import build_p0
from src.maps.rider_acoustic import regularize_density_for_solver
S = json.loads((INPUTS / 'settings.json').read_text())
G = np.load(INPUTS / 'grid.npz')
DENSITY = G['density_kg_m3']
RHO_SOLVER, _ = regularize_density_for_solver(DENSITY, S['density_floor_kg_m3'])
ALPHA, BODY, SENSORS = G['alpha_db_cm_mhz_y'], G['body'], G['sensors_kji']
FWD = {f['name']: f for f in S['forwards']}
print('grid', S['grid_shape_zyx'], f"= {np.prod(S['grid_shape_zyx']) / 1e6:.1f}M voxels at {S['dx_m'] * 1e3} mm,",
      len(SENSORS), 'sensors, t_end', S['t_end_s'], 's')
print('forwards:', list(FWD))"""),
    ("code", """def gpu_used_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])

def run_forward(name):
    spec, target = FWD[name], TRACES / f'{name}.npz'
    if target.exists():
        print(name, 'already on Drive, skipped'); return
    c = np.load(INPUTS / spec['sound_speed'])['sound_speed']
    d = np.load(INPUTS / spec['dose'])
    p0 = build_p0(d['dose_gy'] * S['protons_per_pulse'] / float(d['histories']), DENSITY, BODY, gamma=S['gamma'])
    peak, stop = [0], threading.Event()
    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], gpu_used_mib()); time.sleep(1.0)
    watcher = threading.Thread(target=watch, daemon=True); watcher.start()
    result = run_kwave_forward_3d(c, RHO_SOLVER, p0, SENSORS, S['dx_m'], pml=S['pml_cells'], cfl=S['cfl'],
                                  t_end_s=S['t_end_s'], c_reference=S['c_reference_m_s'], attenuation=ALPHA,
                                  attenuation_power=S['alpha_power'], gpu=True)
    stop.set(); watcher.join()
    local = Path('/content') / f'{name}.npz'
    np.savez(local, traces=result.traces.astype(np.float32), dt=result.dt, nt=result.nt,
             runtime_s=result.runtime_s, peak_gpu_mib=peak[0], sensors_kji=SENSORS, name=name)
    partial = TRACES / f'{name}.npz.partial'
    shutil.copyfile(local, partial); os.replace(partial, target); local.unlink()
    print(f"{name}: grid {S['grid_shape_zyx']}, Nt {result.nt}, dt {result.dt:.3e} s, "
          f"runtime {result.runtime_s:.0f} s, peak GPU memory {peak[0]} MiB -> {target}")"""),
]


def write_notebook(forwards):
    cells = list(SETUP_CELLS) + [("code", f"run_forward({f['name']!r})") for f in forwards]
    cells.append(("code", "print(sorted(p.name for p in TRACES.glob('*.npz')))"))
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [{"cell_type": kind, "metadata": {},
                     "source": text.splitlines(keepends=True),
                     **({"outputs": [], "execution_count": None} if kind == "code" else {})}
                    for kind, text in cells]}
    (PKG / "colab").mkdir(parents=True, exist_ok=True)
    (PKG / "colab" / "kwave_3d_check.ipynb").write_text(json.dumps(nb, indent=1))


def build():
    data_dir = PKG / "data"
    inputs = data_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    ct, tumor, case = load_primary()
    body = body_mask(ct.hu)
    lung = lung_mask(ct.hu, body)
    spacing = (abs(float(ct.spacing_xyz_mm[2])), float(ct.spacing_xyz_mm[1]), float(ct.spacing_xyz_mm[0]))
    cage = thoracic_bone_cage(ct.hu, body, lung, spacing, max_lung_distance_mm=50.0)
    margin = acoustic_margin_mm(pml_cells=PML_CELLS, grid_spacing_mm=DX_MM, wavelengths=2.0,
                                reference_speed_m_s=1540.0, reference_frequency_hz=70000.0)
    domain = complete_domain_definition(ct, lung, cage, grid_spacing_mm=DX_MM, margin_mm=margin)

    hu = iso(extract_domain(ct.hu.astype(np.float32), domain, fill_value=-1000.0), spacing, 1, np.float32)
    body_i = iso(extract_domain(body, domain, fill_value=False).astype(np.uint8), spacing, 0, bool)
    lung_i = iso(extract_domain(lung, domain, fill_value=False).astype(np.uint8), spacing, 0, bool)
    tumor_i = iso(extract_domain(tumor, domain, fill_value=False).astype(np.uint8), spacing, 0, bool)
    shape = tuple(_next_smooth_size(s) for s in hu.shape)
    hu, body_i, lung_i, tumor_i = (pad(v, shape) for v in (hu, body_i, lung_i, tumor_i))

    maps, edge = build_rider_acoustic_maps_fixed(hu, body_i, lung_i, DX_MM)
    attenuation = build_rider_attenuation_map(maps.density, maps.material_labels)
    labels = maps.material_labels
    classes = classes_from_labels(labels, hu)
    tz, ty, tx = np.where(tumor_i)
    target = (int(round(tz.mean())), int(round(ty.mean())), int(round(tx.mean())))
    bone = (labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)
    sensors, theta, shadow, arc_center = skin_sensors(body_i, bone, target)

    # template doses on the same grid (cropped native dose -> full CT -> domain -> 1.25 mm)
    kept = json.loads((CHECK_OUT / "topas_check.json").read_text())["drop_rule"]["cylinder_3d"]["kept"]
    histories = {}
    for tag in kept:
        npz = np.load(CHECK_OUT / f"dose_{tag}.npz")
        full = np.zeros(ct.hu.shape, np.float32)
        (z0, z1), (y0, y1), (x0, x1) = npz["crop_zyx"]
        full[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] = npz["dose"]
        dose = pad(iso(extract_domain(full, domain, fill_value=0.0), spacing, 1, np.float32), shape)
        histories[tag] = int(npz["histories"])
        np.savez_compressed(inputs / f"dose_{tag}.npz", dose_gy=dose, histories=histories[tag],
                            energy_mev=float(npz["energy"]))

    # nominal and true sound-speed maps
    np.savez_compressed(inputs / "c_nominal.npz", sound_speed=maps.sound_speed)
    draws = {}
    for name, c, info in true_sound_speed(maps.sound_speed, classes, labels):
        np.savez_compressed(inputs / f"c_{name}.npz", sound_speed=c)
        draws[name] = info

    f = exp.CONFIG["forward"]
    distance = np.sqrt((((sensors - np.array(target)) * DX_MM * 1e-3) ** 2).sum(1)).max()
    settings = {
        "subject": case.cfg["subject"], "dx_m": DX_MM * 1e-3, "grid_shape_zyx": list(shape),
        "pml_cells": PML_CELLS, "cfl": f["cfl"], "c_reference_m_s": f["c_reference_m_s"],
        "t_end_s": f["t_end_factor"] * float(distance) / f["min_path_speed_m_s"],
        "alpha_power": float(attenuation.alpha_power), "density_floor_kg_m3": f["density_floor_kg_m3"],
        "gamma": exp.CONFIG["source"]["gamma"], "protons_per_pulse": float(exp.protons_per_pulse()),
        "pulse_fwhm_s": exp.CONFIG["crb"]["pulse_fwhm_s"], "target_kji": list(target),
        "arc_deg": ARC_DEG, "arc_center_deg": arc_center, "z_half_mm": Z_HALF_MM,
        "n_sensors": int(len(sensors)), "n_rib_shadowed": int(shadow.sum()),
        "templates_kept": kept, "true_maps": TRUE_MAPS, "true_map_info": draws,
        "map_rule": "experiments/rider_acoustic_fixed.py (v3), built on the 1.25 mm grid",
        "domain": {"bounds_zyx": domain.bounds_zyx, "native_shape_zyx": domain.native_shape_zyx,
                   "isotropic_shape_zyx": domain.isotropic_shape_zyx, "margin_mm": margin,
                   "origin_xyz_mm": domain.origin_xyz_mm},
    }
    np.savez_compressed(inputs / "grid.npz", density_kg_m3=maps.density, alpha_db_cm_mhz_y=attenuation.alpha_coeff,
                        labels=labels, classes=classes, body=body_i, hu=hu, skin_edge=edge,
                        sensors_kji=sensors.astype(np.int32), sensor_theta_deg=theta.astype(np.float32),
                        sensor_rib_shadowed=shadow)
    forwards = ([{"name": f"nominal_{t}", "dose": f"dose_{t}.npz", "sound_speed": "c_nominal.npz"} for t in kept]
                + [{"name": f"true_{n}", "dose": "dose_e0.npz", "sound_speed": f"c_{n}.npz"} for n in TRUE_MAPS])
    settings["forwards"] = forwards
    (inputs / "settings.json").write_text(json.dumps(settings, indent=1))
    write_notebook(forwards)

    # DICOM: CT series and tumor SEG of the main case only
    dicom = data_dir / case.cfg["subject"]
    for name, src in (("ct", case.primary_ct_dir()), ("seg", case.tumor_seg_dir())):
        if not (dicom / name).exists():
            shutil.copytree(src, dicom / name)

    # code
    code = PKG / "code"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    for name in ("src", "config"):
        if (code / name).exists():
            shutil.rmtree(code / name)
        shutil.copytree(REPO / name, code / name, ignore=ignore)
    (code / "experiments").mkdir(parents=True, exist_ok=True)
    for name in ("rider_acoustic_fixed.py", "sos_3d_package.py", "sos_3d_check.py"):
        shutil.copy2(REPO / "experiments" / name, code / "experiments" / name)
    shutil.copy2(REPO / "requirements.txt", code / "requirements.txt")
    print(json.dumps({k: settings[k] for k in ("grid_shape_zyx", "t_end_s", "n_sensors", "n_rib_shadowed",
                                               "templates_kept", "arc_center_deg")}, indent=1))


if __name__ == "__main__":
    build()
