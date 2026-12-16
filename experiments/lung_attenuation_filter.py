"""Lung attenuation applied after the forward run (k-Wave cannot run the lung absorption itself, see
docs/sos_beamangle/LUNG_ATTENUATION_CHECK.md, stability section).

Per detector, L = straight-path length (mm) through LUNG_PARENCHYMA voxels of the v3 fixed map, from the E0
Bragg point (r_true_mm of mismatch_v3.json, 0-deg beam line) to the detector. Every stored v3 trace of that
detector (9 nominal templates, 33 true maps; already pulsed) is multiplied in frequency by
    H(f) = 10^(-A (f / 100 kHz)^y L / 20),   A = 40 (level a) or 400 (level b) dB/cm,  y = map alpha_power
on top of the lung absorption already in the forward. H is real (zero phase): the lung sound speed stays
unchanged, at the price of a non-causal spread around each arrival. One L per detector for every template
and true map, so the filter does not itself depend on range.
Then the unchanged v3 analysis and the single-detector grid search run on the filtered traces.

Stages (per patient and level):
    filter      -> <patient ROOT>/lung_filter_<level>/fwd_*.npz (float64) + lung_mm.json
    analyse     sos_mismatch_2d_v3.stage_analyse with out_dir -> lung_filter_<level>
    gridsearch  sos_gridsearch_v3.run(single) on lung_filter_<level> -> scratchpad/gridsearch_v3_lung_<level>/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from src.maps.rider_acoustic import LUNG_PARENCHYMA  # noqa: E402

LEVELS_DB_CM_100K = {"a": 40.0, "b": 400.0}


def subdir(level):
    return f"lung_filter_{level}"


def lung_lengths_mm(data, meta, allowed, r_true_mm):
    lung = data["labels"] == LUNG_PARENCHYMA
    bragg = np.asarray(exp.bragg_rc(meta, v1.ANGLE, r_true_mm), float)
    out = []
    for s in data["sensors"][allowed]:
        pts, length = exp.ray_samples(bragg, s.astype(float))
        out.append(float(exp.nearest(lung, pts).sum() * length * meta["dx_mm"] / (len(pts) - 1)))
    return np.array(out)


def lung_filter(traces, dt, lung_mm, db_cm_100k, y):
    nt = traces.shape[1]
    n = 2 * nt
    f = np.fft.rfftfreq(n, dt)
    db = db_cm_100k * (f[None, :] / 1e5) ** y * (lung_mm[:, None] / 10.0)
    spectrum = np.fft.rfft(traces, n, axis=1) * 10.0 ** (-db / 20.0)
    return np.fft.irfft(spectrum, n, axis=1)[:, :nt]


def stage_filter(level):
    data, meta, _, allowed, _ = v3.fixed_context()
    src = exp.ROOT / "mismatch_v3"
    r = json.loads((src / "mismatch_v3.json").read_text())
    if r["detectors"] != allowed.tolist():
        raise ValueError("admissible set differs from v3")
    L = lung_lengths_mm(data, meta, allowed, r["r_true_mm"])
    out = exp.ROOT / subdir(level)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("fwd_*.npz"))
    for path in files:
        z = np.load(path)
        if z["detectors"].tolist() != allowed.tolist():
            raise ValueError(f"{path.name}: detector set differs")
        filtered = lung_filter(z["traces"].astype(float), float(z["dt"]), L, LEVELS_DB_CM_100K[level], meta["alpha_power"])
        np.savez_compressed(out / path.name, traces=filtered, detectors=z["detectors"], dt=z["dt"])
    exp.write_json(out / "lung_mm.json", {"level": level, "db_cm_100k": LEVELS_DB_CM_100K[level],
                                          "alpha_power": meta["alpha_power"], "r_true_mm": r["r_true_mm"],
                                          "detectors": allowed.tolist(), "lung_mm": L.tolist(),
                                          "n_files": len(files)})
    exp.log(f"lung filter {exp.PATIENT['subject']} {level}: {len(files)} files, lung length "
            f"{L.min():.1f}..{L.max():.1f} mm")


def stage_analyse(level):
    v3.out_dir = lambda: exp.ROOT / subdir(level)
    v3.stage_analyse()


def stage_gridsearch(level):
    import sos_gridsearch_v3 as gs
    gs.FWD_SUBDIR = subdir(level)
    gs.OUT = REPO / f"scratchpad/gridsearch_v3_lung_{level}"
    gs.run(exp.PATIENT["subject"], only_levels=["single"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["filter", "analyse", "gridsearch"])
    parser.add_argument("--patient", required=True)
    parser.add_argument("--level", choices=list(LEVELS_DB_CM_100K), required=True)
    args = parser.parse_args()
    exp.select_patient(args.patient)
    {"filter": stage_filter, "analyse": stage_analyse, "gridsearch": stage_gridsearch}[args.stage](args.level)
