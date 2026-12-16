"""One vs two point detectors on the v3 traces (no new k-Wave or TOPAS runs), 4 patients.

Step 0: lateral offset of the Bragg peak from the planned beam line in the E0 dose (1M histories).
Step 1: pairs of admissible detectors at least 15 deg apart seen from the E0 Bragg peak on the beam line.
  CRB_pair = 1 / sqrt(F_i + F_j), F = the v3 Fisher (sum g^2 dt/dt_ref / sigma^2) of each detector in its own window.
  J_pair(R) = J_i(R) + J_j(R), J from sos_gridsearch_v3.grid_solve (same grid, interpolation, saturation rule).
Outputs: scratchpad/multidet_v1/<subject>_pairs.npz, <subject>_lateral.json, summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_gridsearch_v3 as gs  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402

OUT = REPO / "scratchpad/multidet_v1"
SUBJECTS = v1.SUBJECTS + v1.EXTRA_SUBJECTS
LABEL = {s: f"Hasta {i + 1}" for i, s in enumerate(SUBJECTS)}
MIN_ANGLE_DEG = 15.0
MAX_PAIRS = 200_000
PAIR_SEED = 20261123
BATCH = 400
WINDOWS = gs.WINDOWS
GROUPS = ["R1"] + list(v1.S_SCENARIOS)


def lateral(subject):
    exp.select_patient(subject)
    data, meta = exp.load_context()
    body = data["body"].astype(bool)
    target, dx = np.array(meta["target_rc"]), meta["dx_mm"]
    entry = json.loads((exp.ROOT / "topas_summary.json").read_text())["000.0"]
    slab = dict(np.load(exp.ROOT / "topas/mm_a000_e0/slab.npz"))
    dose = exp.dose_slice(slab, meta) * body
    t, prof = exp.axis_profile(dose, target, v1.ANGLE, dx, body)
    peak, _ = exp.bragg_position_mm(t, prof)
    u = exp.beam_unit_rc(v1.ANGLE)
    v = np.array([u[1], -u[0]])
    tt = np.arange((peak - 2.0) / dx, (peak + 2.0) / dx + 1e-9, 0.5)
    w = np.arange(-15.0 / dx, 15.0 / dx + 1e-9, 0.25)
    pts = target[None, None] + tt[:, None, None] * u + w[None, :, None] * v
    lat = map_coordinates(dose, pts.reshape(-1, 2).T, order=1).reshape(len(tt), len(w)).sum(0)
    above = w[lat >= 0.5 * lat.max()] * dx
    res = {"subject": subject, "dose": "mm_a000_e0", "histories": int(slab["histories"]),
           "energy_mev": float(slab["energy"]), "peak_depth_mm": peak,
           "peak_centroid_offset_mm": float((lat * w).sum() / lat.sum() * dx),
           "peak_profile_max_offset_mm": float(w[np.argmax(lat)] * dx),
           "peak_profile_fwhm_mm": float(above.max() - above.min()),
           "proximal_centroid_offset_mm": exp.lateral_offset_mm(dose, target, v1.ANGLE, dx, body, peak),
           "dryrun_lateral_offset_mm": entry["dryrun_lateral_offset_mm"], "dryrun_bragg_mm": entry["dryrun_bragg_mm"],
           "sign": "+ = +v, v = (u_col, -u_row) in (row, col); 0 deg beam: +row (posterior)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{subject}_lateral.json").write_text(json.dumps(res, indent=1))
    return res


def setup(subject):
    """Same inputs as sos_gridsearch_v3.run (single-detector level)."""
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    fwd = exp.ROOT / "mismatch_v3"
    r = json.loads((fwd / "mismatch_v3.json").read_text())
    if r["detectors"] != allowed.tolist():
        raise ValueError("admissible set differs from v3")
    load = lambda name: np.load(fwd / f"fwd_{name}.npz")["traces"].astype(float)  # noqa: E731
    dt = float(np.load(fwd / "fwd_nominal_e0.npz")["dt"])
    ranges = np.array(r["template_ranges_mm"])
    names = list(r["scenarios"])
    tpl = np.stack([load(f"nominal_{t}") for t in r["template_order"]])
    Y = np.stack([load(f"true_{n}") for n in names])
    coord = dict(zip(r["all_template_order"], r["all_template_ranges_mm"]))
    g = (load("nominal_p1") - load("nominal_m1")) / (coord["p1"] - coord["m1"])
    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    direct = exp.direct_travel_time(data, meta, bragg_mid, data["sound_speed"].astype(float))[allowed]
    c = exp.CONFIG["crb"]
    cum = np.cumsum(g ** 2, axis=1) * dt / c["noise_reference_dt_s"] / c["noise_rms_pa"] ** 2
    fisher = {"full": cum[:, -1]}
    for gate, win in zip(c["gates_after_direct_s"], WINDOWS[:2]):
        index = np.clip(((direct + gate) / dt).astype(int), 0, cum.shape[1] - 1)
        fisher[win] = cum[np.arange(len(index)), index]
    peak = exp.bragg_rc(meta, v1.ANGLE, r["r_true_mm"])
    look = data["sensors"][allowed] - peak
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    return dict(data=data, meta=meta, allowed=allowed, ranges=ranges, names=names, tpl=tpl, Y=Y,
                ends=v1.window_ends(direct, dt, tpl.shape[2]), fisher=fisher, look=look)


def pairs(subject):
    t0 = time.time()
    S = setup(subject)
    grid, W = gs.grid_weights(S["ranges"])
    n, last = len(S["allowed"]), len(grid) - 1
    J = {w: np.zeros((n, len(S["names"]), len(grid))) for w in WINDOWS}
    single = {k: {w: np.zeros((len(S["names"]), n)) for w in WINDOWS} for k in ("bias", "sat")}
    for j in range(n):
        res = gs.grid_solve(S["tpl"][:, j, :], S["Y"][:, j, :], {w: S["ends"][w][j] for w in WINDOWS}, grid, W)
        for w in WINDOWS:
            J[w][j] = res[w]["J"]
            single["bias"][w][:, j], single["sat"][w][:, j] = res[w]["bias"], res[w]["sat"]
    i, k = np.triu_indices(n, 1)
    angle = np.degrees(np.arccos(np.clip(np.einsum("pd,pd->p", S["look"][i], S["look"][k]), -1, 1)))
    keep = np.flatnonzero(angle >= MIN_ANGLE_DEG)
    n_feasible = len(keep)
    if n_feasible > MAX_PAIRS:
        keep = np.sort(np.random.default_rng(PAIR_SEED).choice(keep, MAX_PAIRS, replace=False))
    i, k, angle = i[keep], k[keep], angle[keep]
    out = {"i": i, "k": k, "angle_deg": angle, "grid_mm": grid}
    for w in WINDOWS:
        out[f"crb_pair_{w}"] = exp.to_crb(S["fisher"][w][i] + S["fisher"][w][k])
        out[f"crb_single_{w}"] = exp.to_crb(S["fisher"][w])
        idx = np.zeros((len(S["names"]), len(i)), int)
        for b in range(0, len(i), BATCH):
            sl = slice(b, b + BATCH)
            idx[:, sl] = np.argmin(J[w][i[sl]] + J[w][k[sl]], axis=2).T
        out[f"bias_pair_{w}"], out[f"sat_pair_{w}"] = grid[idx], (idx == 0) | (idx == last)
        out[f"bias_single_{w}"], out[f"sat_single_{w}"] = single["bias"][w], single["sat"][w].astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{subject}_pairs.npz", names=np.array(S["names"]), allowed=S["allowed"],
                        n_all_pairs=n * (n - 1) // 2, n_feasible=n_feasible, runtime_s=time.time() - t0, **out)
    exp.log(f"multidet {subject}: {n} detectors, {n_feasible} feasible pairs, {len(i)} kept, {time.time() - t0:.0f}s")


def rmse_of(bias, sat, crb, names, group):
    rows = [s for s, nm in enumerate(names) if (nm.startswith("R1") if group == "R1" else nm == group)]
    b, s = bias[rows], sat[rows]
    if group == "R1":
        return np.sqrt(np.mean(b ** 2, 0) + crb ** 2), s.any(0)
    return np.sqrt(b[0] ** 2 + crb ** 2), s[0]


def describe(rmse, sat, crb):
    ok = np.flatnonzero(~sat)
    best_crb = int(np.argmin(crb))
    best = int(ok[np.argmin(rmse[ok])]) if len(ok) else None
    return {"n": int(len(rmse)), "n_saturated": int(sat.sum()), "saturated_fraction": float(sat.mean()),
            "best_rmse_mm": None if best is None else float(rmse[best]), "best_index": best,
            "median_rmse_mm": float(np.median(rmse)), "median_lower_bound": bool(sat.sum() > len(sat) / 2),
            "crb_best_index": best_crb, "crb_best_crb_mm": float(crb[best_crb]),
            "crb_best_rmse_mm": float(rmse[best_crb]), "crb_best_saturated": bool(sat[best_crb])}


def summarise(subjects=None, labels=None, path=None):
    subjects, labels = subjects or SUBJECTS, labels or LABEL
    summary = {"min_angle_deg": MIN_ANGLE_DEG, "max_pairs": MAX_PAIRS, "pair_seed": PAIR_SEED, "patients": {}}
    for subject in subjects:
        z = np.load(OUT / f"{subject}_pairs.npz")
        names = [str(x) for x in z["names"]]
        allowed = z["allowed"]
        gsj = json.loads((gs.OUT / f"{subject}.json").read_text())["levels"]["single"]
        p = {"label": labels[subject], "n_detectors": int(len(allowed)), "n_all_pairs": int(z["n_all_pairs"]),
             "n_feasible_pairs": int(z["n_feasible"]), "n_pairs_used": int(len(z["i"])),
             "runtime_s": float(z["runtime_s"]), "lateral": json.loads((OUT / f"{subject}_lateral.json").read_text()),
             "max_pair_angle_deg": float(z["angle_deg"].max()), "cells": {}}
        in_pair = set(z["i"].tolist()) | set(z["k"].tolist())
        p["n_detectors_in_pairs"] = len(in_pair)
        for w in WINDOWS:
            crb_s = z[f"crb_single_{w}"]
            p[f"max_crb_diff_vs_gridsearch_{w}"] = float(np.max(np.abs(crb_s - np.array(gsj["crb_mm"][w]))))
            p[f"max_bias_diff_vs_gridsearch_{w}"] = float(np.max(np.abs(z[f"bias_single_{w}"] - np.array(gsj["grid"]["bias"][w]))))
            for group in GROUPS:
                rs, ss = rmse_of(z[f"bias_single_{w}"], z[f"sat_single_{w}"], crb_s, names, group)
                rp, sp = rmse_of(z[f"bias_pair_{w}"], z[f"sat_pair_{w}"], z[f"crb_pair_{w}"], names, group)
                one, two = describe(rs, ss, crb_s), describe(rp, sp, z[f"crb_pair_{w}"])
                for key in ("best_index", "crb_best_index"):
                    one[key.replace("index", "detector")] = None if one[key] is None else int(allowed[one[key]])
                one["best_in_a_pair"] = one["best_index"] in in_pair
                for key in ("best_index", "crb_best_index"):
                    q = two[key]
                    two[key.replace("index", "detectors")] = None if q is None else [int(allowed[z["i"][q]]), int(allowed[z["k"][q]])]
                    two[key.replace("index", "angle_deg")] = None if q is None else float(z["angle_deg"][q])
                p["cells"][f"{w}|{group}"] = {"single": one, "pair": two}
        summary["patients"][subject] = p
    (path or OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["lateral", "pairs", "summary"])
    parser.add_argument("--patient", default=None)
    a = parser.parse_args()
    todo = [a.patient] if a.patient else SUBJECTS
    if a.stage == "lateral":
        for s in todo:
            print(json.dumps(lateral(s)))
    elif a.stage == "pairs":
        for s in todo:
            pairs(s)
    else:
        summarise()
