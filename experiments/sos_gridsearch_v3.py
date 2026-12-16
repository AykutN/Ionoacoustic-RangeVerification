"""Grid-search range estimator on the v3 traces (no new k-Wave or TOPAS runs), 3 patients.

For each admissible detector (and probe, w = 5/10/20 mm) and each true signal y (R1 30 draws, S1-S3) and window:
  J(R)   = ||y - s(R)||^2,                    R on the kept-template span in 0.01 mm steps
  J_a(R) = min_a ||y - a s(R)||^2 = ||y||^2 - (y.s)^2 / (s.s),   a = y.s / s.s (unconstrained)
s(R) is the src interpolant (src.metric.rider_path_composition.interpolate_range_waveform: 3-point Lagrange around
the nearest template when there are more than 5 templates). The estimate is the grid argmin. An argmin on the first
or last grid point is saturated (v3 rule). Local minima of J: grid minima (edges included) whose prominence is at
least 1 % of max J - min J over the grid (user decision).
Gauss-Newton reference: v3 json for single detectors; recomputed here for probes with the v3 settings.
Output: scratchpad/gridsearch_v3/<subject>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v2 as v2  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from sos_aperture_v3 import probes as probe_sets  # noqa: E402
from src.metric.rider_path_composition import (  # noqa: E402
    _lagrange_weights_and_derivatives, _local_range_indices,
)

OUT = REPO / "scratchpad/gridsearch_v3"
FWD_SUBDIR = "mismatch_v3"
STEP_MM = 0.01
PROMINENCE = 0.01
WIDTHS_MM = [5.0, 10.0, 20.0]
WINDOWS = v1.WINDOWS


def grid_weights(ranges):
    grid = np.arange(ranges[0], ranges[-1] + STEP_MM / 2, STEP_MM)
    grid[-1] = min(grid[-1], ranges[-1])
    W = np.zeros((len(grid), len(ranges)))
    for i, r in enumerate(grid):
        idx = _local_range_indices(ranges, r)
        w, _ = _lagrange_weights_and_derivatives(ranges[idx], r)
        W[i, idx] = w
    return grid, W


def n_local_minima(J):
    span = float(J.max() - J.min())
    if span <= 0:
        return 1
    x = np.concatenate([[-J.max() - span], -J, [-J.max() - span]])
    peaks, _ = find_peaks(x, prominence=PROMINENCE * span)
    return int(len(peaks))


def grid_solve(tpl, Y, ends_j, grid, W):
    """tpl: (nT, nt) one detector/probe; Y: (nS, nt). Returns per window dict of arrays over scenarios."""
    out = {}
    for w in WINDOWS:
        k = int(ends_j[w])
        S = W @ tpl[:, :k]                       # nR x k
        Yk = Y[:, :k]
        cross = Yk @ S.T                         # nS x nR
        ss = np.einsum("ij,ij->i", S, S)
        yy = np.einsum("ij,ij->i", Yk, Yk)
        J = yy[:, None] - 2.0 * cross + ss[None, :]
        Ja = yy[:, None] - cross ** 2 / ss[None, :]
        i = np.argmin(J, 1)
        ia = np.argmin(Ja, 1)
        last = len(grid) - 1
        out[w] = {"bias": grid[i], "sat": (i == 0) | (i == last),
                  "bias_a": grid[ia], "sat_a": (ia == 0) | (ia == last),
                  "a": cross[np.arange(len(ia)), ia] / ss[ia],
                  "n_minima": np.array([n_local_minima(Jr) for Jr in J]),
                  "J": J}
    return out


def gn_solve(tpl, Y, ends_j, ranges):
    out = {}
    for w in WINDOWS:
        k = int(ends_j[w])
        est, sat = np.zeros(len(Y)), np.zeros(len(Y), bool)
        for s in range(len(Y)):
            e, st, _ = v2.solve(Y[s:s + 1, :k], tpl[:, None, :k], ranges)
            est[s], sat[s] = e, st
        out[w] = {"bias": est, "sat": sat}
    return out


def run(subject, keep_J_for=None, only_levels=None):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    fwd_dir = exp.ROOT / FWD_SUBDIR
    r = json.loads((fwd_dir / "mismatch_v3.json").read_text())
    if r["detectors"] != allowed.tolist():
        raise ValueError("admissible set differs from v3")
    load = lambda name: np.load(fwd_dir / f"fwd_{name}.npz")["traces"].astype(float)  # noqa: E731
    dt = float(np.load(fwd_dir / "fwd_nominal_e0.npz")["dt"])
    order, ranges = r["template_order"], np.array(r["template_ranges_mm"])
    names = list(r["scenarios"])
    tpl = np.stack([load(f"nominal_{t}") for t in order])          # nT x nDet x nt
    Y = np.stack([load(f"true_{n}") for n in names])               # nS x nDet x nt
    coord = dict(zip(r["all_template_order"], r["all_template_ranges_mm"]))
    g = (load("nominal_p1") - load("nominal_m1")) / (coord["p1"] - coord["m1"])
    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    direct_all = exp.direct_travel_time(data, meta, bragg_mid, data["sound_speed"].astype(float))
    grid, W = grid_weights(ranges)
    c = exp.CONFIG["crb"]
    result = {"subject": subject, "names": names, "template_order": order, "span_mm": [float(ranges[0]), float(ranges[-1])],
              "grid_step_mm": STEP_MM, "n_grid": int(len(grid)), "prominence_fraction": PROMINENCE, "levels": {}}

    def crb_of(gp, dirc):
        nt = gp.shape[1]
        cum = np.cumsum(gp ** 2, axis=1) * dt / c["noise_reference_dt_s"] / c["noise_rms_pa"] ** 2
        crb = {"full": exp.to_crb(cum[:, -1])}
        for gate, win in zip(c["gates_after_direct_s"], WINDOWS[:2]):
            index = np.clip(((dirc + gate) / dt).astype(int), 0, nt - 1)
            crb[win] = exp.to_crb(cum[np.arange(len(index)), index])
        return crb

    levels = [("single", None)] + [(f"w{w:g}", w) for w in WIDTHS_MM]
    if only_levels:
        levels = [lv for lv in levels if lv[0] in only_levels]
    for label, w in levels:
        t0 = time.time()
        if w is None:
            centres = allowed
            members = [[i] for i in range(len(allowed))]
        else:
            pr = probe_sets(data, meta, allowed, w)
            centres = np.array([p for p, _ in pr])
            members = [e for _, e in pr]
        tpl_p = np.stack([tpl[:, m, :].mean(1) for m in members], 1)
        Y_p = np.stack([Y[:, m, :].mean(1) for m in members], 1)
        g_p = np.stack([g[m].mean(0) for m in members])
        dirc = direct_all[centres]
        crb = crb_of(g_p, dirc)
        ends = v1.window_ends(dirc, dt, tpl_p.shape[2])
        n = len(centres)
        acc = {key: {win: np.zeros((len(names), n)) for win in WINDOWS} for key in ("bias", "bias_a", "a", "n_minima")}
        accb = {key: {win: np.zeros((len(names), n), bool) for win in WINDOWS} for key in ("sat", "sat_a")}
        gn = {"bias": {win: np.zeros((len(names), n)) for win in WINDOWS},
              "sat": {win: np.zeros((len(names), n), bool) for win in WINDOWS}}
        J_keep = None
        for j in range(n):
            ej = {win: ends[win][j] for win in WINDOWS}
            res = grid_solve(tpl_p[:, j, :], Y_p[:, j, :], ej, grid, W)
            for win in WINDOWS:
                for key in ("bias", "bias_a", "a", "n_minima"):
                    acc[key][win][:, j] = res[win][key]
                for key in ("sat", "sat_a"):
                    accb[key][win][:, j] = res[win][key]
            if keep_J_for is not None and label == "single" and int(centres[j]) == keep_J_for:
                J_keep = {win: res[win]["J"].tolist() for win in WINDOWS}
            if w is None:
                for win in WINDOWS:
                    gn["bias"][win][:, j] = [r["scenarios"][s]["bias_mm"][win][j] for s in names]
                    gn["sat"][win][:, j] = [r["scenarios"][s]["saturated"][win][j] for s in names]
            else:
                res_gn = gn_solve(tpl_p[:, j, :], Y_p[:, j, :], ej, ranges)
                for win in WINDOWS:
                    gn["bias"][win][:, j] = res_gn[win]["bias"]
                    gn["sat"][win][:, j] = res_gn[win]["sat"]
        result["levels"][label] = {
            "centres": [int(x) for x in centres], "n_elements": [len(m) for m in members],
            "arc_mm": (data["arc_px"][centres] * meta["dx_mm"]).tolist(),
            "crb_mm": {win: crb[win].tolist() for win in WINDOWS},
            "grid": {key: {win: acc[key][win].tolist() for win in WINDOWS} for key in acc},
            "grid_sat": {key: {win: accb[key][win].tolist() for win in WINDOWS} for key in accb},
            "gn": {key: {win: gn[key][win].tolist() for win in WINDOWS} for key in gn},
            "runtime_s": time.time() - t0}
        if J_keep is not None:
            result["J_example"] = {"detector": keep_J_for, "grid_mm": grid.tolist(), "J": J_keep}
        exp.log(f"gridsearch {subject} {label}: {n} positions, {time.time() - t0:.0f}s")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{subject}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", required=True)
    parser.add_argument("--keep-J-for", type=int, default=None)
    parser.add_argument("--levels", nargs="*", default=None, help="subset of single w5 w10 w20 (default all)")
    args = parser.parse_args()
    run(args.patient, args.keep_J_for, args.levels)
