"""Finite probe aperture on the v3 traces (no new k-Wave runs), all 3 patients, fixed map.

A probe centred at candidate p averages the cached pulsed traces of every candidate within +/- w/2 mm of p
along the skin contour (arc length, periodic). Only probes whose whole aperture is admissible are used, so
every element has a cached trace. User decisions:
- noise: the probe is one transducer, so its noise std is the single-sensor sigma (not sigma / sqrt(n));
- windows: direct+gate uses the straight-ray direct time of the centre candidate.
CRB, reference bias (noise-free solve, same estimator settings and saturation rules as v3), RMSE and the
CRB-best vs RMSE-best choice follow sos_mismatch_2d_v2 / v3 exactly, with the probe in place of a detector.
Output: scratchpad/aperture_v3/<subject>.json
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
import sos_mismatch_2d_v2 as v2  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402

OUT = REPO / "scratchpad/aperture_v3"
WIDTHS_MM = [5.0, 10.0, 20.0]
WINDOWS = v1.WINDOWS


def probes(data, meta, allowed, w):
    """Centres whose whole aperture (|arc - arc_p| <= w/2, periodic) is admissible; element column indices."""
    dx = meta["dx_mm"]
    arc = data["arc_px"] * dx
    perimeter = meta["perimeter_px"] * dx
    col = {int(d): i for i, d in enumerate(allowed)}
    out = []
    for p in range(len(arc)):
        dist = np.abs((arc - arc[p] + perimeter / 2.0) % perimeter - perimeter / 2.0)
        elements = np.flatnonzero(dist <= w / 2.0)
        if all(int(e) in col for e in elements):
            out.append((p, [col[int(e)] for e in elements]))
    return out


def run(subject, widths=WIDTHS_MM, suffix=""):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    fwd_dir = exp.ROOT / "mismatch_v3"
    r = json.loads((fwd_dir / "mismatch_v3.json").read_text())
    if r["detectors"] != allowed.tolist():
        raise ValueError("admissible set differs from v3")
    load = lambda name: np.load(fwd_dir / f"fwd_{name}.npz")["traces"].astype(float)  # noqa: E731
    dt = float(np.load(fwd_dir / "fwd_nominal_e0.npz")["dt"])
    order, ranges = r["template_order"], np.array(r["template_ranges_mm"])
    coord = dict(zip(r["all_template_order"], r["all_template_ranges_mm"]))
    tpl = np.stack([load(f"nominal_{t}") for t in order])
    g = (load("nominal_p1") - load("nominal_m1")) / (coord["p1"] - coord["m1"])
    names = list(r["scenarios"])
    true = {n: load(f"true_{n}") for n in names}
    c = exp.CONFIG["crb"]
    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    direct = exp.direct_travel_time(data, meta, bragg_mid, data["sound_speed"].astype(float))
    sensors_mm = data["sensors"].astype(float) * meta["dx_mm"]
    r1 = [n for n in names if n.startswith("R1")]
    result = {"subject": subject, "n_candidates": int(len(data["sensors"])), "n_admissible": int(len(allowed)),
              "template_order": order, "span_mm": r["span_mm"], "widths": {}}

    for w in widths:
        pr = probes(data, meta, allowed, w)
        centres = np.array([p for p, _ in pr])
        n_el = np.array([len(e) for _, e in pr])
        avg = lambda a: np.stack([a[e].mean(0) for _, e in pr])  # noqa: E731
        g_p, tpl_p = avg(g), np.stack([avg(t) for t in tpl])
        true_p = {n: avg(true[n]) for n in names}
        nt = g_p.shape[1]
        cumulative = np.cumsum(g_p ** 2, axis=1) * dt / c["noise_reference_dt_s"] / c["noise_rms_pa"] ** 2
        dirc = direct[centres]
        crb = {"full": exp.to_crb(cumulative[:, -1])}
        for gate, win in zip(c["gates_after_direct_s"], WINDOWS[:2]):
            index = np.clip(((dirc + gate) / dt).astype(int), 0, nt - 1)
            crb[win] = exp.to_crb(cumulative[np.arange(len(index)), index])
        ends = v1.window_ends(dirc, dt, nt)

        est = {n: {win: np.zeros(len(pr)) for win in WINDOWS} for n in names}
        sat = {n: {win: np.zeros(len(pr), bool) for win in WINDOWS} for n in names}
        recheck = []
        for n in names:
            for j in range(len(pr)):
                for win in WINDOWS:
                    k = int(ends[win][j])
                    obs, t = true_p[n][j:j + 1, :k], tpl_p[:, j:j + 1, :k]
                    e, s, it = v2.solve(obs, t, ranges)
                    if it >= v2.MAX_ITERATIONS:
                        recheck.append(abs(v2.solve(obs, t, ranges, v2.RECHECK_ITERATIONS)[0] - e))
                    est[n][win][j], sat[n][win][j] = e, s
            exp.log(f"aperture {subject} w={w:g} {n} done")

        elements = [set(e) for _, e in pr]
        cells = {}
        for win in WINDOWS:
            rms = np.sqrt(np.mean([est[n][win] ** 2 for n in r1], 0))
            nsd = np.sum([sat[n][win] for n in r1], 0)
            sets = {"R1_rms": (rms, nsd > 0)}
            sets.update({n: (est[n][win], sat[n][win]) for n in v1.S_SCENARIOS})
            rows = {}
            for scen, (bias, s_) in sets.items():
                x = v2.choice_with_saturation(crb[win], bias, s_)
                a, b = x["crb_best"], x["rmse_best"]
                x["crb_best_centre"] = int(centres[a])
                x["rmse_best_centre"] = None if b is None else int(centres[b])
                x["distance_mm"] = None if b is None else float(np.linalg.norm(sensors_mm[centres[a]] - sensors_mm[centres[b]]))
                x["apertures_overlap"] = None if b is None else bool(elements[a] & elements[b])
                rows[scen] = x
            rows["R1_saturated_solves"] = int(nsd.sum())
            rows["R1_probes_with_saturated_draw"] = int(np.sum(nsd > 0))
            rows["S_saturated_probes"] = {n: int(sat[n][win].sum()) for n in v1.S_SCENARIOS}
            cells[win] = rows
        result["widths"][f"{w:g}"] = {
            "n_probes": int(len(pr)), "elements_min": int(n_el.min()), "elements_max": int(n_el.max()),
            "centres": centres.tolist(), "n_elements": n_el.tolist(),
            "crb_mm": {win: crb[win].tolist() for win in WINDOWS},
            "arc_mm": (data["arc_px"][centres] * meta["dx_mm"]).tolist(),
            "bias_mm": {n: {win: est[n][win].tolist() for win in WINDOWS} for n in names},
            "saturated": {n: {win: sat[n][win].tolist() for win in WINDOWS} for n in names},
            "n_at_iteration_limit": len(recheck), "max_recheck_shift_mm": float(max(recheck)) if recheck else None,
            "cells": cells}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{subject}{suffix}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", required=True)
    parser.add_argument("--widths", type=float, nargs="*", default=WIDTHS_MM)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    run(args.patient, args.widths, args.suffix)
