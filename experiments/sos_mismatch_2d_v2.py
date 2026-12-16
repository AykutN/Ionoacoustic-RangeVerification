"""Follow-up to sos_mismatch_2d.py: wider templates, noise-free nonlinear reference bias,
bent-ray (eikonal) travel-time index.

Same patients, scenarios, windows and admissible detectors as v1. The estimator always uses
the NOMINAL map; the signal comes from the TRUE map (R1 30 draws, S1-S3). src/ is unchanged.

Stages (resumable; outputs under <patient ROOT>/mismatch/):
    topas     TOPAS at E0 -8, -4, +4, +8 MeV (E0, E0 +/- 1, +/- 2 cached by v1 / Experiment A)
    forward   nominal k-Wave forwards of the 4 new template doses
    analyse   reference bias, interpolant + leave-one-out checks, CRB-vs-RMSE choice,
              eikonal index, Spearman per patient -> mismatch_v2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import skfmm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
from src.metric.rider_path_composition import estimate_continuous_range  # noqa: E402
from src.pipeline.rider_baseline import build_p0  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

NEW_ENERGY_OFFSETS = {"m8": -8.0, "m4": -4.0, "p4": 4.0, "p8": 8.0}
TEMPLATE_ORDER = ["m8", "m4", "m2", "m1", "e0", "p1", "p2", "p4", "p8"]
V1_ORDER = v1.TEMPLATE_ORDER
LOO_TAGS = ["m4", "m2", "m1", "p1", "p2", "p4"]
DOSE_NAMES = {"m8": "mm_a000_m8", "m4": "mm_a000_m4", "m2": "mm_a000_m2", "m1": "prod_a000_minus",
              "e0": "mm_a000_e0", "p1": "prod_a000_plus", "p2": "mm_a000_p2", "p4": "mm_a000_p4",
              "p8": "mm_a000_p8"}
MAX_ITERATIONS = 400
RECHECK_ITERATIONS = 2000
P0_PEAK_TOLERANCE_MM = 2.0
WINDOWS = v1.WINDOWS


# --------------------------------------------------------------------------- TOPAS
def stage_topas():
    data, meta, entry, _ = v1.context()
    e0 = entry["energy_corrected_mev"]
    for k, (tag, offset) in enumerate(NEW_ENERGY_OFFSETS.items()):
        exp.log(f"mismatch v2 TOPAS {exp.PATIENT['subject']} {tag} E={e0 + offset:.3f}")
        exp.run_topas_case(DOSE_NAMES[tag], v1.ANGLE, e0 + offset, 500000 + 10 * v1.SEED_ORDER.index(
            exp.PATIENT["subject"]) + k, exp.CONFIG["beam"]["histories_production"], meta)


def template_doses(data, meta, tags):
    body = data["body"].astype(bool)
    target = np.array(meta["target_rc"])
    out = {}
    for tag in tags:
        slab = dict(np.load(exp.ROOT / "topas" / DOSE_NAMES[tag] / "slab.npz"))
        dose = exp.dose_slice(slab, meta) * exp.protons_per_pulse() / float(slab["histories"])
        t, prof = exp.axis_profile(exp.dose_slice(slab, meta), target, v1.ANGLE, meta["dx_mm"], body)
        bragg, r80 = exp.bragg_position_mm(t, prof)
        out[tag] = {"p0": build_p0(dose, data["density"], body, gamma=exp.CONFIG["source"]["gamma"]),
                    "energy": float(slab["energy"]), "bragg_mm": bragg, "r80_mm": r80}
    return out


# --------------------------------------------------------------------------- forwards
def stage_forward():
    data, meta, entry, allowed = v1.context()
    out = v1.out_dir()
    tend = exp.t_end(data, meta)
    c_nom = data["sound_speed"].astype(float)
    doses = template_doses(data, meta, list(NEW_ENERGY_OFFSETS))
    for tag in NEW_ENERGY_OFFSETS:
        path = out / f"fwd_nominal_{tag}.npz"
        if path.exists():
            continue
        result = exp.forward(doses[tag]["p0"], c_nom, data, meta, tend)
        pulsed = apply_temporal_pulse(result.traces[allowed].astype(float), result.dt,
                                      exp.CONFIG["crb"]["pulse_fwhm_s"])
        np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=result.dt)
        exp.log(f"mismatch v2 forward {exp.PATIENT['subject']} nominal_{tag}: {result.runtime_s:.1f}s")


# --------------------------------------------------------------------------- analysis helpers
def solve(observed, templates, ranges, max_iterations=MAX_ITERATIONS):
    """Noise-free nonlinear estimate for one detector/window (src estimator, unchanged)."""
    r = estimate_continuous_range(observed, templates, ranges, initial_range_mm=0.0,
                                  max_iterations=max_iterations)
    return r["range_shift_mm"], r["saturated"], r["iterations"]


def eikonal_times(c, bragg_rc, sensors_rc, dx_m):
    """First-arrival travel time (s) from the Bragg point to each sensor pixel (fast marching)."""
    rr, cc = np.indices(c.shape)
    phi = np.hypot(rr - bragg_rc[0], cc - bragg_rc[1]) - 1.0
    t = skfmm.travel_time(phi, c, dx=dx_m, order=2)
    return np.asarray(t)[sensors_rc[:, 0], sensors_rc[:, 1]]


def choice_with_saturation(crb, bias, saturated):
    """CRB-best vs RMSE-best. A saturated detector keeps |bias| = span edge (a lower bound);
    it stays eligible as CRB-best, never as RMSE-best."""
    rmse = np.sqrt(bias ** 2 + crb ** 2)
    best_crb = int(np.argmin(crb))
    ok = np.flatnonzero(~saturated)
    row = {"crb_best": best_crb, "crb_best_saturated": bool(saturated[best_crb]),
           "bias_at_crb_best_mm": float(bias[best_crb]), "crb_at_crb_best_mm": float(crb[best_crb]),
           "rmse_at_crb_best_mm": float(rmse[best_crb]), "n_excluded_saturated": int(saturated.sum())}
    if len(ok) == 0:
        row.update({"rmse_best": None, "same": None, "rmse_best_mm": None, "rmse_regret": None,
                    "regret_is_lower_bound": None, "n_excluded_below_best": None})
        return row
    best_rmse = int(ok[np.argmin(rmse[ok])])
    row.update({"rmse_best": best_rmse, "same": best_crb == best_rmse, "rmse_best_mm": float(rmse[best_rmse]),
                "rmse_regret": float(rmse[best_crb] / rmse[best_rmse] - 1.0),
                "regret_is_lower_bound": bool(saturated[best_crb]),
                "n_excluded_below_best": int(np.sum(saturated & (rmse < rmse[best_rmse])))})
    return row


def p0_axis_peak_mm(p0, data, meta):
    """Peak position (mm beyond the target) of the laterally integrated p0 along the beam axis."""
    t, prof = exp.axis_profile(p0, np.array(meta["target_rc"]), v1.ANGLE, meta["dx_mm"],
                               data["body"].astype(bool))
    return exp.bragg_position_mm(t, prof)[0]


def monotonic_templates(order, coords):
    """Walk outward from E0 on each side (order is by energy); drop a template whose dose-Bragg range does not
    continue monotonically from the last kept one on that side, i.e. is not between its kept neighbours.
    Returns (kept order, dropped tags). Every template is kept when the ranges already increase."""
    i0 = order.index("e0")
    keep, dropped = ["e0"], []
    for side, sign in ((order[i0 + 1:], 1.0), (order[:i0][::-1], -1.0)):
        last = coords["e0"]
        for t in side:
            if sign * (coords[t] - last) > 0:
                keep.append(t)
                last = coords[t]
            else:
                dropped.append(t)
    return [t for t in order if t in keep], dropped


def kept_templates(p0_peak, coords, order=None):
    """Walk outward from E0 on each side; a template is kept only while its p0 axis peak lies within
    P0_PEAK_TOLERANCE_MM of its dose-Bragg range coordinate. The first failure drops it and every
    template further out. `order` defaults to TEMPLATE_ORDER (the monotonic subset is passed in analyse)."""
    order = TEMPLATE_ORDER if order is None else order
    i0 = order.index("e0")
    keep = ["e0"]
    for side in (order[i0 + 1:], order[:i0][::-1]):
        for t in side:
            if abs(p0_peak[t] - coords[t]) > P0_PEAK_TOLERANCE_MM:
                break
            keep.append(t)
    return [t for t in order if t in keep]


# --------------------------------------------------------------------------- analysis
def stage_analyse():
    data, meta, entry, allowed = v1.context()
    out = v1.out_dir()
    nominal_crb = np.load(exp.ROOT / "expA" / "nominal.npz")
    crb = {w: exp.to_crb(nominal_crb["fisher"] if w == "full"
                         else nominal_crb["fisher_gated"][WINDOWS.index(w)])[allowed] for w in WINDOWS}
    v1_json = json.loads((out / "mismatch.json").read_text())
    if v1_json["detectors"] != allowed.tolist():
        raise ValueError("admissible set differs from v1")
    baseline = {"crb": crb, "v1_ranges": v1_json["template_ranges_mm"],
                "linear": {n: s["linear_bias_mm"] for n, s in v1_json["scenarios"].items()},
                "index_s": {n: s["index_s"] for n, s in v1_json["scenarios"].items() if "index_s" in s},
                "index_R1_rss_s": v1_json["index_R1_rss_s"]}
    analyse(data, meta, entry, allowed, out, baseline, out / "mismatch_v2.json", "v2")


def analyse(data, meta, entry, allowed, out, baseline, out_path, tag):
    """Reference bias, checks, CRB-vs-RMSE choice and indices for one map (forwards under out/)."""
    doses = template_doses(data, meta, TEMPLATE_ORDER)
    r_true = doses["e0"]["bragg_mm"]
    all_ranges = np.array([doses[t]["bragg_mm"] - r_true for t in TEMPLATE_ORDER])
    coords = dict(zip(TEMPLATE_ORDER, all_ranges))
    mono, dropped_mono = monotonic_templates(TEMPLATE_ORDER, coords)
    for t in dropped_mono:
        exp.log(f"mismatch {tag} {exp.PATIENT['subject']}: template {t} dropped (non-monotonic range "
                f"{coords[t]:+.2f} mm)")
    ranges5 = np.array([all_ranges[TEMPLATE_ORDER.index(t)] for t in V1_ORDER])
    p0_peak = {t: p0_axis_peak_mm(doses[t]["p0"], data, meta) - r_true for t in TEMPLATE_ORDER}
    order = kept_templates(p0_peak, coords, mono)
    if len(order) < 2:
        raise ValueError(f"only {order} kept: p0 axis peaks {[round(float(p0_peak[t]), 2) for t in TEMPLATE_ORDER]} mm vs "
                         f"dose-Bragg ranges {[round(float(coords[t]), 2) for t in TEMPLATE_ORDER]} mm (p0-peak rule, "
                         f"{P0_PEAK_TOLERANCE_MM} mm); no range estimate possible")
    if np.any(np.diff([coords[t] for t in order]) <= 0):
        raise ValueError(f"kept template ranges not increasing: {[coords[t] for t in order]}")
    ranges = np.array([all_ranges[TEMPLATE_ORDER.index(t)] for t in order])
    load = lambda name: np.load(out / f"fwd_{name}.npz")  # noqa: E731
    nominal = {t: load(f"nominal_{t}")["traces"].astype(float) for t in TEMPLATE_ORDER}
    dt = float(load("nominal_e0")["dt"])
    nt = nominal["e0"].shape[1]
    tpl9 = np.stack([nominal[t] for t in order])
    tpl5 = np.stack([nominal[t] for t in V1_ORDER])

    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    c_nom = data["sound_speed"].astype(float)
    direct = exp.direct_travel_time(data, meta, bragg_mid, c_nom)[allowed]
    ends = v1.window_ends(direct, dt, nt)
    crb = baseline["crb"]
    if not np.allclose(baseline["v1_ranges"], ranges5):
        raise ValueError("v1 template ranges not reproduced")

    maps = v1.true_maps(data)
    names = list(maps)
    n_det = len(allowed)
    result = {"subject": exp.PATIENT["subject"], "detectors": allowed.tolist(),
              "arc_mm": (data["arc_px"][allowed] * meta["dx_mm"]).tolist(),
              "templates": {t: {k: doses[t][k] for k in ("energy", "bragg_mm", "r80_mm")} for t in TEMPLATE_ORDER},
              "template_order": order, "template_ranges_mm": ranges.tolist(),
              "all_template_order": TEMPLATE_ORDER, "all_template_ranges_mm": all_ranges.tolist(),
              "p0_axis_peak_mm": p0_peak, "dropped_templates": [t for t in TEMPLATE_ORDER if t not in order],
              "dropped_nonmonotonic": dropped_mono,
              "span_mm": [float(ranges[0]), float(ranges[-1])], "v1_span_mm": [float(ranges5[0]), float(ranges5[-1])],
              "r_true_mm": r_true, "max_iterations": MAX_ITERATIONS, "recheck_iterations": RECHECK_ITERATIONS,
              "crb_mm": {w: crb[w].tolist() for w in WINDOWS}, "scenarios": {}}

    # reference bias: one noise-free solve per detector / scenario / window
    est = {n: {w: np.zeros(n_det) for w in WINDOWS} for n in names}
    sat = {n: {w: np.zeros(n_det, bool) for w in WINDOWS} for n in names}
    hit_max = {n: {w: np.zeros(n_det, bool) for w in WINDOWS} for n in names}
    recheck = {n: {w: np.full(n_det, np.nan) for w in WINDOWS} for n in names}
    interp = []
    for n in names:
        s_true = load(f"true_{n}")["traces"].astype(float)
        lin = baseline["linear"][n]
        for j in range(n_det):
            for w in WINDOWS:
                k = int(ends[w][j])
                obs = s_true[j:j + 1, :k]
                e, s, it = solve(obs, tpl9[:, j:j + 1, :k], ranges)
                est[n][w][j], sat[n][w][j], hit_max[n][w][j] = e, s, it >= MAX_ITERATIONS
                if it >= MAX_ITERATIONS:
                    recheck[n][w][j] = solve(obs, tpl9[:, j:j + 1, :k], ranges, RECHECK_ITERATIONS)[0] - e
                if ranges5[0] <= lin[w][j] <= ranges5[-1]:
                    e5, s5, it5 = solve(obs, tpl5[:, j:j + 1, :k], ranges5)
                    interp.append({"scenario": n, "detector": int(allowed[j]), "window": w,
                                   "linear_v1_mm": float(lin[w][j]), "bias_9tpl_mm": float(e),
                                   "saturated_9tpl": bool(s), "bias_5tpl_mm": float(e5),
                                   "saturated_5tpl": bool(s5), "hit_max_5tpl": it5 >= MAX_ITERATIONS})
        result["scenarios"][n] = {"info": maps[n][1],
                                  "bias_mm": {w: est[n][w].tolist() for w in WINDOWS},
                                  "saturated": {w: sat[n][w].tolist() for w in WINDOWS},
                                  "hit_max_iterations": {w: hit_max[n][w].tolist() for w in WINDOWS},
                                  "recheck_shift_mm": {w: [None if np.isnan(x) else float(x) for x in recheck[n][w]]
                                                       for w in WINDOWS}}
        exp.log(f"mismatch {tag} reference {exp.PATIENT['subject']} {n} done")
    result["interpolant_check"] = interp

    # leave-one-out: dropped template as truth on the nominal map (interior kept templates only)
    loo = {}
    for tag in [t for t in LOO_TAGS if t in order[1:-1]]:
        keep = [i for i, t in enumerate(order) if t != tag]
        truth = float(ranges[order.index(tag)])
        loo[tag] = {"truth_mm": truth}
        for w in WINDOWS:
            err, s_list = np.zeros(n_det), np.zeros(n_det, bool)
            for j in range(n_det):
                k = int(ends[w][j])
                e, s, _ = solve(nominal[tag][j:j + 1, :k], tpl9[keep][:, j:j + 1, :k], ranges[keep])
                err[j], s_list[j] = e - truth, s
            loo[tag][w] = {"error_mm": err.tolist(), "saturated": s_list.tolist()}
    result["leave_one_out"] = loo

    # R1 RMS over all 30 draws; saturated draws keep the span-edge value (lower bound)
    r1 = [n for n in names if n.startswith("R1")]
    rms = {w: np.sqrt(np.mean([est[n][w] ** 2 for n in r1], 0)) for w in WINDOWS}
    n_sat_draws = {w: np.sum([sat[n][w] for n in r1], 0) for w in WINDOWS}
    result["r1_rms_bias_mm"] = {w: rms[w].tolist() for w in WINDOWS}
    result["r1_n_saturated_draws"] = {w: n_sat_draws[w].astype(int).tolist() for w in WINDOWS}

    # CRB-best vs RMSE-best with the reference bias
    choice = {}
    for w in WINDOWS:
        rows = {"R1_rms": choice_with_saturation(crb[w], rms[w], n_sat_draws[w] > 0)}
        for n in v1.S_SCENARIOS:
            rows[n] = choice_with_saturation(crb[w], est[n][w], sat[n][w])
        rows["R1_per_draw"] = [choice_with_saturation(crb[w], est[n][w], sat[n][w]) for n in r1]
        choice[w] = rows
    result["crb_vs_rmse_choice"] = choice

    # indices: bent-ray (eikonal) and straight-ray (v1 definitions)
    dx_m = meta["dx_mm"] * 1e-3
    bragg_true = exp.bragg_rc(meta, v1.ANGLE, r_true)
    sensors = data["sensors"][allowed].astype(int)
    t_nom = eikonal_times(c_nom, bragg_true, sensors, dx_m)
    d_t = {n: eikonal_times(maps[n][0], bragg_true, sensors, dx_m) - t_nom for n in names}
    T_cls, _ = v1.path_times(data, meta, bragg_true, allowed, c_nom)
    straight = {n: (sum(maps[n][1]["e"][k] * T_cls[k] for k in v1.R1_SIGMA) if n in r1
                    else np.array(baseline["index_s"][n])) for n in names}
    i_rss = np.array(baseline["index_R1_rss_s"])
    result["eikonal_t_nominal_s"] = t_nom.tolist()
    result["eikonal_dT_s"] = {n: d_t[n].tolist() for n in names}
    result["straight_index_s"] = {n: np.asarray(straight[n]).tolist() for n in names}
    dt_rms = np.sqrt(np.mean([d_t[n] ** 2 for n in r1], 0))
    result["eikonal_dT_rms_s"] = dt_rms.tolist()

    stats = {}
    for w in WINDOWS:
        clean = n_sat_draws[w] == 0
        row = {}
        for label, idx in (("bent", dt_rms), ("straight", i_rss)):
            row[f"R1_main_{label}"] = v1.spearman(idx, rms[w])
            row[f"R1_main_{label}_unsaturated_only"] = v1.spearman(idx[clean], rms[w][clean])
            per_draw, xs, ys = [], [], []
            for n in r1:
                ok = ~sat[n][w]
                x = d_t[n] if label == "bent" else straight[n]
                per_draw.append(v1.spearman(x[ok], est[n][w][ok])["rho"])
                xs.append(x[ok])
                ys.append(est[n][w][ok])
            per_draw = [x for x in per_draw if x is not None]
            row[f"R1_signed_pooled_{label}"] = v1.spearman(np.concatenate(xs), np.concatenate(ys))
            row[f"R1_signed_per_draw_{label}"] = (
                {"median": float(np.median(per_draw)), "min": float(np.min(per_draw)),
                 "max": float(np.max(per_draw)), "n_draws": len(per_draw)} if per_draw else None)
            for n in v1.S_SCENARIOS:
                x = np.abs(d_t[n] if label == "bent" else straight[n])
                ok = ~sat[n][w]
                row[f"{n}_{label}"] = v1.spearman(x[ok], np.abs(est[n][w][ok]))
                row[f"{n}_{label}_with_saturated_at_edge"] = v1.spearman(x, np.abs(est[n][w]))
        stats[w] = row
    result["index_stats"] = stats
    exp.write_json(out_path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["topas", "forward", "analyse"])
    parser.add_argument("--patient", default=None)
    args = parser.parse_args()
    exp.select_patient(args.patient)
    {"topas": stage_topas, "forward": stage_forward, "analyse": stage_analyse}[args.stage]()
