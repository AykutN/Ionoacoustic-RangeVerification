"""Range bias from a wrong SoS map, per detector, and a CT-only path index (2D, beam 0 deg).

The estimator always uses the NOMINAL map (Experiment A map). The measured signal comes
from a TRUE map: R1 random per class (30 draws) or S1-S3 fixed offsets. Density and
attenuation stay nominal. Reuses experiments/sos_beamangle_2d.py for every definition
(slices, targets, candidates, admissible sets, gates, forward solver).

Stages (resumable; outputs under <patient ROOT>/mismatch/):
    topas     TOPAS at E0-2, E0, E0+2 MeV (E0 = Experiment A energy; E0 +/- 1 cached)
    forward   nominal forwards of the 5 template doses + true-map forwards of p0(E0)
    analyse   linear bias, nonlinear check, path index, statistics -> mismatch.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
from src.maps.rider_acoustic import BONE_CORTICAL, BONE_TRABECULAR  # noqa: E402
from src.metric.rider_path_composition import estimate_continuous_range  # noqa: E402
from src.pipeline.rider_baseline import build_p0  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

SUBJECTS = ["RIDER-1346917136", "RIDER-1332496276", "RIDER-1532432635"]
# Added after v3; TOPAS seeds index SUBJECTS + EXTRA_SUBJECTS so the first three keep their seeds.
EXTRA_SUBJECTS = ["RIDER-3115188676"]
# Anatomy-group patients (config extra_patients with a `group` key). Kept out of EXTRA_SUBJECTS so the 4-patient
# multidet/figure scripts are unchanged; appended to SEED_ORDER so every earlier seed is unchanged.
GROUP_SUBJECTS = ["RIDER-3023568408", "RIDER-2655999012", "RIDER-3152132495", "RIDER-9762593735",
                  "RIDER-8509201188", "RIDER-1344011628", "RIDER-1867199702", "RIDER-2669524182"]
# Selector held-out test patients, appended after GROUP_SUBJECTS so every earlier seed is unchanged.
SELECTOR_SUBJECTS = ["RIDER-2619750334", "RIDER-1129164940", "RIDER-2016615262", "RIDER-1225316081"]
SEED_ORDER = SUBJECTS + EXTRA_SUBJECTS + GROUP_SUBJECTS + SELECTOR_SUBJECTS
ANGLE = 0.0
NEW_ENERGY_OFFSETS = {"m2": -2.0, "e0": 0.0, "p2": 2.0}
TEMPLATE_ORDER = ["m2", "m1", "e0", "p1", "p2"]
R1_SIGMA = {"soft_tissue": 0.036, "fat": 0.036, "bone_cortical": 0.06, "bone_trabecular": 0.06}
R1_DRAWS = 30
R1_SEED = 20261011
S_SCENARIOS = {"S1_fat_1445": ("fat_absolute", 1445.0),
               "S2_bone_minus19": ("bone_scale", 0.81),
               "S3_bone_minus28": ("bone_scale", 0.72)}
N_CHECK = 10
CHECK_SEED = 20261012
NOISE_TRIALS = 400
NOISE_SEED = 20261013
WINDOWS = ["direct+10us", "direct+30us", "full"]
INDEX_CLASSES = ["soft_tissue", "fat", "bone_cortical", "bone_trabecular", "air_lung"]


def out_dir():
    path = exp.ROOT / "mismatch"
    path.mkdir(parents=True, exist_ok=True)
    return path


def class_masks(data):
    """Index/perturbation classes: Experiment A classes with bone split by pipeline label."""
    classes, labels = data["classes"], data["labels"]
    return {"air_lung": classes == 0, "fat": classes == 1, "soft_tissue": classes == 2,
            "bone_cortical": (classes == 3) & (labels == BONE_CORTICAL),
            "bone_trabecular": (classes == 3) & (labels == BONE_TRABECULAR)}


def context():
    data, meta = exp.load_context()
    summary = json.loads((exp.ROOT / "topas_summary.json").read_text())
    entry = summary[f"{ANGLE:05.1f}"]
    path_ok, far = exp.admissible(data, meta, ANGLE, entry["bragg_mid_mm"],
                                  exp.CONFIG["candidates"]["entrance_exclusion_mm"])
    if not exp.PATIENT.get("lung_path_rule", True):
        path_ok[:] = True
    allowed = np.flatnonzero(path_ok & far)
    return data, meta, entry, allowed


# --------------------------------------------------------------------------- TOPAS
def stage_topas():
    data, meta, entry, _ = context()
    e0 = entry["energy_corrected_mev"]
    for k, (tag, offset) in enumerate(NEW_ENERGY_OFFSETS.items()):
        exp.log(f"mismatch TOPAS {exp.PATIENT['subject']} {tag} E={e0 + offset:.3f}")
        exp.run_topas_case(f"mm_a000_{tag}", ANGLE, e0 + offset, 400000 + 10 * SEED_ORDER.index(
            exp.PATIENT["subject"]) + k, exp.CONFIG["beam"]["histories_production"], meta)


def template_doses(data, meta):
    names = {"m2": "mm_a000_m2", "m1": "prod_a000_minus", "e0": "mm_a000_e0",
             "p1": "prod_a000_plus", "p2": "mm_a000_p2"}
    body = data["body"].astype(bool)
    target = np.array(meta["target_rc"])
    out = {}
    for tag in TEMPLATE_ORDER:
        slab = dict(np.load(exp.ROOT / "topas" / names[tag] / "slab.npz"))
        dose = exp.dose_slice(slab, meta) * exp.protons_per_pulse() / float(slab["histories"])
        t, prof = exp.axis_profile(exp.dose_slice(slab, meta), target, ANGLE, meta["dx_mm"], body)
        bragg, r80 = exp.bragg_position_mm(t, prof)
        out[tag] = {"p0": build_p0(dose, data["density"], body, gamma=exp.CONFIG["source"]["gamma"]),
                    "energy": float(slab["energy"]), "bragg_mm": bragg, "r80_mm": r80}
    return out


# --------------------------------------------------------------------------- maps
def true_maps(data):
    """name -> (sound speed map, per-class factor dict or description)."""
    c_nom = data["sound_speed"].astype(float)
    masks = class_masks(data)
    rng = np.random.default_rng(R1_SEED)
    maps = {}
    for d in range(R1_DRAWS):
        e = {cls: float(rng.normal(0.0, sigma)) for cls, sigma in R1_SIGMA.items()}
        c = c_nom.copy()
        for cls, value in e.items():
            c[masks[cls]] *= 1.0 + value
        maps[f"R1_d{d:02d}"] = (c, {"e": e})
    for name, (kind, value) in S_SCENARIOS.items():
        c = c_nom.copy()
        if kind == "fat_absolute":
            c[masks["fat"]] = value
        else:
            bone = masks["bone_cortical"] | masks["bone_trabecular"]
            c[bone] *= value
        maps[name] = (c, {"kind": kind, "value": value})
    return maps


# --------------------------------------------------------------------------- forwards
def stage_forward():
    data, meta, entry, allowed = context()
    out = out_dir()
    tend = exp.t_end(data, meta)
    c_nom = data["sound_speed"].astype(float)
    doses = template_doses(data, meta)

    def run(name, source, c):
        path = out / f"fwd_{name}.npz"
        if path.exists():
            return
        result = exp.forward(source, c, data, meta, tend)
        pulsed = apply_temporal_pulse(result.traces[allowed].astype(float), result.dt,
                                      exp.CONFIG["crb"]["pulse_fwhm_s"])
        np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=result.dt)
        exp.log(f"mismatch forward {exp.PATIENT['subject']} {name}: {result.runtime_s:.1f}s")

    for tag in TEMPLATE_ORDER:
        run(f"nominal_{tag}", doses[tag]["p0"], c_nom)
    for name, (c, _) in true_maps(data).items():
        run(f"true_{name}", doses["e0"]["p0"], c)


# --------------------------------------------------------------------------- analysis helpers
def window_ends(direct_s, dt, nt):
    ends = {}
    for gate, name in zip(exp.CONFIG["crb"]["gates_after_direct_s"], WINDOWS[:2]):
        ends[name] = np.clip(((direct_s + gate) / dt).astype(int) + 1, 1, nt)
    ends["full"] = np.full(len(direct_s), nt)
    return ends


def path_times(data, meta, bragg, detectors, c):
    """Per class, nominal straight-ray travel time T_class = sum ds / c (s) from the Bragg
    point to each detector, and path length L_class (mm)."""
    masks = class_masks(data)
    dx_m = meta["dx_mm"] * 1e-3
    T = {k: np.zeros(len(detectors)) for k in INDEX_CLASSES}
    L = {k: np.zeros(len(detectors)) for k in INDEX_CLASSES}
    for i, d in enumerate(detectors):
        pts, length = exp.ray_samples(np.asarray(bragg, float), data["sensors"][d].astype(float))
        ds = length * dx_m / (len(pts) - 1)
        cs = exp.nearest(c, pts)
        for k in INDEX_CLASSES:
            m = exp.nearest(masks[k], pts)
            T[k][i] = float(np.sum(ds / cs[m]))
            L[k][i] = float(np.sum(m) * ds * 1e3)
    return T, L


def s_index(data, meta, bragg, detectors, c_nom, c_true):
    """Plain-sum index I = sum over path of dc / c^2 ds (s) for a fixed-offset scenario."""
    dx_m = meta["dx_mm"] * 1e-3
    out = np.zeros(len(detectors))
    for i, d in enumerate(detectors):
        pts, length = exp.ray_samples(np.asarray(bragg, float), data["sensors"][d].astype(float))
        ds = length * dx_m / (len(pts) - 1)
        cn, ct = exp.nearest(c_nom, pts), exp.nearest(c_true, pts)
        out[i] = float(np.sum((ct - cn) / cn ** 2 * ds))
    return out


def spearman(a, b):
    if len(a) < 3 or np.allclose(np.std(a), 0) or np.allclose(np.std(b), 0):
        return {"rho": None, "p": None, "n": int(len(a))}
    r = spearmanr(a, b)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(a))}


def check_detectors(crb_by_window, allowed):
    chosen = []
    for w in WINDOWS:
        order = allowed[np.argsort(crb_by_window[w][allowed])]
        for d in (order[0], order[len(order) // 2], order[-1]):
            if int(d) not in chosen:
                chosen.append(int(d))
    rng = np.random.default_rng(CHECK_SEED)
    pool = [int(d) for d in allowed if int(d) not in chosen]
    rng.shuffle(pool)
    chosen += pool[:max(0, N_CHECK - len(chosen))]
    return chosen


# --------------------------------------------------------------------------- analysis
def stage_analyse():
    data, meta, entry, allowed = context()
    out = out_dir()
    doses = template_doses(data, meta)
    r_true = doses["e0"]["bragg_mm"]
    ranges = np.array([doses[t]["bragg_mm"] - r_true for t in TEMPLATE_ORDER])
    if np.any(np.diff(ranges) <= 0):
        raise ValueError(f"template ranges not increasing: {ranges}")
    load = lambda name: np.load(out / f"fwd_{name}.npz")  # noqa: E731
    nominal = {t: load(f"nominal_{t}")["traces"].astype(float) for t in TEMPLATE_ORDER}
    dt = float(load("nominal_e0")["dt"])
    nt = nominal["e0"].shape[1]

    cached = np.load(exp.ROOT / "expA" / "nominal_traces.npz")
    if cached["traces"].shape[1] != nt or abs(float(cached["dt"]) - dt) > 1e-15:
        raise ValueError("cached derivative traces and new forwards use different time grids")
    g = apply_temporal_pulse(cached["traces"][allowed].astype(float), dt, exp.CONFIG["crb"]["pulse_fwhm_s"])

    bragg_mid = exp.bragg_rc(meta, ANGLE, entry["bragg_mid_mm"])
    c_nom = data["sound_speed"].astype(float)
    direct = exp.direct_travel_time(data, meta, bragg_mid, c_nom)[allowed]
    ends = window_ends(direct, dt, nt)
    masks_t = {w: np.arange(nt)[None, :] < ends[w][:, None] for w in WINDOWS}

    nominal_crb = np.load(exp.ROOT / "expA" / "nominal.npz")
    crb = {w: exp.to_crb(nominal_crb["fisher"] if w == "full"
                         else nominal_crb["fisher_gated"][WINDOWS.index(w)]) for w in WINDOWS}

    # QA: cached derivative vs finite difference of the new E0 +/- 1 nominal templates
    fd = (nominal["p1"] - nominal["m1"]) / (doses["p1"]["bragg_mm"] - doses["m1"]["bragg_mm"])
    qa = {"g_vs_fd_relative_l2": float(np.linalg.norm(g - fd) / np.linalg.norm(g)),
          "e0_bragg_minus_expA_mid_mm": float(r_true - entry["bragg_mid_mm"])}

    maps = true_maps(data)
    bragg_true = exp.bragg_rc(meta, ANGLE, r_true)
    T, L = path_times(data, meta, bragg_true, allowed, c_nom)
    result = {"subject": exp.PATIENT["subject"], "angle_deg": ANGLE, "detectors": allowed.tolist(),
              "arc_mm": (data["arc_px"][allowed] * meta["dx_mm"]).tolist(),
              "templates": {t: {k: doses[t][k] for k in ("energy", "bragg_mm", "r80_mm")} for t in TEMPLATE_ORDER},
              "template_ranges_mm": ranges.tolist(), "r_true_mm": r_true, "qa": qa,
              "crb_mm": {w: crb[w][allowed].tolist() for w in WINDOWS},
              "path_length_mm": {k: v.tolist() for k, v in L.items()},
              "path_time_s": {k: v.tolist() for k, v in T.items()},
              "scenarios": {}}

    # linear bias for every scenario / window / admissible detector
    def linear_bias(s_true):
        d = s_true - nominal["e0"]
        return {w: (np.sum(g * d * masks_t[w], 1) / np.sum(g * g * masks_t[w], 1)) for w in WINDOWS}

    lin = {}
    for name, (c_true, info) in maps.items():
        s_true = load(f"true_{name}")["traces"].astype(float)
        lin[name] = linear_bias(s_true)
        entry_s = {"info": info, "linear_bias_mm": {w: lin[name][w].tolist() for w in WINDOWS}}
        if name.startswith("S"):
            entry_s["index_s"] = s_index(data, meta, bragg_true, allowed, c_nom, c_true).tolist()
        result["scenarios"][name] = entry_s

    # path index statistics
    stats = {}
    r1 = [n for n in maps if n.startswith("R1")]
    i_rss = np.sqrt(sum((R1_SIGMA[k] * T[k]) ** 2 for k in R1_SIGMA))
    result["index_R1_rss_s"] = i_rss.tolist()
    for w in WINDOWS:
        bias_mat = np.array([lin[n][w] for n in r1])  # draws x detectors
        rms = np.sqrt(np.mean(bias_mat ** 2, 0))
        signed_idx = np.array([sum(maps[n][1]["e"][k] * T[k] for k in R1_SIGMA) for n in r1])
        per_draw = [spearman(signed_idx[i], bias_mat[i])["rho"] for i in range(len(r1))]
        per_draw = [x for x in per_draw if x is not None]
        stats[w] = {"R1_rms_vs_rss": spearman(i_rss, rms),
                    "R1_signed_pooled": spearman(signed_idx.ravel(), bias_mat.ravel()),
                    "R1_signed_per_draw_rho": {"median": float(np.median(per_draw)),
                                               "min": float(np.min(per_draw)), "max": float(np.max(per_draw)),
                                               "n_draws": len(per_draw)}}
        for name in S_SCENARIOS:
            idx = np.array(result["scenarios"][name]["index_s"])
            stats[w][name] = spearman(np.abs(idx), np.abs(lin[name][w]))
        result.setdefault("r1_rms_bias_mm", {})[w] = rms.tolist()
    result["index_stats"] = stats

    # CRB-best vs RMSE-best (linear: std = noise-only CRB)
    choice = {}
    for w in WINDOWS:
        c_adm = crb[w][allowed]
        best_crb = int(np.argmin(c_adm))
        rows = {}
        bias_sets = {"R1_rms": np.array(result["r1_rms_bias_mm"][w])}
        bias_sets.update({n: lin[n][w] for n in S_SCENARIOS})
        for name, b in bias_sets.items():
            rmse = np.sqrt(b ** 2 + c_adm ** 2)
            best_rmse = int(np.argmin(rmse))
            rows[name] = {"crb_best_detector": int(allowed[best_crb]), "rmse_best_detector": int(allowed[best_rmse]),
                          "same": best_crb == best_rmse, "rmse_at_crb_best_mm": float(rmse[best_crb]),
                          "rmse_best_mm": float(rmse[best_rmse]), "bias_at_crb_best_mm": float(b[best_crb]),
                          "crb_at_crb_best_mm": float(c_adm[best_crb]),
                          "rmse_regret": float(rmse[best_crb] / rmse[best_rmse] - 1.0)}
        regrets = []
        for n in r1:
            rmse = np.sqrt(lin[n][w] ** 2 + c_adm ** 2)
            regrets.append(float(rmse[best_crb] / rmse.min() - 1.0))
        rows["R1_per_draw_regret"] = {"median": float(np.median(regrets)),
                                      "p90": float(np.percentile(regrets, 90)), "max": float(np.max(regrets)),
                                      "n_same": int(sum(r == 0.0 for r in regrets))}
        choice[w] = rows
    result["crb_vs_rmse_choice"] = choice

    # nonlinear check at N_CHECK detectors
    check = check_detectors(crb, allowed)
    result["check_detectors"] = check
    col = {int(d): i for i, d in enumerate(allowed)}
    sigma_sample = exp.CONFIG["crb"]["noise_rms_pa"] * np.sqrt(exp.CONFIG["crb"]["noise_reference_dt_s"] / dt)
    templates = np.stack([nominal[t] for t in TEMPLATE_ORDER])  # T x S x time
    rng = np.random.default_rng(NOISE_SEED)
    nl = []
    for name in ["nominal_control"] + list(maps):
        s_true = nominal["e0"] if name == "nominal_control" else load(f"true_{name}")["traces"].astype(float)
        for d in check:
            j = col[d]
            for w in WINDOWS:
                n_t = int(ends[w][j])
                tpl = templates[:, j:j + 1, :n_t]
                clean = s_true[j:j + 1, :n_t]
                est, sat = [], 0
                for _ in range(NOISE_TRIALS):
                    obs = clean + rng.normal(0.0, sigma_sample, clean.shape)
                    r = estimate_continuous_range(obs, tpl, ranges, initial_range_mm=0.0, max_iterations=20)
                    if r["saturated"]:
                        sat += 1
                    else:
                        est.append(r["range_shift_mm"])
                est = np.array(est)
                lin_b = 0.0 if name == "nominal_control" else float(lin[name][w][j])
                nl_b = float(est.mean()) if len(est) else None
                row = {"scenario": name, "detector": d, "window": w, "n_trials": NOISE_TRIALS,
                       "n_saturated": sat, "nonlinear_bias_mm": nl_b,
                       "nonlinear_std_mm": float(est.std(ddof=1)) if len(est) > 1 else None,
                       "nonlinear_bias_se_mm": float(est.std(ddof=1) / np.sqrt(len(est))) if len(est) > 1 else None,
                       "crb_mm": float(crb[w][d]), "linear_bias_mm": lin_b}
                row["abs_diff_mm"] = None if nl_b is None else abs(nl_b - lin_b)
                row["rel_diff"] = (None if nl_b is None or lin_b == 0.0 else abs(nl_b - lin_b) / abs(lin_b))
                row["disagree_gt20pct"] = bool(row["rel_diff"] is not None and row["rel_diff"] > 0.2)
                nl.append(row)
        exp.log(f"mismatch nonlinear {exp.PATIENT['subject']} {name} done")
    result["nonlinear_check"] = nl
    exp.write_json(out / "mismatch.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["topas", "forward", "analyse"])
    parser.add_argument("--patient", default=None)
    args = parser.parse_args()
    exp.select_patient(args.patient)
    {"topas": stage_topas, "forward": stage_forward, "analyse": stage_analyse}[args.stage]()
