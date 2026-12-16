"""Why does RIDER-1332496276 saturate in R1 and S1 much more than the other two patients? (fixed v3 map)

Stage `describe` (Part A, no new runs) writes scratchpad/patient_difference/describe.json:
  1. tissue along the beam axis, R_true - 15 mm ... R_true + 15 mm (class per mm), distance from R_true
     to the nearest lung/air voxel proximally and distally on the axis;
  2. range coordinates and p0 axis peaks of the templates (from mismatch_v3.json), kept span;
  3. straight-path length per class from R_true to each admissible detector, beyond the 1.5 mm skin zone;
  4. expected R1 travel-time std sigma_t = sqrt(sum_c (sigma_c * T_c)^2), T_c = sum over class c of ds / c,
     fat with the soft-tissue sigma, lung 0 (nominal in R1); range equivalent sigma_t * c at R_true;
  5. S1 fat time error dT = sum over fat of ds * (1/1445 - 1/c_nom); range equivalent dT * c at R_true.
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
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

OUT = REPO / "scratchpad/patient_difference"
AXIS_HALF_MM = 15.0
CLASS_NAMES = {-1: "outside", 0: "lung/air", 1: "fat", 2: "soft", 3: "bone"}
PATH_CLASSES = ["fat", "soft_tissue", "bone_cortical", "bone_trabecular", "air_lung"]
SIGMA = {"soft_tissue": 0.036, "fat": 0.036, "bone_cortical": 0.06, "bone_trabecular": 0.06, "air_lung": 0.0}
S1_FAT_M_S = 1445.0


def axis_points(meta, r_true, t_mm):
    return np.array(meta["target_rc"])[None, :] + exp.beam_unit_rc(v1.ANGLE)[None, :] * (r_true + t_mm)[:, None] / meta["dx_mm"]


def describe_axis(data, meta, r_true):
    t = np.arange(-AXIS_HALF_MM, AXIS_HALF_MM + 1e-9, 1.0)
    cls = exp.nearest(data["classes"], axis_points(meta, r_true, t))
    fine = np.arange(-60.0, 60.0 + 1e-9, 0.25)
    lung = exp.nearest(data["classes"], axis_points(meta, r_true, fine)) == 0
    proximal = fine[(fine < 0) & lung]
    distal = fine[(fine > 0) & lung]
    return {"t_mm": t.tolist(), "class": [CLASS_NAMES[int(c)] for c in cls],
            "nearest_lung_proximal_mm": float(-proximal.max()) if len(proximal) else None,
            "nearest_lung_distal_mm": float(distal.min()) if len(distal) else None}


def path_terms(data, meta, bragg_rc, detectors):
    """Per detector and class: path length (mm) and travel time T_c (s) beyond the skin zone, plus the
    S1 fat time error (s)."""
    masks = v1.class_masks(data)
    c = data["sound_speed"].astype(float)
    dx_m = meta["dx_mm"] * 1e-3
    skip_mm = exp.CONFIG["candidates"]["skin_partial_volume_skip_mm"]
    L = {k: np.zeros(len(detectors)) for k in PATH_CLASSES}
    T = {k: np.zeros(len(detectors)) for k in PATH_CLASSES}
    s1 = np.zeros(len(detectors))
    for i, d in enumerate(detectors):
        pts, length = exp.ray_samples(np.asarray(bragg_rc, float), data["sensors"][d].astype(float))
        ds = length * dx_m / (len(pts) - 1)
        from_sensor_mm = (1.0 - np.linspace(0.0, 1.0, len(pts))) * length * meta["dx_mm"]
        keep = from_sensor_mm > skip_mm
        cs = exp.nearest(c, pts)
        for k in PATH_CLASSES:
            m = exp.nearest(masks[k], pts) & keep
            L[k][i] = float(m.sum() * ds * 1e3)
            T[k][i] = float(np.sum(ds / cs[m]))
        fat = exp.nearest(masks["fat"], pts) & keep
        s1[i] = float(np.sum(ds * (1.0 / S1_FAT_M_S - 1.0 / cs[fat])))
    return L, T, s1


def stats(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "max": float(np.max(x))}


def stage_describe():
    out = {}
    for subject in v1.SUBJECTS:
        exp.select_patient(subject)
        v3.extend_templates()
        data, meta, entry, allowed, _ = v3.fixed_context()
        r = json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())
        r_true = r["r_true_mm"]
        bragg = exp.bragg_rc(meta, v1.ANGLE, r_true)
        c_local = float(exp.nearest(data["sound_speed"], bragg[None, :])[0])
        detectors = np.array(r["detectors"])
        L, T, s1_dt = path_terms(data, meta, bragg, detectors)
        sigma_t = np.sqrt(sum((SIGMA[k] * T[k]) ** 2 for k in PATH_CLASSES))
        lo, hi = r["span_mm"]
        sat = {}
        for w in v1.WINDOWS:
            r1 = [n for n in r["scenarios"] if n.startswith("R1")]
            sat[w] = {"R1_saturated_solves": int(sum(np.sum(r["scenarios"][n]["saturated"][w]) for n in r1)),
                      "R1_solves": len(r1) * len(detectors),
                      "S1_saturated_detectors": int(np.sum(r["scenarios"]["S1_fat_1445"]["saturated"][w]))}
        range_r1 = sigma_t * c_local * 1e3
        range_s1 = s1_dt * c_local * 1e3
        out[subject] = {
            "n_adm": int(len(detectors)), "r_true_mm": r_true, "c_at_r_true_m_s": c_local,
            "axis": describe_axis(data, meta, r_true),
            "templates": {"order": r["all_template_order"], "coord_mm": r["all_template_ranges_mm"],
                          "p0_peak_mm": [r["p0_axis_peak_mm"][t] for t in r["all_template_order"]],
                          "dropped": r["dropped_templates"], "kept_span_mm": [lo, hi],
                          "p0_peak_extent_mm": [min(r["p0_axis_peak_mm"][t] for t in r["template_order"]),
                                                max(r["p0_axis_peak_mm"][t] for t in r["template_order"])]},
            "path_length_mm": {k: stats(L[k]) for k in PATH_CLASSES},
            "r1_sigma_t_ns": stats(sigma_t * 1e9), "r1_range_equiv_mm": stats(range_r1),
            "r1_fraction_2sigma_beyond_neg_edge": float(np.mean(2 * range_r1 > abs(lo))),
            "r1_fraction_2sigma_beyond_pos_edge": float(np.mean(2 * range_r1 > hi)),
            "s1_dt_ns": stats(s1_dt * 1e9), "s1_range_equiv_mm": stats(range_s1),
            "s1_fraction_beyond_neg_edge": float(np.mean(range_s1 > abs(lo))),
            "s1_fraction_beyond_pos_edge": float(np.mean(range_s1 > hi)),
            "observed_saturation": sat,
            "per_detector": {"detectors": detectors.tolist(), "path_length_mm": {k: L[k].tolist() for k in PATH_CLASSES},
                             "r1_sigma_t_s": sigma_t.tolist(), "s1_dt_s": s1_dt.tolist()},
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "describe.json").write_text(json.dumps(out, indent=1))


NOFAT_SUBJECT = "RIDER-1332496276"


def nofat_r1_maps(data):
    """The 30 v1/v3 R1 draws (same generator and order), with the fat factor set to 0 after drawing,
    so every other class keeps exactly its v3 factor."""
    c_nom = data["sound_speed"].astype(float)
    masks = v1.class_masks(data)
    rng = np.random.default_rng(v1.R1_SEED)
    for d in range(v1.R1_DRAWS):
        e = {cls: float(rng.normal(0.0, sigma)) for cls, sigma in v1.R1_SIGMA.items()}
        e["fat"] = 0.0
        c = c_nom.copy()
        for cls, value in e.items():
            c[masks[cls]] *= 1.0 + value
        yield f"R1_d{d:02d}", c, e


def stage_nofat():
    """Part B: R1 for RIDER-1332496276 with the fat error set to 0; same templates, CRB, windows,
    estimator settings and saturation rules as v3."""
    exp.select_patient(NOFAT_SUBJECT)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    v3_dir = exp.ROOT / "mismatch_v3"
    out = exp.ROOT / "mismatch_v3_nofat"
    out.mkdir(parents=True, exist_ok=True)
    r = json.loads((v3_dir / "mismatch_v3.json").read_text())
    if r["detectors"] != allowed.tolist():
        raise ValueError("admissible set differs from v3")
    p0 = v2.template_doses(data, meta, ["e0"])["e0"]["p0"]
    tend = exp.t_end(data, meta)
    draws = {}
    for name, c, e in nofat_r1_maps(data):
        draws[name] = e
        path = out / f"fwd_true_{name}.npz"
        if path.exists():
            continue
        result = exp.forward(p0, c, data, meta, tend)
        pulsed = apply_temporal_pulse(result.traces[allowed].astype(float), result.dt, exp.CONFIG["crb"]["pulse_fwhm_s"])
        np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=result.dt)
        exp.log(f"nofat forward {NOFAT_SUBJECT} {name}: {result.runtime_s:.1f}s")

    order, ranges = r["template_order"], np.array(r["template_ranges_mm"])
    tpl = np.stack([np.load(v3_dir / f"fwd_nominal_{t}.npz")["traces"].astype(float) for t in order])
    dt = float(np.load(v3_dir / "fwd_nominal_e0.npz")["dt"])
    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    direct = exp.direct_travel_time(data, meta, bragg_mid, data["sound_speed"].astype(float))[allowed]
    ends = v1.window_ends(direct, dt, tpl.shape[2])
    n_det = len(allowed)
    est = {n: {w: np.zeros(n_det) for w in v1.WINDOWS} for n in draws}
    sat = {n: {w: np.zeros(n_det, bool) for w in v1.WINDOWS} for n in draws}
    recheck = []
    for n in draws:
        s_true = np.load(out / f"fwd_true_{n}.npz")["traces"].astype(float)
        for j in range(n_det):
            for w in v1.WINDOWS:
                k = int(ends[w][j])
                e, s_, it = v2.solve(s_true[j:j + 1, :k], tpl[:, j:j + 1, :k], ranges)
                if it >= v2.MAX_ITERATIONS:
                    recheck.append(abs(v2.solve(s_true[j:j + 1, :k], tpl[:, j:j + 1, :k], ranges,
                                                v2.RECHECK_ITERATIONS)[0] - e))
                est[n][w][j], sat[n][w][j] = e, s_
        exp.log(f"nofat reference {NOFAT_SUBJECT} {n} done")

    result = {"subject": NOFAT_SUBJECT, "detectors": allowed.tolist(), "span_mm": r["span_mm"],
              "template_order": order, "draws_e": draws,
              "n_at_iteration_limit": len(recheck), "max_recheck_shift_mm": float(max(recheck)) if recheck else None,
              "windows": {}}
    r1 = [n for n in r["scenarios"] if n.startswith("R1")]
    for w in v1.WINDOWS:
        rows = {}
        for label, b_of, s_of in (("normal", lambda n: np.array(r["scenarios"][n]["bias_mm"][w]),
                                   lambda n: np.array(r["scenarios"][n]["saturated"][w])),
                                  ("fat_error_0", lambda n: est[n][w], lambda n: sat[n][w])):
            b = np.array([b_of(n) for n in r1])
            s_ = np.array([s_of(n) for n in r1])
            rms = np.sqrt(np.mean(b ** 2, 0))
            n_sat_draws = s_.sum(0)
            clean = n_sat_draws == 0
            rows[label] = {"saturated_solves": int(s_.sum()), "solves": int(s_.size),
                           "saturated_at_lower_edge": int(np.sum(s_ & (b < 0))),
                           "saturated_at_upper_edge": int(np.sum(s_ & (b > 0))),
                           "detectors_with_saturated_draw": int(np.sum(n_sat_draws > 0)),
                           "rms_bias_median_all_mm": float(np.median(rms)),
                           "rms_bias_p90_all_mm": float(np.percentile(rms, 90)),
                           "rms_bias_median_unsaturated_mm": float(np.median(rms[clean])) if clean.any() else None,
                           "n_unsaturated_detectors": int(clean.sum()),
                           "rms_bias_mm": rms.tolist(), "n_saturated_draws": n_sat_draws.astype(int).tolist()}
        result["windows"][w] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nofat.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["describe", "nofat"])
    args = parser.parse_args()
    {"describe": stage_describe, "nofat": stage_nofat}[args.stage]()
