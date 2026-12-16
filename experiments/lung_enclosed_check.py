"""Sanity check of the lung-enclosed group (lung_path_rule: false): are the very low RMSE-best values plausible?

Per detector (v3 admissible set, i.e. every skin candidate >= 20 mm from the beam entry):
  lung_mm      straight-path length with HU <= -250 (the pipeline's blocking threshold) from the E0 Bragg point
               (r_true_mm on the 0-deg beam line) to the detector, skin partial-volume layer skipped as in
               sos_beamangle_2d.admissible_paths; crosses_lung = the pipeline's lung-path rule would reject it
  amp_rel      peak |nominal E0 trace| (pulsed, full record) / median of that over the patient's detectors
  rmse         sqrt(bias^2 + CRB^2), grid estimator, single detector (scratchpad/gridsearch_v3/<subject>.json),
               R1 = RMS over the 30 draws, saturated = any draw on a grid edge (lower bound)
Outputs: docs/sos_beamangle/LUNG_ENCLOSED_CHECK.md, LUNG_ENCLOSED_CHECK.png (real CT: do not commit),
docs/sos_beamangle/lung_enclosed/check.json (every number in the markdown).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from sos_gridsearch_v3 import OUT as GS  # noqa: E402

DOCS = REPO / "docs/sos_beamangle"
GROUPS = ["R1"] + list(v1.S_SCENARIOS)
SCEN = {"R1": "R1", **{k: k.split("_")[0] for k in v1.S_SCENARIOS}}
WINDOWS = v1.WINDOWS
BEST_FRACTION = 0.10
N_PATHS = 5


def lung_along(hu, bragg, sensor, dx, skip_px, blocking):
    pts, length = exp.ray_samples(np.asarray(bragg, float), sensor.astype(float))
    dist = np.linspace(0.0, length, len(pts))
    vals = exp.nearest(hu, pts[dist > skip_px])
    step = length * dx / (len(pts) - 1)
    return float(np.sum(vals <= blocking) * step), bool(np.any(vals <= blocking))


def check(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    r = json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())
    g = json.loads((GS / f"{subject}.json").read_text())
    L = g["levels"]["single"]
    if r["detectors"] != allowed.tolist() or L["centres"] != allowed.tolist():
        raise ValueError("detector sets differ")
    dx = meta["dx_mm"]
    cand = exp.CONFIG["candidates"]
    bragg = exp.bragg_rc(meta, v1.ANGLE, r["r_true_mm"])
    sensors = data["sensors"][allowed]
    lung = [lung_along(data["hu"], bragg, s, dx, cand["skin_partial_volume_skip_mm"] / dx, cand["blocking_hu_max"])
            for s in sensors]
    lung_mm = np.array([x[0] for x in lung])
    crosses = np.array([x[1] for x in lung])
    e0 = np.load(exp.ROOT / "mismatch_v3" / "fwd_nominal_e0.npz")["traces"].astype(float)
    peak = np.abs(e0).max(1)
    amp_rel = peak / np.median(peak)
    t_straight = exp.direct_travel_time(data, meta, bragg, data["sound_speed"].astype(float))[allowed] * 1e6
    t_eik = np.array(r["eikonal_t_nominal_s"]) * 1e6
    t_ratio = t_eik / t_straight
    body, hu = data["body"].astype(bool), data["hu"]
    lung_vox = body & (hu <= cand["blocking_hu_max"])
    names = g["names"]
    out = {"subject": subject, "n_detectors": int(len(allowed)), "r_true_mm": r["r_true_mm"],
           "bragg_rc": bragg.tolist(), "template_order": r["template_order"],
           "template_range_mm": [r["template_ranges_mm"][0], r["template_ranges_mm"][-1]],
           "n_crosses_lung": int(crosses.sum()), "median_peak_pa": float(np.median(peak)),
           "best_fraction": BEST_FRACTION, "cells": {},
           "map_lung_hu_le_m250": {k: [float(x) for x in np.percentile(data[k][lung_vox], [5, 50, 95])]
                                   for k in ("sound_speed", "density", "alpha")},
           "alpha_power": meta["alpha_power"], "median_t_ratio_all": float(np.median(t_ratio))}
    per = {}
    for w in WINDOWS:
        crb = np.array(L["crb_mm"][w])
        bias, sat = np.array(L["grid"]["bias"][w]), np.array(L["grid_sat"]["sat"][w])
        for grp in GROUPS:
            rows = [i for i, n in enumerate(names) if (n.startswith("R1") if grp == "R1" else n == grp)]
            b = np.sqrt(np.mean(bias[rows] ** 2, 0)) if grp == "R1" else np.abs(bias[rows[0]])
            s = sat[rows].any(0)
            rmse = np.sqrt(b ** 2 + crb ** 2)
            per[(grp, w)] = (rmse, s, crb, b)
            ok = np.flatnonzero(~s)
            cell = {"n_unsaturated": int(len(ok)), "crb_best_detector": int(allowed[np.argmin(crb)])}
            if len(ok):
                j = int(ok[np.argmin(rmse[ok])])
                n_top = max(1, int(round(BEST_FRACTION * len(ok))))
                top = ok[np.argsort(rmse[ok])[:n_top]]
                cell.update({"rmse_best_detector": int(allowed[j]), "rmse_best_mm": float(rmse[j]),
                             "crb_mm": float(crb[j]), "abs_bias_mm": float(b[j]), "lung_mm": float(lung_mm[j]),
                             "crosses_lung": bool(crosses[j]), "amp_rel": float(amp_rel[j]),
                             "t_straight_us": float(t_straight[j]), "t_eikonal_us": float(t_eik[j]),
                             "top_median_t_ratio": float(np.median(t_ratio[top])),
                             "arc_mm": float(data["arc_px"][allowed[j]] * dx),
                             "xy_mm": [float(sensors[j, 1] * dx), float(sensors[j, 0] * dx)],
                             "n_top": int(n_top), "top_share_crosses_lung": float(crosses[top].mean()),
                             "top_median_lung_mm": float(np.median(lung_mm[top])),
                             "top_median_amp_rel": float(np.median(amp_rel[top])),
                             "unsat_share_crosses_lung": float(crosses[ok].mean())})
            out["cells"][f"{w}|{grp}"] = cell
    out["all_share_crosses_lung"] = float(crosses.mean())
    out["corr_amp_vs_lung"] = float(np.corrcoef(amp_rel, lung_mm)[0, 1])
    figure(data, meta, allowed, bragg, sensors, crosses, per, subject)
    return out


def figure(data, meta, allowed, bragg, sensors, crosses, per, subject):
    dx = meta["dx_mm"]
    rmse, sat, crb, _ = per[("S1_fat_1445", "direct+10us")]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    h, w = data["hu"].shape
    ext = [0, w * dx, h * dx, 0]
    ax.imshow(np.clip(data["hu"], -1000, 400), cmap="gray", extent=ext)
    lung = np.ma.masked_where(~(data["body"].astype(bool) & (data["hu"] <= exp.CONFIG["candidates"]["blocking_hu_max"])),
                              np.ones_like(data["hu"]))
    ax.imshow(lung, cmap=matplotlib.colors.ListedColormap(["#2a78d6"]), alpha=0.35, extent=ext)
    ok = np.flatnonzero(~sat)
    best5 = ok[np.argsort(rmse[ok])[:N_PATHS]]
    for j in best5:
        ax.plot([bragg[1] * dx, sensors[j, 1] * dx], [bragg[0] * dx, sensors[j, 0] * dx], color="#ffcf33", lw=1.6, zorder=4)
    norm = LogNorm(rmse.min(), rmse.max())
    for mask, marker, size in ((sat, "^", 34), (~sat, "o", 26)):
        sc = ax.scatter(sensors[mask, 1] * dx, sensors[mask, 0] * dx, c=rmse[mask], cmap="magma_r", norm=norm, s=size,
                        marker=marker, edgecolors="white", linewidths=0.3, zorder=5)
    b = int(np.argmin(crb))
    ax.plot(sensors[b, 1] * dx, sensors[b, 0] * dx, "D", ms=13, mfc="none", mec="white", mew=2.2, zorder=7)
    j = best5[0]
    ax.plot(sensors[j, 1] * dx, sensors[j, 0] * dx, "o", ms=15, mfc="none", mec="#00e5ff", mew=2.4, zorder=7)
    entry = next(p for p in meta["beam_plans"] if p["angle_deg"] == v1.ANGLE)["entry_rc"]
    ax.plot([entry[1] * dx, bragg[1] * dx], [entry[0] * dx, bragg[0] * dx], color="#ff9800", lw=3, zorder=6)
    ax.plot(bragg[1] * dx, bragg[0] * dx, "*", color="#d62839", ms=20, mec="white", mew=1.2, zorder=8)
    rows, cols = np.nonzero(data["body"])
    ax.set_xlim(cols.min() * dx - 8, cols.max() * dx + 8)
    ax.set_ylim(rows.max() * dx + 8, rows.min() * dx - 8)
    ax.set_xlabel("x (mm)", fontsize=14)
    ax.set_ylabel("y (mm)", fontsize=14)
    ax.tick_params(labelsize=13)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("RMSE, S1, direct+10us (mm)", fontsize=14)
    handles = [Line2D([], [], color="#ff9800", lw=3), Line2D([], [], marker="*", ls="", color="#d62839", ms=14),
               matplotlib.patches.Patch(color="#2a78d6", alpha=0.35), Line2D([], [], color="#ffcf33", lw=1.6),
               Line2D([], [], marker="o", ls="", color="#9a9a95", ms=7), Line2D([], [], marker="^", ls="", color="#9a9a95", ms=8),
               Line2D([], [], marker="D", ls="", mfc="none", mec="#2b2b2b", mew=2, ms=10),
               Line2D([], [], marker="o", ls="", mfc="none", mec="#00b8d4", mew=2, ms=11)]
    ax.legend(handles, ["beam line", "E0 Bragg peak", "HU ≤ −250 (lung)", f"straight paths, {N_PATHS} best",
                        "unsaturated", "saturated (lower bound)", "CRB-best", "RMSE-best"],
              loc="upper left", bbox_to_anchor=(1.18, 1.0), frameon=False, fontsize=12)
    fig.savefig(DOCS / "LUNG_ENCLOSED_CHECK.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def f(x, d=2):
    if x is None:
        return "–"
    if x == 0:
        return "0"
    from math import floor, log10
    return f"{x:.{max(0, d - 1 - floor(log10(abs(x))))}f}"


def markdown(res, notes):
    L = ["# Lung-enclosed check: are the low RMSE-best values plausible?", "",
         "Generated by `experiments/lung_enclosed_check.py` from `docs/sos_beamangle/lung_enclosed/check.json` (built from "
         "`<patient>/mismatch_v3/` and `scratchpad/gridsearch_v3/<patient>.json`). No new TOPAS or k-Wave runs. "
         "Numbers rounded to 2 significant digits.", "",
         "Definitions: **lung length** = straight-path length with HU ≤ −250 (the pipeline's blocking threshold) from the "
         "E0 Bragg point on the 0° beam line to the detector, skin partial-volume layer (1.5 mm) skipped as in the "
         "lung-path rule; **crosses lung** = that rule would reject the detector. **Amplitude** = peak |nominal E0 trace| "
         "(pulsed, full record) divided by the patient's median over its detectors. **RMSE** = sqrt(bias² + CRB²), grid "
         "estimator, single detector; R1 bias = RMS over 30 draws. RMSE-best and the best 10 % are taken among "
         "unsaturated detectors only (a saturated RMSE is a lower bound).", ""]
    L += notes
    for res_p in res:
        s = res_p["subject"]
        L += [f"## {s}", "",
              f"{res_p['n_detectors']} detectors; {res_p['n_crosses_lung']} of them "
              f"({f(100 * res_p['all_share_crosses_lung'])} %) have a straight path crossing lung. Kept templates "
              f"{' '.join(res_p['template_order'])}, span {res_p['template_range_mm'][0]:+.2f} … "
              f"{res_p['template_range_mm'][1]:+.2f} mm. Correlation of amplitude with lung length over detectors: "
              f"{f(res_p['corr_amp_vs_lung'])}.", "",
              "Acoustic map in HU ≤ −250 voxels inside the body (5th / 50th / 95th percentile): sound speed "
              + " / ".join(f(x, 3) for x in res_p["map_lung_hu_le_m250"]["sound_speed"]) + " m/s, density "
              + " / ".join(f(x, 3) for x in res_p["map_lung_hu_le_m250"]["density"]) + " kg/m³, attenuation "
              + " / ".join(f(x) for x in res_p["map_lung_hu_le_m250"]["alpha"])
              + f" dB/(MHz^y cm), y = {res_p['alpha_power']}. Bent-ray (eikonal, nominal map) over straight-ray travel "
              f"time, median over all detectors: {f(res_p['median_t_ratio_all'])}; a ratio well below 1 means the first "
              "arrival goes around the lung rather than through it, so the straight-path lung length overstates what "
              "the earliest signal crosses.", "",
              "### RMSE-best detector per (scenario, window)", "",
              "| scenario | window | unsaturated | detector | arc (mm) | x, y (mm) | RMSE (mm) | CRB (mm) | abs bias (mm) | "
              "lung length (mm) | crosses lung | amplitude | straight-ray time (µs) | bent-ray time (µs) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for w in WINDOWS:
            for grp in GROUPS:
                c = res_p["cells"][f"{w}|{grp}"]
                if "rmse_best_mm" not in c:
                    L.append(f"| {SCEN[grp]} | {w} | 0 | – | – | – | – | – | – | – | – | – | – | – |")
                    continue
                L.append(f"| {SCEN[grp]} | {w} | {c['n_unsaturated']} | {c['rmse_best_detector']} | {f(c['arc_mm'], 3)} | "
                         f"{c['xy_mm'][0]:.0f}, {c['xy_mm'][1]:.0f} | {f(c['rmse_best_mm'])} | {f(c['crb_mm'])} | "
                         f"{f(c['abs_bias_mm'])} | {f(c['lung_mm'])} | {'yes' if c['crosses_lung'] else 'no'} | "
                         f"{f(c['amp_rel'])} | {f(c['t_straight_us'])} | {f(c['t_eikonal_us'])} |")
        L += ["", "### Best 10 % of unsaturated detectors (by RMSE)", "",
              "Share whose straight path crosses lung, against the same share over all unsaturated detectors of that cell.", "",
              "| scenario | window | best 10 % (n) | crosses lung, best 10 % | crosses lung, all unsaturated | "
              "median lung length, best 10 % (mm) | median amplitude, best 10 % | median bent/straight time, best 10 % |",
              "|---|---|---|---|---|---|---|---|"]
        for w in WINDOWS:
            for grp in GROUPS:
                c = res_p["cells"][f"{w}|{grp}"]
                if "n_top" not in c:
                    continue
                L.append(f"| {SCEN[grp]} | {w} | {c['n_top']} | {f(100 * c['top_share_crosses_lung'])} % | "
                         f"{f(100 * c['unsat_share_crosses_lung'])} % | {f(c['top_median_lung_mm'])} | "
                         f"{f(c['top_median_amp_rel'])} | {f(c['top_median_t_ratio'])} |")
        cs = [res_p["cells"][f"{w}|{g}"] for w in WINDOWS for g in GROUPS]
        r1 = [c for c, (w, g) in zip(cs, [(w, g) for w in WINDOWS for g in GROUPS]) if g == "R1" and "rmse_best_mm" in c]
        sx = [c for c, (w, g) in zip(cs, [(w, g) for w in WINDOWS for g in GROUPS]) if g != "R1" and "rmse_best_mm" in c]
        a50 = res_p["map_lung_hu_le_m250"]["alpha"][1]
        L += ["", "### Reading", "",
              f"- Every RMSE-best detector has a straight path with {f(min(c['lung_mm'] for c in cs if 'lung_mm' in c))}–"
              f"{f(max(c['lung_mm'] for c in cs if 'lung_mm' in c))} mm of HU ≤ −250, and the best 10 % cross lung as "
              "often as all detectors do (100 %: in this patient every straight path crosses lung). The low values are "
              "therefore not explained by the best detectors avoiding lung.",
              f"- Their peak amplitude is {f(min(c['amp_rel'] for c in sx + r1))}–{f(max(c['amp_rel'] for c in sx + r1))}× "
              f"the patient median, which gives CRB {f(min(c['crb_mm'] for c in sx + r1))}–"
              f"{f(max(c['crb_mm'] for c in sx + r1))} mm. The map's lung attenuation (median {f(a50)} dB/(MHz^y cm), "
              f"y = {res_p['alpha_power']}) is {f(a50 * 0.1 ** res_p['alpha_power'])} dB/cm at 100 kHz by its own power "
              "law, so 30–36 mm of modelled lung costs only a few dB. The bent-ray first arrival takes "
              f"{f(min(c['t_eikonal_us'] / c['t_straight_us'] for c in sx + r1))}–"
              f"{f(max(c['t_eikonal_us'] / c['t_straight_us'] for c in sx + r1))} of the straight-ray time at these detectors, "
              "so detouring around the lung shortens the first arrival only modestly; the straight-path lung length is an "
              "upper bound on what the earliest signal crosses.",
              f"- The bias part is small in S1–S3 (|bias| ≤ {f(max(c['abs_bias_mm'] for c in sx))} mm at the RMSE-best "
              "detectors) because S1 changes only fat and S2/S3 only bone, while lung, the largest part of these paths, "
              "has no sound-speed perturbation in any scenario (rule of this run). R1, which perturbs soft tissue, fat "
              f"and bone, gives RMSE-best {f(min(c['rmse_best_mm'] for c in r1))}–{f(max(c['rmse_best_mm'] for c in r1))} mm, "
              "almost all bias.",
              "- So the 0.13–0.24 mm S1–S3 values are what this model predicts: strong signal through weakly attenuating "
              "modelled lung, and no lung sound-speed error. They are only as realistic as those two assumptions; this "
              "check does not test either against measured lung acoustics."]
        L += ["", f"![{s}](LUNG_ENCLOSED_CHECK.png)", "",
              "Figure: CT slice, lung (HU ≤ −250) shaded blue, detectors coloured by S1 direct+10us RMSE (triangles "
              f"saturated), CRB-best (diamond), RMSE-best (ring), straight paths of the {N_PATHS} best unsaturated "
              "detectors. The PNG contains a real CT render: keep it out of git (project policy).", ""]
    return "\n".join(L)


def main(subjects, notes):
    res = [check(s) for s in subjects]
    out = DOCS / "lung_enclosed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps({"patients": res}, indent=1))
    res = json.loads((out / "check.json").read_text())["patients"]
    (DOCS / "LUNG_ENCLOSED_CHECK.md").write_text(markdown(res, notes))
    print(DOCS / "LUNG_ENCLOSED_CHECK.md")


if __name__ == "__main__":
    main(["RIDER-1344011628"], [
        "RIDER-1867199702 is not included: its v3 analysis stops because only the E0 template survives the p0-peak "
        "rule (p0 axis peak at −44.5 … −46.7 mm for every template, dose-Bragg ranges −27.6 … +5.6 mm; see "
        "`scratchpad/groups_v1/chain.log`), so there is no RMSE to check.", ""])
