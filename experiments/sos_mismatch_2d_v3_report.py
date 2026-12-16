"""v2 vs v3 side by side (sections 3, 4, 5 of MISMATCH_RESULTS_v2.md).

Reads <patient ROOT>/mismatch/mismatch_v2.json and <patient ROOT>/mismatch_v3/mismatch_v3.json,
writes docs/sos_beamangle/mismatch_v3/summary.json and docs/sos_beamangle/MISMATCH_RESULTS_v3.md.
Every number in the markdown is read from summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
from src.maps.rider_acoustic import FREE_AIR  # noqa: E402
from rider_acoustic_fixed import SKIN_EDGE_MM, SOFT  # noqa: E402
from sos_mismatch_2d import S_SCENARIOS, SUBJECTS, WINDOWS  # noqa: E402
from sos_mismatch_2d_v2_report import bias_rows, choice_rows, f, sp  # noqa: E402

DOCS = REPO / "docs/sos_beamangle"
OUT = DOCS / "mismatch_v3"
VERSIONS = ("v2", "v3")


def load(subject):
    exp.select_patient(subject)
    return {"v2": json.loads((exp.ROOT / "mismatch" / "mismatch_v2.json").read_text()),
            "v3": json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())}


def signal_check(subject, r):
    """Nominal E0 signal and CRB, v3 vs v2, for sensors within 1 px of a v2 FREE_AIR voxel and the rest."""
    exp.select_patient(subject)
    data, _, _, allowed = v1.context()
    near = binary_dilation(data["labels"] == FREE_AIR, iterations=1)
    sensors = data["sensors"][allowed].astype(int)
    on = near[sensors[:, 0], sensors[:, 1]]
    a = np.load(exp.ROOT / "mismatch" / "fwd_nominal_e0.npz")["traces"].astype(float)
    b = np.load(exp.ROOT / "mismatch_v3" / "fwd_nominal_e0.npz")["traces"].astype(float)
    signal = np.sqrt((b ** 2).sum(1) / (a ** 2).sum(1))
    rows = []
    for group, mask in (("within 1 px of v2 FREE_AIR", on), ("other", ~on)):
        row = {"group": group, "n": int(mask.sum()),
               "median_signal_rms_ratio": float(np.median(signal[mask])) if mask.any() else None}
        for w in WINDOWS:
            ratio = np.array(r["v2"]["crb_mm"][w]) / np.array(r["v3"]["crb_mm"][w])
            row[f"median_crb_ratio_{w}"] = float(np.median(ratio[mask])) if mask.any() else None
        rows.append(row)
    return {"n_adm": len(allowed), "rows": rows}


def recheck(r):
    rows = []
    for w in WINDOWS:
        shift = [abs(v) for n in r["scenarios"] for v in r["scenarios"][n]["recheck_shift_mm"][w] if v is not None]
        rows.append({"window": w, "n": len(shift), "max": float(max(shift)) if shift else None})
    return rows


def summarise(results):
    s = {"map_changes": {}, "templates": {}, "bias": {}, "choice": {}, "per_draw": {}, "index": {},
         "recheck": {}, "totals": {}, "signal": {}}
    for subject, r in results.items():
        s["map_changes"][subject] = r["v3"]["map_changes"]
        s["templates"][subject] = {v: {"dropped": r[v]["dropped_templates"], "span_mm": r[v]["span_mm"],
                                       "order": r[v]["all_template_order"],
                                       "energies_mev": {t: r[v]["templates"][t]["energy"] for t in r[v]["all_template_order"]},
                                       "coord_mm": dict(zip(r[v]["all_template_order"], r[v]["all_template_ranges_mm"])),
                                       "p0_peak_mm": r[v]["p0_axis_peak_mm"]}
                                   for v in VERSIONS}
        s["bias"][subject] = {v: bias_rows(r[v]) for v in VERSIONS}
        s["choice"][subject], s["per_draw"][subject] = {}, {}
        for v in VERSIONS:
            s["choice"][subject][v], s["per_draw"][subject][v] = choice_rows(r[v])
        s["index"][subject] = {v: r[v]["index_stats"] for v in VERSIONS}
        s["recheck"][subject] = {v: recheck(r[v]) for v in VERSIONS}
        s["signal"][subject] = signal_check(subject, r)
    for v in VERSIONS:
        cells = [x for subject in results for x in s["choice"][subject][v]]
        s["totals"][v] = {"n_cells": len(cells), "n_same": sum(bool(x["same"]) for x in cells),
                          "n_crb_best_saturated": sum(x["crb_best_saturated"] for x in cells)}
    return s


def bound(value, lower):
    if not lower:
        return f(value)
    return ("≥ " if value > 0 else "≤ ") + f(value)


def added(t):
    tags = [x for x in t["v3"]["order"] if x not in t["v2"]["order"]]
    return ", ".join(f"{x} ({t['v3']['energies_mev'][x]:.2f} MeV, coord {t['v3']['coord_mm'][x]:+.2f} mm, "
                     f"p0 peak {t['v3']['p0_peak_mm'][x]:+.2f} mm)" for x in tags) or "none"


def regret(x):
    if x["rmse_regret"] is None:
        return "—"
    lb = "≥ " if x["crb_best_saturated"] else ""
    return f"{lb}{x['rmse_regret']:.4f}" + (" ⚑" if x["crb_best_saturated"] else "")


def same(x):
    return "—" if x["same"] is None else ("yes" if x["same"] else "no")


def markdown(s):
    L = ["# SoS-mismatch range bias, v3: v2 rerun on the fixed lung / FREE_AIR map", "",
         "Generated by `experiments/sos_mismatch_2d_v3_report.py` from the per-patient `mismatch_v2.json` and "
         "`mismatch_v3/mismatch_v3.json`, via `docs/sos_beamangle/mismatch_v3/summary.json`. Numbers are reported "
         "without judging their size. Definitions are those of MISMATCH_RESULTS_v2.md; choices: ASSUMPTIONS.md "
         "sections H and I.", "",
         "## 0. What changed between v2 and v3", "",
         "v3 changes **two** things in the nominal acoustic map, and therefore in every true map built from it "
         "(`experiments/rider_acoustic_fixed.py`; src/ is unchanged). Both apply only to body voxels that are not "
         "bone, not in the lung mask and have −900 < HU ≤ −250, which v2 labelled FREE_AIR (1.14 kg/m³, 353 m/s):",
         "",
         f"1. **Interior lung-band voxels** (more than {SKIN_EDGE_MM:g} mm from the body boundary) → lung branch "
         "(density from HU, lung speed model).",
         f"2. **Skin-edge layer** (within {SKIN_EDGE_MM:g} mm of the body boundary; skin/air partial volume) → soft "
         f"tissue with the nominal soft-tissue values ({SOFT['sound_speed_m_s']:g} m/s, {SOFT['density_kg_m3']:g} "
         "kg/m³), not HU-derived density.", "",
         "Templates: as v2, plus any per-patient template added in v3 (`EXTRA_TEMPLATES` in "
         "`experiments/sos_mismatch_2d_v3.py`; ASSUMPTIONS.md I-4), subject to the same drop rule.", "",
         "Voxels with HU ≤ −900 outside the lung mask stay FREE_AIR (internal gas). TOPAS doses are reused; p0 is "
         "rebuilt with the fixed density, so templates, true signals, CRB and derivative are all recomputed. The "
         "CRB is computed from the new E0 ± 1 MeV forwards with the Experiment A definition; on the v2 map this "
         "reproduces the cached Experiment A CRB (ASSUMPTIONS.md I-3).", "",
         "| subject | FREE_AIR v2 | FREE_AIR v3 | → lung | → soft tissue (skin edge) | voxels with changed speed | templates added in v3 | dropped templates v2 | dropped v3 | span v2 (mm) | span v3 (mm) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for subject, m in s["map_changes"].items():
        t = s["templates"][subject]
        L.append(f"| {subject} | {m['free_air_v2']} | {m['free_air_v3']} | {m['to_lung']} | {m['to_soft_tissue_skin_edge']} | "
                 f"{m['changed_sound_speed']} | {added(t)} | {', '.join(t['v2']['dropped']) or 'none'} | "
                 f"{', '.join(t['v3']['dropped']) or 'none'} | "
                 f"[{t['v2']['span_mm'][0]:+.2f}, {t['v2']['span_mm'][1]:+.2f}] | "
                 f"[{t['v3']['span_mm'][0]:+.2f}, {t['v3']['span_mm'][1]:+.2f}] |")
    L += ["", "Effect of the map change on the nominal signal and the CRB. Sensors are split by whether their "
          "pixel is within 1 px of a voxel that v2 labelled FREE_AIR. Signal ratio = RMS of the v3 nominal E0 trace "
          "/ RMS of the v2 trace (pulsed, full record). CRB ratio = v2 CRB / v3 CRB at the same detector (> 1: "
          "lower CRB in v3). Medians over the group.", "",
          "| subject | sensor group | n of n adm. | signal RMS v3/v2 | CRB v2/v3 direct+10us | CRB v2/v3 direct+30us | CRB v2/v3 full |",
          "|---|---|---|---|---|---|---|"]
    for subject, sig in s["signal"].items():
        for x in sig["rows"]:
            L.append(f"| {subject} | {x['group']} | {x['n']} of {sig['n_adm']} | {f(x['median_signal_rms_ratio'])} | "
                     + " | ".join(f(x[f'median_crb_ratio_{w}']) for w in WINDOWS) + " |")
    L += ["", "Experiment A, v1 and v2 used the v2 map, so their CRB values include this effect.", "",
          "Solves that hit the 400-iteration limit, re-solved with 2000 (largest change, all 33 scenarios):", "",
          "| subject | window | v2 at limit | v2 max \\|change\\| (mm) | v3 at limit | v3 max \\|change\\| (mm) |",
          "|---|---|---|---|---|---|"]
    for subject, r in s["recheck"].items():
        for a, b in zip(r["v2"], r["v3"]):
            L.append(f"| {subject} | {a['window']} | {a['n']} | {f(a['max'])} | {b['n']} | {f(b['max'])} |")

    L += ["", "## 3. Reference bias per detector (v2 | v3)", "",
          "Saturated det.: for R1, detectors with ≥ 1 saturated draw. Median and max over unsaturated detectors. "
          "≥ / ≤ at CRB-best: that solve saturated, |bias| is a lower bound.", "",
          "| subject | window | scenario | saturated det. v2 | v3 | median \\|bias\\| v2 (mm) | v3 | max \\|bias\\| v2 (mm) | v3 | bias at CRB-best v2 (mm) | v3 | CRB at CRB-best v2 (mm) | v3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for subject, b in s["bias"].items():
        for a, c in zip(b["v2"], b["v3"]):
            L.append(f"| {subject} | {a['window']} | {a['scenario']} | {a['n_sat_detectors']} | {c['n_sat_detectors']} | "
                     f"{f(a['median_abs_unsat'])} | {f(c['median_abs_unsat'])} | {f(a['max_abs_unsat'])} | "
                     f"{f(c['max_abs_unsat'])} | {bound(a['at_crb_best'], a['at_crb_best_lower_bound'])} | "
                     f"{bound(c['at_crb_best'], c['at_crb_best_lower_bound'])} | {f(a['crb_best'])} | {f(c['crb_best'])} |")

    L += ["", "## 4. CRB-best vs RMSE-best (v2 | v3)", "",
          "Rules as in v2: RMSE-best over unsaturated detectors only; ⚑ = CRB-best saturated, regret is a lower "
          "bound.", "",
          "| subject | window | scenario | CRB-best v2 | v3 | RMSE-best v2 | v3 | same v2 | v3 | regret v2 | v3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for subject, c in s["choice"].items():
        for a, b in zip(c["v2"], c["v3"]):
            L.append(f"| {subject} | {a['window']} | {a['scenario']} | {a['crb_best_det']} | {b['crb_best_det']} | "
                     f"{f(a['rmse_best_det'])} | {f(b['rmse_best_det'])} | {same(a)} | {same(b)} | {regret(a)} | {regret(b)} |")
    t = s["totals"]
    L += ["", f"Cells where CRB-best = RMSE-best: v2 {t['v2']['n_same']} of {t['v2']['n_cells']}, "
          f"v3 {t['v3']['n_same']} of {t['v3']['n_cells']}. Cells with CRB-best saturated: v2 "
          f"{t['v2']['n_crb_best_saturated']}, v3 {t['v3']['n_crb_best_saturated']}.", "",
          "R1 per-draw RMSE regret of choosing by CRB:", "",
          "| subject | window | median v2 | v3 | p90 v2 | v3 | max v2 | v3 | draws CRB-best = RMSE-best v2 | v3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for subject, p in s["per_draw"].items():
        for a, b in zip(p["v2"], p["v3"]):
            L.append(f"| {subject} | {a['window']} | {f(a['median'])} | {f(b['median'])} | {f(a['p90'])} | {f(b['p90'])} | "
                     f"{f(a['max'])} | {f(b['max'])} | {a['n_same']}/{a['n_draws']} | {b['n_same']}/{b['n_draws']} |")

    def pd(x):
        return "—" if x is None else f"{x['median']:+.3f} [{x['min']:+.3f}, {x['max']:+.3f}]"

    L += ["", "## 5. Path index vs reference bias (Spearman, per patient; v2 | v3)", "",
          "Bent ray = eikonal dT on the respective nominal and true maps; straight ray = v1 index on the respective "
          "map. Sign conventions as in v2 §5b (bent and straight signed indices have opposite signs).", "",
          "### 5a. R1 main: RMS bias vs RMS dT / I_R1", "",
          "| subject | window | bent all v2 | v3 | bent no-saturated-draw v2 | v3 | straight all v2 | v3 | straight no-saturated-draw v2 | v3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for subject, ix in s["index"].items():
        for w in WINDOWS:
            a, b = ix["v2"][w], ix["v3"][w]
            L.append(f"| {subject} | {w} | " + " | ".join(
                f"{sp(a[k])} | {sp(b[k])}" for k in ("R1_main_bent", "R1_main_bent_unsaturated_only",
                                                    "R1_main_straight", "R1_main_straight_unsaturated_only")) + " |")
    L += ["", "### 5b. R1 secondary: signed bias vs signed index (saturated solves excluded)", "",
          "| subject | window | bent pooled v2 | v3 | bent per-draw median [min, max] v2 | v3 | straight pooled v2 | v3 | straight per-draw v2 | v3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for subject, ix in s["index"].items():
        for w in WINDOWS:
            a, b = ix["v2"][w], ix["v3"][w]
            L.append(f"| {subject} | {w} | {sp(a['R1_signed_pooled_bent'])} | {sp(b['R1_signed_pooled_bent'])} | "
                     f"{pd(a['R1_signed_per_draw_bent'])} | {pd(b['R1_signed_per_draw_bent'])} | "
                     f"{sp(a['R1_signed_pooled_straight'])} | {sp(b['R1_signed_pooled_straight'])} | "
                     f"{pd(a['R1_signed_per_draw_straight'])} | {pd(b['R1_signed_per_draw_straight'])} |")
    L += ["", "### 5c. S1–S3: |bias| vs |dT| / |I| (saturated detectors excluded; 'edge' = included at span edge)", "",
          "| subject | window | scenario | bent v2 | v3 | straight v2 | v3 | bent edge v2 | v3 | straight edge v2 | v3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for subject, ix in s["index"].items():
        for w in WINDOWS:
            a, b = ix["v2"][w], ix["v3"][w]
            for n in S_SCENARIOS:
                L.append(f"| {subject} | {w} | {n} | " + " | ".join(
                    f"{sp(a[k])} | {sp(b[k])}" for k in (f"{n}_bent", f"{n}_straight", f"{n}_bent_with_saturated_at_edge",
                                                        f"{n}_straight_with_saturated_at_edge")) + " |")
    L.append("")
    return "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {subject: load(subject) for subject in SUBJECTS}
    summary = summarise(results)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (DOCS / "MISMATCH_RESULTS_v3.md").write_text(markdown(json.loads((OUT / "summary.json").read_text())))


if __name__ == "__main__":
    main()
