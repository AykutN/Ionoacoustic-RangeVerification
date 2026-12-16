"""docs/sos_beamangle/GROUPS_v1.md: the 8 anatomy-group patients (narrow window, wide window, lung-enclosed).

Every number is read back from result files: <patient ROOT>/mismatch_v3/mismatch_v3.json, scratchpad/gridsearch_v3/
<subject>.json (single-detector level), the chain status file scratchpad/groups_v1/status.tsv and the config.
Per-cell numbers use sos_gridsearch_v3_report.summarise_patient, i.e. the same definitions as the 48-cell summary.
Also writes docs/sos_beamangle/groups_v1/summary.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_gridsearch_v3_report as gr  # noqa: E402
from sos_gridsearch_v3 import OUT as GS  # noqa: E402
from sos_mismatch_2d import GROUP_SUBJECTS, S_SCENARIOS, WINDOWS  # noqa: E402

DOCS = REPO / "docs/sos_beamangle"
STATUS = REPO / "scratchpad/groups_v1/status.tsv"
STEP_LOGS = REPO / "scratchpad/groups_v1/logs"
SKIPPED_ANGLES = DOCS / "groups_v1/skipped_angles.json"
GROUP_ORDER = ["narrow_window", "wide_window", "lung_enclosed"]
GROUP_NAME = {"narrow_window": "narrow window", "wide_window": "wide window", "lung_enclosed": "lung-enclosed"}
SCEN = {"R1": "R1", **{k: k.split("_")[0] for k in S_SCENARIOS}}
CELLS = [(g, w) for g in ["R1"] + list(S_SCENARIOS) for w in WINDOWS]
gr.LEVELS = ["single"]


def f(x, d=2):
    return "–" if x is None else gr.f(x, d).replace(",", ".")


def lb(x, flag):
    return ("≥ " if flag else "") + f(x)


def status_rows():
    if not STATUS.exists():
        return {}
    out = {}
    for row in csv.reader(STATUS.open(), delimiter="\t"):
        if len(row) >= 3:
            out.setdefault(row[0], []).append(row)
    return out


def patient(subject, st):
    cfg = exp.CONFIG["extra_patients"][subject]
    p = {"subject": subject, "group": cfg["group"], "slice_k": cfg["target_slice_k"],
         "lung_path_rule": cfg.get("lung_path_rule", True), "series": cfg["series"]}
    rows = st.get(subject, [])
    bad = [r for r in rows if r[2] in ("skip", "failed")]
    p["status"] = "done" if any(r[1] == "all" for r in rows) else (
        f"{bad[-1][2]} at {bad[-1][1]}" if bad else "not run / incomplete")
    if bad and p["status"] != "done":
        step = bad[-1][1]
        logs = [STEP_LOGS / f"{subject}_{step}_rerun.log", STEP_LOGS / f"{subject}_{step}.log"]
        log = next((x for x in logs if x.exists()), None)
        lines = [x for x in log.read_text().splitlines() if x.strip()] if log else []
        p["status_reason"] = (lines[-1].replace("ValueError: ", "").replace("SKIP ", "") if lines else bad[-1][3])
        p["status_log"] = None if log is None else str(log.relative_to(REPO))
    root = exp.BASE / "patients" / subject
    mj = root / "mismatch_v3" / "mismatch_v3.json"
    gj = GS / f"{subject}.json"
    if not (mj.exists() and gj.exists()):
        return p
    r = json.loads(mj.read_text())
    d = json.loads(gj.read_text())
    p["n_detectors"] = len(r["detectors"])
    p["template_order"] = r["template_order"]
    p["template_range_mm"] = [r["template_ranges_mm"][0], r["template_ranges_mm"][-1]]
    p["dropped_templates"] = r.get("dropped_templates")
    L = d["levels"]["single"]
    sat = np.array([L["grid_sat"]["sat"][w] for w in WINDOWS])
    p["n_saturated_estimates"], p["n_estimates"] = int(sat.sum()), int(sat.size)
    p["cells"] = gr.summarise_patient(d, [], [])["levels"]["single"]["cells"]
    same = [c["same_best"] for c in p["cells"].values()]
    p["n_same_best"], p["n_cells_with_rmse_best"] = int(sum(bool(x) for x in same)), int(sum(x is not None for x in same))
    return p


def skipped_angles_section():
    if not SKIPPED_ANGLES.exists():
        return []
    d = json.loads(SKIPPED_ANGLES.read_text())
    L = ["", "### Skipped patients: beam angles clear of the couch (report only, not run)", "",
         "From `docs/sos_beamangle/groups_v1/skipped_angles.json` (`experiments/groups_v1_angles.py`). The beam plans are "
         "the 15° set in `context.json`. No TOPAS was run, so the Bragg point is taken at the target; the 20 mm entrance "
         "exclusion uses each angle's own entry point. The mismatch pipeline is fixed at 0°, so running any of these "
         "angles needs that constant changed.", ""]
    for subject, v in d.items():
        clear = [r for r in v["angles"] if not r["crosses_couch"]]
        rule = "lung-free straight path and ≥ 20 mm from entry" if v["lung_path_rule"] else "≥ 20 mm from entry only"
        L += [f"**{subject}** ({GROUP_NAME[v['group']]}, slice k {v['slice_k']}, detector rule: {rule}). "
              f"{len(clear)} of {len(v['angles'])} angles avoid the couch; lateral angle on the tumor side "
              f"(Experiment A rule): {v['exp_a_angle_deg']:g}°.", "",
              "| angle (°) | WEPL energy (MeV) | entry–target path (mm) | lung fraction of path | lung-free paths | ≥ 20 mm from entry | detectors |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r['angle_deg']:g} | {f(r['energy_wepl_mev'], 3)} | {f(r['path_length_mm'], 3)} | {f(r['frac_path_lung'])} | "
              f"{r['n_lung_free']} | {r['n_far']} | {r['n_detectors']} |" for r in clear]
        L.append("")
    return L


def markdown(P):
    L = ["# Anatomy groups v1: 8 RIDER patients, mismatch v3 + single-detector grid search", "",
         "Generated by `experiments/groups_v1_report.py` from `docs/sos_beamangle/groups_v1/summary.json`, which it builds "
         "from `<patient>/mismatch_v3/mismatch_v3.json`, `scratchpad/gridsearch_v3/<patient>.json` and "
         "`scratchpad/groups_v1/status.tsv`. Same pipeline as RIDER-3115188676 (`scratchpad/sos_beamangle_v1/"
         "patient4_chain.sh`), without the w5/w10/w20 probe grid searches. Multidet pairs are in "
         "`scratchpad/multidet_v1/<patient>_pairs.npz` (not summarised here). Numbers rounded to 2 significant digits.", "",
         "Rules: narrow/wide use the slice k of the best series in `target_search_all.json`; lung-enclosed use the "
         "largest-tumor-area lesion slice passing the edge rules (`scratchpad/groups_v1/slices.json`) and "
         "`lung_path_rule: false` (every skin candidate ≥ 20 mm from the beam entry is a detector). Lung sound speed "
         "is unperturbed in R1 and S1–S3 for every patient. Templates whose p0 peak leaves the dose Bragg position "
         "(lung) are dropped by the v2 rule. Added 2026-12-05: before that rule, a template whose dose-Bragg range is "
         "not between its neighbours (non-monotonic in energy) is dropped and logged; on the 4 original and the 5 "
         "finished group patients it keeps exactly the same templates as before (checked against the stored v2/v3 "
         "results), and it drops only p8 for RIDER-1867199702.", "",
         "## 1. All patients", "",
         "Saturated estimates: grid estimates on the first or last grid point, over all true-map scenarios (30 R1 draws + S1–S3) × detectors × 3 windows. "
         "Match count: (scenario group, window) cells, out of 12, where the CRB-best detector is also the RMSE-best "
         "(cells with every detector saturated have no RMSE-best and cannot match).", "",
         "| patient | group | slice k | status | detectors | template range (mm) | kept templates | saturated estimates | CRB-best = RMSE-best |",
         "|---|---|---|---|---|---|---|---|---|"]
    for p in P:
        if "cells" in p:
            L.append(f"| {p['subject']} | {GROUP_NAME[p['group']]} | {p['slice_k']} | {p['status']} | {p['n_detectors']} | "
                     f"{p['template_range_mm'][0]:+.2f} … {p['template_range_mm'][1]:+.2f} | {' '.join(p['template_order'])} | "
                     f"{p['n_saturated_estimates']} / {p['n_estimates']} | {p['n_same_best']} / 12 "
                     f"({p['n_cells_with_rmse_best']} with an RMSE-best) |")
        else:
            L.append(f"| {p['subject']} | {GROUP_NAME[p['group']]} | {p['slice_k']} | {p['status']} | – | – | – | – | – |")
    done = [p for p in P if "cells" in p]
    notes = [p for p in P if "status_reason" in p]
    if notes:
        L += ["", "Not finished:", ""]
        L += [f"- {p['subject']} ({p['status']}): {p['status_reason']} (`{p['status_log']}`)" for p in notes]
    edge = [p for p in done if 0.0 in (p["template_range_mm"][0], p["template_range_mm"][1])]
    if edge:
        L += ["", "Template span ending at E0 (range 0, the true range of every scenario): "
              + ", ".join(f"{p['subject']} ({p['template_range_mm'][0]:+.2f} … {p['template_range_mm'][1]:+.2f} mm)"
                          for p in edge)
              + ". Every template above E0 was dropped by the p0-peak rule, so the truth sits on the span edge and any "
              "positive bias saturates; read their saturation counts with that in mind."]
    L += skipped_angles_section()
    L += ["", "### Match count per (scenario, window)", "",
          "CRB-best = RMSE-best, counted over the finished patients of each group (x / n).", "",
          "| scenario | window | " + " | ".join(GROUP_NAME[g] for g in GROUP_ORDER) + " |", "|---|---|" + "---|" * len(GROUP_ORDER)]
    for g, w in CELLS:
        cols = []
        for grp in GROUP_ORDER:
            ps = [p for p in done if p["group"] == grp]
            cols.append(f"{sum(bool(p['cells'][f'{w}|{g}']['same_best']) for p in ps)} / {len(ps)}" if ps else "–")
        L.append(f"| {SCEN[g]} | {w} | " + " | ".join(cols) + " |")
    for grp in GROUP_ORDER:
        ps = [p for p in done if p["group"] == grp]
        L += ["", f"## {GROUP_ORDER.index(grp) + 2}. {GROUP_NAME[grp]}", ""]
        if not ps:
            L.append("No finished patient in this group.")
            continue
        L += ["Same quantities as the 48-cell summary (`docs/sos_beamangle/gridsearch/summary.json`, single detector). "
              "RMSE in mm. '≥': CRB-best detector saturated (lower bound). Regret = RMSE(CRB-best)/RMSE(RMSE-best) − 1.", "",
              "| patient | window | scenario | CRB-best RMSE | RMSE-best | same | regret | median RMSE | saturated detectors |",
              "|---|---|---|---|---|---|---|---|---|"]
        for p in ps:
            for g, w in CELLS:
                c = p["cells"][f"{w}|{g}"]
                reg = None if c["rmse_best_mm"] is None else c["crb_best_rmse_mm"] / c["rmse_best_mm"] - 1.0
                same = "–" if c["same_best"] is None else ("yes" if c["same_best"] else "no")
                L.append(f"| {p['subject']} | {w} | {SCEN[g]} | {lb(c['crb_best_rmse_mm'], c['crb_best_saturated'])} | "
                         f"{f(c['rmse_best_mm'])} | {same} | {lb(reg, c['crb_best_saturated'] and reg is not None)} | "
                         f"{lb(c['median_rmse_mm'], c['median_lower_bound'])} | {c['n_saturated_positions']} / {c['n_positions']} |")
    return "\n".join(L) + "\n"


def main():
    st = status_rows()
    P = [patient(s, st) for s in GROUP_SUBJECTS]
    P.sort(key=lambda p: (GROUP_ORDER.index(p["group"]), GROUP_SUBJECTS.index(p["subject"])))
    out = DOCS / "groups_v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"patients": P}, indent=1))
    (DOCS / "GROUPS_v1.md").write_text(markdown(json.loads((out / "summary.json").read_text())["patients"]))
    print(DOCS / "GROUPS_v1.md")


if __name__ == "__main__":
    main()
