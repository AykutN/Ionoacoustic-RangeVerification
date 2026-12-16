"""Tables and figures for experiments/sos_mismatch_2d_v2.py.

Reads <patient ROOT>/mismatch/mismatch_v2.json (and v1 mismatch.json for the linear bias),
writes docs/sos_beamangle/mismatch_v2/{summary.json, *.csv, *.png} and
docs/sos_beamangle/MISMATCH_RESULTS_v2.md. Every number in the markdown is read from
summary.json; nothing is typed by hand. Figures contain no CT. No pooled statistics.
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
from sos_mismatch_2d import S_SCENARIOS, SUBJECTS, WINDOWS  # noqa: E402
from sos_mismatch_2d_v2 import LOO_TAGS, P0_PEAK_TOLERANCE_MM  # noqa: E402

DOCS = REPO / "docs/sos_beamangle"
OUT = DOCS / "mismatch_v2"
GROUPS = ["R1"] + list(S_SCENARIOS)


def load(subject):
    exp.select_patient(subject)
    d = exp.ROOT / "mismatch"
    return json.loads((d / "mismatch_v2.json").read_text()), json.loads((d / "mismatch.json").read_text())


def f(x, d=4):
    return "—" if x is None else f"{x:.{d}g}"


def r1_names(r):
    return [n for n in r["scenarios"] if n.startswith("R1")]


def setup_rows(r):
    order = r["all_template_order"]
    return {"n_adm": len(r["detectors"]), "e0_mev": r["templates"]["e0"]["energy"],
            "energies_mev": [r["templates"][t]["energy"] for t in order],
            "ranges_mm": r["all_template_ranges_mm"], "span_mm": r["span_mm"], "v1_span_mm": r["v1_span_mm"],
            "r80_rel_mm": [r["templates"][t]["r80_mm"] - r["templates"]["e0"]["r80_mm"] for t in order],
            "p0_peak_mm": [r["p0_axis_peak_mm"][t] for t in order],
            "dropped": r["dropped_templates"], "n_kept": len(r["template_order"])}


def interpolant_rows(r):
    rows = []
    for w in WINDOWS:
        sel = [x for x in r["interpolant_check"] if x["window"] == w]
        both = [x for x in sel if not x["saturated_9tpl"] and not x["saturated_5tpl"]]
        diff = np.array([abs(x["bias_9tpl_mm"] - x["bias_5tpl_mm"]) for x in both])
        rel = np.array([abs(x["bias_9tpl_mm"] - x["bias_5tpl_mm"]) / abs(x["bias_9tpl_mm"])
                        for x in both if x["bias_9tpl_mm"] != 0.0])
        rows.append({"window": w, "n_pairs": len(sel),
                     "n_sat_9": sum(x["saturated_9tpl"] for x in sel),
                     "n_sat_5": sum(x["saturated_5tpl"] for x in sel),
                     "n_compared": len(both),
                     "median_abs_diff": float(np.median(diff)) if len(diff) else None,
                     "p95_abs_diff": float(np.percentile(diff, 95)) if len(diff) else None,
                     "max_abs_diff": float(np.max(diff)) if len(diff) else None,
                     "n_rel_gt20": int(np.sum(rel > 0.2))})
    return rows


def loo_rows(r):
    rows = []
    order, ranges = r["template_order"], r["template_ranges_mm"]
    for tag in [t for t in LOO_TAGS if t in r["leave_one_out"]]:
        x = r["leave_one_out"][tag]
        i = order.index(tag)
        gap = ranges[i + 1] - ranges[i - 1]
        for w in WINDOWS:
            err = np.array(x[w]["error_mm"])
            s = np.array(x[w]["saturated"])
            e = np.abs(err[~s])
            rows.append({"tag": tag, "truth_mm": x["truth_mm"], "neighbour_gap_mm": gap, "window": w,
                         "n_saturated": int(s.sum()),
                         "median_signed_err": float(np.median(err[~s])) if np.any(~s) else None,
                         "n": int(len(s)), "median_abs_err": float(np.median(e)) if len(e) else None,
                         "p95_abs_err": float(np.percentile(e, 95)) if len(e) else None,
                         "max_abs_err": float(np.max(e)) if len(e) else None})
    return rows


def bias_rows(r):
    rows = []
    r1 = r1_names(r)
    for w in WINDOWS:
        crb = np.array(r["crb_mm"][w])
        best = int(np.argmin(crb))
        rms = np.array(r["r1_rms_bias_mm"][w])
        nsd = np.array(r["r1_n_saturated_draws"][w])
        hit = sum(int(np.sum(r["scenarios"][n]["hit_max_iterations"][w])) for n in r1)
        shift = [abs(v) for n in r["scenarios"] for v in r["scenarios"][n]["recheck_shift_mm"][w] if v is not None]
        rows.append({"window": w, "scenario": "R1 (RMS, 30 draws)", "n_sat_detectors": int(np.sum(nsd > 0)),
                     "n_sat_solves": int(nsd.sum()), "n_solves": len(r1) * len(crb), "n_hit_max": hit,
                     "window_max_recheck_shift": float(max(shift)) if shift else None,
                     "window_n_hit_max_all": len(shift),
                     "median_abs_unsat": float(np.median(rms[nsd == 0])) if np.any(nsd == 0) else None,
                     "max_abs_unsat": float(np.max(rms[nsd == 0])) if np.any(nsd == 0) else None,
                     "at_crb_best": float(rms[best]), "at_crb_best_lower_bound": bool(nsd[best] > 0),
                     "crb_best": float(crb[best])})
        for n in S_SCENARIOS:
            b = np.array(r["scenarios"][n]["bias_mm"][w])
            s = np.array(r["scenarios"][n]["saturated"][w])
            rows.append({"window": w, "scenario": n, "n_sat_detectors": int(s.sum()), "n_sat_solves": int(s.sum()),
                         "n_solves": len(b), "n_hit_max": int(np.sum(r["scenarios"][n]["hit_max_iterations"][w])),
                         "median_abs_unsat": float(np.median(np.abs(b[~s]))) if np.any(~s) else None,
                         "max_abs_unsat": float(np.max(np.abs(b[~s]))) if np.any(~s) else None,
                         "at_crb_best": float(b[best]), "at_crb_best_lower_bound": bool(s[best]),
                         "crb_best": float(crb[best])})
    return rows


def linear_vs_reference(r, r_v1):
    rows = []
    for w in WINDOWS:
        n_pairs = n_unsat = n_gt20 = 0
        for n in r["scenarios"]:
            ref = np.array(r["scenarios"][n]["bias_mm"][w])
            s = np.array(r["scenarios"][n]["saturated"][w])
            lin = np.array(r_v1["scenarios"][n]["linear_bias_mm"][w])
            n_pairs += len(ref)
            ok = ~s & (ref != 0.0)
            n_unsat += int(ok.sum())
            n_gt20 += int(np.sum(np.abs(lin[ok] - ref[ok]) / np.abs(ref[ok]) > 0.2))
        rows.append({"window": w, "n_pairs": n_pairs, "n_unsaturated": n_unsat, "n_rel_gt20": n_gt20})
    return rows


def choice_rows(r):
    rows, per_draw = [], []
    for w in WINDOWS:
        c = r["crb_vs_rmse_choice"][w]
        det = r["detectors"]
        for n in ["R1_rms"] + list(S_SCENARIOS):
            x = dict(c[n])
            x["crb_best_det"] = det[x["crb_best"]]
            x["rmse_best_det"] = None if x["rmse_best"] is None else det[x["rmse_best"]]
            rows.append({"window": w, "scenario": n, **x})
        draws = c["R1_per_draw"]
        reg = np.array([d["rmse_regret"] for d in draws if d["rmse_regret"] is not None])
        per_draw.append({"window": w, "n_draws": len(draws), "n_no_unsaturated": sum(d["rmse_best"] is None for d in draws),
                         "n_crb_best_saturated": sum(d["crb_best_saturated"] for d in draws),
                         "median": float(np.median(reg)) if len(reg) else None,
                         "p90": float(np.percentile(reg, 90)) if len(reg) else None,
                         "max": float(np.max(reg)) if len(reg) else None,
                         "n_same": sum(bool(d["same"]) for d in draws)})
    return rows, per_draw


def write_csv(results):
    keys = ["subject", "scenario", "detector", "window", "linear_v1_mm", "bias_9tpl_mm", "saturated_9tpl",
            "bias_5tpl_mm", "saturated_5tpl", "hit_max_5tpl"]
    with open(OUT / "interpolant_check.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for r, _ in results:
            for x in r["interpolant_check"]:
                writer.writerow({"subject": r["subject"], **x})
    keys = ["subject", "scenario", "window", "detector", "crb_mm", "reference_bias_mm", "saturated",
            "hit_max_iterations", "eikonal_dT_ns", "straight_index_ns"]
    with open(OUT / "reference_bias.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for r, _ in results:
            for n, s in r["scenarios"].items():
                for w in WINDOWS:
                    for j, d in enumerate(r["detectors"]):
                        writer.writerow({"subject": r["subject"], "scenario": n, "window": w, "detector": d,
                                         "crb_mm": r["crb_mm"][w][j], "reference_bias_mm": s["bias_mm"][w][j],
                                         "saturated": s["saturated"][w][j],
                                         "hit_max_iterations": s["hit_max_iterations"][w][j],
                                         "eikonal_dT_ns": r["eikonal_dT_s"][n][j] * 1e9,
                                         "straight_index_ns": r["straight_index_s"][n][j] * 1e9})


def figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for label, key in (("bent", "eikonal"), ("straight", "straight")):
        fig, axes = plt.subplots(len(WINDOWS), 4, figsize=(17, 11), squeeze=False)
        for i, w in enumerate(WINDOWS):
            for j, g in enumerate(GROUPS):
                ax = axes[i, j]
                for k, (r, r_v1) in enumerate(results):
                    if g == "R1":
                        if key == "eikonal":
                            x = np.array(r["eikonal_dT_rms_s"])
                        else:
                            x = np.array(r_v1["index_R1_rss_s"])
                        y = np.array(r["r1_rms_bias_mm"][w])
                        sat = np.array(r["r1_n_saturated_draws"][w]) > 0
                    else:
                        x = np.abs(np.array(r["eikonal_dT_s" if key == "eikonal" else "straight_index_s"][g]))
                        y = np.abs(np.array(r["scenarios"][g]["bias_mm"][w]))
                        sat = np.array(r["scenarios"][g]["saturated"][w])
                    x = x * 1e9
                    ax.plot(x[~sat], y[~sat], "o", ms=3, alpha=0.7, color=f"C{k}",
                            label=r["subject"] if (i, j) == (0, 0) else None)
                    ax.plot(x[sat], y[sat], "x", ms=4, alpha=0.7, color=f"C{k}",
                            label=f"{r['subject']} (saturated, |bias| = edge)" if (i, j) == (0, 0) else None)
                if g == "R1":
                    ax.set_xlabel("RMS dT over draws (ns)" if key == "eikonal" else "I_R1 straight (ns)")
                    ax.set_ylabel("RMS reference bias (mm)")
                else:
                    ax.set_xlabel("|dT| eikonal (ns)" if key == "eikonal" else "|I| straight (ns)")
                    ax.set_ylabel("|reference bias| (mm)")
                ax.set_title(f"{g} — {w} ({label} ray)", fontsize=9)
        axes[0, 0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(OUT / f"bias_vs_{label}_index.png", dpi=110)
        plt.close(fig)

    fig, axes = plt.subplots(len(results), len(WINDOWS), figsize=(16, 4 * len(results)), squeeze=False)
    for i, (r, _) in enumerate(results):
        arc = np.array(r["arc_mm"])
        order = np.argsort(arc)
        for j, w in enumerate(WINDOWS):
            ax = axes[i, j]
            crb = np.array(r["crb_mm"][w])
            ax.plot(arc[order], crb[order], "k.-", lw=0.8, ms=3, label="CRB (noise only)")
            ax.plot(arc[order], np.sqrt(np.array(r["r1_rms_bias_mm"][w]) ** 2 + crb ** 2)[order], ".-",
                    lw=0.8, ms=3, label="RMSE, R1 (RMS reference bias)")
            for k, n in enumerate(S_SCENARIOS):
                b = np.array(r["scenarios"][n]["bias_mm"][w])
                ax.plot(arc[order], np.sqrt(b ** 2 + crb ** 2)[order], ".-", lw=0.6, ms=2,
                        color=f"C{k + 2}", label=f"RMSE, {n}")
            ax.set_yscale("log")
            ax.set_title(f"{r['subject']} — {w}", fontsize=9)
            ax.set_xlabel("position along skin contour (mm)")
            ax.set_ylabel("mm")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "crb_vs_rmse_along_contour.png", dpi=110)
    plt.close(fig)


def sp(x):
    return "—" if x is None or x["rho"] is None else f"{x['rho']:+.3f} (p={x['p']:.2g}, n={x['n']})"


def markdown(results, summary):
    L = ["# SoS-mismatch range bias, v2: wider templates, nonlinear reference bias, bent-ray index", "",
         "Generated by `experiments/sos_mismatch_2d_v2_report.py` from `scratchpad/.../mismatch/mismatch_v2.json` "
         "(per patient) and `docs/sos_beamangle/mismatch_v2/summary.json`. Follow-up to MISMATCH_RESULTS.md: same "
         "patients, scenarios (R1 30 draws, S1–S3), windows and admissible detectors. Choices not set by the task: "
         "ASSUMPTIONS.md section H. Numbers are reported without judging their size. No pooled statistics.", "",
         "Reference bias = the nonlinear estimator (`estimate_continuous_range`, unchanged src/) run once on the "
         "noise-free true-map signal, initial range 0 = truth, max "
         f"{results[0][0]['max_iterations']} iterations. Std = noise-only CRB. RMSE = sqrt(bias² + CRB²). "
         "A saturated solve sits on a span edge; its |bias| is set to that edge and is a lower bound.", "",
         "## 1. Templates and span", "",
         "All 9 TOPAS templates per patient (E0 − 8, − 4, − 2, − 1, 0, + 1, + 2, + 4, + 8 MeV). 'p0 peak' = peak of "
         "the laterally integrated p0 along the beam axis, same method as the Bragg coordinate. A template is "
         f"dropped if |p0 peak − range coordinate| > {P0_PEAK_TOLERANCE_MM:g} mm, together with every template "
         "further from E0 on that side (ASSUMPTIONS.md H-7).", "",
         "| subject | n adm. | E0 (MeV) | template energies (MeV) | template ranges rel. to R_true (mm) | p0 peak rel. to R_true (mm) | R80 rel. to E0 R80 (mm) | dropped | span v2, kept (mm) | span v1 (mm) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r, _ in results:
        s = summary["setup"][r["subject"]]
        L.append(f"| {r['subject']} | {s['n_adm']} | {s['e0_mev']:.2f} | "
                 + ", ".join(f"{x:.2f}" for x in s["energies_mev"]) + " | "
                 + ", ".join(f"{x:+.2f}" for x in s["ranges_mm"]) + " | "
                 + ", ".join(f"{x:+.2f}" for x in s["p0_peak_mm"]) + " | "
                 + ", ".join(f"{x:+.2f}" for x in s["r80_rel_mm"]) + " | "
                 + (", ".join(s["dropped"]) or "none")
                 + f" | [{s['span_mm'][0]:+.2f}, {s['span_mm'][1]:+.2f}] | [{s['v1_span_mm'][0]:+.2f}, {s['v1_span_mm'][1]:+.2f}] |")
    L += ["", "Range coordinates are Bragg-peak positions (Experiment A axis-profile method); R80 is shown for "
          "comparison only.", "",
          "With 8 or 9 templates the estimator uses a local 3-template quadratic; with 5 (v1) it uses one "
          "4th-degree polynomial through all 5 (`_local_range_indices` in src/metric/rider_path_composition.py). "
          "Section 2 checks both effects.", "",
          "## 2. Interpolation checks", "",
          "### 2a. Interpolant check (kept-template local quadratic vs 5-template 4th degree)", "",
          "Columns labelled '9 tpl' use the kept templates (8 for RIDER-1532432635).", "",
          "Pairs (scenario × detector × window) whose v1 linear bias lies inside the v1 span; both noise-free. "
          "|diff| compared only where neither solve saturated. Rows: `mismatch_v2/interpolant_check.csv`.", "",
          "| subject | window | pairs | saturated (9 tpl) | saturated (5 tpl) | compared | median \\|diff\\| (mm) | p95 \\|diff\\| (mm) | max \\|diff\\| (mm) | \\|diff\\| > 20 % of \\|bias 9 tpl\\| |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, _ in results:
        for x in summary["interpolant"][r["subject"]]:
            L.append(f"| {r['subject']} | {x['window']} | {x['n_pairs']} | {x['n_sat_9']} | {x['n_sat_5']} | "
                     f"{x['n_compared']} | {f(x['median_abs_diff'])} | {f(x['p95_abs_diff'])} | "
                     f"{f(x['max_abs_diff'])} | {x['n_rel_gt20']} |")
    L += ["", "### 2b. Leave-one-out", "",
          "The dropped template is the truth signal (nominal map); its range is estimated from the other kept templates. Only interior kept templates are tested (an end template would need extrapolation). "
          "Error = estimate − its range. Saturated solves excluded from the error columns. 'Gap' = distance "
          "between the two templates that bracket the dropped one; it is larger than any gap in the full "
          "9-template set. The error contains both the interpolation error and any offset between the dropped "
          "template's measured Bragg coordinate and the range its waveform implies; this test does not separate "
          "the two. A signed median of similar size for every window points to the second.", "",
          "| subject | dropped | truth (mm) | gap (mm) | window | saturated / n | median signed err (mm) | median \\|err\\| (mm) | p95 \\|err\\| (mm) | max \\|err\\| (mm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, _ in results:
        for x in summary["loo"][r["subject"]]:
            L.append(f"| {r['subject']} | {x['tag']} | {x['truth_mm']:+.2f} | {x['neighbour_gap_mm']:.2f} | "
                     f"{x['window']} | {x['n_saturated']} / {x['n']} | {f(x['median_signed_err'])} | "
                     f"{f(x['median_abs_err'])} | {f(x['p95_abs_err'])} | {f(x['max_abs_err'])} |")
    L += ["", "## 3. Reference bias per detector (admissible set)", "",
          "Saturated: for R1, detectors with ≥ 1 saturated draw (and total saturated solves); for S1–S3, saturated "
          "detectors. Median and max over unsaturated detectors only. 'hit max it.' = solves that stopped at the "
          "iteration limit. Bias at CRB-best marked ≥ (positive) or ≤ (negative) when that solve saturated: |bias| is then a lower bound. "
          "Rows: `mismatch_v2/reference_bias.csv`.", "",
          "| subject | window | scenario | saturated det. | saturated solves / solves | hit max it. | median \\|bias\\| (mm) | max \\|bias\\| (mm) | bias at CRB-best (mm) | CRB at CRB-best (mm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, _ in results:
        for x in summary["bias"][r["subject"]]:
            bound = ("≥ " if x["at_crb_best"] > 0 else "≤ ") if x["at_crb_best_lower_bound"] else ""
            at = bound + f(x["at_crb_best"])
            L.append(f"| {r['subject']} | {x['window']} | {x['scenario']} | {x['n_sat_detectors']} | "
                     f"{x['n_sat_solves']} / {x['n_solves']} | {x['n_hit_max']} | {f(x['median_abs_unsat'])} | "
                     f"{f(x['max_abs_unsat'])} | {at} | {f(x['crb_best'])} |")
    L += ["", f"Solves that hit the {results[0][0]['max_iterations']}-iteration limit were re-solved with "
          f"{results[0][0]['recheck_iterations']} iterations; the table gives the largest change of the estimate "
          "(all 33 scenarios):", "",
          "| subject | window | solves at limit | max \\|change\\| (mm) |", "|---|---|---|---|"]
    for r, _ in results:
        for x in summary["bias"][r["subject"]]:
            if x["scenario"].startswith("R1"):
                L.append(f"| {r['subject']} | {x['window']} | {x['window_n_hit_max_all']} | "
                         f"{f(x['window_max_recheck_shift'])} |")
    L += ["", "v1 linear bias vs this reference bias (all 33 scenarios, unsaturated reference solves with "
          "nonzero bias):", "",
          "| subject | window | pairs | unsaturated | \\|linear − reference\\| > 20 % of \\|reference\\| |", "|---|---|---|---|---|"]
    for r, _ in results:
        for x in summary["linear_vs_reference"][r["subject"]]:
            L.append(f"| {r['subject']} | {x['window']} | {x['n_pairs']} | {x['n_unsaturated']} | {x['n_rel_gt20']} |")
    L += ["", "## 4. Is the CRB-best detector also the RMSE-best detector? (reference bias, std = CRB)", "",
          "CRB-best = argmin CRB over all admissible detectors. RMSE-best = argmin RMSE over unsaturated detectors "
          "(R1: detectors with no saturated draw). If the CRB-best detector saturated, its RMSE and the regret are "
          "lower bounds (≥, flagged ⚑). 'excl. sat. below best' = excluded saturated detectors whose lower-bound "
          "RMSE is below the chosen best RMSE (their true RMSE is unknown relative to it).", "",
          "| subject | window | scenario | CRB-best det. | RMSE-best det. | same | RMSE at CRB-best (mm) | best RMSE (mm) | RMSE regret | excluded saturated | excl. sat. below best |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, _ in results:
        for x in summary["choice"][r["subject"]]:
            lb = "≥ " if x["crb_best_saturated"] else ""
            flag = " ⚑" if x["crb_best_saturated"] else ""
            same = "—" if x["same"] is None else ("yes" if x["same"] else "no")
            regret = "—" if x["rmse_regret"] is None else f"{lb}{x['rmse_regret']:.4f}{flag}"
            L.append(f"| {r['subject']} | {x['window']} | {x['scenario']} | {x['crb_best_det']} | "
                     f"{f(x['rmse_best_det'])} | {same} | {lb}{f(x['rmse_at_crb_best_mm'])} | "
                     f"{f(x['rmse_best_mm'])} | {regret} | {x['n_excluded_saturated']} | {f(x['n_excluded_below_best'])} |")
    L += ["", f"Cells where CRB-best = RMSE-best: {summary['n_same']} of {summary['n_cells']}. "
          f"Cells with CRB-best saturated: {summary['n_crb_best_saturated']}.", "",
          "R1 per-draw RMSE regret of choosing by CRB (30 draws; lower-bound regrets included as their value):", "",
          "| subject | window | median | p90 | max | draws where CRB-best = RMSE-best | draws with CRB-best saturated | draws with no unsaturated detector |",
          "|---|---|---|---|---|---|---|---|"]
    for r, _ in results:
        for x in summary["per_draw"][r["subject"]]:
            L.append(f"| {r['subject']} | {x['window']} | {f(x['median'])} | {f(x['p90'])} | {f(x['max'])} | "
                     f"{x['n_same']}/{x['n_draws']} | {x['n_crb_best_saturated']} | {x['n_no_unsaturated']} |")
    L += ["", "## 5. Path index vs reference bias (Spearman, per patient)", "",
          "Bent ray: dT(p) = T_true(p) − T_nom(p), first-arrival times from fast marching (scikit-fmm, 2nd order) "
          "started at the Bragg point on the true and the nominal map. Straight ray: v1 indices (I_R1 = "
          "sqrt(Σ (σ·T_class)²), I_draw = Σ e·T_class, S: plain sum of dc/c² along the straight path), now compared "
          "with the reference bias.", "",
          "### 5a. R1 main: RMS reference bias vs RMS dT (bent) / I_R1 (straight)", "",
          "All detectors (saturated draws at span edge), and only detectors with no saturated draw.", "",
          "| subject | window | bent ρ (all) | bent ρ (no saturated draw) | straight ρ (all) | straight ρ (no saturated draw) |",
          "|---|---|---|---|---|---|"]
    for r, _ in results:
        for w in WINDOWS:
            s = r["index_stats"][w]
            L.append(f"| {r['subject']} | {w} | {sp(s['R1_main_bent'])} | {sp(s['R1_main_bent_unsaturated_only'])} | "
                     f"{sp(s['R1_main_straight'])} | {sp(s['R1_main_straight_unsaturated_only'])} |")
    L += ["", "### 5b. R1 secondary: signed bias vs signed index, per draw (saturated solves excluded)", "",
          "Sign conventions differ by construction: e > 0 is a faster true map, which makes I_draw = Σ e·T_class "
          "positive and dT = T_true − T_nom negative. Equal |ρ| with opposite sign is the same ordering.", "",
          "| subject | window | bent pooled over draws ρ | bent per-draw ρ median [min, max] | straight pooled over draws ρ | straight per-draw ρ median [min, max] |",
          "|---|---|---|---|---|---|"]

    def pdr(x):
        return "—" if x is None else f"{x['median']:+.3f} [{x['min']:+.3f}, {x['max']:+.3f}] (draws={x['n_draws']})"

    for r, _ in results:
        for w in WINDOWS:
            s = r["index_stats"][w]
            L.append(f"| {r['subject']} | {w} | {sp(s['R1_signed_pooled_bent'])} | {pdr(s['R1_signed_per_draw_bent'])} | "
                     f"{sp(s['R1_signed_pooled_straight'])} | {pdr(s['R1_signed_per_draw_straight'])} |")
    L += ["", "### 5c. S1–S3: |reference bias| vs |dT| (bent) / |I| (straight)", "",
          "Main columns exclude saturated detectors; 'edge' columns include them with |bias| = span edge.", "",
          "| subject | window | scenario | bent ρ | straight ρ | bent ρ (edge) | straight ρ (edge) |",
          "|---|---|---|---|---|---|---|"]
    for r, _ in results:
        for w in WINDOWS:
            s = r["index_stats"][w]
            for n in S_SCENARIOS:
                L.append(f"| {r['subject']} | {w} | {n} | {sp(s[f'{n}_bent'])} | {sp(s[f'{n}_straight'])} | "
                         f"{sp(s[f'{n}_bent_with_saturated_at_edge'])} | {sp(s[f'{n}_straight_with_saturated_at_edge'])} |")
    L += ["", "Detectors with zero straight-ray index in S2/S3 and their bent-ray |dT|:", "",
          "| subject | scenario | n with straight I = 0 | of n adm. | median \\|dT\\| there (ns) | max \\|dT\\| there (ns) |",
          "|---|---|---|---|---|---|"]
    for row in summary["zero_index"]:
        L.append(f"| {row['subject']} | {row['scenario']} | {row['n_zero']} | {row['n_adm']} | "
                 f"{f(row['median_abs_dt_ns'])} | {f(row['max_abs_dt_ns'])} |")
    L += ["", "## Figures (no CT pixels)", "",
          "- `mismatch_v2/bias_vs_bent_index.png`: reference bias vs eikonal dT, per window and scenario; colour = "
          "patient, × = saturated (|bias| = edge).",
          "- `mismatch_v2/bias_vs_straight_index.png`: same with the straight-ray index.",
          "- `mismatch_v2/crb_vs_rmse_along_contour.png`: CRB and RMSE (reference bias) along the skin contour.", ""]
    return "\n".join(L)


def zero_index(results):
    rows = []
    for r, _ in results:
        for n in ("S2_bone_minus19", "S3_bone_minus28"):
            zero = np.array(r["straight_index_s"][n]) == 0.0
            d = np.abs(np.array(r["eikonal_dT_s"][n]))[zero] * 1e9
            rows.append({"subject": r["subject"], "scenario": n, "n_zero": int(zero.sum()), "n_adm": int(len(zero)),
                         "median_abs_dt_ns": float(np.median(d)) if len(d) else None,
                         "max_abs_dt_ns": float(np.max(d)) if len(d) else None})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [load(s) for s in SUBJECTS]
    choice, per_draw = {}, {}
    for r, _ in results:
        choice[r["subject"]], per_draw[r["subject"]] = choice_rows(r)
    cells = [x for rows in choice.values() for x in rows]
    summary = {"setup": {r["subject"]: setup_rows(r) for r, _ in results},
               "interpolant": {r["subject"]: interpolant_rows(r) for r, _ in results},
               "loo": {r["subject"]: loo_rows(r) for r, _ in results},
               "bias": {r["subject"]: bias_rows(r) for r, _ in results},
               "linear_vs_reference": {r["subject"]: linear_vs_reference(r, r1) for r, r1 in results},
               "choice": choice, "per_draw": per_draw,
               "n_cells": len(cells), "n_same": sum(bool(x["same"]) for x in cells),
               "n_crb_best_saturated": sum(x["crb_best_saturated"] for x in cells),
               "zero_index": zero_index(results)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    write_csv(results)
    figures(results)
    (DOCS / "MISMATCH_RESULTS_v2.md").write_text(markdown(results, summary))


if __name__ == "__main__":
    main()
