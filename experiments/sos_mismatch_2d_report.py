"""Tables and figures for experiments/sos_mismatch_2d.py.

Reads <patient ROOT>/mismatch/mismatch.json for the 3 patients, writes
docs/sos_beamangle/mismatch/{summary.json, nonlinear_check.csv, *.png} and
docs/sos_beamangle/MISMATCH_RESULTS.md. Every number in the markdown is read from
summary.json or the per-patient json; nothing is typed by hand. Figures contain no CT.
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
from sos_mismatch_2d import S_SCENARIOS, SUBJECTS, WINDOWS, spearman  # noqa: E402

DOCS = REPO / "docs/sos_beamangle"
OUT = DOCS / "mismatch"


def load(subject):
    exp.select_patient(subject)
    return json.loads((exp.ROOT / "mismatch" / "mismatch.json").read_text())


def f(x, d=4):
    return "—" if x is None else f"{x:.{d}g}"


def pooled_stats(results):
    pooled = {}
    for w in WINDOWS:
        rss = np.concatenate([r["index_R1_rss_s"] for r in results])
        rms = np.concatenate([r["r1_rms_bias_mm"][w] for r in results])
        row = {"R1_rms_vs_rss": spearman(rss, rms)}
        for name in S_SCENARIOS:
            idx = np.abs(np.concatenate([r["scenarios"][name]["index_s"] for r in results]))
            b = np.abs(np.concatenate([r["scenarios"][name]["linear_bias_mm"][w] for r in results]))
            row[name] = spearman(idx, b)
        pooled[w] = row
    return pooled


def bias_summary(r):
    rows = []
    for w in WINDOWS:
        crb = np.array(r["crb_mm"][w])
        best = int(np.argmin(crb))
        rms = np.array(r["r1_rms_bias_mm"][w])
        rows.append({"window": w, "scenario": "R1 (RMS over 30 draws)", "median_abs": float(np.median(rms)),
                     "max_abs": float(np.max(rms)), "at_crb_best": float(rms[best]), "crb_best": float(crb[best])})
        for name in S_SCENARIOS:
            b = np.array(r["scenarios"][name]["linear_bias_mm"][w])
            rows.append({"window": w, "scenario": name, "median_abs": float(np.median(np.abs(b))),
                         "max_abs": float(np.max(np.abs(b))), "at_crb_best": float(b[best]),
                         "crb_best": float(crb[best])})
    return rows


def nonlinear_summary(r):
    rows = []
    for w in WINDOWS:
        sel = [x for x in r["nonlinear_check"] if x["window"] == w and x["scenario"] != "nominal_control"]
        rel = [x["rel_diff"] for x in sel if x["rel_diff"] is not None]
        rows.append({"window": w, "n_pairs": len(sel),
                     "n_pairs_with_saturation": sum(x["n_saturated"] > 0 for x in sel),
                     "saturated_trials": sum(x["n_saturated"] for x in sel),
                     "total_trials": sum(x["n_trials"] for x in sel),
                     "n_all_saturated": sum(x["nonlinear_bias_mm"] is None for x in sel),
                     "n_disagree_gt20pct": sum(x["disagree_gt20pct"] for x in sel),
                     "n_disagree_gt20pct_and_gt_2se": sum(
                         x["disagree_gt20pct"] and x["abs_diff_mm"] > 2 * x["nonlinear_bias_se_mm"] for x in sel
                         if x["nonlinear_bias_se_mm"] is not None),
                     "median_rel_diff": float(np.median(rel)) if rel else None,
                     "max_rel_diff": float(np.max(rel)) if rel else None})
    return rows


def zero_index(results):
    rows = []
    for r in results:
        for name in S_SCENARIOS:
            idx = np.array(r["scenarios"][name]["index_s"])
            zero = idx == 0.0
            for w in WINDOWS:
                b = np.abs(np.array(r["scenarios"][name]["linear_bias_mm"][w]))[zero]
                rows.append({"subject": r["subject"], "scenario": name, "window": w, "n_zero": int(zero.sum()),
                             "n_adm": int(len(idx)),
                             "median_abs_bias": float(np.median(b)) if len(b) else None,
                             "max_abs_bias": float(np.max(b)) if len(b) else None})
    return rows


def scenario_group(name):
    return "R1" if name.startswith("R1") else name


def disagreement_where(r):
    lo, hi = min(r["template_ranges_mm"]), max(r["template_ranges_mm"])
    rows = []
    for w in WINDOWS:
        for group in ["R1"] + list(S_SCENARIOS):
            for inside in ("yes", "no"):
                sel = [x for x in r["nonlinear_check"] if x["window"] == w and x["scenario"] != "nominal_control"
                       and scenario_group(x["scenario"]) == group
                       and (lo <= x["linear_bias_mm"] <= hi) == (inside == "yes")]
                if not sel:
                    continue
                rows.append({"window": w, "group": group, "inside_span": inside, "n_pairs": len(sel),
                             "n_pairs_with_saturation": sum(x["n_saturated"] > 0 for x in sel),
                             "n_all_saturated": sum(x["nonlinear_bias_mm"] is None for x in sel),
                             "n_disagree": sum(x["disagree_gt20pct"] for x in sel),
                             "n_disagree_gt_2se": sum(
                                 x["disagree_gt20pct"] and x["abs_diff_mm"] > 2 * x["nonlinear_bias_se_mm"]
                                 for x in sel if x["nonlinear_bias_se_mm"] is not None)})
    return rows


def write_csv(results):
    keys = ["subject", "scenario", "detector", "window", "n_trials", "n_saturated", "linear_bias_mm",
            "nonlinear_bias_mm", "nonlinear_bias_se_mm", "nonlinear_std_mm", "crb_mm", "abs_diff_mm",
            "rel_diff", "disagree_gt20pct"]
    with open(OUT / "nonlinear_check.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for r in results:
            for x in r["nonlinear_check"]:
                writer.writerow({"subject": r["subject"], **{k: x[k] for k in keys if k != "subject"}})
    with open(OUT / "disagreements.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for r in results:
            for x in r["nonlinear_check"]:
                if x["disagree_gt20pct"]:
                    writer.writerow({"subject": r["subject"], **{k: x[k] for k in keys if k != "subject"}})


def figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(WINDOWS), 4, figsize=(17, 11), squeeze=False)
    for i, w in enumerate(WINDOWS):
        for j, name in enumerate(["R1"] + list(S_SCENARIOS)):
            ax = axes[i, j]
            for k, r in enumerate(results):
                if name == "R1":
                    x = np.array(r["index_R1_rss_s"]) * 1e9
                    y = np.array(r["r1_rms_bias_mm"][w])
                else:
                    x = np.abs(np.array(r["scenarios"][name]["index_s"])) * 1e9
                    y = np.abs(np.array(r["scenarios"][name]["linear_bias_mm"][w]))
                ax.plot(x, y, "o", ms=3, alpha=0.7, color=f"C{k}", label=r["subject"] if (i, j) == (0, 0) else None)
            ax.set_xlabel("I_R1 (ns)" if name == "R1" else "|I| (ns)")
            ax.set_ylabel("RMS bias (mm)" if name == "R1" else "|bias| (mm)")
            ax.set_title(f"{name} — {w}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "bias_vs_index.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(len(results), len(WINDOWS), figsize=(16, 4 * len(results)), squeeze=False)
    for i, r in enumerate(results):
        arc = np.array(r["arc_mm"])
        order = np.argsort(arc)
        for j, w in enumerate(WINDOWS):
            ax = axes[i, j]
            crb = np.array(r["crb_mm"][w])
            ax.plot(arc[order], crb[order], "k.-", lw=0.8, ms=3, label="CRB (noise only)")
            ax.plot(arc[order], np.sqrt(np.array(r["r1_rms_bias_mm"][w]) ** 2 + crb ** 2)[order], ".-",
                    lw=0.8, ms=3, label="RMSE, R1 (RMS bias)")
            for k, name in enumerate(S_SCENARIOS):
                b = np.array(r["scenarios"][name]["linear_bias_mm"][w])
                ax.plot(arc[order], np.sqrt(b ** 2 + crb ** 2)[order], ".-", lw=0.6, ms=2,
                        color=f"C{k + 2}", label=f"RMSE, {name}")
            ax.set_yscale("log")
            ax.set_title(f"{r['subject']} — {w}", fontsize=9)
            ax.set_xlabel("position along skin contour (mm)")
            ax.set_ylabel("mm")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "crb_vs_rmse_along_contour.png", dpi=110)
    plt.close(fig)


def markdown(results, summary):
    L = ["# SoS-mismatch range bias per detector, and a CT-only path index", "",
         "Generated by `experiments/sos_mismatch_2d_report.py` from `scratchpad/.../mismatch/mismatch.json` "
         "(per patient) and `docs/sos_beamangle/mismatch/summary.json`. Definitions and every choice not set "
         "by the task: ASSUMPTIONS.md section G. Numbers are reported without judging their size.", "",
         "Bias = mean(estimated R) − true R. Linear bias per detector: Σ g·(s_true − s_nom) / Σ g², "
         "with g the cached nominal derivative trace (Experiment A), all after the 3.7 µs pulse. "
         "Linear std = noise-only CRB (Experiment A, same window). RMSE = sqrt(bias² + std²).", "",
         "## 1. Setup and QA", "",
         "| subject | n adm. | E0 (MeV) | template ranges rel. to R_true (mm) | E0 Bragg − Exp A mid (mm) | ‖g − FD(E0±1)‖/‖g‖ |",
         "|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['subject']} | {len(r['detectors'])} | {r['templates']['e0']['energy']:.2f} | "
                 + ", ".join(f"{x:+.2f}" for x in r["template_ranges_mm"])
                 + f" | {r['qa']['e0_bragg_minus_expA_mid_mm']:+.3f} | {r['qa']['g_vs_fd_relative_l2']:.3f} |")
    L += ["", "`‖g − FD‖/‖g‖` compares the cached derivative (difference of E0 ± 1 MeV doses, Experiment A) with the "
          "finite difference of the newly forwarded E0 ± 1 MeV templates; both come from the same doses, so this "
          "checks the forward pipeline reproduces the cache.", "",
          "## 2. Linear bias per detector (admissible set)", "",
          "| subject | window | scenario | median \\|bias\\| (mm) | max \\|bias\\| (mm) | bias at CRB-best (mm) | CRB at CRB-best (mm) |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        for row in summary["bias_summary"][r["subject"]]:
            L.append(f"| {r['subject']} | {row['window']} | {row['scenario']} | {f(row['median_abs'])} | "
                     f"{f(row['max_abs'])} | {f(row['at_crb_best'])} | {f(row['crb_best'])} |")
    L += ["", "## 3. Path index vs bias (Spearman, admissible detectors)", "",
          "Main test (R1): RMS bias over 30 draws vs I_R1 = sqrt(Σ (σ·T_class)²). "
          "Secondary (R1): signed per-draw bias vs I_draw = Σ e·T_class, pooled over draws and per draw. "
          "S1–S3: |bias| vs |plain-sum index|.", "",
          "| subject | window | R1 main ρ (p, n) | R1 signed pooled ρ (n) | R1 per-draw ρ median [min, max] | S1 ρ | S2 ρ | S3 ρ |",
          "|---|---|---|---|---|---|---|---|"]

    def sp(x):
        return "—" if x["rho"] is None else f"{x['rho']:+.3f} (p={x['p']:.2g}, n={x['n']})"

    for r in results:
        for w in WINDOWS:
            s = r["index_stats"][w]
            pd = s["R1_signed_per_draw_rho"]
            pooled = s["R1_signed_pooled"]
            pooled_text = "—" if pooled["rho"] is None else f"{pooled['rho']:+.3f} (n={pooled['n']})"
            L.append(f"| {r['subject']} | {w} | {sp(s['R1_rms_vs_rss'])} | {pooled_text} | "
                     f"{pd['median']:+.3f} [{pd['min']:+.3f}, {pd['max']:+.3f}] | "
                     + " | ".join(sp(s[n]) for n in S_SCENARIOS) + " |")
    for w in WINDOWS:
        s = summary["pooled_index_stats"][w]
        L.append(f"| **pooled (3 patients)** | {w} | {sp(s['R1_rms_vs_rss'])} | — | — | "
                 + " | ".join(sp(s[n]) for n in S_SCENARIOS) + " |")
    L += ["", "Detectors whose straight path has zero index (the perturbed class is not on the straight "
          "Bragg→detector path), and their linear |bias|:", "",
          "| subject | scenario | window | n detectors with I = 0 | of n adm. | median \\|bias\\| (mm) | max \\|bias\\| (mm) |",
          "|---|---|---|---|---|---|---|"]
    for row in summary["zero_index"]:
        L.append(f"| {row['subject']} | {row['scenario']} | {row['window']} | {row['n_zero']} | {row['n_adm']} | "
                 f"{f(row['median_abs_bias'])} | {f(row['max_abs_bias'])} |")
    L += ["", "## 4. Is the CRB-best detector also the RMSE-best detector? (linear bias, std = CRB)", "",
          "| subject | window | scenario | CRB-best det. | RMSE-best det. | same | RMSE at CRB-best (mm) | best RMSE (mm) | RMSE regret |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for w in WINDOWS:
            for name, x in r["crb_vs_rmse_choice"][w].items():
                if name == "R1_per_draw_regret":
                    continue
                L.append(f"| {r['subject']} | {w} | {name} | {x['crb_best_detector']} | {x['rmse_best_detector']} | "
                         f"{'yes' if x['same'] else 'no'} | {f(x['rmse_at_crb_best_mm'])} | {f(x['rmse_best_mm'])} | "
                         f"{x['rmse_regret']:.4f} |")
    L += ["", "R1 per-draw RMSE regret of choosing by CRB (30 draws):", "",
          "| subject | window | median | p90 | max | draws where CRB-best = RMSE-best |", "|---|---|---|---|---|---|"]
    for r in results:
        for w in WINDOWS:
            x = r["crb_vs_rmse_choice"][w]["R1_per_draw_regret"]
            L.append(f"| {r['subject']} | {w} | {x['median']:.4f} | {x['p90']:.4f} | {x['max']:.4f} | {x['n_same']}/30 |")
    L += ["", "## 5. Nonlinear estimator check (10 detectors per patient, 400 noise trials each)", "",
          "All 33 true-map scenarios × 10 detectors × 3 windows per patient. Full rows: `mismatch/nonlinear_check.csv`.", "",
          "| subject | window | pairs | pairs with ≥1 saturated trial | saturated / total trials | pairs fully saturated | "
          "pairs disagreeing > 20 % | … of which > 2 SE | median rel. diff | max rel. diff |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for row in summary["nonlinear_summary"][r["subject"]]:
            L.append(f"| {r['subject']} | {row['window']} | {row['n_pairs']} | {row['n_pairs_with_saturation']} | "
                     f"{row['saturated_trials']} / {row['total_trials']} | {row['n_all_saturated']} | "
                     f"{row['n_disagree_gt20pct']} | {row['n_disagree_gt20pct_and_gt_2se']} | "
                     f"{f(row['median_rel_diff'])} | {f(row['max_rel_diff'])} |")
    L += ["", "Where the disagreements are. Pairs grouped by scenario group and by whether the linear bias lies "
          "inside the template span [min, max template range] (outside it the bounded estimator cannot report "
          "the linear value). Every disagreeing pair is listed in `mismatch/disagreements.csv`.", "",
          "| subject | window | scenario group | linear bias inside span? | pairs | pairs with ≥1 saturated | "
          "fully saturated | disagree > 20 % | … of which > 2 SE |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for row in summary["disagreement_where"][r["subject"]]:
            L.append(f"| {r['subject']} | {row['window']} | {row['group']} | {row['inside_span']} | {row['n_pairs']} | "
                     f"{row['n_pairs_with_saturation']} | {row['n_all_saturated']} | {row['n_disagree']} | "
                     f"{row['n_disagree_gt_2se']} |")
    L += ["", "Measured std over noise trials vs CRB at each checked detector (nominal-map control: truth = nominal):", "",
          "| subject | det. | window | CRB (mm) | measured std (mm) | std / CRB | control bias (mm) | saturated |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        for x in r["nonlinear_check"]:
            if x["scenario"] == "nominal_control":
                ratio = None if x["nonlinear_std_mm"] is None else x["nonlinear_std_mm"] / x["crb_mm"]
                L.append(f"| {r['subject']} | {x['detector']} | {x['window']} | {f(x['crb_mm'])} | "
                         f"{f(x['nonlinear_std_mm'])} | {f(ratio, 3)} | {f(x['nonlinear_bias_mm'])} | {x['n_saturated']} |")
    L += ["", "## Figures (no CT pixels)", "",
          "- `mismatch/bias_vs_index.png`: |bias| (or RMS bias) vs index, every admissible detector, 3 patients.",
          "- `mismatch/crb_vs_rmse_along_contour.png`: CRB and RMSE along the skin contour per patient and window.", ""]
    return "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [load(s) for s in SUBJECTS]
    summary = {"pooled_index_stats": pooled_stats(results),
               "bias_summary": {r["subject"]: bias_summary(r) for r in results},
               "nonlinear_summary": {r["subject"]: nonlinear_summary(r) for r in results},
               "disagreement_where": {r["subject"]: disagreement_where(r) for r in results},
               "zero_index": zero_index(results)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    write_csv(results)
    figures(results)
    (DOCS / "MISMATCH_RESULTS.md").write_text(markdown(results, summary))


if __name__ == "__main__":
    main()
