"""Final presentation: slide figures 2, 3 and 5 of experiments/multidet_slides.py for the 7 final patients,
grouped narrow | wide, plus the numbers in docs/sos_beamangle/FINAL_7_PATIENTS.md.

No new k-Wave or TOPAS runs. Inputs: scratchpad/gridsearch_v3/<subject>.json (single detector) and
scratchpad/multidet_v1/<subject>_pairs.npz (pairs). Outputs go to docs/sos_beamangle/final7/ (the skin map contains
CT pixels: keep it out of git) and scratchpad/multidet_v1/summary_final7.json (the 4-patient summary.json is untouched).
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

import multidet_slides as ms  # noqa: E402
import sos_gridsearch_v3 as gs  # noqa: E402
import sos_multidet_v1 as md  # noqa: E402
from sos_gridsearch_v3_report import rmse_set, rows_of  # noqa: E402

FINAL = ["RIDER-1346917136", "RIDER-1332496276", "RIDER-1532432635", "RIDER-3115188676",
         "RIDER-3152132495", "RIDER-9762593735", "RIDER-8509201188"]
LABEL = {s: f"Hasta {i + 1}" for i, s in enumerate(FINAL)}
GROUPS = {"dar pencere": ["RIDER-1346917136", "RIDER-3152132495", "RIDER-9762593735"],
          "geniş pencere": ["RIDER-1332496276", "RIDER-1532432635", "RIDER-3115188676", "RIDER-8509201188"]}
ORDER = [s for g in GROUPS.values() for s in g]
OUT = REPO / "docs/sos_beamangle/final7"
SUMMARY = md.OUT / "summary_final7.json"
WIN = ms.WIN
WIN_TR = {"direct+10us": "kısa kayıt", "direct+30us": "orta kayıt", "full": "tam kayıt"}
SCEN = ms.SCEN
GAP = 0.8
ms.LABEL.clear()
ms.LABEL.update(LABEL)
ms.SLIDES = OUT
DATA = {}


def xpos():
    """x position per subject in ORDER, with a gap between the groups, and the group centres."""
    x, pos, centres = 0.0, {}, {}
    for g, subs in GROUPS.items():
        first = x
        for s in subs:
            pos[s] = x
            x += 1
        centres[g] = (first + x - 1) / 2
        x += GAP
    return pos, centres


def group_axis(ax, pos, centres):
    ax.set_xticks([pos[s] for s in ORDER], [LABEL[s] for s in ORDER])
    xs = [pos[s] for s in GROUPS["geniş pencere"]][0] - (1 + GAP) / 2
    ax.axvline(xs, color=ms.GREY, lw=1, ls="--")
    for g, c in centres.items():
        ax.text(c, -0.13, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=16, fontweight="bold",
                color=ms.INK)


def crb_best_values(P):
    j = P["best_crb"]
    bias, sat = np.array(P["g"]["grid"]["bias"][WIN]), np.array(P["g"]["grid_sat"]["sat"][WIN])
    vals = {"CRB": (float(P["crb"][j]), False)}
    for sc in SCEN:
        rows = rows_of(P["names"], sc)
        b = np.sqrt(np.mean(bias[rows, j] ** 2)) if sc == "R1" else abs(bias[rows[0], j])
        vals[sc] = (float(b), bool(sat[rows, j].any()))
    return j, vals


def fig2(Ps):
    keys = ["CRB"] + list(SCEN)
    colors = [ms.INK, ms.BLUE, ms.ORANGE, ms.AQUA, "#8e5bd6"]
    pos, centres = xpos()
    fig, ax = plt.subplots(figsize=(13.3, 6.2))
    width = 0.16
    out = {}
    for n, P in enumerate(Ps):
        j, vals = crb_best_values(P)
        out[LABEL[P["subject"]]] = {"detector": int(P["allowed"][j]),
                                    **{k: {"mm": v, "saturated": s} for k, (v, s) in vals.items()}}
        for ki, k in enumerate(keys):
            v, s = vals[k]
            ax.bar(pos[P["subject"]] + (ki - 2) * width, v, width, color=colors[ki], hatch="//" if s else None,
                   edgecolor="white",
                   label=(("CRB (gürültü)" if k == "CRB" else f"|sapma|, {SCEN[k]}" + (" (RMS, 30 çekiliş)" if k == "R1" else ""))
                          if n == 0 else None))
    ax.set_yscale("log")
    group_axis(ax, pos, centres)
    ax.set_ylabel("mm (log ölçek)")
    ax.grid(axis="y", color="#e6e6e1", lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(matplotlib.patches.Patch(facecolor="white", edgecolor=ms.INK, hatch="//"))
    labels.append("taralı: doymuş, alt sınır")
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ms.comma(ax)
    ms.save(fig, "2_gurultu_vs_sapma_7hasta.png")
    DATA["2_gurultu_vs_sapma_7hasta"] = {"window": WIN, "detector": "CRB-best single detector", "values": out}


def inset(ax, P, a, norm):
    lo, hi = a.min(0) - 6, a.max(0) + 6
    ins = ax.inset_axes([0.60, 0.04, 0.38, 0.50], zorder=10)
    d, dx = P["data"], P["meta"]["dx_mm"]
    ins.imshow(np.clip(d["hu"], -1000, 400), cmap="gray", extent=[0, d["hu"].shape[1] * dx, d["hu"].shape[0] * dx, 0])
    ins.set_xlim(lo[1], hi[1])
    ins.set_ylim(hi[0], lo[0])
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color("white")
    ms.skin_points(ins, P, a, np.ones(len(a), bool), norm, scale=0.6)
    ax.indicate_inset_zoom(ins, edgecolor="white", alpha=1)


def fig3(Ps):
    by = {P["subject"]: P for P in Ps}
    vals = np.concatenate([P["rmse"] for P in Ps])
    norm = LogNorm(vals.min(), vals.max())
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), gridspec_kw={"hspace": 0.12, "wspace": 0.32})
    slots = {"dar pencere": axes[0, :3], "geniş pencere": axes[1, :]}
    out = {}
    for g, subs in GROUPS.items():
        for ax, s in zip(slots[g], subs):
            P = by[s]
            dx = P["meta"]["dx_mm"]
            ms.ct(ax, P)
            ms.beam(ax, P)
            a = P["data"]["sensors"][P["allowed"]] * dx
            keep = ms.thin(a, ms.MAP_SPACING_MM, ~P["sat"])
            sc = ms.skin_points(ax, P, a, keep, norm, scale=0.7)
            if keep.sum() < 10:
                inset(ax, P, a, norm)
                keep = np.ones(len(a), bool)
            fx, fy = ms.free_corner(ax, a)
            ax.text(fx, fy, LABEL[s], transform=ax.transAxes, va="top" if fy > 0.5 else "bottom",
                    ha="right" if fx > 0.5 else "left", color="white", fontsize=14, fontweight="bold", bbox=ms.LABEL_BOX,
                    zorder=9)
            for lab in (ax.xaxis.label, ax.yaxis.label):
                lab.set_size(12)
            ax.tick_params(labelsize=11)
            out[LABEL[s]] = {"group": g, "crb_best_detector": int(P["allowed"][P["best_crb"]]),
                             "crb_best_rmse_mm": float(P["rmse"][P["best_crb"]]),
                             "crb_best_saturated": bool(P["sat"][P["best_crb"]]),
                             "rmse_best_detector": None if P["best_rmse"] is None else int(P["allowed"][P["best_rmse"]]),
                             "rmse_best_mm": None if P["best_rmse"] is None else float(P["rmse"][P["best_rmse"]]),
                             "n_saturated": int(P["sat"].sum()), "n": int(len(P["sat"])),
                             "n_drawn": int(keep.sum()), "drawn_min_spacing_mm": ms.MAP_SPACING_MM}
    for g, row in (("dar pencere", 0), ("geniş pencere", 1)):
        axes[row, 0].annotate(g, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center",
                              fontsize=16, fontweight="bold", color=ms.INK)
    side = axes[0, 3]
    side.axis("off")
    cax = side.inset_axes([0.05, 0.08, 0.08, 0.86])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("RMSE, R1 (mm)", fontsize=13)
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 1, 2, 3, 4, 6]))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.ax.tick_params(labelsize=11)
    handles = [Line2D([], [], color="#ff9800", lw=3), Line2D([], [], marker="*", ls="", color=ms.RED, ms=14),
               Line2D([], [], marker="o", ls="", color=ms.GREY, ms=7), Line2D([], [], marker="^", ls="", color=ms.GREY, ms=8),
               Line2D([], [], marker="D", ls="", mfc="none", mec=ms.INK, mew=2, ms=10),
               Line2D([], [], marker="o", ls="", mfc="none", mec="#00b8d4", mew=2, ms=11)]
    side.legend(handles, ["demet hattı", "Bragg tepesi", "doymamış", "doymuş (alt sınır)", "gürültüye göre en iyi",
                          "RMSE'ye göre en iyi"], loc="center left", bbox_to_anchor=(0.42, 0.5), frameon=False, fontsize=12,
                title="kısa kayıt, R1", title_fontsize=12)
    ms.save(fig, "3_deri_haritasi_7hasta.png")
    DATA["3_deri_haritasi_7hasta"] = {"window": WIN, "scenario": "R1", "values": out}


def fig5():
    pos, centres = xpos()
    fig, axes = plt.subplots(2, 1, figsize=(13.3, 8.6))
    out = {}
    for ax, group in zip(axes, ["S1_fat_1445", "R1"]):
        data, xs, cols = [], [], []
        for s in ORDER:
            z = np.load(md.OUT / f"{s}_pairs.npz")
            names = [str(x) for x in z["names"]]
            rs, ss = md.rmse_of(z[f"bias_single_{WIN}"], z[f"sat_single_{WIN}"], z[f"crb_single_{WIN}"], names, group)
            rp, sp = md.rmse_of(z[f"bias_pair_{WIN}"], z[f"sat_pair_{WIN}"], z[f"crb_pair_{WIN}"], names, group)
            data += [rs, rp]
            xs += [pos[s] - 0.2, pos[s] + 0.2]
            cols += [ms.BLUE, ms.ORANGE]
            out[f"{LABEL[s]}|{SCEN[group]}"] = {
                k: {"n": int(len(r)), "median_mm": float(np.median(r)), "q25_mm": float(np.percentile(r, 25)),
                    "q75_mm": float(np.percentile(r, 75)), "min_mm": float(r.min()), "saturated_fraction": float(sa.mean())}
                for k, r, sa in (("1_dedektor", rs, ss), ("2_dedektor", rp, sp))}
        bp = ax.boxplot(data, positions=xs, widths=0.34, patch_artist=True, showfliers=False, whis=(5, 95),
                        medianprops={"color": ms.INK, "lw": 2})
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
            [t for t in (0.01, 0.03, 0.1, 0.3, 0.5, 1, 2, 3, 5, 7, 10) if lo <= t <= hi]))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        group_axis(ax, pos, centres)
        if group == "S1_fat_1445":
            for t in ax.texts:
                t.set_visible(False)
        ax.set_ylabel(f"RMSE, {SCEN[group]} (mm)")
        ax.grid(axis="y", color="#e6e6e1", lw=0.8)
        ax.set_axisbelow(True)
        ax.text(0.01, 0.98, SCEN[group], transform=ax.transAxes, va="top", fontsize=18, fontweight="bold")
        ms.comma(ax)
    fig.legend([matplotlib.patches.Patch(color=ms.BLUE, alpha=0.75), matplotlib.patches.Patch(color=ms.ORANGE, alpha=0.75),
                Line2D([], [], color="none")],
               ["1 dedektör (tüm kabul edilebilir noktalar)", "2 dedektör (≥ 15° ayrık tüm çiftler)",
                "kutu: 25.–75. yüzdelik, çizgi: medyan, bıyıklar: 5. ve 95. yüzdelik; kısa kayıt"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    ms.save(fig, "5_bir_vs_iki_dedektor_7hasta.png")
    DATA["5_bir_vs_iki_dedektor_7hasta"] = {"window": WIN, "note": "saturated positions included at their lower-bound value",
                                            "values": out}


def single_cells():
    """All 84 single-detector cells from scratchpad/gridsearch_v3/<subject>.json, same rule as sos_gridsearch_v3_report."""
    rows = []
    for s in FINAL:
        d = json.loads((gs.OUT / f"{s}.json").read_text())
        L, names = d["levels"]["single"], d["names"]
        for w in gs.WINDOWS:
            crb = np.array(L["crb_mm"][w])
            gb, gsat = np.array(L["grid"]["bias"][w]), np.array(L["grid_sat"]["sat"][w])
            best = int(np.argmin(crb))
            for g in SCEN:
                b, sat = rmse_set(gb, gsat, crb, rows_of(names, g), g)
                rmse = np.sqrt(b ** 2 + crb ** 2)
                ok = np.flatnonzero(~sat)
                rows.append({"subject": s, "label": LABEL[s], "window": w, "scenario": SCEN[g],
                             "crb_best_crb_mm": float(crb[best]), "crb_best_sos_mm": float(b[best]),
                             "crb_best_saturated": bool(sat[best]), "ratio_sos_over_noise": float(b[best] / crb[best]),
                             "crb_best_rmse_mm": float(rmse[best]),
                             "rmse_best_mm": float(rmse[ok].min()) if len(ok) else None,
                             "same_best": (int(ok[np.argmin(rmse[ok])]) == best) if len(ok) else None})
    return rows


def stored_same_best():
    """same_best as stored by the earlier summary files, for the cross-check."""
    out = {}
    g = json.loads((REPO / "docs/sos_beamangle/gridsearch/summary.json").read_text())["patients"]
    srcs = {s: g[s]["levels"]["single"]["cells"] for s in g}
    srcs["RIDER-3115188676"] = json.loads((gs.OUT / "RIDER-3115188676_summary.json").read_text())["levels"]["single"]["cells"]
    for p in json.loads((REPO / "docs/sos_beamangle/groups_v1/summary.json").read_text())["patients"]:
        if p["subject"] in FINAL:
            srcs[p["subject"]] = p["cells"]
    for s, cells in srcs.items():
        if s in FINAL:
            for k, c in cells.items():
                w, sc = k.split("|")
                out[(s, w, SCEN[sc])] = c["same_best"]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Ps = [ms.patient(s) for s in ORDER]
    fig2(Ps)
    fig3(Ps)
    fig5()
    md.summarise(FINAL, LABEL, SUMMARY)
    cells = single_cells()
    stored = stored_same_best()
    mism = [c for c in cells if stored.get((c["subject"], c["window"], c["scenario"]), "missing") != c["same_best"]]
    DATA["single_cells"] = cells
    DATA["same_best_crosscheck"] = {"n_cells": len(cells), "n_stored": len(stored), "n_mismatch": len(mism)}
    DATA["patients"] = {LABEL[s]: {"subject": s, "group": g} for g, subs in GROUPS.items() for s in subs}
    (OUT / "final7_data.json").write_text(json.dumps(DATA, indent=1))
    print(DATA["same_best_crosscheck"])
    report()
    print("\n".join(str(p) for p in sorted(OUT.glob("*"))))



def g2(x):
    if x is None:
        return "none"
    if x == 0:
        return "0"
    from math import floor, log10
    return f"{x:.{max(0, 1 - floor(log10(abs(x))))}f}"


def report():
    D = json.loads((OUT / "final7_data.json").read_text())
    S = json.loads(SUMMARY.read_text())["patients"]
    old = json.loads((md.OUT / "summary.json").read_text())["patients"]
    gv = {p["subject"]: p for p in json.loads((REPO / "docs/sos_beamangle/groups_v1/summary.json").read_text())["patients"]}
    cells = D["single_cells"]
    short = [c for c in cells if c["window"] == WIN]
    unsat = [c for c in short if not c["crb_best_saturated"]]
    rng = lambda xs: f"{g2(min(xs))}–{g2(max(xs))}"  # noqa: E731
    L = ["# Final 7 patients: slide figures and numbers", "",
         "Generated by `experiments/final7_slides.py` from `scratchpad/gridsearch_v3/<subject>.json` (single detector), "
         "`scratchpad/multidet_v1/<subject>_pairs.npz` (pairs) and `scratchpad/multidet_v1/summary_final7.json`. "
         "No new k-Wave or TOPAS runs. Every number below is read back from those files (also dumped to "
         "`final7/final7_data.json`). Short window = `direct+10us` (\"kısa kayıt\" in the figures). Numbers rounded to "
         "two significant figures.", "",
         "## Patients", "", "| label | subject | group |", "|---|---|---|"]
    for lab, p in D["patients"].items():
        L.append(f"| {lab} | {p['subject']} | {p['group'].replace('dar pencere', 'narrow').replace('geniş pencere', 'wide')} |")
    L += ["", "Excluded: RIDER-2655999012 (template span ends at E0, 1 of 12 cells comparable) and all lung-enclosed patients.",
          "", "## Figures (`docs/sos_beamangle/final7/`)", "",
          "| file | content |", "|---|---|",
          "| `2_gurultu_vs_sapma_7hasta.png` | Log bar chart: at the CRB-best single detector, CRB vs abs. bias for R1 (RMS of 30 draws), S1, S2, S3; short window; grouped dar pencere / geniş pencere. Hatched = saturated (lower bound). No CT. |",
          "| `3_deri_haritasi_7hasta.png` | Skin map, R1, short window: admissible points coloured by RMSE (common log scale), CRB-best = diamond (\"gürültüye göre en iyi\"), RMSE-best = ring (\"RMSE'ye göre en iyi\"); top row narrow, bottom row wide. **Contains CT: do not commit.** |",
          "| `5_bir_vs_iki_dedektor_7hasta.png` | One vs two detectors, RMSE distributions for S1 (top) and R1 (bottom), short window, grouped narrow / wide. No CT. |",
          "", "Same plotting code as `experiments/multidet_slides.py` (helpers imported from it); the 4-patient slides in "
          "`scratchpad/multidet_v1/slides/` are unchanged. Figure 6 (example pair) is single-patient (Hasta 3) and was not "
          "regenerated.", "", "Skin map, points drawn / admissible (display thinning to ≥ 9 mm, as before; fewer than 10 → all in a zoom inset):", ""]
    sk = D["3_deri_haritasi_7hasta"]["values"]
    L.append("| patient | drawn / admissible | saturated (R1) | CRB-best RMSE (mm) | RMSE-best RMSE (mm) |")
    L.append("|---|---|---|---|---|")
    for lab, v in sk.items():
        L.append(f"| {lab} | {v['n_drawn']} / {v['n']} | {v['n_saturated']} | {'≥ ' if v['crb_best_saturated'] else ''}{g2(v['crb_best_rmse_mm'])} | "
                 f"{g2(v['rmse_best_mm']) if v['rmse_best_mm'] is not None else 'none (all saturated)'} |")
    L += ["", "## 1. SoS error / noise error at the CRB-best detector (short window)", "",
          "Ratio = |bias| (R1: RMS over 30 draws) / CRB, both at the single detector with the smallest CRB. "
          "'sat' = estimate hit the template-span edge in at least one draw: the bias is then a lower bound.", "",
          "| patient | CRB (mm) | R1 bias (mm) | R1 ratio | S1 bias | S1 ratio | S2 bias | S2 ratio | S3 bias | S3 ratio |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in D["patients"]:
        cs = {c["scenario"]: c for c in short if c["label"] == lab}
        row = [lab, g2(cs["R1"]["crb_best_crb_mm"])]
        for sc in ("R1", "S1", "S2", "S3"):
            c = cs[sc]
            mark = " (sat)" if c["crb_best_saturated"] else ""
            row += [g2(c["crb_best_sos_mm"]) + mark, ("≥ " if mark else "") + g2(c["ratio_sos_over_noise"])]
        L.append("| " + " | ".join(row) + " |")
    h6 = [c for c in short if c["label"] == "Hasta 6" and c["scenario"] != "R1"]
    L += ["", f"- Range over all {len(short)} cells (7 patients × 4 scenarios): {rng([c['ratio_sos_over_noise'] for c in short])}.",
          f"- Range over the {len(unsat)} cells where the CRB-best detector is not saturated: "
          f"{rng([c['ratio_sos_over_noise'] for c in unsat])}. "
          f"{sum(c['ratio_sos_over_noise'] > 1 for c in unsat)} of {len(unsat)} are above 1, "
          f"{sum(c['ratio_sos_over_noise'] > 10 for c in unsat)} above 10.",
          f"- By scenario (unsaturated only): " + "; ".join(
              f"{sc} {rng([c['ratio_sos_over_noise'] for c in unsat if c['scenario'] == sc])} "
              f"(n={sum(c['scenario'] == sc for c in unsat)})" for sc in ("R1", "S1", "S2", "S3") if any(c['scenario'] == sc for c in unsat)) + ".",
          f"- **Hasta 6 caveat.** Its template span is {g2(gv['RIDER-9762593735']['template_range_mm'][0])} to "
          f"{g2(gv['RIDER-9762593735']['template_range_mm'][1])} mm, i.e. it ends at E0 (dropped templates: "
          f"{', '.join(gv['RIDER-9762593735']['dropped_templates'])}). In S1–S3 the CRB-best estimate is pinned at that end: "
          f"bias {g2(h6[0]['crb_best_sos_mm'])} mm, ratio {g2(h6[0]['ratio_sos_over_noise'])}. That is the distance from the "
          "truth to the span end, not a small error. These three cells are the bottom of the all-cell range and look like "
          "near-zero bars in the bar chart. This is the same defect that excluded RIDER-2655999012, only milder.", "",
          "## 2. CRB-best = RMSE-best, single detector, all 84 cells (7 patients × 3 windows × 4 scenarios)", ""]
    n_t = sum(c["same_best"] is True for c in cells)
    n_f = sum(c["same_best"] is False for c in cells)
    n_n = sum(c["same_best"] is None for c in cells)
    L += [f"- Same detector: **{n_t} / 84**. Different: {n_f}. No RMSE-best (every detector saturated): {n_n}.",
          f"- Of the {84 - n_n} cells with an RMSE-best detector: {n_t} / {84 - n_n}.",
          f"- Cross-check: recomputed `same_best` agrees with the stored summaries (`docs/sos_beamangle/gridsearch/summary.json`, "
          f"`scratchpad/gridsearch_v3/RIDER-3115188676_summary.json`, `docs/sos_beamangle/groups_v1/summary.json`) in "
          f"{D['same_best_crosscheck']['n_cells'] - D['same_best_crosscheck']['n_mismatch']} / {D['same_best_crosscheck']['n_cells']} cells.", "",
          "| patient | same | different | no RMSE-best |", "|---|---|---|---|"]
    for lab in D["patients"]:
        cs = [c for c in cells if c["label"] == lab]
        L.append(f"| {lab} | {sum(c['same_best'] is True for c in cs)} | {sum(c['same_best'] is False for c in cs)} | "
                 f"{sum(c['same_best'] is None for c in cs)} |")
    L += ["", "Cells with the same detector: " + ", ".join(f"{c['label']} {c['window']} {c['scenario']}" for c in cells if c["same_best"]) + ".",
          "", "## 3. Two detectors (multidet pairs), 7 patients", "",
          "Pairs: admissible detectors ≥ 15° apart seen from the E0 Bragg peak; CRB_pair and J_pair as in "
          "`experiments/sos_multidet_v1.py`. Summary in `scratchpad/multidet_v1/summary_final7.json` (the 4-patient "
          "`summary.json` is untouched)." + (" Its cells for Hasta 1–4 are identical to the 4-patient summary."
                                               if all(old[k]["cells"] == S[k]["cells"] for k in old) else
                                               " WARNING: cells for Hasta 1–4 differ from the 4-patient summary."),
          f"Single-detector control (recomputed CRB and grid bias vs gridsearch_v3): largest difference "
          f"{g2(max(max(p[k] for k in p if k.startswith('max_crb_diff') or k.startswith('max_bias_diff')) for p in S.values()))} for all 7.", "",
          "| patient | admissible | all pairs | ≥ 15° pairs | detectors in a pair | largest angle (°) |", "|---|---|---|---|---|---|"]
    for s in ORDER:
        p = S[s]
        L.append(f"| {p['label']} | {p['n_detectors']} | {p['n_all_pairs']} | {p['n_feasible_pairs']} | "
                 f"{p['n_detectors_in_pairs']} | {g2(p['max_pair_angle_deg'])} |")
    L += ["", "Numbers behind `5_bir_vs_iki_dedektor_7hasta.png` (same quantities as the 4-patient slide: all positions, "
          "saturated ones at their lower-bound value; short window):", "",
          "| patient | scenario | 1 det: n | median | 25–75 % | min | sat. | 2 det: n | median | 25–75 % | min | sat. |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    F5 = D["5_bir_vs_iki_dedektor_7hasta"]["values"]
    for sc in ("S1", "R1"):
        for s in ORDER:
            v = F5[f"{LABEL[s]}|{sc}"]
            row = [LABEL[s], sc]
            for k in ("1_dedektor", "2_dedektor"):
                x = v[k]
                row += [str(x["n"]), g2(x["median_mm"]), f"{g2(x['q25_mm'])}–{g2(x['q75_mm'])}", g2(x["min_mm"]),
                        f"{100 * x['saturated_fraction']:.0f} %"]
            L.append("| " + " | ".join(row) + " |")
    L += ["", "Best and CRB-best, short window (best = lowest RMSE among unsaturated; ≥ = saturated, lower bound):", "",
          "| patient | scenario | best single (mm) | best pair (mm) | CRB-best single (mm) | CRB-best pair (mm) |",
          "|---|---|---|---|---|---|"]
    for sc, key in (("S1", "S1_fat_1445"), ("R1", "R1")):
        for s in ORDER:
            c = S[s]["cells"][f"{WIN}|{key}"]
            a, b = c["single"], c["pair"]
            L.append(f"| {LABEL[s]} | {sc} | {g2(a['best_rmse_mm'])} | {g2(b['best_rmse_mm'])} | "
                     f"{'≥ ' if a['crb_best_saturated'] else ''}{g2(a['crb_best_rmse_mm'])} | "
                     f"{'≥ ' if b['crb_best_saturated'] else ''}{g2(b['crb_best_rmse_mm'])} |")
    L += ["", "## Reading notes", "",
          "- Narrow-window patients have few admissible points and few ≥ 15° pairs (Hasta 1: "
          f"{S['RIDER-1346917136']['n_feasible_pairs']}, Hasta 5: {S['RIDER-3152132495']['n_feasible_pairs']}, Hasta 6: "
          f"{S['RIDER-9762593735']['n_feasible_pairs']}), so their two-detector boxes rest on very few values.",
          "- Hasta 6 two-detector S1: all pairs saturated (see the span caveat in section 1); its narrow box is the span end, not precision.",
          "- 'Best' gets optimistic as the number of candidates grows (Hasta 4: 451 single vs 81050 pairs); compare medians.",
          ""]
    (REPO / "docs/sos_beamangle/FINAL_7_PATIENTS.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
