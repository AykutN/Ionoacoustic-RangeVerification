"""Thesis figures 2 and 3 (no CT pixels). Figure 1 is the local 3D view in scratchpad/figures_3d/.

Şekil 2: RIDER-1532432635, w = 10 mm probe: CRB and RMSE (R1 RMS bias, S1 bias) along the skin, per window,
         CRB-best and RMSE-best probes marked. Source: scratchpad/aperture_v3/RIDER-1532432635_w10_detail.json.
Şekil 3: cells (of 12) where the CRB-best and RMSE-best probes do not overlap vs w. Source:
         docs/sos_beamangle/aperture/summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs/thesis/figures"
INK, BLUE, ORANGE, AQUA = "#3a3a38", "#2a78d6", "#eb6834", "#1baf7a"
WINDOWS = ["direct+10us", "direct+30us", "full"]
WINDOW_TR = {"direct+10us": "doğrudan varış + 10 µs", "direct+30us": "doğrudan varış + 30 µs", "full": "tüm kayıt"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9a95", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def segments(x, gap=2.5):
    """Split sorted arc positions where consecutive probes are more than `gap` mm apart."""
    cut = np.flatnonzero(np.diff(x) > gap) + 1
    return np.split(np.arange(len(x)), cut)


def figure_2():
    d = json.loads((REPO / "scratchpad/aperture_v3/RIDER-1532432635_w10_detail.json").read_text())
    w = d["widths"]["10"]
    arc = np.array(w["arc_mm"])
    order = np.argsort(arc)
    r1 = [n for n in w["bias_mm"] if n.startswith("R1")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, win in zip(axes, WINDOWS):
        crb = np.array(w["crb_mm"][win])
        rms = np.sqrt(np.mean([np.array(w["bias_mm"][n][win]) ** 2 for n in r1], 0))
        r1_sat = np.any([w["saturated"][n][win] for n in r1], 0)
        s1 = np.abs(np.array(w["bias_mm"]["S1_fat_1445"][win]))
        s1_sat = np.array(w["saturated"]["S1_fat_1445"][win])
        curves = [("CRB", crb, None, INK, "-"), ("RMSE, R1", np.sqrt(rms ** 2 + crb ** 2), r1_sat, BLUE, "-"),
                  ("RMSE, S1", np.sqrt(s1 ** 2 + crb ** 2), s1_sat, ORANGE, "--")]
        for label, y, sat, color, ls in curves:
            for k, seg in enumerate(segments(arc[order])):
                idx = order[seg]
                ax.plot(arc[idx], y[idx], color=color, lw=1.6, ls=ls, label=label if k == 0 else None)
            if sat is not None and sat.any():
                ax.plot(arc[sat], y[sat], "x", color=color, ms=4, mew=1.0)
        cells = w["cells"][win]
        centres = np.array(w["centres"])
        pos = {int(c): i for i, c in enumerate(centres)}
        cb = pos[cells["R1_rms"]["crb_best_centre"]]
        ax.plot(arc[cb], crb[cb], "D", color=INK, ms=8, mec="white", mew=1.5, zorder=5)
        ax.annotate("CRB-en iyi", (arc[cb], crb[cb]), xytext=(4, -12), textcoords="offset points", color=INK, fontsize=8)
        for scen, color, y in (("R1_rms", BLUE, np.sqrt(rms ** 2 + crb ** 2)),
                               ("S1_fat_1445", ORANGE, np.sqrt(s1 ** 2 + crb ** 2))):
            c = cells[scen]["rmse_best_centre"]
            if c is None:
                continue
            i = pos[c]
            ax.plot(arc[i], y[i], "o", color=color, ms=9, mec="white", mew=1.5, zorder=5)
            name = "R1" if scen == "R1_rms" else "S1"
            ax.annotate(f"RMSE-en iyi, {name}", (arc[i], y[i]), xytext=(4, 6), textcoords="offset points",
                        color=INK, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(WINDOW_TR[win], color=INK, fontsize=9)
        ax.set_xlabel("prob merkezinin deri boyunca konumu (mm)")
        ax.grid(axis="y", color="#e6e6e1", lw=0.6)
    axes[0].set_ylabel("mm")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.5, -0.04, "× : doymuş prob (sapma bir alt sınırdır). Elmas: CRB-en iyi prob. Daire: RMSE-en iyi prob.",
             ha="center", color=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sekil2_RIDER-1532432635_w10_crb_rmse.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return w["cells"]


def figure_3():
    s = json.loads((REPO / "docs/sos_beamangle/aperture/summary.json").read_text())
    colors = {"RIDER-1532432635": BLUE, "RIDER-1332496276": ORANGE, "RIDER-1346917136": AQUA}
    markers = {"RIDER-1532432635": "o", "RIDER-1332496276": "s", "RIDER-1346917136": "^"}
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [0, 5, 10, 20]
    for subject in ("RIDER-1532432635", "RIDER-1332496276", "RIDER-1346917136"):
        p = s["patients"][subject]
        ys = [p["single_detector_v3"]["n_different"]] + [p["widths"][f"{w}"]["counts"]["n_not_overlapping"] for w in xs[1:]]
        ax.plot(xs, ys, marker=markers[subject], color=colors[subject], lw=2, ms=8, mec="white", mew=1.2, label=subject)
        label = subject + (" (ana vaka)" if subject == "RIDER-1346917136" else "")
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=8)
    ax.set_xticks(xs, ["tek\ndedektör", "5", "10", "20"])
    ax.set_xlim(-1, 30)
    ax.set_ylim(-0.5, 12.5)
    ax.set_yticks(range(0, 13, 2))
    ax.set_xlabel("prob genişliği w (mm)")
    ax.set_ylabel("örtüşmeyen hücre sayısı (12 hücreden)")
    ax.grid(axis="y", color="#e6e6e1", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "sekil3_ortusmeyen_hucreler.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cells = figure_2()
    figure_3()
    s = json.loads((REPO / "docs/sos_beamangle/aperture/summary.json").read_text())
    main = s["patients"]["RIDER-1532432635"]["widths"]["10"]["cells"]
    same = all(cells[win][sc]["crb_best_centre"] == main[win][sc]["crb_best_centre"]
               and cells[win][sc]["rmse_best_centre"] == main[win][sc]["rmse_best_centre"]
               for win in WINDOWS for sc in ("R1_rms", "S1_fat_1445"))
    print("detail rerun matches the aperture summary choices:", same)
