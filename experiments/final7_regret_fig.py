"""Backup slide: CRB-best RMSE / RMSE-best RMSE per cell, 7 patients. Reads final7/final7_data.json only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[1]
F = REPO / "docs/sos_beamangle/final7"
d = json.load(open(F / "final7_data.json"))
order = ["Hasta 1", "Hasta 5", "Hasta 6", "Hasta 2", "Hasta 3", "Hasta 4", "Hasta 7"]
xpos = {p: (i if i < 3 else i + 0.8) for i, p in enumerate(order)}
col = {"R1": "#1F5FA8", "S1": "#D9822B", "S2": "#2E8B57", "S3": "#6B4FA0"}
mk = {"direct+10us": "o", "direct+30us": "s", "full": "^"}
off = {"direct+10us": -0.2, "direct+30us": 0.0, "full": 0.2}
plt.rcParams.update({"font.size": 15})
fig, ax = plt.subplots(figsize=(15, 6))
summ = {}
for c in d["single_cells"]:
    if c["rmse_best_mm"] is None:
        continue
    sc = c["scenario"].split("_")[0]
    r = c["crb_best_rmse_mm"] / c["rmse_best_mm"]
    summ.setdefault(c["label"], []).append(r)
    x = xpos[c["label"]] + off[c["window"]] + (["R1", "S1", "S2", "S3"].index(sc) - 1.5) * 0.04
    ax.scatter(x, r, s=80, marker=mk[c["window"]], facecolor="none" if c["crb_best_saturated"] else col[sc],
               edgecolor=col[sc], lw=1.8, zorder=3)
ax.axhline(1, color="#646D7A", ls="--", lw=1.2)
ax.text(8.0, 1.05, "aynı dedektör", color="#646D7A", fontsize=13, va="bottom", ha="right")
ax.set_yscale("log"); ax.set_yticks([0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0,3", "1", "3", "10", "30"]); ax.set_xticks([xpos[p] for p in order]); ax.set_xticklabels(order)
ax.axvline(2.9, color="#9AA3AF", ls=":", lw=1)
ax.text(1, -0.16, "dar pencere", transform=ax.get_xaxis_transform(), ha="center", fontweight="bold")
ax.text(5.3, -0.16, "geniş pencere", transform=ax.get_xaxis_transform(), ha="center", fontweight="bold")
ax.set_ylabel("Gürültü kuralının hatası /\nen iyi dedektörün hatası")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#E3E7EC"); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=col[k], markersize=10, label=k) for k in col]
h += [Line2D([], [], marker="o", ls="", color="#3F4A59", markerfacecolor="none", markersize=10, label="boş: alt sınır")]
h += [Line2D([], [], marker=mk[k], ls="", color="#3F4A59", markersize=10, label=l)
      for k, l in [("direct+10us", "10 µs"), ("direct+30us", "30 µs"), ("full", "tamamı")]]
ax.legend(handles=h, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=13)
fig.tight_layout()
fig.savefig(F / "4_pismanlik_7hasta.png", dpi=150, facecolor="white")
for p in order:
    v = summ.get(p, [])
    print(p, len(v), round(min(v), 2) if v else None, round(np.median(v), 2) if v else None, round(max(v), 1) if v else None)
