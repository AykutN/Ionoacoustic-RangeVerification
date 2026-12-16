"""Slide figure for the detector selector (held-out 4 new patients, wider-span labels).

Reads docs/sos_beamangle/selector_v1/results_r1span.json ('after' labels, GB 'as_before').
No new simulations. Output: docs/sos_beamangle/final7/7_secici_test.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
d = json.load(open(REPO / "docs/sos_beamangle/selector_v1/results_r1span.json"))["after"]
gb = d["gb"]["variants"]["as_before"]
rules = d["rules"]["test"]
names = {"RIDER-2619750334": "Yeni A", "RIDER-1129164940": "Yeni B",
         "RIDER-2016615262": "Yeni C", "RIDER-1225316081": "Yeni D"}
kw = {(r["subject"], r["w"], r["sc"]): r for r in rules}

rows = []
for cell, v in gb.items():
    w, sc = cell.split("|")
    for subj, x in v["test"].items():
        if x["sat_frac"] >= 0.2:
            continue
        k = kw.get((subj, w, sc))
        rows.append(dict(p=names[subj], crb=x["crb"]["top1"], gb=x["gb"]["top1"],
                         kw=k["kw"]["top1"] if k else np.nan,
                         crb_mm=x["crb"]["pick_mm"], gb_mm=x["gb"]["pick_mm"]))
print("reliable cells", len(rows))

BLUE, ORANGE, GREY, INK = "#1F5FA8", "#D9822B", "#8A93A0", "#1A2433"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": "#9AA3AF",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw={"width_ratios": [1.15, 1]})
rng = np.random.default_rng(0)
meth = [("crb", "Gürültü kuralı\n(en küçük CRB)", GREY), ("kw", "k-Wave duyarlılık\nkuralı", ORANGE),
        ("gb", "Öğrenen seçici\n(gradyan artırma)", BLUE)]
for i, (key, lab, col) in enumerate(meth):
    y = np.array([r[key] for r in rows], float); y = y[~np.isnan(y)]
    a1.scatter(i + rng.uniform(-0.17, 0.17, len(y)), y, s=46, color=col, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
    m = np.median(y)
    a1.plot([i - 0.3, i + 0.3], [m, m], color=INK, lw=3, zorder=4)
    a1.text(i + 0.33, m, f"medyan %{m:.0f}", va="center", fontsize=14, color=INK, fontweight="bold")
a1.set_xticks(range(3)); a1.set_xticklabels([m[1] for m in meth])
a1.set_xlim(-0.5, 2.9); a1.set_ylim(-3, 103)
a1.set_ylabel("Seçilen dedektörün sırası (%)\n0 = gerçekten en iyi dedektör")
a1.set_title("Seçilen dedektör, adaylar arasında ne kadar iyi?", fontsize=16, color=INK, loc="left")
for s in ("top", "right"): a1.spines[s].set_visible(False)
a1.grid(axis="y", color="#E3E7EC", lw=1); a1.set_axisbelow(True)

pc = {"Yeni A": "#1F5FA8", "Yeni B": "#D9822B", "Yeni C": "#6B4FA0", "Yeni D": "#2E8B57"}
mk = {"Yeni A": "o", "Yeni B": "s", "Yeni C": "^", "Yeni D": "D"}
x = np.array([r["crb_mm"] for r in rows]); y = np.array([r["gb_mm"] for r in rows])
lo, hi = min(x.min(), y.min()) * 0.6, max(x.max(), y.max()) * 1.6
a2.fill_between([lo, hi], [lo, hi], [lo, lo], color="#EAF1FA", zorder=0)
a2.plot([lo, hi], [lo, hi], color=GREY, lw=1.5, ls="--")
for p in pc:
    sel = [i for i, r in enumerate(rows) if r["p"] == p]
    if sel:
        a2.scatter(x[sel], y[sel], s=70, color=pc[p], marker=mk[p], edgecolor="white", lw=0.7, label=p, zorder=3)
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlim(lo, hi); a2.set_ylim(lo, hi)
a2.set_xlabel("Gürültü kuralının seçtiği dedektörde hata (mm)")
a2.set_ylabel("Seçicinin seçtiği dedektörde hata (mm)")
nb = int((y < x).sum())
a2.text(0.04, 0.93, f"Seçici daha iyi: {nb} / {len(rows)} durum", transform=a2.transAxes, fontsize=15,
        color=BLUE, fontweight="bold")
a2.set_title("Aynı durumda iki seçimin hatası", fontsize=16, color=INK, loc="left")
a2.legend(frameon=False, loc="lower right", fontsize=13)
for s in ("top", "right"): a2.spines[s].set_visible(False)
fig.tight_layout()
out = REPO / "docs/sos_beamangle/final7/7_secici_test.png"
fig.savefig(out, dpi=150, facecolor="white")
print(out, "better", nb, "of", len(rows),
      "median top1 crb/kw/gb", np.median([r["crb"] for r in rows]), np.nanmedian([r["kw"] for r in rows]), np.median([r["gb"] for r in rows]))
print("median pick mm crb/gb", np.median(x), np.median(y))
