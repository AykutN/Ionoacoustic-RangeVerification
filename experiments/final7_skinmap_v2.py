"""Skin map v2 for the 7 final patients: each panel is zoomed to the beam and its admissible skin points, so every
drawn detector is visible (v1 squeezed the narrow-window patients into a strip with a small inset).

Display only, same data as final7_slides.fig3 (R1, short window). Output: docs/sos_beamangle/final7/
3_deri_haritasi_7hasta_v2.png. Contains CT pixels: keep it out of git.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import final7_slides as f7  # noqa: E402
import multidet_slides as ms  # noqa: E402

ASPECT = 1.3      # panel width / height
N_ACROSS = 24     # about this many points fit across the longer side of a panel


def crop(P, a):
    dx = P["meta"]["dx_mm"]
    pts = np.vstack([a, P["bragg"][None] * dx])          # entry left out: the beam line may run off the panel
    lo, hi = pts.min(0) - 15, pts.max(0) + 15
    c, h, w = (lo + hi) / 2, hi[0] - lo[0], hi[1] - lo[1]
    w, h = max(w, h * ASPECT), max(h, w / ASPECT)
    H, W = np.array(P["data"]["hu"].shape) * dx           # keep the panel inside the CT image
    h, w = min(h, H), min(w, W)
    c = np.clip(c, [h / 2, w / 2], [H - h / 2, W - w / 2])
    return c, h, w


def panel(ax, P, norm):
    dx = P["meta"]["dx_mm"]
    a = P["data"]["sensors"][P["allowed"]] * dx
    c, h, w = crop(P, a)
    ms.ct(ax, P, margin_mm=0)
    ax.set_xlim(c[1] - w / 2, c[1] + w / 2)
    ax.set_ylim(c[0] + h / 2, c[0] - h / 2)
    ms.beam(ax, P)
    keep = ms.thin(a, max(w, h) / N_ACROSS, ~P["sat"])
    for b in (P["best_crb"], P["best_rmse"]):
        if b is not None:
            keep[b] = True
    for mask, marker, s, z in ((P["sat"] & keep, "^", 150, 4), (~P["sat"] & keep, "o", 120, 5)):
        sc = ax.scatter(a[mask, 1], a[mask, 0], c=P["rmse"][mask], cmap="magma_r", norm=norm, s=s, marker=marker,
                        edgecolors="white", linewidths=0.8, zorder=z)
    b = P["best_crb"]
    ax.plot(a[b, 1], a[b, 0], "D", ms=17, mfc="none", mec="white", mew=2.8, zorder=7)
    if P["best_rmse"] is not None:
        b = P["best_rmse"]
        ax.plot(a[b, 1], a[b, 0], "o", ms=21, mfc="none", mec="#00e5ff", mew=2.8, zorder=7)
    ax.set_xlabel("x (mm)", fontsize=12)
    ax.set_ylabel("y (mm)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.set_title(f"{f7.LABEL[P['subject']]}   ({int(keep.sum())} / {len(a)} nokta)", fontsize=14, fontweight="bold",
                 color=ms.INK, pad=6)
    return sc, int(keep.sum()), len(a)


def main():
    if "--no-scipy" in __import__("sys").argv:  # display only needs hu, body, sensors and the admissible set
        ms.v3.fixed_context = lambda: (*ms.v1.context(), None)
    Ps = {s: ms.patient(s) for s in f7.ORDER}
    vals = np.concatenate([P["rmse"] for P in Ps.values()])
    norm = LogNorm(vals.min(), vals.max())
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6), gridspec_kw={"hspace": 0.22, "wspace": 0.28})
    slots = {"dar pencere": axes[0, :3], "geniş pencere": axes[1, :]}
    for g, subs in f7.GROUPS.items():
        for ax, s in zip(slots[g], subs):
            sc, n, tot = panel(ax, Ps[s], norm)
            print(f7.LABEL[s], n, tot)
    for g, row in (("dar pencere", 0), ("geniş pencere", 1)):
        axes[row, 0].annotate(g, xy=(-0.36, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center",
                              fontsize=16, fontweight="bold", color=ms.INK)
    side = axes[0, 3]
    side.axis("off")
    cax = side.inset_axes([0.0, 0.06, 0.07, 0.88])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("RMSE, R1 (mm)", fontsize=13)
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 1, 2, 3, 4, 6]))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cb.ax.tick_params(labelsize=11)
    handles = [Line2D([], [], color="#ff9800", lw=3), Line2D([], [], marker="*", ls="", color=ms.RED, ms=14),
               Line2D([], [], marker="o", ls="", color=ms.GREY, ms=9), Line2D([], [], marker="^", ls="", color=ms.GREY, ms=10),
               Line2D([], [], marker="D", ls="", mfc="none", mec=ms.INK, mew=2, ms=11),
               Line2D([], [], marker="o", ls="", mfc="none", mec="#00b8d4", mew=2, ms=13)]
    side.legend(handles, ["demet hattı", "Bragg tepesi", "dedektör (doymamış)", "dedektör (doymuş, alt sınır)",
                          "gürültüye göre en iyi", "RMSE'ye göre en iyi"], loc="center left", bbox_to_anchor=(0.30, 0.5),
                frameon=False, fontsize=12, title="kısa kayıt, R1\n(başlıkta: çizilen / uygun nokta)", title_fontsize=12)
    ms.save(fig, "3_deri_haritasi_7hasta_v2.png")


if __name__ == "__main__":
    main()
