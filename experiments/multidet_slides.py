"""Final-presentation figures (Turkish labels, 300 dpi, 16:9 slide size, no in-figure titles).

All figures go to scratchpad/multidet_v1/slides/ (never in git; 1, 3 and 6 contain CT pixels).
Plotted numbers are also written to scratchpad/multidet_v1/slides/figure_data.json.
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
import sos_gridsearch_v3 as gs  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from sos_multidet_v1 import LABEL, OUT, SUBJECTS, rmse_of  # noqa: E402

SLIDES = OUT / "slides"
WIN = "direct+10us"
SETUP_PATIENT = PAIR_PATIENT = "RIDER-1532432635"
GS_SUMMARY = {**{s: REPO / "docs/sos_beamangle/gridsearch/summary.json" for s in v1.SUBJECTS},
              "RIDER-3115188676": gs.OUT / "RIDER-3115188676_summary.json"}
INK, BLUE, ORANGE, AQUA, RED, GREY = "#2b2b2b", "#2a78d6", "#eb6834", "#1baf7a", "#d62839", "#9a9a95"
CAND = "#3b4cc0"
MAP_SPACING_MM = 9.0
LABEL_BOX = {"boxstyle": "round,pad=0.25", "facecolor": "#1a1a1a", "edgecolor": "none", "alpha": 0.85}
SCEN = {"R1": "R1", "S1_fat_1445": "S1", "S2_bone_minus19": "S2", "S3_bone_minus28": "S3"}
CLASS_TR = {"soft_tissue": ("yumuşak doku", "#e9a3a3"), "fat": ("yağ", "#f2d16b"), "bone_cortical": ("kortikal kemik", "#f5f5f5"),
            "bone_trabecular": ("trabeküler kemik", "#b9b9b9"), "air_lung": ("akciğer / hava", "#4a6fa5")}
plt.rcParams.update({"font.size": 16, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "legend.fontsize": 14, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG_DATA = {}


def comma(ax, which="y"):
    for axis in ([ax.xaxis] if which == "x" else [ax.yaxis]):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def save(fig, name):
    fig.savefig(SLIDES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def patient(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    r = json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())
    g = json.loads((gs.OUT / f"{subject}.json").read_text())["levels"]["single"]
    names = json.loads((gs.OUT / f"{subject}.json").read_text())["names"]
    crb = np.array(g["crb_mm"][WIN])
    rmse, sat = rmse_of(np.array(g["grid"]["bias"][WIN]), np.array(g["grid_sat"]["sat"][WIN]), crb, names, "R1")
    ok = np.flatnonzero(~sat)
    plan = next(p for p in meta["beam_plans"] if p["angle_deg"] == v1.ANGLE)
    return {"subject": subject, "data": data, "meta": meta, "allowed": allowed, "names": names, "g": g, "crb": crb,
            "rmse": rmse, "sat": sat, "best_crb": int(np.argmin(crb)),
            "best_rmse": int(ok[np.argmin(rmse[ok])]) if len(ok) else None,
            "entry": np.array(plan["entry_rc"]), "bragg": exp.bragg_rc(meta, v1.ANGLE, r["r_true_mm"])}


def ct(ax, P, margin_mm=8):
    d, dx = P["data"], P["meta"]["dx_mm"]
    h, w = d["hu"].shape
    ax.imshow(np.clip(d["hu"], -1000, 400), cmap="gray", extent=[0, w * dx, h * dx, 0])
    rows, cols = np.nonzero(d["body"])
    ax.set_xlim(max(0, cols.min() * dx - margin_mm), min(w * dx, cols.max() * dx + margin_mm))
    ax.set_ylim(min(h * dx, rows.max() * dx + margin_mm), max(0, rows.min() * dx - margin_mm))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")


def beam(ax, P):
    dx = P["meta"]["dx_mm"]
    ax.plot([P["entry"][1] * dx, P["bragg"][1] * dx], [P["entry"][0] * dx, P["bragg"][0] * dx], color="#ff9800", lw=3,
            label="demet hattı")
    ax.plot(P["bragg"][1] * dx, P["bragg"][0] * dx, "*", color=RED, ms=22, mec="white", mew=1.2, zorder=6,
            label="Bragg tepesi")


def thin(pts_mm, spacing, first):
    """Display-only: greedy subset of points at least `spacing` mm apart (points in `first` picked first)."""
    keep = np.zeros(len(pts_mm), bool)
    for i in np.r_[np.flatnonzero(first), np.flatnonzero(~first)]:
        if not keep.any() or np.min(np.hypot(*(pts_mm[keep] - pts_mm[i]).T)) >= spacing:
            keep[i] = True
    return keep


def skin_points(ax, P, a, keep, norm, scale=1.0):
    for mask, marker, size, z in ((P["sat"] & keep, "^", 120, 4), (~P["sat"] & keep, "o", 80, 5)):
        sc = ax.scatter(a[mask, 1], a[mask, 0], c=P["rmse"][mask], cmap="magma_r", norm=norm, s=size * scale, marker=marker,
                        edgecolors="white", linewidths=0.5, zorder=z)
    b = P["best_crb"]
    ax.plot(a[b, 1], a[b, 0], "D", ms=14 * scale ** 0.5, mfc="none", mec="white", mew=2.5, zorder=7)
    if P["best_rmse"] is not None:
        b = P["best_rmse"]
        ax.plot(a[b, 1], a[b, 0], "o", ms=16 * scale ** 0.5, mfc="none", mec="#00e5ff", mew=2.5, zorder=7)
    return sc


def free_corner(ax, pts_xy_mm):
    """Axes-fraction anchor of the corner farthest from all plotted markers (x=col, y=row in mm)."""
    xy = ax.transAxes.inverted().transform(ax.transData.transform(np.c_[pts_xy_mm[:, 1], pts_xy_mm[:, 0]]))
    corners = [(0.02, 0.97), (0.98, 0.97), (0.02, 0.03), (0.98, 0.03)]
    return max(corners, key=lambda c: np.min(np.hypot(*(xy - c).T)))


def fig1_setup(P):
    dx = P["meta"]["dx_mm"]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    ct(ax, P)
    s = P["data"]["sensors"] * dx
    ax.scatter(s[:, 1], s[:, 0], s=10, color=CAND, label="deri üzerindeki aday noktalar", zorder=3)
    a = s[P["allowed"]]
    ax.scatter(a[:, 1], a[:, 0], s=22, color=AQUA, label="kabul edilebilir dedektör noktaları", zorder=4)
    beam(ax, P)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, "1_kurulum.png")
    FIG_DATA["1_kurulum"] = {"patient": LABEL[P["subject"]], "n_candidates": int(len(s)), "n_admissible": int(len(a))}


def fig2_noise_vs_bias(Ps):
    keys = ["CRB"] + list(SCEN)
    colors = [INK, BLUE, ORANGE, AQUA, "#8e5bd6"]
    fig, ax = plt.subplots(figsize=(12, 6.2))
    width = 0.16
    out = {}
    for pi, P in enumerate(Ps):
        j = P["best_crb"]
        bias, sat = np.array(P["g"]["grid"]["bias"][WIN]), np.array(P["g"]["grid_sat"]["sat"][WIN])
        vals = {"CRB": (float(P["crb"][j]), False)}
        for sc in SCEN:
            rows = [s for s, n in enumerate(P["names"]) if (n.startswith("R1") if sc == "R1" else n == sc)]
            b = np.sqrt(np.mean(bias[rows, j] ** 2)) if sc == "R1" else abs(bias[rows[0], j])
            vals[sc] = (float(b), bool(sat[rows, j].any()))
        out[LABEL[P["subject"]]] = {"detector": int(P["allowed"][j]),
                                    **{k: {"mm": v, "saturated": s} for k, (v, s) in vals.items()}}
        for ki, k in enumerate(keys):
            v, s = vals[k]
            ax.bar(pi + (ki - 2) * width, v, width, color=colors[ki], hatch="//" if s else None, edgecolor="white",
                   label=(("CRB (gürültü)" if k == "CRB" else f"|sapma|, {SCEN[k]}" + (" (RMS, 30 çekiliş)" if k == "R1" else ""))
                          if pi == 0 else None))
    ax.set_yscale("log")
    ax.set_xticks(range(len(Ps)), [LABEL[P["subject"]] for P in Ps])
    ax.set_ylabel("mm (log ölçek)")
    ax.grid(axis="y", color="#e6e6e1", lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(matplotlib.patches.Patch(facecolor="white", edgecolor=INK, hatch="//"))
    labels.append("taralı: doymuş, alt sınır")
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    comma(ax)
    save(fig, "2_gurultu_vs_sapma.png")
    FIG_DATA["2_gurultu_vs_sapma"] = {"window": WIN, "detector": "CRB-best single detector", "values": out}


def fig3_skin_map(Ps):
    vals = np.concatenate([P["rmse"] for P in Ps])
    norm = LogNorm(vals.min(), vals.max())
    fig, axes = plt.subplots(2, 2, figsize=(13.3, 7.5), gridspec_kw={"hspace": 0.32})
    out = {}
    for ax, P in zip(axes.flat, Ps):
        dx = P["meta"]["dx_mm"]
        ct(ax, P)
        beam(ax, P)
        a = P["data"]["sensors"][P["allowed"]] * dx
        keep = thin(a, MAP_SPACING_MM, ~P["sat"])
        sc = skin_points(ax, P, a, keep, norm)
        if keep.sum() < 10:
            lo, hi = a.min(0) - 6, a.max(0) + 6
            ins = ax.inset_axes([0.60, 0.04, 0.38, 0.50], zorder=10)
            d, dxx = P["data"], P["meta"]["dx_mm"]
            ins.imshow(np.clip(d["hu"], -1000, 400), cmap="gray", extent=[0, d["hu"].shape[1] * dxx, d["hu"].shape[0] * dxx, 0])
            ins.set_xlim(lo[1], hi[1])
            ins.set_ylim(hi[0], lo[0])
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_visible(True)
                sp.set_color("white")
            skin_points(ins, P, a, np.ones(len(a), bool), norm, scale=0.6)
            ax.indicate_inset_zoom(ins, edgecolor="white", alpha=1)
            keep = np.ones(len(a), bool)
        fx, fy = free_corner(ax, a)
        ax.text(fx, fy, LABEL[P["subject"]], transform=ax.transAxes, va="top" if fy > 0.5 else "bottom",
                ha="right" if fx > 0.5 else "left", color="white", fontsize=17, fontweight="bold", bbox=LABEL_BOX, zorder=9)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        out[LABEL[P["subject"]]] = {"crb_best_detector": int(P["allowed"][P["best_crb"]]),
                                    "crb_best_rmse_mm": float(P["rmse"][P["best_crb"]]),
                                    "crb_best_saturated": bool(P["sat"][P["best_crb"]]),
                                    "rmse_best_detector": None if P["best_rmse"] is None else int(P["allowed"][P["best_rmse"]]),
                                    "rmse_best_mm": None if P["best_rmse"] is None else float(P["rmse"][P["best_rmse"]]),
                                    "n_saturated": int(P["sat"].sum()), "n": int(len(P["sat"])),
                                    "n_drawn": int(keep.sum()), "drawn_min_spacing_mm": MAP_SPACING_MM}
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("RMSE, R1 (mm)")
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 3, 4, 6]))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    handles = [Line2D([], [], color="#ff9800", lw=3), Line2D([], [], marker="*", ls="", color=RED, ms=16),
               Line2D([], [], marker="o", ls="", color=GREY, ms=7), Line2D([], [], marker="^", ls="", color=GREY, ms=8),
               Line2D([], [], marker="D", ls="", mfc="none", mec=INK, mew=2, ms=11),
               Line2D([], [], marker="o", ls="", mfc="none", mec="#00b8d4", mew=2, ms=12)]
    fig.legend(handles, ["demet hattı", "Bragg tepesi", "doymamış", "doymuş (alt sınır)", "CRB-en iyi", "RMSE-en iyi"],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.45, -0.06), fontsize=14)
    save(fig, "3_deri_haritasi.png")
    FIG_DATA["3_deri_haritasi"] = {"window": WIN, "scenario": "R1", "values": out}


def fig4_regret():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    markers = {"direct+10us": "o", "direct+30us": "s", "full": "^"}
    colors = {"R1": BLUE, "S1_fat_1445": ORANGE, "S2_bone_minus19": AQUA, "S3_bone_minus28": "#8e5bd6"}
    rng = np.random.default_rng(0)
    out = {}
    for pi, subject in enumerate(SUBJECTS):
        S = json.loads(GS_SUMMARY[subject].read_text())
        cells = (S["patients"][subject] if "patients" in S else S)["levels"]["single"]["cells"]
        rows = []
        for key, c in cells.items():
            w, sc = key.split("|")
            reg = None if c["rmse_best_mm"] is None else c["crb_best_rmse_mm"] / c["rmse_best_mm"] - 1.0
            rows.append({"window": w, "scenario": SCEN[sc], "regret": reg, "lower_bound": c["crb_best_saturated"],
                         "same": c["same_best"]})
            if reg is None:
                continue
            x = pi + rng.uniform(-0.25, 0.25)
            lb = c["crb_best_saturated"]
            ax.scatter(x, reg, marker=markers[w], s=120, facecolors="none" if lb else colors[sc],
                       edgecolors=colors[sc], linewidths=2, zorder=3)
        out[LABEL[subject]] = rows
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(-0.1, 80)
    ax.set_xticks(range(len(SUBJECTS)), [LABEL[s] for s in SUBJECTS])
    ax.set_ylabel("pişmanlık")
    ax.grid(axis="y", color="#e6e6e1", lw=0.8)
    ax.set_axisbelow(True)
    handles = ([Line2D([], [], marker="o", ls="", color=c, ms=11) for c in colors.values()]
               + [Line2D([], [], marker=m, ls="", color=GREY, ms=11) for m in markers.values()]
               + [Line2D([], [], marker="o", ls="", mfc="none", mec=GREY, mew=2, ms=11)])
    labels = [SCEN[k] for k in colors] + list(markers) + ["boş: CRB-en iyi doymuş (alt sınır)"]
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    comma(ax)
    save(fig, "4_pismanlik.png")
    FIG_DATA["4_pismanlik"] = {"definition": "crb_best_rmse_mm / rmse_best_mm - 1, single detector, grid estimator",
                               "sources": {LABEL[s]: str(GS_SUMMARY[s].relative_to(REPO)) for s in SUBJECTS},
                               "values": out}


def fig5_one_vs_two():
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 6.2), sharey=False)
    out = {}
    for ax, group in zip(axes, ["S1_fat_1445", "R1"]):
        data, pos, cols = [], [], []
        for pi, subject in enumerate(SUBJECTS):
            z = np.load(OUT / f"{subject}_pairs.npz")
            names = [str(x) for x in z["names"]]
            rs, ss = rmse_of(z[f"bias_single_{WIN}"], z[f"sat_single_{WIN}"], z[f"crb_single_{WIN}"], names, group)
            rp, sp = rmse_of(z[f"bias_pair_{WIN}"], z[f"sat_pair_{WIN}"], z[f"crb_pair_{WIN}"], names, group)
            data += [rs, rp]
            pos += [3 * pi, 3 * pi + 1]
            cols += [BLUE, ORANGE]
            out[f"{LABEL[subject]}|{SCEN[group]}"] = {
                k: {"n": int(len(r)), "median_mm": float(np.median(r)), "q25_mm": float(np.percentile(r, 25)),
                    "q75_mm": float(np.percentile(r, 75)), "min_mm": float(r.min()), "saturated_fraction": float(s.mean())}
                for k, r, s in (("1_dedektor", rs, ss), ("2_dedektor", rp, sp))}
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False, whis=(5, 95),
                        medianprops={"color": INK, "lw": 2})
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
            [t for t in (0.01, 0.03, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10) if lo <= t <= hi]))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([3 * i + 0.5 for i in range(len(SUBJECTS))], [LABEL[s] for s in SUBJECTS])
        ax.set_ylabel(f"RMSE, {SCEN[group]} (mm)")
        ax.grid(axis="y", color="#e6e6e1", lw=0.8)
        ax.set_axisbelow(True)
        ax.text(0.02, 0.98, SCEN[group], transform=ax.transAxes, va="top", fontsize=18, fontweight="bold")
        comma(ax)
    fig.legend([matplotlib.patches.Patch(color=BLUE, alpha=0.75), matplotlib.patches.Patch(color=ORANGE, alpha=0.75),
                Line2D([], [], color="none")],
               ["1 dedektör (tüm kabul edilebilir noktalar)", "2 dedektör (≥ 15° ayrık tüm çiftler)",
                "kutu: 25.–75. yüzdelik, çizgi: medyan, bıyıklar: 5. ve 95. yüzdelik"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "5_bir_vs_iki_dedektor.png")
    FIG_DATA["5_bir_vs_iki_dedektor"] = {"window": WIN, "note": "saturated positions included at their lower-bound value",
                                         "values": out}


def fig6_pair(P):
    s = json.loads((OUT / "summary.json").read_text())["patients"][P["subject"]]["cells"][f"{WIN}|R1"]["pair"]
    dets = s["best_detectors"]
    dx = P["meta"]["dx_mm"]
    masks = v1.class_masks(P["data"])
    cls = np.full(P["data"]["hu"].shape, "", object)
    for k, m in masks.items():
        cls[m] = k
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.3, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ct(ax, P)
    beam(ax, P)
    lengths = {}
    for n, det in enumerate(dets, 1):
        sensor = P["data"]["sensors"][det].astype(float)
        pts, length = exp.ray_samples(P["bragg"], sensor)
        c = exp.nearest(cls, pts)
        step = length * dx / (len(pts) - 1)
        lengths[f"yol {n}"] = {k: float(np.sum(c == k) * step) for k in CLASS_TR}
        for a in range(len(pts) - 1):
            if c[a] in CLASS_TR:
                ax.plot(pts[a:a + 2, 1] * dx, pts[a:a + 2, 0] * dx, color=CLASS_TR[c[a]][1], lw=5, solid_capstyle="butt",
                        zorder=5)
        ax.plot(sensor[1] * dx, sensor[0] * dx, "o", ms=16, color="#00e5ff", mec="white", mew=2, zorder=7)
        side = 1 if sensor[1] >= np.mean([P["data"]["sensors"][d][1] for d in dets]) else -1
        ax.annotate(f"D{n}", (sensor[1] * dx, sensor[0] * dx), xytext=(side * 16, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", color="white", fontsize=18, fontweight="bold",
                    bbox=LABEL_BOX, zorder=8)
    left = np.zeros(len(dets))
    labels = list(lengths)
    for k, (name, color) in CLASS_TR.items():
        v = np.array([lengths[p][k] for p in labels])
        if not v.any():
            continue
        bx.barh(labels, v, left=left, color=color, edgecolor=INK, lw=0.6, label=name)
        left += v
    bx.invert_yaxis()
    bx.set_yticks(range(len(labels)), [f"D{i + 1}" for i in range(len(labels))])
    bx.set_xlabel("yol uzunluğu (mm)")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    comma(bx, "x")
    fig.tight_layout()
    save(fig, "6_ornek_cift.png")
    FIG_DATA["6_ornek_cift"] = {"patient": LABEL[P["subject"]], "window": WIN, "scenario": "R1",
                                "pair": "RMSE-best unsaturated pair", "detectors": dets, "angle_deg": s["best_angle_deg"],
                                "rmse_mm": s["best_rmse_mm"], "path_mm": lengths}


def main():
    SLIDES.mkdir(parents=True, exist_ok=True)
    Ps = [patient(s) for s in SUBJECTS]
    by = dict(zip(SUBJECTS, Ps))
    fig1_setup(by[SETUP_PATIENT])
    fig2_noise_vs_bias(Ps)
    fig3_skin_map(Ps)
    fig4_regret()
    fig5_one_vs_two()
    fig6_pair(by[PAIR_PATIENT])
    (SLIDES / "figure_data.json").write_text(json.dumps(FIG_DATA, indent=1))
    print("\n".join(str(p) for p in sorted(SLIDES.glob("*.png"))))


if __name__ == "__main__":
    main()
