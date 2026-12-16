"""Thesis figures 4a-4e (Turkish labels, 300 dpi).

4a, 4b contain CT pixels -> scratchpad/thesis_figures_local/ (never in git).
4c, 4d, 4e contain no CT -> docs/thesis/figures/.
4a: CT slice and v3 sound-speed map, beam line, Bragg target, admissible detectors coloured by CRB (direct+10us).
4b: same, detectors coloured by R1 RMSE (grid-search bias, direct+10us), CRB-best and RMSE-best marked.
4c: CRB vs R1 RMSE per detector, direct+10us, 3 patients.
4d: main case, CRB-best detector: nominal E0 signal and R1 draw 0 signal.
4e: main case, CRB-best detector: J(R) for R1 draw 0, direct+10us.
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402

LOCAL = REPO / "scratchpad/thesis_figures_local"
DOCS = REPO / "docs/thesis/figures"
GRID = REPO / "scratchpad/gridsearch_v3"
WIN = "direct+10us"
INK, BLUE, ORANGE, AQUA = "#3a3a38", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def patient(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    r = json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())
    g = json.loads((GRID / f"{subject}.json").read_text())
    single = g["levels"]["single"]
    names = g["names"]
    crb = np.array(single["crb_mm"][WIN])
    r1 = [i for i, n in enumerate(names) if n.startswith("R1")]
    bias = np.array(single["grid"]["bias"][WIN])[r1]
    sat = np.array(single["grid_sat"]["sat"][WIN])[r1].any(0)
    rmse = np.sqrt(np.mean(bias ** 2, 0) + crb ** 2)
    best_crb = int(np.argmin(crb))
    ok = np.flatnonzero(~sat)
    best_rmse = int(ok[np.argmin(rmse[ok])]) if len(ok) else None
    plan = next(p for p in meta["beam_plans"] if p["angle_deg"] == v1.ANGLE)
    return {"subject": subject, "data": data, "meta": meta, "allowed": allowed, "crb": crb, "rmse": rmse, "sat": sat,
            "best_crb": best_crb, "best_rmse": best_rmse, "entry": np.array(plan["entry_rc"]),
            "bragg": exp.bragg_rc(meta, v1.ANGLE, r["r_true_mm"]), "g": g, "r": r, "names": names}


def anatomy_panels(P, values, label, norm, cmap, path, mark_best):
    d, m = P["data"], P["meta"]
    dx = m["dx_mm"]
    h, w = d["hu"].shape
    ext = [0, w * dx, h * dx, 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].imshow(np.clip(d["hu"], -1000, 400), cmap="gray", extent=ext)
    axes[0].set_title("BT kesiti (HU)", color=INK)
    im = axes[1].imshow(np.where(d["body"].astype(bool), d["sound_speed"], np.nan), cmap="viridis", extent=ext)
    fig.colorbar(im, ax=axes[1], shrink=0.75, label="ses hızı (m/s), v3 haritası")
    axes[1].set_title("Ses hızı haritası", color=INK)
    sens = d["sensors"][P["allowed"]] * dx
    for ax in axes:
        ax.plot([P["entry"][1] * dx, P["bragg"][1] * dx], [P["entry"][0] * dx, P["bragg"][0] * dx],
                color="#ff9800", lw=2, label="demet hattı")
        ax.plot(P["bragg"][1] * dx, P["bragg"][0] * dx, "*", color="#ff1744", ms=13, mec="white", label="Bragg hedefi")
        sc = ax.scatter(sens[:, 1], sens[:, 0], c=values, cmap=cmap, norm=norm, s=14, edgecolors="none", zorder=4)
        if mark_best:
            b = P["best_crb"]
            ax.plot(sens[b, 1], sens[b, 0], "D", ms=10, mfc="none", mec="white", mew=2, zorder=5, label="CRB-en iyi")
            if P["best_rmse"] is not None:
                b = P["best_rmse"]
                ax.plot(sens[b, 1], sens[b, 0], "o", ms=12, mfc="none", mec="#00e5ff", mew=2, zorder=5, label="RMSE-en iyi")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.8)
    fig.colorbar(sc, ax=axes[0], shrink=0.75, label=label)
    note = "" if P["best_rmse"] is not None or not mark_best else " (RMSE-en iyi yok: tüm dedektörlerde doymuş çekiliş var)"
    fig.suptitle(f"{P['subject']}, 0° demet, doğrudan varış + 10 µs penceresi{note}", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_4c(Ps):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, P in zip(axes, Ps):
        ax.scatter(P["crb"][~P["sat"]], P["rmse"][~P["sat"]], s=12, color=BLUE, label="doymamış")
        ax.scatter(P["crb"][P["sat"]], P["rmse"][P["sat"]], s=16, marker="x", color=ORANGE, label="doymuş (alt sınır)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(P["subject"], color=INK, fontsize=9)
        ax.set_xlabel("CRB (mm)")
        ax.grid(color="#e6e6e1", lw=0.6)
    axes[0].set_ylabel("RMSE, R1 (mm)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Dedektör başına CRB ve R1 RMSE, doğrudan varış + 10 µs, ızgara kestiricisi", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(DOCS / "sekil4c_crb_rmse_sacilim.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_4d_4e(P):
    exp.select_patient(P["subject"])
    j = P["best_crb"]
    det = int(P["allowed"][j])
    fwd = exp.ROOT / "mismatch_v3"
    nom = np.load(fwd / "fwd_nominal_e0.npz")
    tr = np.load(fwd / "fwd_true_R1_d00.npz")
    dt = float(nom["dt"])
    t = np.arange(nom["traces"].shape[1]) * dt * 1e6
    bragg_mid = exp.bragg_rc(P["meta"], v1.ANGLE, json.loads((exp.ROOT / "topas_summary.json").read_text())["000.0"]["bragg_mid_mm"])
    direct = exp.direct_travel_time(P["data"], P["meta"], bragg_mid, P["data"]["sound_speed"].astype(float))[det]
    end = (direct + exp.CONFIG["crb"]["gates_after_direct_s"][0]) * 1e6
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(t, nom["traces"][j], color=INK, lw=1.3, label="nominal harita (E0)")
    ax.plot(t, tr["traces"][j], color=BLUE, lw=1.3, ls="--", label="R1 çekiliş 0 (gerçek harita)")
    ax.axvline(direct * 1e6, color=AQUA, lw=1, ls=":", label="doğrudan varış (düz ışın, Bragg tepesinden)")
    ax.axvline(end, color=ORANGE, lw=1, ls=":", label="doğrudan varış + 10 µs sonu")
    ax.set_xlabel("zaman (µs)")
    ax.set_ylabel("basınç (Pa)")
    ax.set_xlim(0, min(t[-1], end + 40))
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"{P['subject']}, CRB-en iyi dedektör ({det})", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(DOCS / "sekil4d_sinyal_karsilastirma.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    ex = P["g"]["J_example"]
    if ex["detector"] != det:
        raise ValueError(f"J example kept for detector {ex['detector']}, CRB-best is {det}")
    grid = np.array(ex["grid_mm"])
    s = P["names"].index("R1_d00")
    J = np.array(ex["J"][WIN][s])
    single = P["g"]["levels"]["single"]
    gb = single["grid"]["bias"][WIN][s][j]
    nb = single["gn"]["bias"][WIN][s][j]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(grid, J, color=INK, lw=1.4)
    ax.axvline(0, color=AQUA, lw=1.2, label="gerçek menzil (R = 0)")
    ax.axvline(gb, color=BLUE, lw=1.2, ls="--", label=f"ızgara argmin ({gb:+.2f} mm)".replace(".", ","))
    ax.axvline(nb, color=ORANGE, lw=1.2, ls=":", label=f"Gauss-Newton ({nb:+.2f} mm)".replace(".", ","))
    for c in P["r"]["template_ranges_mm"]:
        ax.plot(c, J.min(), "|", color="#9a9a95", ms=10)
    ax.set_xlabel("R (mm), gerçek menzile göre")
    ax.set_ylabel("J(R) = ||y − s(R)||² (Pa²)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"{P['subject']}, dedektör {det}, R1 çekiliş 0, doğrudan varış + 10 µs. Gri çizgiler: şablonlar.",
                 color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(DOCS / "sekil4e_J_egrisi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    Ps = [patient(s) for s in v1.SUBJECTS]
    for P in Ps:
        anatomy_panels(P, P["crb"], "CRB (mm)", LogNorm(), "viridis_r",
                       LOCAL / f"sekil4a_{P['subject']}_crb.png", mark_best=False)
        anatomy_panels(P, P["rmse"], "RMSE, R1 (mm)", LogNorm(), "magma_r",
                       LOCAL / f"sekil4b_{P['subject']}_rmse.png", mark_best=True)
    fig_4c(Ps)
    fig_4d_4e(Ps[0])
    print("\n".join(str(p) for p in sorted(LOCAL.glob("sekil4*")) + sorted(DOCS.glob("sekil4*"))))


if __name__ == "__main__":
    main()
