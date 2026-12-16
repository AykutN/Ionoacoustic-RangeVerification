"""Diagnostic for Experiment A: why does the optimal detector move for some patients?

Read-only on cached Experiment A outputs (no TOPAS, no k-Wave). Writes to
docs/sos_beamangle/diagnostic/. Detector set = Experiment A primary set (lung-free path
and 20 mm entrance exclusion); windows and sigmas as in Experiment A.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, hilbert

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
from sos_beamangle_2d_report import WINDOWS, crb_of  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

OUT = REPO / "docs/sos_beamangle/diagnostic"
SUBJECTS = ["RIDER-1346917136", "RIDER-1332496276", "RIDER-1532432635"]
SIGMAS = exp.CONFIG["experiment_a"]["sigmas"]
CLASSES = exp.CLASS_NAMES
ARRIVAL_THRESHOLD = 0.15


def patient_state(subject):
    exp.select_patient(subject)
    data, meta = exp.load_context()
    summary = json.loads((exp.ROOT / "topas_summary.json").read_text())
    angle = meta["exp_a_angle_deg"]
    entry = summary[f"{angle:05.1f}"]
    path_ok, far = exp.admissible(data, meta, angle, entry["bragg_mid_mm"],
                                  exp.CONFIG["candidates"]["entrance_exclusion_mm"])
    allowed = np.flatnonzero(path_ok & far)
    bragg = exp.bragg_rc(meta, angle, entry["bragg_mid_mm"])
    root = exp.ROOT / "expA"
    nominal = np.load(root / "nominal.npz")
    draws = {sigma: [np.load(f) for f in sorted(root.glob(f"s{int(round(sigma * 1000)):03d}_d*.npz"))]
             for sigma in SIGMAS}
    return data, meta, allowed, bragg, nominal, draws, root


def path_composition(data, meta, bragg, detectors):
    """Length and nominal-travel-time fractions per perturbation class along the straight
    Bragg -> detector segment; 'other' = coupling or unclassified."""
    classes = data["classes"]
    c = data["sound_speed"].astype(float)
    rows = []
    for i in detectors:
        pts, length = exp.ray_samples(np.asarray(bragg, float), data["sensors"][i].astype(float))
        cls = exp.nearest(classes, pts)
        slowness = 1.0 / exp.nearest(c, pts)
        row = {"path_mm": length * meta["dx_mm"]}
        for k, name in enumerate(CLASSES):
            row[f"len_{name}"] = float(np.mean(cls == k))
            row[f"time_{name}"] = float(slowness[cls == k].sum() / slowness.sum())
        row["len_other"] = float(np.mean(cls < 0))
        rows.append(row)
    return rows


def first_arrival(trace, dt):
    """First envelope peak above 15% of the envelope maximum (same envelope/threshold as
    src.metric.rider_range_estimators.pick_trace_arrival, but the earliest peak). The trace
    is zero-padded before the FFT-based Hilbert transform: these traces end at high amplitude
    (ongoing reverberation), which otherwise wraps onto t = 0."""
    envelope = np.abs(hilbert(np.concatenate([trace, np.zeros_like(trace)])))[:len(trace)]
    peaks, _ = find_peaks(envelope, height=envelope.max() * ARRIVAL_THRESHOLD)
    index = int(peaks[0]) if peaks.size else int(np.argmax(envelope))
    return index * dt


def analyse(subject):
    data, meta, allowed, bragg, nominal, draws, root = patient_state(subject)
    dx = meta["dx_mm"]
    arc = data["arc_px"] * dx
    perimeter = meta["perimeter_px"]
    comp = dict(zip(allowed, path_composition(data, meta, bragg, allowed)))
    result = {"subject": subject, "n_admissible": int(len(allowed)), "windows": {}}
    for window in WINDOWS:
        crb_nom = crb_of(nominal, window)
        order = allowed[np.argsort(crb_nom[allowed])]
        best = crb_nom[order[0]]
        rank = {int(d): r + 1 for r, d in enumerate(order)}
        w = {"top": [{"detector": int(d), "rank": r + 1, "crb_mm": float(crb_nom[d]),
                      "rel_gap": float(crb_nom[d] / best - 1.0),
                      "arc_from_best_mm": float(exp.arc_distance_mm(data["arc_px"][d], data["arc_px"][order[0]],
                                                                    perimeter, dx)),
                      "arc_mm": float(arc[d]), **comp[d]} for r, d in enumerate(order[:5])],
             "n_within_5pct": int(np.sum(crb_nom[allowed] <= 1.05 * best)),
             "n_within_10pct": int(np.sum(crb_nom[allowed] <= 1.10 * best)),
             "rank": rank, "sigmas": {}}
        p0 = int(order[0])
        for sigma in SIGMAS:
            winners, factors = [], []
            for d in draws[sigma]:
                crb_k = crb_of(d, window)
                winners.append(int(allowed[np.argmin(crb_k[allowed])]))
                factors.append(d["factors"] - 1.0)
            winners, factors = np.array(winners), np.array(factors)
            moved = winners != p0
            counts = {int(k): int(v) for k, v in zip(*np.unique(winners, return_counts=True))}
            per_winner = {}
            for k in counts:
                sel = winners == k
                per_winner[k] = {"n": counts[k], "nominal_rank": rank[k],
                                 "arc_from_p0_mm": float(exp.arc_distance_mm(data["arc_px"][k], data["arc_px"][p0],
                                                                             perimeter, dx)),
                                 "mean_e_pct": (factors[sel].mean(0) * 100).tolist(),
                                 "len_diff_vs_p0": [comp[k][f"len_{c}"] - comp[p0][f"len_{c}"] for c in CLASSES],
                                 "time_diff_vs_p0": [comp[k][f"time_{c}"] - comp[p0][f"time_{c}"] for c in CLASSES]}
            corr = []
            for j in range(len(CLASSES)):
                if moved.all() or not moved.any() or np.std(factors[:, j]) == 0:
                    corr.append(None)
                else:
                    corr.append(float(np.corrcoef(factors[:, j], moved.astype(float))[0, 1]))
            w["sigmas"][f"{sigma:.2f}"] = {"p0": p0, "counts": counts, "per_winner": per_winner,
                                          "n_moved": int(moved.sum()), "pointbiserial_e_vs_moved": corr}
        result["windows"][window] = w

    traces = np.load(root / "nominal_traces.npz")
    dt = float(traces["dt"])
    top = sorted({t["detector"] for w in result["windows"].values() for t in w["top"]})
    pulsed = apply_temporal_pulse(traces["traces"][top].astype(float), dt, exp.CONFIG["crb"]["pulse_fwhm_s"])
    straight = exp.direct_travel_time(data, meta, bragg, data["sound_speed"].astype(float))
    result["arrival"] = [{"detector": d, "straight_ray_us": float(straight[d] * 1e6),
                          "trace_first_arrival_us": float(first_arrival(p, dt) * 1e6)}
                         for d, p in zip(top, pulsed)]
    result["composition_all"] = [{"detector": int(d), "arc_mm": float(arc[d]), **comp[d],
                                  **{f"crb_{w}": float(crb_of(nominal, w)[d]) for w in WINDOWS},
                                  **{f"rank_{w}": result["windows"][w]["rank"][int(d)] for w in WINDOWS}}
                                 for d in allowed]
    result["_plot"] = {"arc": arc, "allowed": allowed, "nominal": nominal}
    return result


def write_csvs(results):
    with open(OUT / "path_composition.csv", "w", newline="") as handle:
        rows = [{"subject": r["subject"], **row} for r in results for row in r["composition_all"]]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUT / "winner_counts.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "window", "sigma", "p0", "winner", "n_wins_of_30", "nominal_rank",
                         "arc_from_p0_mm"] + [f"mean_e_{c}_pct" for c in CLASSES])
        for r in results:
            for window, w in r["windows"].items():
                for sigma, s in w["sigmas"].items():
                    for k, v in s["per_winner"].items():
                        writer.writerow([r["subject"], window, sigma, s["p0"], k, v["n"], v["nominal_rank"],
                                         f"{v['arc_from_p0_mm']:.1f}"] + [f"{x:+.2f}" for x in v["mean_e_pct"]])


def comp_label(c):
    return (f"L{c['len_air_lung']:.2f} F{c['len_fat']:.2f}\nS{c['len_soft_tissue']:.2f} "
            f"B{c['len_bone']:.2f}")


def figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for r in results:
        p = r["_plot"]
        fig, axes = plt.subplots(1, len(WINDOWS), figsize=(17, 4.8))
        for ax, window in zip(axes, WINDOWS):
            crb = crb_of(p["nominal"], window)
            ax.plot(p["arc"][p["allowed"]], crb[p["allowed"]], "o", ms=3, color="0.55")
            lines = []
            for t in r["windows"][window]["top"]:
                ax.plot(t["arc_mm"], t["crb_mm"], "o", ms=7, mfc="none", color="C3")
                ax.annotate(str(t["rank"]), (t["arc_mm"], t["crb_mm"]), fontsize=7, color="C3",
                            xytext=(-3 + 7 * (t["rank"] % 2), -12 - 8 * (t["rank"] // 2)), textcoords="offset points")
                lines.append(f"#{t['rank']} det {t['detector']} ({t['arc_mm']:.0f} mm, +{100 * t['rel_gap']:.1f}%): "
                             + comp_label(t).replace("\n", " "))
            ax.text(0.99, 0.99, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=6,
                    family="monospace", bbox={"fc": "white", "ec": "0.7", "alpha": 0.9})
            ax.set_yscale("log")
            ax.set_title(f"{r['subject']} — {window}", fontsize=9)
            ax.set_xlabel("position along skin contour (mm)")
            ax.set_ylabel("nominal range CRB (mm)")
        fig.text(0.01, 0.01, "top-5 (red) annotated with straight-path length fractions: "
                 "L air/lung, F fat, S soft tissue, B bone", fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(OUT / f"crb_top5_{r['subject']}.png", dpi=130)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [analyse(s) for s in SUBJECTS]
    write_csvs(results)
    figure(results)
    for r in results:
        r.pop("_plot")
        for w in r["windows"].values():
            w.pop("rank")
    (OUT / "diagnostic.json").write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
