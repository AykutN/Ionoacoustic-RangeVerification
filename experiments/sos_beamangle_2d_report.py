"""Tables and figures for experiments/sos_beamangle_2d.py (numbers only, no interpretation).

Writes scratchpad/sos_beamangle_v1/report.json and figures under docs/sos_beamangle/figures
(the figures contain no CT pixels).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402

FIG = REPO / "docs/sos_beamangle/figures"
WINDOWS = [f"direct+{int(round(g * 1e6))}us" for g in exp.CONFIG["crb"]["gates_after_direct_s"]] + ["full"]


def crb_of(npz, window, key="fisher"):
    if window == "full":
        return exp.to_crb(npz[key])
    return exp.to_crb(npz[f"{key}_gated"][WINDOWS.index(window)])


def stats(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "min": float(values.min()), "max": float(values.max()),
            "n": int(len(values))}


def regret_analysis(nominal_crb, draws, allowed, arc_px, perimeter, dx):
    ids = np.flatnonzero(allowed)
    p0 = ids[np.argmin(nominal_crb[ids])]
    rows = []
    for name, crb in draws:
        pk = ids[np.argmin(crb[ids])]
        rows.append({"draw": name, "pk": int(pk), "crb_pk_mm": float(crb[pk]), "crb_p0_mm": float(crb[p0]),
                     "regret": float(crb[p0] / crb[pk] - 1.0),
                     "shift_mm": float(exp.arc_distance_mm(arc_px[pk], arc_px[p0], perimeter, dx))})
    return int(p0), rows


def summarize(rows):
    return {"shift_mm": stats([r["shift_mm"] for r in rows]),
            "regret": stats([r["regret"] for r in rows]),
            "fraction_pk_equals_p0": float(np.mean([r["shift_mm"] == 0.0 for r in rows])),
            "n_distinct_pk": int(len({r["pk"] for r in rows}))}


def experiment_a(data, meta, summary):
    root = exp.ROOT / "expA"
    nominal_npz = np.load(root / "nominal.npz")
    angle = meta["exp_a_angle_deg"]
    entry = summary[f"{angle:05.1f}"]
    dx = meta["dx_mm"]
    path_ok, far = exp.admissible(data, meta, angle, entry["bragg_mid_mm"],
                                  exp.CONFIG["candidates"]["entrance_exclusion_mm"])
    sets = {"primary_path_and_entrance": path_ok & far, "secondary_path_only": path_ok}
    out = {"n_candidates": int(len(nominal_npz["crb"])), "angle_deg": angle,
           "energy_mev": entry["energy_corrected_mev"], "bragg_mid_mm": entry["bragg_mid_mm"],
           "delta_r_mm": entry["delta_r_mm"]}
    for window in WINDOWS:
        nominal = crb_of(nominal_npz, window)
        for set_name, allowed in sets.items():
            block = {"n_admissible": int(allowed.sum())}
            for sigma in exp.CONFIG["experiment_a"]["sigmas"]:
                tag = f"s{int(round(sigma * 1000)):03d}"
                files = sorted(root.glob(f"{tag}_d*.npz"))
                draws = [(f.stem, crb_of(np.load(f), window)) for f in files]
                p0, rows = regret_analysis(nominal, draws, allowed, data["arc_px"], meta["perimeter_px"], dx)
                block[f"sigma_{sigma:.2f}"] = {**summarize(rows), "rows": rows,
                                               "factors": [np.load(f)["factors"].tolist() for f in files]}
                block["p0"] = p0
                block["p0_crb_mm"] = float(nominal[p0])
                block["p0_arc_mm"] = float(data["arc_px"][p0] * dx)
            out[f"{window}/{set_name}"] = block
    qa = root / "qa_mc_noise.npz"
    if qa.exists():
        noise = np.load(qa)
        allowed = sets["primary_path_and_entrance"]
        out["mc_noise_qa"] = {"definition": "Fisher of forward((p0_seedA - p0_seedB)/dR) at one energy, divided "
                                            "by the derivative Fisher; estimates the Monte Carlo share of the "
                                            "derivative Fisher (each endpoint is one run)"}
        for window in WINDOWS:
            f_noise = crb_of(noise, window, "fisher_noise") ** -2.0
            f_sig = crb_of(nominal_npz, window) ** -2.0
            p0 = out[f"{window}/primary_path_and_entrance"]["p0"]
            out["mc_noise_qa"][window] = {"admissible_ratio": stats(f_noise[allowed] / f_sig[allowed]),
                                          "ratio_at_p0": float(f_noise[p0] / f_sig[p0])}
    return out, sets


def experiment_b(data, meta, summary):
    dx = meta["dx_mm"]
    rows = []
    for key, entry in sorted(summary.items(), key=lambda kv: kv[1]["angle_deg"]):
        angle = entry["angle_deg"]
        path = exp.ROOT / "expB" / f"a{int(angle):03d}.npz"
        if not path.exists():
            continue
        npz = np.load(path)
        bragg = np.array(meta["target_rc"]) + exp.beam_unit_rc(angle) * entry["bragg_mid_mm"] / dx
        plan = next(p for p in meta["beam_plans"] if p["angle_deg"] == angle)
        pts, length = exp.ray_samples(np.array(plan["entry_rc"]), bragg)
        hu = exp.nearest(data["hu"], pts)
        row = {"angle_deg": angle, "energy_wepl_mev": entry["energy_wepl_mev"],
               "energy_used_mev": entry["energy_corrected_mev"],
               "dryrun_bragg_mm": entry["dryrun_bragg_mm"], "bragg_mid_mm": entry["bragg_mid_mm"],
               "lateral_offset_mm": entry.get("dryrun_lateral_offset_mm"),
               "delta_r_mm": entry["delta_r_mm"], "beam_path_mm": float(length * dx),
               "frac_path_lung": float(np.mean(hu <= exp.CONFIG["candidates"]["blocking_hu_max"])),
               "frac_path_bone": float(np.mean(hu > 200.0))}
        for radius in exp.CONFIG["candidates"]["entrance_exclusion_sweep_mm"]:
            path_ok, far = exp.admissible(data, meta, angle, entry["bragg_mid_mm"], radius)
            allowed = path_ok & far
            block = {"n_admissible": int(allowed.sum())}
            for window in WINDOWS:
                crb = crb_of(npz, window)
                best = int(np.flatnonzero(allowed)[np.argmin(crb[allowed])]) if allowed.any() else -1
                block[window] = {"verifiability_crb_mm": float(crb[best]) if best >= 0 else None,
                                 "best_sensor": best,
                                 "best_arc_mm": float(data["arc_px"][best] * dx) if best >= 0 else None}
            row[f"excl{int(radius)}"] = block
        rows.append(row)
    return rows


def repeat_scan(data, meta, sets):
    root = exp.ROOT / "repeat"
    if not (root / "sos_only.npz").exists():
        return None
    nominal_npz = np.load(exp.ROOT / "expA" / "nominal.npz")
    out = {"registration": json.loads((root / "registration.json").read_text()),
           "slice_stats": json.loads((root / "slice_stats.json").read_text())}
    for variant in ("sos_only", "full_maps"):
        for window in WINDOWS:
            crb = crb_of(np.load(root / f"{variant}.npz"), window)
            for set_name, allowed in sets.items():
                _, rows = regret_analysis(crb_of(nominal_npz, window), [(variant, crb)], allowed,
                                          data["arc_px"], meta["perimeter_px"], meta["dx_mm"])
                out[f"{variant}/{window}/{set_name}"] = rows[0]
    return out


def figures(data, meta, a, sets, b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    dx = meta["dx_mm"]
    arc = data["arc_px"] * dx
    nominal_npz = np.load(exp.ROOT / "expA" / "nominal.npz")
    allowed = sets["primary_path_and_entrance"]
    window_ids = np.flatnonzero(sets["secondary_path_only"])
    sigmas = exp.CONFIG["experiment_a"]["sigmas"]
    fig, axes = plt.subplots(len(WINDOWS), len(sigmas), figsize=(15, 3.6 * len(WINDOWS)), squeeze=False)
    for row, window in enumerate(WINDOWS):
        nominal = crb_of(nominal_npz, window)
        for col, sigma in enumerate(sigmas):
            ax = axes[row, col]
            tag = f"s{int(round(sigma * 1000)):03d}"
            for f in sorted((exp.ROOT / "expA").glob(f"{tag}_d*.npz")):
                ax.plot(arc[window_ids], crb_of(np.load(f), window)[window_ids], ".", color="0.7", ms=2)
            ax.plot(arc[window_ids], nominal[window_ids], "o", color="C0", ms=3, label="nominal, path-admissible")
            ax.plot(arc[allowed], nominal[allowed], "o", color="C3", ms=3, label="nominal, primary set")
            ax.set_yscale("log")
            ax.set_title(f"{window}, sigma {sigma:.0%} (grey: 30 draws)", fontsize=9)
            ax.set_xlabel("position along skin contour (mm)")
            ax.set_ylabel("range CRB (mm)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "expA_crb_along_contour.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(len(WINDOWS), 2, figsize=(10, 3.2 * len(WINDOWS)), squeeze=False)
    labels = [f"{s:.0%}" for s in sigmas]
    for row, window in enumerate(WINDOWS):
        block = a[f"{window}/primary_path_and_entrance"]
        for ax, metric, title in ((axes[row, 0], "shift_mm", "|p_k - p_0| along contour (mm)"),
                                  (axes[row, 1], "regret", "regret CRB_k(p0)/CRB_k(pk) - 1")):
            for i, sigma in enumerate(sigmas):
                v = [r[metric] for r in block[f"sigma_{sigma:.2f}"]["rows"]]
                ax.plot(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, "o", ms=3, alpha=0.7)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_title(f"{window}: {title}", fontsize=9)
        axes[row, 0].set_xlabel("sigma")
        axes[row, 1].set_xlabel("sigma")
    fig.tight_layout()
    fig.savefig(FIG / "expA_shift_regret.png", dpi=110)
    plt.close(fig)

    if not b:
        return
    by_angle = {r["angle_deg"]: r for r in b}
    angles = [p["angle_deg"] for p in meta["beam_plans"]]
    b = [by_angle.get(angle) for angle in angles]
    skipped = [p["angle_deg"] for p in meta["beam_plans"] if p["crosses_couch"]]
    fig, axes = plt.subplots(3, 1, figsize=(8, 9.5), sharex=True)
    for window, color in zip(WINDOWS, ("C0", "C1", "C2")):
        for radius, style in zip(exp.CONFIG["candidates"]["entrance_exclusion_sweep_mm"], (":", "-", "--")):
            v = [None if r is None else r[f"excl{int(radius)}"][window]["verifiability_crb_mm"] for r in b]
            v = [np.nan if x is None else x for x in v]
            label = f"{window}" if radius == exp.CONFIG["candidates"]["entrance_exclusion_mm"] else None
            axes[0].plot(angles, v, "o" + style, color=color, ms=3, lw=1, label=label)
    for radius, style in zip(exp.CONFIG["candidates"]["entrance_exclusion_sweep_mm"], (":", "-", "--")):
        axes[1].plot(angles, [np.nan if r is None else r[f"excl{int(radius)}"]["n_admissible"] for r in b], "o" + style, color="k",
                     ms=3, lw=1, label=f"entrance exclusion {radius:g} mm")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("best single-detector\nrange CRB (mm)")
    axes[0].legend(fontsize=7, title="window (solid: 20 mm excl.;\ndotted 10, dashed 40)", title_fontsize=7)
    axes[1].set_ylabel("admissible detectors")
    axes[1].legend(fontsize=7)
    axes[2].plot(angles, [np.nan if r is None else r["frac_path_lung"] for r in b], "o-", label="lung/air (HU <= -250)")
    axes[2].plot(angles, [np.nan if r is None else r["frac_path_bone"] for r in b], "s-", label="bone (HU > 200)")
    axes[2].set_ylabel("fraction of beam path\n(skin entry to Bragg peak)")
    axes[2].legend(fontsize=7)
    axes[2].set_xlabel("beam angle (deg; 0 = right lateral entry, 90 = posterior entry)")
    for ax in axes:
        for skip in skipped:
            ax.axvspan(skip - 7.5, skip + 7.5, color="0.9", zorder=0)
    axes[0].set_title("Verifiability vs beam angle (grey: couch-skipped)")
    fig.tight_layout()
    fig.savefig(FIG / "expB_verifiability_vs_angle.png", dpi=130)
    plt.close(fig)


def fmt(x, digits=4):
    return "—" if x is None else f"{x:.{digits}g}"


def markdown_tables(report, meta):
    a = report["experiment_a"]
    lines = [f"<!-- generated by experiments/sos_beamangle_2d_report.py from report.json; subject {meta['subject']} -->",
             f"Beam {a['angle_deg']:g} deg, E0 {a['energy_mev']:.2f} MeV, Bragg (mid of E0 -/+ 1 MeV) "
             f"{a['bragg_mid_mm']:+.2f} mm from target, dR {a['delta_r_mm']:.3f} mm, {a['n_candidates']} skin candidates.", ""]
    for set_name in ("primary_path_and_entrance", "secondary_path_only"):
        lines += [f"**Admissible set: {set_name}**", "",
                  "| window | n adm. | p0 CRB (mm) | sigma | shift mean / median / p90 (mm) | regret mean / median / p90 | P(pk = p0) | distinct pk |",
                  "|---|---|---|---|---|---|---|---|"]
        for window in WINDOWS:
            block = a[f"{window}/{set_name}"]
            for sigma in exp.CONFIG["experiment_a"]["sigmas"]:
                x = block[f"sigma_{sigma:.2f}"]
                sh, rg = x["shift_mm"], x["regret"]
                lines.append(f"| {window} | {block['n_admissible']} | {block['p0_crb_mm']:.4f} | {sigma:.0%} | "
                             f"{sh['mean']:.2f} / {sh['median']:.2f} / {sh['p90']:.2f} | "
                             f"{rg['mean']:.4f} / {rg['median']:.4f} / {rg['p90']:.4f} | "
                             f"{x['fraction_pk_equals_p0']:.2f} | {x['n_distinct_pk']} |")
        lines.append("")
    if "mc_noise_qa" in a:
        lines += ["**Monte Carlo noise QA** (Fisher of same-energy seed difference / derivative Fisher, primary set)", "",
                  "| window | median | max | at p0 |", "|---|---|---|---|"]
        for window in WINDOWS:
            q = a["mc_noise_qa"][window]
            lines.append(f"| {window} | {q['admissible_ratio']['median']:.2e} | {q['admissible_ratio']['max']:.2e} | {q['ratio_at_p0']:.2e} |")
        lines.append("")
    rs = report.get("repeat_scan")
    if rs:
        lines += ["**A6 repeat scan (scan 2 = truth, scan 1 = nominal)**", "",
                  "| variant | window | set | shift (mm) | regret |", "|---|---|---|---|---|"]
        for key, v in rs.items():
            if key.count("/") == 2:
                variant, window, set_name = key.split("/")
                lines.append(f"| {variant} | {window} | {set_name} | {v['shift_mm']:.1f} | {v['regret']:.4f} |")
        lines.append("")
    b = report.get("experiment_b") or []
    if b:
        lines += ["**Experiment B** (verifiability = min single-detector CRB over admissible detectors; entrance exclusion 20 mm unless noted)", "",
                  "| angle | E_WEPL | E used | dry-run miss | Bragg mid | lat. off. | dR | lung frac | bone frac | n adm (10/20/40 mm) | CRB direct+10us | CRB direct+30us | CRB full | CRB full, excl 10 / 40 mm |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in b:
            e = r["excl20"]
            lines.append(
                f"| {r['angle_deg']:g} | {r['energy_wepl_mev']:.1f} | {r['energy_used_mev']:.2f} | {r['dryrun_bragg_mm']:+.2f} | "
                f"{r['bragg_mid_mm']:+.2f} | {r['lateral_offset_mm']:+.2f} | {r['delta_r_mm']:.2f} | {r['frac_path_lung']:.2f} | "
                f"{r['frac_path_bone']:.2f} | {r['excl10']['n_admissible']} / {e['n_admissible']} / {r['excl40']['n_admissible']} | "
                f"{fmt(e['direct+10us']['verifiability_crb_mm'])} | {fmt(e['direct+30us']['verifiability_crb_mm'])} | "
                f"{fmt(e['full']['verifiability_crb_mm'])} | {fmt(r['excl10']['full']['verifiability_crb_mm'])} / "
                f"{fmt(r['excl40']['full']['verifiability_crb_mm'])} |")
        skipped = [p["angle_deg"] for p in meta["beam_plans"] if p["crosses_couch"]]
        lines += ["", f"Couch-skipped angles: {', '.join(f'{x:g}' for x in skipped)}.", ""]
    return "\n".join(lines)


def main():
    import argparse

    global FIG
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", default=None)
    args = parser.parse_args()
    exp.select_patient(args.patient)
    if not exp.PATIENT["main"]:
        FIG = FIG / exp.PATIENT["subject"]
    data, meta = exp.load_context()
    summary = json.loads((exp.ROOT / "topas_summary.json").read_text())
    report = {}
    a, sets = experiment_a(data, meta, summary)
    report["experiment_a"] = a
    report["experiment_b"] = experiment_b(data, meta, summary) if exp.PATIENT["main"] else []
    report["repeat_scan"] = repeat_scan(data, meta, sets) if exp.PATIENT["main"] else None
    report["topas_summary"] = summary
    exp.write_json(exp.ROOT / "report.json", report)
    (REPO / "docs/sos_beamangle" / f"tables_{meta['subject']}.md").write_text(markdown_tables(report, meta))
    figures(data, meta, a, sets, report["experiment_b"])
    for window in WINDOWS:
        for set_name in ("primary_path_and_entrance", "secondary_path_only"):
            block = a[f"{window}/{set_name}"]
            print(f"[A] {window} {set_name}: n={block['n_admissible']} p0={block['p0']} "
                  f"CRB={block['p0_crb_mm']:.4g} mm")
            for sigma in exp.CONFIG["experiment_a"]["sigmas"]:
                x = block[f"sigma_{sigma:.2f}"]
                print(f"   sigma {sigma:.0%}: shift mean/med/p90 {x['shift_mm']['mean']:.2f}/"
                      f"{x['shift_mm']['median']:.2f}/{x['shift_mm']['p90']:.2f} mm; regret "
                      f"{x['regret']['mean']:.4f}/{x['regret']['median']:.4f}/{x['regret']['p90']:.4f}; "
                      f"pk==p0 {x['fraction_pk_equals_p0']:.2f}; distinct {x['n_distinct_pk']}")
    if "mc_noise_qa" in a:
        for window in WINDOWS:
            print("[QA]", window, a["mc_noise_qa"][window])
    for r in report["experiment_b"]:
        e = r["excl20"]
        crbs = " ".join(f"{w}={e[w]['verifiability_crb_mm']}" for w in WINDOWS)
        print(f"[B] {r['angle_deg']:5.1f} E {r['energy_used_mev']:.2f} bragg {r['bragg_mid_mm']:+.2f} "
              f"n {e['n_admissible']:3d} {crbs} lung {r['frac_path_lung']:.2f} bone {r['frac_path_bone']:.2f}")
    if report["repeat_scan"]:
        rs = report["repeat_scan"]
        print("[A6]", rs["registration"]["after_registration"])
        for k, v in rs.items():
            if k.count("/") == 2:
                print("   ", k, {x: v[x] for x in ("shift_mm", "regret")})


if __name__ == "__main__":
    main()
