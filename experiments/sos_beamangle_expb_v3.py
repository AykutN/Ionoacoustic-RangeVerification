"""Experiment B (verifiability vs beam angle, main case, 2D) rerun on the fixed v3 acoustic map.

Same angles, TOPAS doses (E +/- 1 MeV slabs), derivative source definition, CRB windows and admissible
sets as sos_beamangle_2d.experiment_b; only the acoustic map (and p0, through density) changes.
Outputs: <ROOT>/expB_v3/aNNN.npz and expB_v3.json (with the old-map values alongside).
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
import sos_mismatch_2d_v3 as v3  # noqa: E402
from sos_beamangle_2d_report import WINDOWS, crb_of  # noqa: E402


def main():
    exp.select_patient(None)
    old_data, _ = exp.load_context()
    data, meta, _, _, _ = v3.fixed_context()
    summary = json.loads((exp.ROOT / "topas_summary.json").read_text())
    out = exp.ROOT / "expB_v3"
    out.mkdir(exist_ok=True)
    tend = exp.t_end(data, meta)
    c = data["sound_speed"].astype(float)
    entries = sorted((e for e in summary.values() if e.get("done")), key=lambda e: e["angle_deg"])
    for entry in entries:
        angle = entry["angle_deg"]
        path = out / f"a{int(angle):03d}.npz"
        if path.exists():
            continue
        q, _ = exp.derivative_source(angle, data, meta, summary)
        direct = exp.direct_travel_time(data, meta, exp.bragg_rc(meta, angle, entry["bragg_mid_mm"]), c)
        result = exp.forward(q, c, data, meta, tend)
        crb, fisher, gated = exp.crb_mm(result.traces, result.dt, direct)
        np.savez_compressed(path, crb=crb, fisher=fisher, fisher_gated=gated, direct_time_s=direct)
        exp.log(f"expB v3 angle {angle}: runtime {result.runtime_s:.1f}s")

    rows = []
    for entry in entries:
        angle = entry["angle_deg"]
        new = np.load(out / f"a{int(angle):03d}.npz")
        old = np.load(exp.ROOT / "expB" / f"a{int(angle):03d}.npz")
        row = {"angle_deg": angle}
        for radius in exp.CONFIG["candidates"]["entrance_exclusion_sweep_mm"]:
            path_ok, far = exp.admissible(old_data, meta, angle, entry["bragg_mid_mm"], radius)
            allowed = path_ok & far
            block = {"n_admissible": int(allowed.sum())}
            for window in WINDOWS:
                for tag, npz in (("v3", new), ("v2", old)):
                    crb = crb_of(npz, window)
                    best = int(np.flatnonzero(allowed)[np.argmin(crb[allowed])]) if allowed.any() else -1
                    block.setdefault(window, {})[tag] = {"verifiability_crb_mm": float(crb[best]) if best >= 0 else None,
                                                         "best_sensor": best}
            row[f"excl{int(radius)}"] = block
        rows.append(row)
    spread = {}
    for window in WINDOWS:
        for tag in ("v3", "v2"):
            vals = [(r["angle_deg"], r["excl20"][window][tag]["verifiability_crb_mm"]) for r in rows
                    if r["excl20"][window][tag]["verifiability_crb_mm"] is not None]
            best = min(vals, key=lambda x: x[1])
            worst = max(vals, key=lambda x: x[1])
            spread.setdefault(window, {})[tag] = {"best_angle": best[0], "best_crb_mm": best[1],
                                                  "worst_angle": worst[0], "worst_crb_mm": worst[1],
                                                  "worst_over_best": worst[1] / best[1],
                                                  "median_crb_mm": float(np.median([v for _, v in vals])),
                                                  "n_angles": len(vals)}
    (out / "expB_v3.json").write_text(json.dumps({"rows": rows, "spread_excl20": spread,
                                                  "couch_skipped": sorted({int(a) for a in range(0, 360, 15)}
                                                                          - {int(e["angle_deg"]) for e in entries})},
                                                 indent=1))


if __name__ == "__main__":
    main()
