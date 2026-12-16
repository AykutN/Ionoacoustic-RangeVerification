"""Wider template span so the R1 labels stop being lower bounds (additional experiment).

Problem: the grid-search estimate saturates when the true signal fits a range beyond the outermost kept template
(E0 +/- 8 MeV), so most R1 detector labels (RMS over 30 draws) are lower bounds.
Fix: on every side whose outermost template was NOT removed by the v2 drop rules, add TOPAS templates at
+/-12 and +/-16 MeV (HISTORIES histories, fewer than production: only the outer shape is needed), run their nominal
k-Wave forwards on the v3 map, apply the same two drop rules (monotonic dose range, p0 peak within 2 mm), then
redo the single-detector grid search on the wider span for all 33 true signals. Sides already cut by the drop
rule (lung) cannot be widened this way and stay as they were.
Outputs: <patient>/topas/mm_a000_{m,p}{12,16}/, <patient>/mismatch_v3/fwd_nominal_{tag}.npz,
scratchpad/gridsearch_v4/<subject>.json (single level only, same layout as gridsearch_v3).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_gridsearch_v3 as gs  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v2 as v2  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
import selector_v1 as sv  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

HISTORIES = 300000
NEW = {"p": [("p12", 12.0), ("p16", 16.0)], "m": [("m12", -12.0), ("m16", -16.0)]}
OUT = REPO / "scratchpad/gridsearch_v4"
SUBJECTS = sv.TRAIN + sv.TEST_ORDER


def open_sides(r):
    order, allt = r["template_order"], r["all_template_order"]
    sides = []
    if order[-1] == allt[-1]:
        sides.append("p")
    if order[0] == allt[0]:
        sides.append("m")
    return sides


def run(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    fdir = exp.ROOT / "mismatch_v3"
    r = json.loads((fdir / "mismatch_v3.json").read_text())
    e0 = entry["energy_corrected_mev"]
    tend = exp.t_end(data, meta)
    c_nom = data["sound_speed"].astype(float)
    r_true = r["r_true_mm"]
    order, ranges = list(r["template_order"]), list(r["template_ranges_mm"])
    log = {"subject": subject, "open_sides": open_sides(r), "added": [], "rejected": []}
    k = 0
    for side in log["open_sides"]:
        last = ranges[-1] if side == "p" else ranges[0]
        for tag, off in NEW[side]:
            v2.DOSE_NAMES[tag] = f"mm_a000_{tag}"
            t0 = time.time()
            exp.run_topas_case(v2.DOSE_NAMES[tag], v1.ANGLE, e0 + off, 710000 + 10 * SUBJECTS.index(subject) + k,
                               HISTORIES, meta)
            k += 1
            dose = v2.template_doses(data, meta, [tag])[tag]
            coord = dose["bragg_mm"] - r_true
            peak = v2.p0_axis_peak_mm(dose["p0"], data, meta) - r_true
            sign = 1.0 if side == "p" else -1.0
            ok = sign * (coord - last) > 0 and abs(peak - coord) <= v2.P0_PEAK_TOLERANCE_MM
            info = {"tag": tag, "range_mm": coord, "p0_peak_mm": peak, "topas_s": time.time() - t0}
            if not ok:
                log["rejected"].append(info)
                print(subject, tag, "rejected", info, flush=True)
                break
            path = fdir / f"fwd_nominal_{tag}.npz"
            if not path.exists():
                res = exp.forward(dose["p0"], c_nom, data, meta, tend)
                pulsed = apply_temporal_pulse(res.traces[allowed].astype(float), res.dt,
                                              exp.CONFIG["crb"]["pulse_fwhm_s"])
                np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=res.dt)
            log["added"].append(info)
            print(subject, tag, "added", info, flush=True)
            last = coord
            if side == "p":
                order.append(tag)
                ranges.append(coord)
            else:
                order.insert(0, tag)
                ranges.insert(0, coord)
    grid_search(subject, data, meta, entry, allowed, r, order, np.array(ranges), log)


def grid_search(subject, data, meta, entry, allowed, r, order, ranges, log):
    fdir = exp.ROOT / "mismatch_v3"
    load = lambda name: np.load(fdir / f"fwd_{name}.npz")["traces"].astype(float)  # noqa: E731
    dt = float(np.load(fdir / "fwd_nominal_e0.npz")["dt"])
    names = list(r["scenarios"])
    tpl = np.stack([load(f"nominal_{t}") for t in order])
    Y = np.stack([load(f"true_{n}") for n in names])
    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    direct = exp.direct_travel_time(data, meta, bragg_mid, data["sound_speed"].astype(float))[allowed]
    ends = v1.window_ends(direct, dt, tpl.shape[2])
    grid, W = gs.grid_weights(ranges)
    n = len(allowed)
    bias = {w: np.zeros((len(names), n)) for w in gs.WINDOWS}
    sat = {w: np.zeros((len(names), n), bool) for w in gs.WINDOWS}
    for j in range(n):
        res = gs.grid_solve(tpl[:, j, :], Y[:, j, :], {w: ends[w][j] for w in gs.WINDOWS}, grid, W)
        for w in gs.WINDOWS:
            bias[w][:, j], sat[w][:, j] = res[w]["bias"], res[w]["sat"]
    old = json.loads((gs.OUT / f"{subject}.json").read_text())
    result = {"subject": subject, "names": names, "template_order": order, "span_mm": [float(ranges[0]), float(ranges[-1])],
              "old_span_mm": old["span_mm"], "histories_new": HISTORIES, "log": log,
              "levels": {"single": {"centres": [int(x) for x in allowed],
                                    "crb_mm": old["levels"]["single"]["crb_mm"],
                                    "grid": {"bias": {w: bias[w].tolist() for w in gs.WINDOWS}},
                                    "grid_sat": {"sat": {w: sat[w].tolist() for w in gs.WINDOWS}}}}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{subject}.json").write_text(json.dumps(result))
    r1 = [i for i, nm in enumerate(names) if nm.startswith("R1")]
    w = "direct+10us"
    print(f"{subject}: span {old['span_mm']} -> {result['span_mm']}; R1 draws saturated "
          f"{np.array(old['levels']['single']['grid_sat']['sat'][w])[r1].mean():.2f} -> {sat[w][r1].mean():.2f}",
          flush=True)


if __name__ == "__main__":
    for s in (sys.argv[1:] or SUBJECTS):
        run(s)
