"""Four more physics features on top of selector_kwave_sens_v1 (k-Wave 1 % sensitivity), then the same evaluation
on the 7 patients (LOPO) and the 4 new test patients (selector_test4).

New k-Wave forwards (nominal E0 source, nominal v3 map, one class changed): fat -5 %, soft tissue -5 %, bone -10 %
(the direction of S1-S3; bone larger because S2/S3 are -19 / -28 %). About 15-20 s each.
Per detector and window (g = E0 range derivative, d = perturbed - nominal E0 trace, window mask as in v3):
  1. shape change    : the part of d that a range shift cannot explain, r = d - s * g with s = <g,d>/<g,g>;
                       feature = ||r|| / ||y_E0|| for each class at +1 % and at the large change (6 features).
  2. non-linearity   : range shift per % at the large change, s_big / (-5 or -10), and its ratio to the +1 %
                       sensitivity (6 features). Ratio 1 = linear.
  3. SoS / noise     : log10(|R1-scaled k-Wave shift| / CRB) (1 feature).
  4. neighbour spread: std of the R1-scaled k-Wave shift over the detector and its 2 neighbours on each side along
                       the skin, divided by its mean there (1 feature).
Rules without training: 'kw' = 1 % sensitivity (selector_kwave_sens_v1); 'kw_big' = shift at the large change of the
scenario's tissue (S1: fat, S2/S3: bone; R1: R1-scaled combination of the large-change shifts).
Outputs: <patient>/mismatch_v3/fwd_sensbig_<class>.npz, scratchpad/selector_v1/features_kwave_v2/<subject>.npz,
docs/sos_beamangle/selector_v1/results_kwave_v2.json, docs/sos_beamangle/SELECTOR_KWAVE_v2.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import selector_diag_v1 as dg  # noqa: E402
import selector_kwave_sens_v1 as kw  # noqa: E402
import selector_v1 as sv  # noqa: E402
import selector_why_v1 as wy  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

exp, v1, v3, v2 = kw.exp, kw.v1, kw.v3, kw.v2
BIG = {"fat": -5.0, "soft": -5.0, "bone": -10.0}
FEAT_DIR = REPO / "scratchpad/selector_v1/features_kwave_v2"
DOC = REPO / "docs/sos_beamangle/SELECTOR_KWAVE_v2.md"
SUBJECTS = sv.TRAIN + sv.TEST_ORDER


def stage_forward(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, _, allowed, _ = v3.fixed_context()
    out = v3.out_dir()
    tend = exp.t_end(data, meta)
    doses = v2.template_doses(data, meta, ["e0"])
    masks = v1.class_masks(data)
    for name, members in kw.CLASSES.items():
        path = out / f"fwd_sensbig_{name}.npz"
        if path.exists():
            continue
        c = data["sound_speed"].astype(float).copy()
        for m in members:
            c[masks[m]] *= 1.0 + BIG[name] / 100.0
        result = exp.forward(doses["e0"]["p0"], c, data, meta, tend)
        pulsed = apply_temporal_pulse(result.traces[allowed].astype(float), result.dt,
                                      exp.CONFIG["crb"]["pulse_fwhm_s"])
        np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=result.dt)
        print(f"{subject} big {name}: {result.runtime_s:.1f}s", flush=True)


def neighbour_spread(values, allowed):
    order = np.argsort(allowed)
    v = values[order]
    out = np.empty_like(v)
    for i in range(len(v)):
        seg = v[max(0, i - 2):i + 3]
        out[i] = seg.std() / max(abs(seg.mean()), 1e-12)
    res = np.empty_like(out)
    res[order] = out
    return res


def stage_features(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    out = v3.out_dir()
    load = lambda name: np.load(out / f"fwd_{name}.npz")["traces"].astype(float)  # noqa: E731
    doses = v2.template_doses(data, meta, ["m1", "e0", "p1"])
    fwd = {t: load(f"nominal_{t}") for t in ("m1", "e0", "p1")}
    fwd["dt"] = float(np.load(out / "fwd_nominal_e0.npz")["dt"])
    g, crb, direct = v3.crb_and_derivative(fwd, doses, data, meta, entry, allowed)
    nt = g.shape[1]
    ends = v1.window_ends(direct, fwd["dt"], nt)
    res = {}
    for w in v3.WINDOWS:
        mask = np.arange(nt)[None, :] < ends[w][:, None]
        gm = g * mask
        gg = np.sum(gm * gm, 1)
        y_norm = np.sqrt(np.sum((fwd["e0"] * mask) ** 2, 1))
        cols, s1, sb = [], {}, {}
        for k in kw.CLASSES:
            for tag, store, pct in (("sens1pct", s1, 1.0), ("sensbig", sb, BIG[k])):
                d = (load(f"{tag}_{k}") - fwd["e0"]) * mask
                s = np.sum(gm * d, 1) / gg
                store[k] = s / pct
                cols.append(np.sqrt(np.sum((d - s[:, None] * gm) ** 2, 1)) / y_norm)
        for k in kw.CLASSES:
            cols += [sb[k], sb[k] / np.where(np.abs(s1[k]) > 1e-12, s1[k], 1e-12)]
        r1 = np.sqrt((3.6 * s1["fat"]) ** 2 + (3.6 * s1["soft"]) ** 2 + (6.0 * s1["bone"]) ** 2)
        cols.append(np.log10(r1 / crb[w]))
        cols.append(neighbour_spread(r1, allowed))
        r1_big = np.sqrt((3.6 * sb["fat"]) ** 2 + (3.6 * sb["soft"]) ** 2 + (6.0 * sb["bone"]) ** 2)
        res[w] = np.column_stack(cols)
        res[f"big_rule|{w}"] = np.column_stack([r1_big, np.abs(sb["fat"]), np.abs(sb["bone"])])
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(FEAT_DIR / f"{subject}.npz", **res)


def load_v2(subject, refresh=False):
    P = kw.load_kw(subject, refresh)
    z = np.load(FEAT_DIR / f"{subject}.npz")
    for w in v3.WINDOWS:
        P[f"kw2|{w}"] = z[w]
        P[f"big_rule|{w}"] = z[f"big_rule|{w}"]
    return P


def design_v2(P, w):
    return np.column_stack([kw.design_kw(P, w), P[f"kw2|{w}"]])


def rule_scores(P, w, sc):
    i = 0 if sc == "R1" else (1 if sc == "S1_fat_1445" else 2)
    F = P[f"kw|{w}"]
    one = F[:, -1] if sc == "R1" else (F[:, 3] if sc == "S1_fat_1445" else F[:, 5])
    return {"kw": one, "kw_big": P[f"big_rule|{w}"][:, i]}


def main():
    for s in SUBJECTS:
        stage_forward(s)
    for s in SUBJECTS:
        stage_features(s)
        print(s, "features", flush=True)
    sv.load = load_v2
    cache = sv.OUT / "results_kwave_v2.json"
    if cache.exists():
        res = json.loads(cache.read_text())
    else:
        res = {"old": wy.run_variant(kw.design_kw, ["gb"], sv.TEST_ORDER),
               "new": wy.run_variant(design_v2, ["gb"], sv.TEST_ORDER)}
        rules = {"lopo": [], "test": []}
        for w in sv.gs.WINDOWS:
            for sc in sv.SCENARIOS:
                for split, group in (("lopo", sv.TRAIN), ("test", sv.TEST_ORDER)):
                    for s in group:
                        P = sv.load(s)
                        r = {"sat_frac": float(P[f"sat|{w}|{sc}"].mean()), "crb": dg.metrics(P[f"crb|{w}"], P, w, sc)}
                        r.update({k: dg.metrics(v, P, w, sc) for k, v in rule_scores(P, w, sc).items()})
                        rules[split].append(r)
        res["rules"] = rules
        cache.write_text(json.dumps(res, indent=1))

    def fmt(x, beats=True):
        return f"{x['top1']:.0f} / {x['top5']:.0f} / {x['spearman']:.2f}" + (f" / {x['beats_crb']}" if beats else "")

    def rule_sum(rows, k):
        return {"top1": float(np.median([r[k]["top1"] for r in rows])),
                "top5": float(np.median([r[k]["top5"] for r in rows])),
                "spearman": float(np.median([r[k]["spearman"] for r in rows])),
                "beats_crb": sum(r[k]["pick_mm"] < r["crb"]["pick_mm"] for r in rows)}

    L = ["# Selector with four more physics features (additional experiment)", "",
         "Generated by `experiments/selector_kwave_v2.py` (feature definitions in its docstring). Cells: top1 / top5 / "
         "Spearman / better than the noise rule (count). top1, top5 = rank % of the pick / mean rank % of the 5 "
         "best-scored (0 = best). LOPO = 7 patients, test = 4 new patients (48 cells; trained on the 7). Reliable = "
         "held-out patient < 20 % saturated. Old GB = gradient boosting with the 1 % k-Wave sensitivity "
         "(`SELECTOR_KWAVE_v1.md`), new GB = old + the four new feature groups.", "",
         "| split | cells | noise rule | 1 % sensitivity rule | large-change sensitivity rule | old GB (as_before) | "
         "new GB (as_before) | old GB (clean) | new GB (clean) |", "|---|---|---|---|---|---|---|---|---|"]
    for split in ("lopo", "test"):
        for reliable in (False, True):
            rows = [r for r in res["rules"][split] if not reliable or r["sat_frac"] < dg.RELIABLE_SAT]
            Sa_o = wy.rows(res["old"], "as_before", split, reliable, ["gb"])
            Sa_n = wy.rows(res["new"], "as_before", split, reliable, ["gb"])
            Sc_o = wy.rows(res["old"], "clean", split, reliable, ["gb"])
            Sc_n = wy.rows(res["new"], "clean", split, reliable, ["gb"])
            L.append(f"| {split} | {'reliable' if reliable else 'all'} ({len(rows)}) | {fmt(Sa_o['crb'], False)} | "
                     f"{fmt(rule_sum(rows, 'kw'))} | {fmt(rule_sum(rows, 'kw_big'))} | {fmt(Sa_o['gb'])} | "
                     f"{fmt(Sa_n['gb'])} | {fmt(Sc_o['gb'])} | {fmt(Sc_n['gb'])} |")
    DOC.write_text("\n".join(L) + "\n")
    print(DOC.read_text())


if __name__ == "__main__":
    main()
