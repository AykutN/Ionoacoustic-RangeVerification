"""k-Wave sound-speed sensitivity as a selector feature (follows selector_sos_v3.py).

For each patient, three extra 2D k-Wave forwards of the nominal E0 source on the nominal v3 map with one tissue
class's sound speed raised by 1 % (fat, soft tissue, bone = cortical + trabecular). No true map is used, so the
features carry no knowledge of the test scenarios' actual errors: they are what a planner could compute from the CT.

Per detector and window, the linearised range shift that a +1 % error in class k causes (mm):
    s_k = sum(g * (y_k - y_E0) * mask_w) / sum(g * g * mask_w)
with g the E0 +/- 1 MeV range derivative and the window masks of sos_mismatch_2d_v3 (the same linearisation it uses
for its 'linear' bias, there applied to the true maps). Features: s_fat, s_soft, s_bone, their absolute values, and
the R1-scaled combination sqrt((3.6 s_fat)^2 + (3.6 s_soft)^2 + (6 s_bone)^2) (R1_SIGMA in %).

Stages:
  forward  -> <patient>/mismatch_v3/fwd_sens1pct_<class>.npz   (about 15-40 s per forward)
  features -> scratchpad/selector_v1/features_kwave/<subject>.npz
  train    -> same models/variants/splits/metrics as SELECTOR_SOS_v3 with these features added to 'SoS + CRB';
              also the k-Wave sensitivity alone as a simple rule. docs/sos_beamangle/SELECTOR_KWAVE_v1.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import selector_diag_v1 as dg  # noqa: E402
import selector_feat_v2 as f2  # noqa: E402
import selector_sos_v3 as s3  # noqa: E402
import selector_v1 as sv  # noqa: E402
import selector_why_v1 as wy  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

exp, v1, v3 = sv.exp, sv.v1, sv.v3
v2 = v3.v2
CLASSES = {"fat": ["fat"], "soft": ["soft_tissue"], "bone": ["bone_cortical", "bone_trabecular"]}
FEAT_DIR = REPO / "scratchpad/selector_v1/features_kwave"
DOC = REPO / "docs/sos_beamangle/SELECTOR_KWAVE_v1.md"
KW_NAMES = ["kw_s_fat", "kw_s_soft", "kw_s_bone", "kw_abs_fat", "kw_abs_soft", "kw_abs_bone", "kw_r1"]


def subjects():
    done = [s for s in sv.TEST_ORDER if (sv.gs.OUT / f"{s}.json").exists()][:2]
    return sv.TRAIN + done, done


def stage_forward(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, _, allowed, _ = v3.fixed_context()
    out = v3.out_dir()
    tend = exp.t_end(data, meta)
    doses = v2.template_doses(data, meta, ["e0"])
    masks = v1.class_masks(data)
    for name, members in CLASSES.items():
        path = out / f"fwd_sens1pct_{name}.npz"
        if path.exists():
            continue
        c = data["sound_speed"].astype(float).copy()
        for m in members:
            c[masks[m]] *= 1.01
        result = exp.forward(doses["e0"]["p0"], c, data, meta, tend)
        pulsed = apply_temporal_pulse(result.traces[allowed].astype(float), result.dt,
                                      exp.CONFIG["crb"]["pulse_fwhm_s"])
        np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=result.dt)
        print(f"{subject} sens {name}: {result.runtime_s:.1f}s", flush=True)


def stage_features(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, entry, allowed, _ = v3.fixed_context()
    out = v3.out_dir()
    load = lambda name: np.load(out / f"fwd_{name}.npz")  # noqa: E731
    doses = v2.template_doses(data, meta, ["m1", "e0", "p1"])
    fwd = {t: load(f"nominal_{t}")["traces"].astype(float) for t in ("m1", "e0", "p1")}
    fwd["dt"] = float(load("nominal_e0")["dt"])
    g, _, direct = v3.crb_and_derivative(fwd, doses, data, meta, entry, allowed)
    nt = g.shape[1]
    ends = v1.window_ends(direct, fwd["dt"], nt)
    res = {}
    for w in v3.WINDOWS:
        mask = np.arange(nt)[None, :] < ends[w][:, None]
        s = {k: np.sum(g * (load(f"sens1pct_{k}")["traces"].astype(float) - fwd["e0"]) * mask, 1) /
             np.sum(g * g * mask, 1) for k in CLASSES}
        r1 = np.sqrt((3.6 * s["fat"]) ** 2 + (3.6 * s["soft"]) ** 2 + (6.0 * s["bone"]) ** 2)
        res[w] = np.column_stack([s["fat"], s["soft"], s["bone"], np.abs(s["fat"]), np.abs(s["soft"]),
                                  np.abs(s["bone"]), r1])
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(FEAT_DIR / f"{subject}.npz", **res)


def load_kw(subject, refresh=False):
    P = f2.load_v2(subject, refresh)
    z = np.load(FEAT_DIR / f"{subject}.npz")
    P.update({f"kw|{w}": z[w] for w in z.files})
    return P


def design_kw(P, w):
    return np.column_stack([s3.design_sos_crb(P, w), P[f"kw|{w}"]])


def kw_rule(rows_by_cell):
    """The k-Wave R1 sensitivity alone used as a rule (smallest predicted shift), same metrics."""
    out = {}
    for split in ("lopo", "test"):
        for reliable in (False, True):
            rows = [r for r in rows_by_cell[split] if not reliable or r["sat_frac"] < dg.RELIABLE_SAT]
            out[f"{split}|{reliable}"] = {m: float(np.median([r["kw"][m] for r in rows])) for m in ("top1", "top5", "spearman")}
            out[f"{split}|{reliable}"]["beats_crb"] = sum(r["kw"]["pick_mm"] < r["crb"]["pick_mm"] for r in rows)
            out[f"{split}|{reliable}"]["n"] = len(rows)
    return out


def stage_train():
    sv.load = load_kw
    subs, done = subjects()
    cache = sv.OUT / "results_kwave.json"
    if cache.exists():
        res = json.loads(cache.read_text())
    else:
        res = wy.run_variant(design_kw, ["rf", "gb"], done)
        cache.write_text(json.dumps(res, indent=1))
    rule_rows = {"lopo": [], "test": []}
    for w in sv.gs.WINDOWS:
        for sc in sv.SCENARIOS:
            for split, group in (("lopo", sv.TRAIN), ("test", done)):
                for s in group:
                    P = sv.load(s)
                    kw = P[f"kw|{w}"][:, -1] if sc == "R1" else (
                        P[f"kw|{w}"][:, 3] if sc == "S1_fat_1445" else P[f"kw|{w}"][:, 5])
                    rule_rows[split].append({"sat_frac": float(P[f"sat|{w}|{sc}"].mean()),
                                             "crb": dg.metrics(P[f"crb|{w}"], P, w, sc),
                                             "kw": dg.metrics(kw, P, w, sc)})
    rule = kw_rule(rule_rows)
    old = json.loads((sv.OUT / "results_sos_v3.json").read_text())["sos_crb"]
    L = ["# Selector with k-Wave sound-speed sensitivity (additional experiment)", "",
         "Generated by `experiments/selector_kwave_sens_v1.py` (definitions in its docstring). Metrics as in "
         "`SELECTOR_DIAG_v1.md`: top1 / top5 / Spearman / beats rule (top1, top5 = rank % of the pick / mean rank % of "
         "the 5 best-scored, 0 = best). Old = 'SoS + CRB' of `SELECTOR_SOS_v3.md` (straight-ray sensitivity). "
         "New = old + k-Wave sensitivity features. Reliable = held-out patient < 20 % saturated.", "",
         "| variant | split | cells | method | noise rule | old | new |", "|---|---|---|---|---|---|---|"]

    def fmt(x, beats=True):
        return f"{x['top1']:.0f} / {x['top5']:.0f} / {x['spearman']:.2f}" + (f" / {x['beats_crb']}" if beats else "")

    for variant in ("as_before", "clean"):
        for split in ("lopo", "test"):
            for reliable in (False, True):
                So = wy.rows(old, variant, split, reliable, ["rf", "gb"])
                Sn = wy.rows(res, variant, split, reliable, ["rf", "gb"])
                for k in ("rf", "gb"):
                    L.append(f"| {variant} | {split} | {'reliable' if reliable else 'all'} ({Sn['n']}) | "
                             f"{dg.NAME[k]} | {fmt(Sn['crb'], False)} | {fmt(So[k])} | {fmt(Sn[k])} |")
    L += ["", "## k-Wave sensitivity alone as a rule (no training)", "",
          "Pick the detector with the smallest predicted shift for the scenario's error type (R1: `kw_r1`; S1: "
          "|s_fat|; S2/S3: |s_bone|).", "", "| split | cells | noise rule | k-Wave sensitivity rule |",
          "|---|---|---|---|"]
    crb_rule = {}
    for split in ("lopo", "test"):
        for reliable in (False, True):
            rows = [r for r in rule_rows[split] if not reliable or r["sat_frac"] < dg.RELIABLE_SAT]
            c = {m: float(np.median([r["crb"][m] for r in rows])) for m in ("top1", "top5", "spearman")}
            k = rule[f"{split}|{reliable}"]
            crb_rule[f"{split}|{reliable}"] = c
            L.append(f"| {split} | {'reliable' if reliable else 'all'} ({k['n']}) | {fmt(c, False)} | {fmt(k)} |")
    (sv.OUT / "results_kwave_rule.json").write_text(json.dumps({"kw_rule": rule, "crb_rule": crb_rule}, indent=1))
    DOC.write_text("\n".join(L) + "\n")
    print(DOC.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["forward", "features", "train", "all"])
    args = ap.parse_args()
    subs, _ = subjects()
    if args.stage in ("forward", "all"):
        for s in subs:
            stage_forward(s)
    if args.stage in ("features", "all"):
        for s in subs:
            stage_features(s)
            print(s, "features done", flush=True)
    if args.stage in ("train", "all"):
        stage_train()


if __name__ == "__main__":
    main()
