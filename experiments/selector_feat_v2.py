"""Selector with enriched features (follows selector_diag_v1.py): same models, variants, splits and metrics; only the
per-detector features change.

Already in v1: path length, fraction of the path in air/lung, fat, soft tissue, bone, bone crossings, mean and std of
sound speed on the path, angle to the beam, log10 CRB (absolute and relative to the patient median).
Added here (straight ray, E0 Bragg point to detector, v3 fixed map):
  len_<class>_mm      path length in each tissue class (mm). A sound-speed error in a class shifts the arrival time
                      by about L_class * dc / c^2, so the absolute length matters, not only the fraction.
  dt_<class>_us       that time shift for a 1 % sound-speed error in the class (us): sum over the class of
                      dl * 0.01 / c. This is the arrival-time sensitivity to each tissue's sound-speed error.
  travel_time_us      straight-ray travel time through the nominal map.
  n_interfaces        number of tissue-class changes along the path (reflection/refraction proxy).
  max_sos_jump        largest sound-speed step between neighbouring path samples (m/s).
  along_beam_mm       detector position along the beam axis relative to the Bragg point (+ = distal).
  lateral_mm          detector distance from the beam axis.
  entry_dist_mm       detector distance from the beam entry point (entrance dose sits there).

Outputs: scratchpad/selector_v1/features_v2/<subject>.npz, docs/sos_beamangle/selector_v1/results_feat_v2.json,
docs/sos_beamangle/SELECTOR_FEAT_v2.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))

import selector_diag_v1 as dg  # noqa: E402
import selector_v1 as sv  # noqa: E402

CLASSES = ["air_lung", "fat", "soft", "bone"]
NEW = ([f"len_{c}_mm" for c in CLASSES] + [f"dt_{c}_us" for c in CLASSES] +
       ["travel_time_us", "n_interfaces", "max_sos_jump", "along_beam_mm", "lateral_mm", "entry_dist_mm"])
FEAT_DIR = REPO / "scratchpad/selector_v1/features_v2"
DOC = REPO / "docs/sos_beamangle/SELECTOR_FEAT_v2.md"
OLD_JSON = sv.OUT / "results_diag.json"


def compute_extra(subject):
    sv.exp.select_patient(subject)
    sv.v3.extend_templates()
    data, meta, _, allowed, _ = sv.v3.fixed_context()
    r_true = json.loads((sv.exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())["r_true_mm"]
    plan = next(p for p in meta["beam_plans"] if p["angle_deg"] == sv.v1.ANGLE)
    bragg = np.asarray(sv.exp.bragg_rc(meta, sv.v1.ANGLE, r_true), float)
    entry = np.asarray(plan["entry_rc"], float)
    beam = (bragg - entry) / np.linalg.norm(bragg - entry)
    dx = meta["dx_mm"]
    rows = []
    for s in data["sensors"][allowed].astype(float):
        pts, length = sv.exp.ray_samples(bragg, s)
        c = sv.exp.nearest(data["classes"], pts)
        sos = sv.exp.nearest(data["sound_speed"], pts).astype(float)
        dl = length * dx / (len(pts) - 1)
        lens = [np.sum(c == k) * dl for k in range(4)]
        dts = [np.sum(dl * 1e-3 * 0.01 / sos[c == k]) * 1e6 for k in range(4)]
        rel = (s - bragg) * dx
        along = float(rel @ beam)
        rows.append(lens + dts + [np.sum(dl * 1e-3 / sos) * 1e6, int(np.sum(np.diff(c) != 0)),
                                  float(np.max(np.abs(np.diff(sos)))) if len(sos) > 1 else 0.0, along,
                                  float(np.sqrt(max(rel @ rel - along ** 2, 0.0))),
                                  float(np.linalg.norm(s - entry) * dx)])
    out = np.array(rows)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEAT_DIR / f"{subject}.npy", out)
    return out


def extra(subject):
    f = FEAT_DIR / f"{subject}.npy"
    return np.load(f) if f.exists() else compute_extra(subject)


_load_v1 = sv.load
_design_v1 = sv.design


def load_v2(subject, refresh=False):
    P = _load_v1(subject, refresh)
    P["extra"] = extra(subject)
    return P


def design_v2(P, w):
    return np.column_stack([_design_v1(P, w), P["extra"]])


def compare(old, new):
    L = ["| variant | split | cells | method | top1 old → new | top5 old → new | Spearman old → new | "
         "beats rule old → new |", "|---|---|---|---|---|---|---|---|"]
    for variant in ("as_before", "clean"):
        for split in ("lopo", "test"):
            for reliable in (False, True):
                rows_o = [c[split][s] for c in old["variants"][variant].values() for s in c[split]]
                rows_n = [c[split][s] for c in new["variants"][variant].values() for s in c[split]]
                So, Sn = dg.summary(rows_o, reliable), dg.summary(rows_n, reliable)
                for k in dg.MODELS:
                    o, n = So[k], Sn[k]
                    b = "–" if k == "crb" else f"{o['beats_crb']} → {n['beats_crb']} / {Sn['n']}"
                    L.append(f"| {variant} | {split} | {'reliable' if reliable else 'all'} ({Sn['n']}) | {dg.NAME[k]} | "
                             f"{o['top1']:.0f} → {n['top1']:.0f} | {o['top5']:.0f} → {n['top5']:.0f} | "
                             f"{o['spearman']:.2f} → {n['spearman']:.2f} | {b} |")
    return L


def importance():
    from sklearn.inspection import permutation_importance
    w, sc = sv.MAIN_WIN, "S1_fat_1445"
    Ps = [sv.load(s) for s in sv.TRAIN]
    X, y, wt = dg.xy(Ps, w, sc, "clean")
    m = dg.fit("gb", Ps, w, sc, "clean")
    imp = permutation_importance(m, X, y, n_repeats=10, random_state=0, n_jobs=-1)
    names = sv.FEATURES + NEW
    return sorted(zip(names, imp.importances_mean), key=lambda x: -x[1])


def main():
    sv.load, sv.design = load_v2, design_v2
    done = [s for s in sv.TEST_ORDER if (sv.gs.OUT / f"{s}.json").exists()][:2]
    for s in sv.TRAIN + done:
        extra(s)
    old = json.loads(OLD_JSON.read_text())
    json_path = sv.OUT / "results_feat_v2.json"
    if json_path.exists():
        new = json.loads(json_path.read_text())
    else:
        dg_out = sv.OUT / "results_diag.json"
        backup = dg_out.read_text()
        new = dg.run(done)
        dg_out.write_text(backup)
        json_path.write_text(json.dumps(new, indent=1))
    imp = importance()
    L = ["# Selector with enriched features v2 (additional experiment)", "",
         "Generated by `experiments/selector_feat_v2.py`. Same models, variants, splits and metrics as "
         "`SELECTOR_DIAG_v1.md` (old = its results, `results_diag.json`; new = `results_feat_v2.json`). Only the "
         "features change: the 11 v1 features plus " + ", ".join(f"`{f}`" for f in NEW) + " (definitions in the "
         "script docstring).", "",
         "top1 / top5 = rank % of the picked detector / mean rank % of the 5 best-scored (0 = best). "
         "Reliable = held-out patient < 20 % saturated in that cell. The noise rule does not use features, so its "
         "row does not change.", ""]
    L += compare(old, new)
    L += ["", "## Feature importance (gradient boosting, clean variant, S1, short window, trained on all 7)", "",
          "| feature | importance |", "|---|---|"]
    L += [f"| `{f}` | {v:.3f} |" for f, v in imp[:12]]
    DOC.write_text("\n".join(L) + "\n")
    print(DOC.read_text())


if __name__ == "__main__":
    main()
