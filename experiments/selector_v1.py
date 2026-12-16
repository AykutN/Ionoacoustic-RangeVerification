"""Detector selector (additional experiment): a random forest that predicts, from cheap CT-path features, how large
the range error (RMSE) at a detector will be, so the detector with the smallest predicted error can be picked without
running the SoS-mismatch simulations.

Labels: per-detector RMSE = sqrt(bias^2 + CRB^2) from scratchpad/gridsearch_v3/<subject>.json (R1: RMS over the 30
draws; saturated estimates kept at their lower-bound value and flagged), exactly as in experiments/final7_slides.py.
Features (straight ray from the E0 Bragg point to the detector, v3 fixed map): path length, fraction of the path in
air/lung, fat, soft tissue and bone, number of separate bone crossings, mean and std of sound speed along the path,
angle between the beam and the ray, log10 CRB and log10 CRB relative to the patient median.
Target: log10 RMSE minus the patient median (only the ranking inside a patient matters for picking a detector).
Each patient gets equal total weight in training (sample weight 1 / n_detectors).

Evaluation:
  dev  = leave-one-patient-out on the 7 final patients;
  test = train on all 7, test once on the held-out patients of scratchpad/selector_v1/chain.sh (pre-registered order,
         first two that finished).
Compared per held-out patient: detector picked by the model vs by the noise rule (smallest CRB), the best detector
(oracle) and the median detector.

No new k-Wave or TOPAS runs. Outputs: scratchpad/selector_v1/features/<subject>.npz, docs/sos_beamangle/selector_v1/
results.json, docs/sos_beamangle/SELECTOR_v1.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_gridsearch_v3 as gs  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from sos_gridsearch_v3_report import rmse_set, rows_of  # noqa: E402

TRAIN = ["RIDER-1346917136", "RIDER-3152132495", "RIDER-9762593735",
         "RIDER-1332496276", "RIDER-1532432635", "RIDER-3115188676", "RIDER-8509201188"]
LABEL = {s: f"Hasta {i}" for i, s in enumerate(
    ["RIDER-1346917136", "RIDER-1332496276", "RIDER-1532432635", "RIDER-3115188676",
     "RIDER-3152132495", "RIDER-9762593735", "RIDER-8509201188"], 1)}
TEST_ORDER = ["RIDER-2619750334", "RIDER-1129164940", "RIDER-2016615262", "RIDER-1225316081"]
LABEL.update({"RIDER-2619750334": "Yeni A", "RIDER-1129164940": "Yeni B",
              "RIDER-2016615262": "Yeni C", "RIDER-1225316081": "Yeni D"})
FEATURES = ["path_mm", "frac_air_lung", "frac_fat", "frac_soft", "frac_bone", "n_bone_crossings",
            "sos_mean", "sos_std", "angle_deg", "log_crb", "log_crb_rel"]
SCENARIOS = ["R1", "S1_fat_1445", "S2_bone_minus19", "S3_bone_minus28"]
SCEN_SHORT = {"R1": "R1", "S1_fat_1445": "S1", "S2_bone_minus19": "S2", "S3_bone_minus28": "S3"}
MAIN_WIN, MAIN_SCEN = "direct+10us", "R1"
FEAT_DIR = REPO / "scratchpad/selector_v1/features"
OUT = REPO / "docs/sos_beamangle/selector_v1"
DOC = REPO / "docs/sos_beamangle/SELECTOR_v1.md"


def compute_features(subject):
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, _, allowed, _ = v3.fixed_context()
    r_true = json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())["r_true_mm"]
    plan = next(p for p in meta["beam_plans"] if p["angle_deg"] == v1.ANGLE)
    bragg = np.asarray(exp.bragg_rc(meta, v1.ANGLE, r_true), float)
    beam = bragg - np.asarray(plan["entry_rc"], float)
    beam /= np.linalg.norm(beam)
    dx = meta["dx_mm"]
    rows = []
    for s in data["sensors"][allowed].astype(float):
        pts, length = exp.ray_samples(bragg, s)
        c = exp.nearest(data["classes"], pts)
        sos = exp.nearest(data["sound_speed"], pts).astype(float)
        bone = c == 3
        ray = (s - bragg) / np.linalg.norm(s - bragg)
        rows.append([length * dx, np.mean(c == 0), np.mean(c == 1), np.mean(c == 2), np.mean(bone),
                     int(np.sum(np.diff(bone.astype(int)) == 1) + bone[0]), sos.mean(), sos.std(),
                     np.degrees(np.arccos(np.clip(ray @ beam, -1, 1)))])
    g = json.loads((gs.OUT / f"{subject}.json").read_text())
    single, names = g["levels"]["single"], g["names"]
    out = {"geometry": np.array(rows), "allowed": np.asarray(allowed)}
    for w in gs.WINDOWS:
        crb = np.array(single["crb_mm"][w])
        out[f"crb|{w}"] = crb
        bias, sat = np.array(single["grid"]["bias"][w]), np.array(single["grid_sat"]["sat"][w])
        for sc in SCENARIOS:
            b, sflag = rmse_set(bias, sat, crb, rows_of(names, sc), sc)
            out[f"rmse|{w}|{sc}"] = np.sqrt(b ** 2 + crb ** 2)
            out[f"sat|{w}|{sc}"] = sflag
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(FEAT_DIR / f"{subject}.npz", **out)
    return out


def load(subject, refresh=False):
    f = FEAT_DIR / f"{subject}.npz"
    if f.exists() and not refresh:
        return dict(np.load(f))
    return compute_features(subject)


def design(P, w):
    log_crb = np.log10(P[f"crb|{w}"])
    return np.column_stack([P["geometry"], log_crb, log_crb - np.median(log_crb)])


def target(P, w, sc):
    y = np.log10(P[f"rmse|{w}|{sc}"])
    return y - np.median(y)


def fit(Ps, w, sc, seed=0):
    X = np.vstack([design(P, w) for P in Ps])
    y = np.concatenate([target(P, w, sc) for P in Ps])
    wt = np.concatenate([np.full(len(P["geometry"]), 1.0 / len(P["geometry"])) for P in Ps])
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=-1)
    model.fit(X, y, sample_weight=wt)
    return model


def evaluate(model, P, w, sc):
    rmse, sat = P[f"rmse|{w}|{sc}"], P[f"sat|{w}|{sc}"]
    pred = model.predict(design(P, w))
    pick = {"model": int(np.argmin(pred)), "crb": int(np.argmin(P[f"crb|{w}"]))}
    n = len(rmse)
    res = {"n": n, "n_saturated": int(sat.sum()), "spearman": float(spearmanr(pred, rmse).statistic) if n > 2 else None,
           "spearman_crb": float(spearmanr(P[f"crb|{w}"], rmse).statistic) if n > 2 else None,
           "oracle_mm": float(rmse.min()), "median_mm": float(np.median(rmse))}
    for k, j in pick.items():
        res[f"{k}_mm"] = float(rmse[j])
        res[f"{k}_sat"] = bool(sat[j])
        res[f"{k}_pct"] = float(np.mean(rmse < rmse[j]) * 100)
    return res


def run(test_subjects, refresh=False):
    train = {s: load(s, refresh) for s in TRAIN}
    test = {s: load(s, refresh) for s in test_subjects}
    results = {"train": TRAIN, "test": test_subjects, "features": FEATURES, "cells": {}}
    for w in gs.WINDOWS:
        for sc in SCENARIOS:
            cell = {"lopo": {}, "test": {}}
            for s in TRAIN:
                model = fit([train[t] for t in TRAIN if t != s], w, sc)
                cell["lopo"][s] = evaluate(model, train[s], w, sc)
            if test:
                model = fit(list(train.values()), w, sc)
                for s, P in test.items():
                    cell["test"][s] = evaluate(model, P, w, sc)
            results["cells"][f"{w}|{sc}"] = cell
    model = fit(list(train.values()), MAIN_WIN, MAIN_SCEN)
    X = np.vstack([design(P, MAIN_WIN) for P in train.values()])
    y = np.concatenate([target(P, MAIN_WIN, MAIN_SCEN) for P in train.values()])
    imp = permutation_importance(model, X, y, n_repeats=20, random_state=0, n_jobs=-1)
    results["importance_main"] = {f: float(v) for f, v in zip(FEATURES, imp.importances_mean)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    return results


def g2(x):
    return "–" if x is None else f"{x:.2g}" if abs(x) < 100 else f"{x:.0f}"


def mm(r, k):
    return ("≥ " if r[f"{k}_sat"] else "") + g2(r[f"{k}_mm"])


def table(rows):
    L = ["| patient | detectors | saturated | best (mm) | median (mm) | noise rule pick (mm) | its rank % | "
         "model pick (mm) | its rank % | Spearman, CRB | Spearman, model |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in rows.items():
        L.append(f"| {LABEL[s]} | {r['n']} | {r['n_saturated']} | {g2(r['oracle_mm'])} | {g2(r['median_mm'])} | "
                 f"{mm(r, 'crb')} | {r['crb_pct']:.0f} | {mm(r, 'model')} | {r['model_pct']:.0f} | {g2(r['spearman_crb'])} | {g2(r['spearman'])} |")
    return L


def tally(rows):
    better = sum(r["model_mm"] < r["crb_mm"] for r in rows.values())
    worse = sum(r["model_mm"] > r["crb_mm"] for r in rows.values())
    return better, worse, len(rows) - better - worse


def report(res):
    main = res["cells"][f"{MAIN_WIN}|{MAIN_SCEN}"]
    L = ["# Detector selector v1 (additional experiment)", "",
         f"Generated by `experiments/selector_v1.py` from `docs/sos_beamangle/selector_v1/results.json`. "
         "No new k-Wave or TOPAS runs for the 7 training patients. Numbers rounded to 2 significant digits.", "",
         "**Question.** Can a small model look only at cheap CT-path features and pick a detector whose real "
         "range error (RMSE under SoS mismatch) is lower than the detector the noise rule (smallest CRB) picks?", "",
         "**Model.** Random forest regression (300 trees, min 5 detectors per leaf). Target: log10 RMSE minus the "
         "patient median. Each patient weighs the same in training. The model picks the detector with the smallest "
         "predicted value.", "",
         "**Features (straight ray, E0 Bragg point to detector).** " + ", ".join(f"`{f}`" for f in res["features"]) + ".",
         "", "**Rank %** = share of that patient's detectors with a lower true RMSE (0 = the best detector, "
         "50 = a median one). Spearman = rank agreement over all detectors of the patient between the score "
         "(CRB, or model prediction) and the true RMSE (1 = same order). '≥' = the picked detector is saturated, so its RMSE is a lower bound.", "",
         f"## 1. Leave-one-patient-out on the 7 patients ({MAIN_SCEN}, short window `{MAIN_WIN}`)", ""]
    L += table(main["lopo"])
    b, wv, t = tally(main["lopo"])
    L += ["", f"Model pick lower RMSE than the noise-rule pick: {b} / 7, higher: {wv}, same: {t}."]
    if main["test"]:
        L += ["", f"## 2. Held-out test: trained on all 7, tested once ({MAIN_SCEN}, `{MAIN_WIN}`)", ""]
        L += table(main["test"])
        L += ["", "Test patients (pre-registered order in `scratchpad/selector_v1/chain.sh`): " +
              ", ".join(f"{LABEL[s]} = {s}" for s in res["test"]) + "."]
    else:
        L += ["", "## 2. Held-out test", "", "Not run yet: the new patients' TOPAS + k-Wave chain "
              "(`scratchpad/selector_v1/chain.sh`) has not finished."]
    L += ["", "## 3. All 12 cells (3 windows × 4 scenarios): model pick vs noise-rule pick", "",
          "Count of patients where the model's detector has lower / higher / equal RMSE than the noise rule's, and "
          "the median rank % of each pick.", "",
          "| window | scenario | LOPO better / worse / same | LOPO median rank % noise rule → model | "
          "test better / worse / same |", "|---|---|---|---|---|"]
    for key, cell in res["cells"].items():
        w, sc = key.split("|")
        b, wv, t = tally(cell["lopo"])
        mc = np.median([r["crb_pct"] for r in cell["lopo"].values()])
        mmod = np.median([r["model_pct"] for r in cell["lopo"].values()])
        tt = "/".join(map(str, tally(cell["test"]))) if cell["test"] else "–"
        L.append(f"| {w} | {SCEN_SHORT[sc]} | {b}/{wv}/{t} | {mc:.0f} → {mmod:.0f} | {tt} |")
    allb = sum(tally(c["lopo"])[0] for c in res["cells"].values())
    allw = sum(tally(c["lopo"])[1] for c in res["cells"].values())
    n_all = sum(len(c["lopo"]) for c in res["cells"].values())
    L += ["", f"Over all {n_all} LOPO patient-cells: model pick better in {allb}, worse in {allw}, same in "
          f"{n_all - allb - allw}."]
    L += ["", f"## 4. Which features the model uses ({MAIN_SCEN}, `{MAIN_WIN}`, trained on all 7)", "",
          "Permutation importance: how much the fit gets worse when one feature is shuffled (larger = more used).", "",
          "| feature | importance |", "|---|---|"]
    for f, v in sorted(res["importance_main"].items(), key=lambda x: -x[1]):
        L.append(f"| `{f}` | {v:.3f} |")
    L += ["", "## Caveats", "",
          "- 7 training patients only; this is an additional experiment, not the main result.",
          "- Saturated detectors enter training at their lower-bound RMSE. In R1 some patients are fully saturated "
          "(Hasta 2, 5, 6), so their ranking is only partly informative.",
          "- Features use the straight ray from the E0 Bragg point; refraction and reflections are not represented.",
          "- The narrow-window patients have 21–44 detectors, so a single rank step there is 2–5 %."]
    DOC.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    args = ap.parse_args()
    done = [s for s in TEST_ORDER if (gs.OUT / f"{s}.json").exists()][:2]
    res = run(done, args.refresh)
    report(res)
    print(DOC.read_text())


if __name__ == "__main__":
    main()
