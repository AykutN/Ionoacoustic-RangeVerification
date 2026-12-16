"""Selector diagnostics (follows selector_v1.py / selector_nn_v1.py): is the data set well defined, and does gradient
boosting or a cleaner target change the picture?

Models: noise rule (smallest CRB), random forest (selector_v1), MLP (selector_nn_v1), gradient boosting
(sklearn HistGradientBoostingRegressor, the same idea as XGBoost; xgboost is not installed).
Two training variants:
  as_before = target log10 RMSE minus patient median, all detectors (selector_v1);
  clean     = saturated detectors left out of training (their RMSE is only a lower bound), target = rank of the
              detector's RMSE inside its patient (0 = best, 1 = worst).
Same LOPO (7 patients) and held-out test (2 new patients) splits, all 12 cells.

Metrics per held-out patient-cell, all on the picked detectors' true RMSE among all of the patient's detectors:
  top1 = rank % of the single picked detector (0 = best), top5 = mean rank % of the 5 best-scored detectors,
  spearman = rank agreement between score and true RMSE over all detectors.
'Reliable' cells: held-out patient has < 20 % saturated detectors in that cell (labels mostly real values, not
lower bounds). Output: docs/sos_beamangle/selector_v1/results_diag.json, docs/sos_beamangle/SELECTOR_DIAG_v1.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))

import selector_nn_v1 as nn  # noqa: E402
import selector_v1 as sv  # noqa: E402

DOC = REPO / "docs/sos_beamangle/SELECTOR_DIAG_v1.md"
MODELS = ["crb", "rf", "gb", "mlp"]
NAME = {"crb": "noise rule (CRB)", "rf": "random forest", "gb": "gradient boosting", "mlp": "MLP"}
RELIABLE_SAT = 0.2


def xy(Ps, w, sc, variant):
    X, y, wt = [], [], []
    for P in Ps:
        Xp, rmse, sat = sv.design(P, w), P[f"rmse|{w}|{sc}"], P[f"sat|{w}|{sc}"]
        if variant == "clean":
            keep = ~sat
            if keep.sum() < 5:
                continue
            Xp, rmse = Xp[keep], rmse[keep]
            yp = (rankdata(rmse) - 1) / max(len(rmse) - 1, 1)
        else:
            yp = np.log10(rmse) - np.median(np.log10(rmse))
        X.append(Xp)
        y.append(yp)
        wt.append(np.full(len(yp), 1.0 / len(yp)))
    wt = np.concatenate(wt)
    return np.vstack(X), np.concatenate(y), wt / wt.sum()


def fit(kind, Ps, w, sc, variant):
    X, y, wt = xy(Ps, w, sc, variant)
    if kind == "rf":
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1)
    elif kind == "gb":
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)
    else:
        return nn.MLPEnsemble(X, y, wt)
    return m.fit(X, y, sample_weight=wt * len(wt))


def metrics(score, P, w, sc):
    rmse = P[f"rmse|{w}|{sc}"]
    order = np.argsort(score, kind="stable")
    pct = np.array([np.mean(rmse < rmse[j]) * 100 for j in order[:5]])
    return {"top1": float(pct[0]), "top5": float(pct.mean()), "spearman": float(spearmanr(score, rmse).statistic),
            "pick_mm": float(rmse[order[0]])}


def evaluate(train_Ps, P, w, sc, variant):
    out = {"crb": metrics(P[f"crb|{w}"], P, w, sc), "sat_frac": float(P[f"sat|{w}|{sc}"].mean())}
    for k in MODELS[1:]:
        out[k] = metrics(fit(k, train_Ps, w, sc, variant).predict(sv.design(P, w)), P, w, sc)
    return out


def run(test_subjects):
    train = {s: sv.load(s) for s in sv.TRAIN}
    test = {s: sv.load(s) for s in test_subjects}
    res = {"test": test_subjects, "variants": {}}
    for variant in ("as_before", "clean"):
        cells = {}
        for w in sv.gs.WINDOWS:
            for sc in sv.SCENARIOS:
                cells[f"{w}|{sc}"] = {
                    "lopo": {s: evaluate([train[t] for t in sv.TRAIN if t != s], train[s], w, sc, variant)
                             for s in sv.TRAIN},
                    "test": {s: evaluate(list(train.values()), P, w, sc, variant) for s, P in test.items()}}
                print(variant, w, sc, flush=True)
        res["variants"][variant] = cells
    sv.OUT.mkdir(parents=True, exist_ok=True)
    (sv.OUT / "results_diag.json").write_text(json.dumps(res, indent=1))
    return res


def label_stats(subjects):
    w, sc = sv.MAIN_WIN, sv.MAIN_SCEN
    L = ["| patient | detectors | saturated R1 / S1 / S2 / S3 (%) | RMSE min / median / max, R1 (mm) |", "|---|---|---|---|"]
    for s in subjects:
        P = sv.load(s)
        r = P[f"rmse|{w}|{sc}"]
        sat = " / ".join(f"{P[f'sat|{w}|{c}'].mean() * 100:.0f}" for c in sv.SCENARIOS)
        L.append(f"| {sv.LABEL[s]} | {len(r)} | {sat} | {sv.g2(r.min())} / {sv.g2(np.median(r))} / {sv.g2(r.max())} |")
    return L


def summary(rows, reliable_only):
    rows = [r for r in rows if not reliable_only or r["sat_frac"] < RELIABLE_SAT]
    out = {"n": len(rows)}
    for k in MODELS:
        out[k] = {m: float(np.median([r[k][m] for r in rows])) if rows else None for m in ("top1", "top5", "spearman")}
        out[k]["beats_crb"] = sum(r[k]["pick_mm"] < r["crb"]["pick_mm"] for r in rows) if k != "crb" else None
    return out


def report(res):
    L = ["# Selector diagnostics: data set, gradient boosting, cleaner target (additional experiment)", "",
         "Generated by `experiments/selector_diag_v1.py` from `docs/sos_beamangle/selector_v1/results_diag.json`. "
         "Numbers rounded to 2 significant digits.", "",
         f"## 1. Labels (short window `{sv.MAIN_WIN}`)", ""]
    L += label_stats(sv.TRAIN + res["test"])
    L += ["", "A saturated detector's RMSE is only a lower bound (the estimate hit the template-span edge). R1 is "
          "mostly saturated in several patients, so its ranking of detectors is largely undefined. S1–S3 are almost "
          "free of saturation except Hasta 6, whose template span ends at E0.", "",
          "## 2. Results, medians over held-out patient-cells", "",
          "top1 / top5 = rank % of the picked detector / mean rank % of the 5 best-scored (0 = best detector, "
          "50 = median). Spearman = rank agreement of the score with the true RMSE. 'beats rule' = patient-cells where "
          f"the picked detector's RMSE is lower than the noise rule's pick. Reliable = held-out patient < "
          f"{RELIABLE_SAT * 100:.0f} % saturated in that cell.", ""]
    for variant, cells in res["variants"].items():
        for split in ("lopo", "test"):
            rows = [c[split][s] for c in cells.values() for s in c[split]]
            for reliable in (False, True):
                S = summary(rows, reliable)
                L += [f"**{variant}, {split}, {'reliable cells' if reliable else 'all cells'} (n = {S['n']})**", "",
                      "| method | top1 | top5 | Spearman | beats rule |", "|---|---|---|---|---|"]
                for k in MODELS:
                    v = S[k]
                    if v["top1"] is None:
                        continue
                    beats = "–" if v["beats_crb"] is None else f"{v['beats_crb']} / {S['n']}"
                    L.append(f"| {NAME[k]} | {v['top1']:.0f} | {v['top5']:.0f} | {v['spearman']:.2f} | {beats} |")
                L.append("")
    DOC.write_text("\n".join(L) + "\n")


def main():
    done = [s for s in sv.TEST_ORDER if (sv.gs.OUT / f"{s}.json").exists()][:2]
    res = run(done)
    report(res)
    print(DOC.read_text())


if __name__ == "__main__":
    main()
