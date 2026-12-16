"""Learning to rank instead of regression (additional experiment).

Same features (selector_kwave_v2 design_v2), wider-span labels (selector_r1span_v1.load_after), splits and metrics.
Model 'rank' = LightGBM LambdaRank, one query group per training patient; relevance = 0..30 by rank inside the
patient (30 = smallest RMSE), so NDCG puts the weight on the top of the list. Saturated detectors keep their
lower-bound RMSE (as_before). Score for picking = minus the predicted relevance. Compared with the GB regressor.
Outputs: docs/sos_beamangle/selector_v1/results_rank.json, docs/sos_beamangle/SELECTOR_RANK_v1.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import selector_diag_v1 as dg  # noqa: E402
import selector_kwave_v2 as k2  # noqa: E402
import selector_r1span_v1 as rsp  # noqa: E402
import selector_v1 as sv  # noqa: E402
import selector_why_v1 as wy  # noqa: E402

JSON = sv.OUT / "results_rank.json"
DOC = REPO / "docs/sos_beamangle/SELECTOR_RANK_v1.md"
LEVELS = 30


class Ranker:
    def __init__(self, Ps, w, sc):
        X, y, g = [], [], []
        for P in Ps:
            rmse = P[f"rmse|{w}|{sc}"]
            X.append(sv.design(P, w))
            y.append(np.floor(LEVELS * (1 - (rankdata(rmse) - 1) / max(len(rmse) - 1, 1))).astype(int))
            g.append(len(rmse))
        self.m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=8,
                                min_child_samples=20, reg_lambda=1.0, label_gain=list(range(LEVELS + 1)),
                                lambdarank_truncation_level=20, random_state=0, verbose=-1)
        self.m.fit(np.vstack(X), np.concatenate(y), group=g)

    def predict(self, X):
        return -self.m.predict(X)


_fit = dg.fit


def fit(kind, Ps, w, sc, variant):
    return Ranker(Ps, w, sc) if kind == "rank" else _fit(kind, Ps, w, sc, variant)


def table(res, models, title, doc):
    L = [title, "",
         "Cells: median top1 / top5 rank % (0 = best) / Spearman, and how many cells beat the noise rule. "
         "Reliable = < 20 % saturated. Labels = wider span (`SELECTOR_R1SPAN_v1.md`, after).", "",
         "| split | scenario | cells (reliable / all) | noise rule, all | " + " | ".join(f"{m}, all" for m in models) +
         " | noise rule, reliable | " + " | ".join(f"{m}, reliable" for m in models) + " |",
         "|" + "---|" * (4 + 2 * len(models))]

    def f(rows, k):
        if not rows:
            return "-"
        s = f"{np.median([r[k]['top1'] for r in rows]):.0f} / {np.median([r[k]['top5'] for r in rows]):.0f} / " \
            f"{np.median([r[k]['spearman'] for r in rows]):.2f}"
        return s if k == "crb" else s + f" / {sum(r[k]['pick_mm'] < r['crb']['pick_mm'] for r in rows)}"

    for split in ("test", "lopo"):
        for sc in (None, "R1"):
            rows = [c for key, cc in res["variants"]["as_before"].items() if not sc or key.endswith(f"|{sc}")
                    for c in cc[split].values()]
            rel = [r for r in rows if r["sat_frac"] < dg.RELIABLE_SAT]
            L.append(f"| {split} | {sc or 'all'} | {len(rel)} / {len(rows)} | {f(rows, 'crb')} | "
                     + " | ".join(f(rows, m) for m in models) + f" | {f(rel, 'crb')} | "
                     + " | ".join(f(rel, m) for m in models) + " |")
    doc.write_text("\n".join(L) + "\n")
    print(doc.read_text())


def main():
    dg.fit = fit
    if JSON.exists():
        res = json.loads(JSON.read_text())
    else:
        sv.load = rsp.load_after
        res = wy.run_variant(k2.design_v2, ["gb", "rank"], sv.TEST_ORDER)
        JSON.write_text(json.dumps(res, indent=1))
    table(res, ["gb", "rank"], "# Learning to rank (LambdaRank) vs GB regression (additional experiment)", DOC)


if __name__ == "__main__":
    main()
