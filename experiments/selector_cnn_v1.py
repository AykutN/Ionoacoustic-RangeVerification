"""Small 1D CNN on the tissue profile along each detector's path (additional experiment).

Input per detector: straight ray from the E0 Bragg point to the detector (v3 fixed map), resampled to 64 points
(Bragg end first); 6 channels = sound speed (m/s, centred on 1540 and /100), density (kg/m3, centred on 1000 and /500),
one-hot tissue class (air/lung, fat, soft, bone); plus path length (mm / 100) broadcast as a 7th channel.
Model: conv(7->8, k5) - ReLU - conv(8->8, k5, dilation 2) - ReLU - [global mean, global max] -> linear(16->1);
about 700 weights. Target: rank inside the patient (0 = best RMSE, 1 = worst), patient weight 1 / n_detectors.
Augmentation each epoch: random shift of the profile by up to +/-2 points, sound speed and density x (1 +/- 2 %).
No flips: the Bragg->detector direction carries physics. 3 seeds averaged, Adam lr 3e-3, 200 full-batch epochs,
weight decay 1e-3. Labels = wider span (selector_r1span_v1.load_after). Test split only (4 new patients, trained on the 7), same metrics as the GB selector; LOPO skipped for time.
'cnn+gb' = mean of the two models' within-patient rank of the score.
Outputs: scratchpad/selector_v1/features_cnn/<subject>.npz, docs/sos_beamangle/selector_v1/results_cnn.json,
docs/sos_beamangle/SELECTOR_CNN_v1.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import selector_diag_v1 as dg  # noqa: E402
import selector_kwave_v2 as k2  # noqa: E402
import selector_r1span_v1 as rsp  # noqa: E402
import selector_rank_v1 as rk  # noqa: E402
import selector_v1 as sv  # noqa: E402

exp, v1, v3 = k2.exp, k2.v1, k2.v3
N = 64
FEAT_DIR = REPO / "scratchpad/selector_v1/features_cnn"
JSON = sv.OUT / "results_cnn.json"
DOC = REPO / "docs/sos_beamangle/SELECTOR_CNN_v1.md"
SEEDS = range(3)
torch.set_num_threads(4)


def profiles(subject):
    f = FEAT_DIR / f"{subject}.npz"
    if f.exists():
        return np.load(f)["x"]
    exp.select_patient(subject)
    v3.extend_templates()
    data, meta, _, allowed, _ = v3.fixed_context()
    r_true = json.loads((exp.ROOT / "mismatch_v3" / "mismatch_v3.json").read_text())["r_true_mm"]
    bragg = np.asarray(exp.bragg_rc(meta, v1.ANGLE, r_true), float)
    out = []
    for s in data["sensors"][allowed].astype(float):
        pts, length = exp.ray_samples(bragg, s)
        idx = np.linspace(0, len(pts) - 1, N).round().astype(int)
        p = pts[idx]
        c = exp.nearest(data["classes"], p)
        out.append(np.stack([(exp.nearest(data["sound_speed"], p).astype(float) - 1540) / 100,
                             (exp.nearest(data["density"], p).astype(float) - 1000) / 500,
                             c == 0, c == 1, c == 2, c == 3,
                             np.full(N, length * meta["dx_mm"] / 100)]).astype(np.float32))
    x = np.stack(out)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x)
    return x


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = torch.nn.Conv1d(7, 8, 5, padding=2)
        self.c2 = torch.nn.Conv1d(8, 8, 5, padding=4, dilation=2)
        self.fc = torch.nn.Linear(16, 1)

    def forward(self, x):
        h = torch.relu(self.c2(torch.relu(self.c1(x))))
        return self.fc(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze(1)


def augment(x, g):
    shift = int(torch.randint(-2, 3, (1,), generator=g))
    x = torch.roll(x, shift, 2)
    scale = 1 + 0.02 * (2 * torch.rand(x.shape[0], 2, 1, generator=g) - 1)
    x = x.clone()
    x[:, 0] = ((x[:, 0] * 100 + 1540) * scale[:, 0] - 1540) / 100
    x[:, 1] = ((x[:, 1] * 500 + 1000) * scale[:, 1] - 1000) / 500
    return x


def train(X, y, wt):
    X, y, wt = torch.tensor(X), torch.tensor(y, dtype=torch.float32), torch.tensor(wt, dtype=torch.float32)
    nets = []
    for s in SEEDS:
        torch.manual_seed(s)
        g = torch.Generator().manual_seed(s)
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(200):
            opt.zero_grad()
            loss = torch.sum(wt * (net(augment(X, g)) - y) ** 2)
            loss.backward()
            opt.step()
        nets.append(net.eval())
    return nets


def predict(nets, X):
    with torch.no_grad():
        X = torch.tensor(X)
        return np.mean([n(X).numpy() for n in nets], 0)


def cell(train_Ps, train_X, P, x, w, sc):
    Xs, ys, ws = [], [], []
    for Pt, xt in zip(train_Ps, train_X):
        rmse = Pt[f"rmse|{w}|{sc}"]
        Xs.append(xt)
        ys.append((rankdata(rmse) - 1) / max(len(rmse) - 1, 1))
        ws.append(np.full(len(rmse), 1.0 / len(rmse)))
    wt = np.concatenate(ws)
    cnn = predict(train(np.concatenate(Xs), np.concatenate(ys), wt / wt.sum()), x)
    sv.design = k2.design_v2
    gb = dg.fit("gb", train_Ps, w, sc, "as_before").predict(sv.design(P, w))
    both = rankdata(cnn) + rankdata(gb)
    return {"crb": dg.metrics(P[f"crb|{w}"], P, w, sc), "sat_frac": float(P[f"sat|{w}|{sc}"].mean()),
            "gb": dg.metrics(gb, P, w, sc), "cnn": dg.metrics(cnn, P, w, sc), "cnn+gb": dg.metrics(both, P, w, sc)}


def main():
    if JSON.exists():
        res = json.loads(JSON.read_text())
    else:
        P = {s: rsp.load_after(s) for s in sv.TRAIN + sv.TEST_ORDER}
        X = {s: profiles(s) for s in P}
        cells = {}
        for w in sv.gs.WINDOWS:
            for sc in sv.SCENARIOS:
                cells[f"{w}|{sc}"] = {
                    "lopo": {},
                    "test": {s: cell([P[t] for t in sv.TRAIN], [X[t] for t in sv.TRAIN], P[s], X[s], w, sc)
                             for s in sv.TEST_ORDER}}
                print(w, sc, "done", flush=True)
        res = {"variants": {"as_before": cells}}
        JSON.write_text(json.dumps(res, indent=1))
    rk.table(res, ["gb", "cnn", "cnn+gb"], "# Small 1D CNN on the path profile vs GB (additional experiment)", DOC)


if __name__ == "__main__":
    main()
