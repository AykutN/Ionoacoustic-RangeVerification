"""SoS-mismatch v3: v2 rerun on the fixed acoustic map (experiments/rider_acoustic_fixed.py).

Two changes vs v2, both in the nominal map (and therefore in every true map built from it):
interior -900 < HU <= -250 non-lung-mask voxels go from FREE_AIR to the lung branch, and the
skin-edge layer of that band goes to nominal soft tissue. TOPAS doses are reused; p0 is rebuilt
with the fixed density. Everything else (patients, scenarios, windows, admissible sets, template
drop rule, estimator) is v2. Outputs under <patient ROOT>/mismatch_v3/.

Stages:
    forward   nominal forwards of the 9 template doses + 33 true-map forwards of p0(E0)
    analyse   CRB and linear bias from the new E0 +/- 1 MeV forwards, then the v2 analysis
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

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d as v1  # noqa: E402
import sos_mismatch_2d_v2 as v2  # noqa: E402
from rider_acoustic_fixed import build_rider_acoustic_maps_fixed  # noqa: E402
from src.maps.rider_acoustic import (  # noqa: E402
    BONE_CORTICAL, BONE_TRABECULAR, FREE_AIR, LUNG_PARENCHYMA, SOFT_TISSUE, build_rider_attenuation_map,
)
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

WINDOWS = v1.WINDOWS
# Per-patient extra templates (tag -> (energy offset MeV, TOPAS seed)), inserted into the v2 template
# order by energy. RIDER-1332496276: E0 - 8 MeV is dropped by the drop rule (lung), leaving the negative
# edge at E0 - 4. E0 - 6 MeV passed the 30k-history pre-check but failed the rule at 1M histories
# (kept here so the drop is reported); E0 - 5 MeV is the fallback.
EXTRA_TEMPLATES = {"RIDER-1332496276": {"m6": (-6.0, 600010), "m5": (-5.0, 600011)}}
OFFSETS = {"m8": -8, "m4": -4, "m2": -2, "m1": -1, "e0": 0, "p1": 1, "p2": 2, "p4": 4, "p8": 8}


def extend_templates():
    """Insert this patient's extra templates into v2.TEMPLATE_ORDER / DOSE_NAMES (in place, so the v2
    analysis and drop rule use them) and run their TOPAS doses if missing."""
    extra = EXTRA_TEMPLATES.get(exp.PATIENT["subject"], {})
    if not extra:
        return
    _, meta, entry, _ = v1.context()
    for tag, (offset, seed) in extra.items():
        v2.DOSE_NAMES[tag] = f"mm_a000_{tag}"
        exp.run_topas_case(v2.DOSE_NAMES[tag], v1.ANGLE, entry["energy_corrected_mev"] + offset, seed,
                           exp.CONFIG["beam"]["histories_production"], meta)
        if tag not in v2.TEMPLATE_ORDER:
            OFFSETS[tag] = offset
            v2.TEMPLATE_ORDER.append(tag)
            v2.TEMPLATE_ORDER.sort(key=OFFSETS.get)


def out_dir():
    path = exp.ROOT / "mismatch_v3"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fixed_context():
    """v1 context with sound speed, density, labels, attenuation and classes from the fixed map."""
    data, meta, entry, allowed = v1.context()
    maps, edge = build_rider_acoustic_maps_fixed(data["hu"], data["body"], data["lung"], meta["dx_mm"])
    attenuation = build_rider_attenuation_map(maps.density, maps.material_labels)
    labels, hu = maps.material_labels, data["hu"]
    classes = np.full(hu.shape, -1, int)
    classes[(labels == FREE_AIR) | (labels == LUNG_PARENCHYMA)] = 0
    fat_lo, fat_hi = exp.CONFIG["tissue_classes_hu"]["fat_hu"]
    soft = labels == SOFT_TISSUE
    classes[soft & (hu >= fat_lo) & (hu <= fat_hi)] = 1
    classes[soft & ~((hu >= fat_lo) & (hu <= fat_hi))] = 2
    classes[(labels == BONE_TRABECULAR) | (labels == BONE_CORTICAL)] = 3
    old_labels = data["labels"]
    fixed = dict(data, sound_speed=maps.sound_speed, density=maps.density, labels=labels,
                 alpha=attenuation.alpha_coeff, classes=classes)
    body = data["body"].astype(bool)
    changes = {"free_air_v2": int(np.sum(body & (old_labels == FREE_AIR))),
               "free_air_v3": int(np.sum(body & (labels == FREE_AIR))),
               "to_lung": int(np.sum((old_labels == FREE_AIR) & (labels == LUNG_PARENCHYMA))),
               "to_soft_tissue_skin_edge": int(edge.sum()),
               "changed_sound_speed": int(np.sum(data["sound_speed"] != maps.sound_speed)),
               "changed_density": int(np.sum(data["density"] != maps.density))}
    return fixed, meta, entry, allowed, changes


def stage_forward():
    extend_templates()
    data, meta, entry, allowed, _ = fixed_context()
    out = out_dir()
    tend = exp.t_end(data, meta)
    doses = v2.template_doses(data, meta, v2.TEMPLATE_ORDER)

    def run(name, source, c):
        path = out / f"fwd_{name}.npz"
        if path.exists():
            return
        result = exp.forward(source, c, data, meta, tend)
        pulsed = apply_temporal_pulse(result.traces[allowed].astype(float), result.dt,
                                      exp.CONFIG["crb"]["pulse_fwhm_s"])
        np.savez_compressed(path, traces=pulsed.astype(np.float32), detectors=allowed, dt=result.dt)
        exp.log(f"mismatch v3 forward {exp.PATIENT['subject']} {name}: {result.runtime_s:.1f}s")

    for tag in v2.TEMPLATE_ORDER:
        run(f"nominal_{tag}", doses[tag]["p0"], data["sound_speed"].astype(float))
    for name, (c, _) in v1.true_maps(data).items():
        run(f"true_{name}", doses["e0"]["p0"], c)


def crb_and_derivative(fwd, doses, data, meta, entry, allowed):
    """Derivative g = finite difference of the E0 +/- 1 MeV pulsed forwards (the Experiment A
    definition), Fisher accumulated as in sos_beamangle_2d.crb_mm, gated at the straight-ray
    direct time from the Experiment A Bragg midpoint."""
    c = exp.CONFIG["crb"]
    dt = fwd["dt"]
    g = (fwd["p1"] - fwd["m1"]) / (doses["p1"]["bragg_mm"] - doses["m1"]["bragg_mm"])
    cumulative = np.cumsum(g ** 2, axis=1) * dt / c["noise_reference_dt_s"] / c["noise_rms_pa"] ** 2
    bragg_mid = exp.bragg_rc(meta, v1.ANGLE, entry["bragg_mid_mm"])
    direct = exp.direct_travel_time(data, meta, bragg_mid, data["sound_speed"].astype(float))[allowed]
    crb = {"full": exp.to_crb(cumulative[:, -1])}
    for gate, w in zip(c["gates_after_direct_s"], WINDOWS[:2]):
        index = np.clip(((direct + gate) / dt).astype(int), 0, g.shape[1] - 1)
        crb[w] = exp.to_crb(cumulative[np.arange(len(index)), index])
    return g, crb, direct


def stage_analyse():
    extend_templates()
    data, meta, entry, allowed, changes = fixed_context()
    out = out_dir()
    doses = v2.template_doses(data, meta, ["m1", "e0", "p1"])
    load = lambda name: np.load(out / f"fwd_{name}.npz")  # noqa: E731
    fwd = {t: load(f"nominal_{t}")["traces"].astype(float) for t in ("m1", "e0", "p1")}
    fwd["dt"] = float(load("nominal_e0")["dt"])
    g, crb, direct = crb_and_derivative(fwd, doses, data, meta, entry, allowed)
    nt = g.shape[1]
    ends = v1.window_ends(direct, fwd["dt"], nt)
    masks_t = {w: np.arange(nt)[None, :] < ends[w][:, None] for w in WINDOWS}

    maps = v1.true_maps(data)
    linear = {}
    for n in maps:
        d = load(f"true_{n}")["traces"].astype(float) - fwd["e0"]
        linear[n] = {w: (np.sum(g * d * masks_t[w], 1) / np.sum(g * g * masks_t[w], 1)).tolist() for w in WINDOWS}

    c_nom = data["sound_speed"].astype(float)
    bragg_true = exp.bragg_rc(meta, v1.ANGLE, doses["e0"]["bragg_mm"])
    T, _ = v1.path_times(data, meta, bragg_true, allowed, c_nom)
    v1_doses = v2.template_doses(data, meta, v1.TEMPLATE_ORDER)
    baseline = {"crb": crb, "v1_ranges": [v1_doses[t]["bragg_mm"] - doses["e0"]["bragg_mm"] for t in v1.TEMPLATE_ORDER],
                "linear": linear,
                "index_s": {n: v1.s_index(data, meta, bragg_true, allowed, c_nom, maps[n][0]).tolist()
                            for n in v1.S_SCENARIOS},
                "index_R1_rss_s": np.sqrt(sum((v1.R1_SIGMA[k] * T[k]) ** 2 for k in v1.R1_SIGMA)).tolist()}
    path = out / "mismatch_v3.json"
    v2.analyse(data, meta, entry, allowed, out, baseline, path, "v3")
    result = json.loads(path.read_text())
    result["map_changes"] = changes
    result["linear_bias_mm"] = linear
    exp.write_json(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["forward", "analyse"])
    parser.add_argument("--patient", default=None)
    args = parser.parse_args()
    exp.select_patient(args.patient)
    {"forward": stage_forward, "analyse": stage_analyse}[args.stage]()
