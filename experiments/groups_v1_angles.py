"""Report-only: for group patients skipped because the 0-deg beam crosses the couch, which beam angles avoid the couch
and how many detectors pass the rules at each. No TOPAS: the Bragg point is taken at the target (bragg_mm = 0),
the same approximation as the pre-launch check; the entrance exclusion uses each angle's own entry point.
Output: docs/sos_beamangle/groups_v1/skipped_angles.json (read by experiments/groups_v1_report.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402

SKIPPED = ["RIDER-3023568408", "RIDER-2669524182"]


def main():
    out = {}
    for subject in SKIPPED:
        exp.select_patient(subject)
        data, meta = exp.load_context()
        lung_rule = exp.PATIENT.get("lung_path_rule", True)
        rows = []
        for plan in meta["beam_plans"]:
            a = plan["angle_deg"]
            row = {"angle_deg": a, "crosses_couch": plan["crosses_couch"], "energy_wepl_mev": plan["energy_wepl_mev"],
                   "path_length_mm": plan["path_length_mm"], "frac_path_lung": plan["frac_path_lung_wepl_ray"]}
            if not plan["crosses_couch"]:
                ok, far = exp.admissible(data, meta, a, 0.0, exp.CONFIG["candidates"]["entrance_exclusion_mm"])
                row.update(n_lung_free=int(ok.sum()), n_far=int(far.sum()),
                           n_detectors=int(((ok & far) if lung_rule else far).sum()))
            rows.append(row)
        out[subject] = {"group": exp.PATIENT["group"], "lung_path_rule": lung_rule, "slice_k": meta["slice_k"],
                        "exp_a_angle_deg": meta["exp_a_angle_deg"], "angles": rows}
    path = REPO / "docs/sos_beamangle/groups_v1/skipped_angles.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(path)


if __name__ == "__main__":
    main()
