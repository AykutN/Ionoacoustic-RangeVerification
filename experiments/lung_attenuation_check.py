"""Lung attenuation check, stability stage (the stage that gates the reruns).

Lung voxels (label LUNG_PARENCHYMA in the v3 fixed map) get one alpha_coeff so that the power law
(global y from the map) gives a) 40 or b) 400 dB/cm at 100 kHz: alpha0 = A / 0.1**y dB/(MHz^y cm).
Nothing else changes. Three checks with the production solver path (run_kwave_forward_2d -> C++ binary):
  1. k-Wave's own stability estimate (kwave.utils.checks.check_stability) vs the production dt, per patient
  2. the E0 nominal forward of RIDER-1344011628 at the production dt with a) and b), compared with the
     stored v3 forward (mismatch_v3/fwd_nominal_e0.npz)
  3. a homogeneous lung block (c 593.5 m/s, rho 222 kg/m3, production dx, c_ref 3400 m/s): attenuation and
     phase speed at 100 kHz between sensors 10.2 and 20.4 mm from a Gaussian p0, at the production CFL and
     at a CFL below k-Wave's estimate
Note: the C++ path writes only alpha_coeff and alpha_power (save_to_disk_func), so absorption always comes
with its Kramers-Kronig dispersion term; alpha_mode = 'no_dispersion' is not available on this path.
Output: docs/sos_beamangle/lung_attenuation/stability.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import sos_beamangle_2d as exp  # noqa: E402
import sos_mismatch_2d_v2 as v2  # noqa: E402
import sos_mismatch_2d_v3 as v3  # noqa: E402
from src.maps.rider_acoustic import LUNG_PARENCHYMA  # noqa: E402
from src.pipeline.rider_uncertainty import run_kwave_forward_2d  # noqa: E402
from src.source.temporal_pulse import apply_temporal_pulse  # noqa: E402

LEVELS_DB_CM_100K = {"a": 40.0, "b": 400.0}
OUT = REPO / "docs/sos_beamangle/lung_attenuation/stability.json"
PATIENTS = {"RIDER-1344011628": ["a", "b"], "RIDER-8509201188": ["a"]}


def lung_alpha0(db_cm_100k, y):
    return db_cm_100k / 0.1 ** y


def with_lung_alpha(data, level, y):
    alpha = data["alpha"].astype(np.float32).copy()
    lung = data["labels"] == LUNG_PARENCHYMA
    alpha[lung] = lung_alpha0(LEVELS_DB_CM_100K[level], y)
    return dict(data, alpha=alpha), lung


def kwave_limits(subject):
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.utils.checks import check_stability
    exp.select_patient(subject)
    data, meta, _, _, _ = v3.fixed_context()
    y, f = meta["alpha_power"], exp.CONFIG["forward"]
    grid = kWaveGrid(Vector(list(data["alpha"].shape)), Vector([meta["dx_mm"] * 1e-3] * 2))
    grid.makeTime(f["c_reference_m_s"], f["cfl"], exp.t_end(data, meta))
    lung = data["labels"] == LUNG_PARENCHYMA
    row = {"dt_production_s": float(grid.dt), "alpha_power": y, "n_lung_voxels": int(lung.sum()),
           "original_lung_alpha0": [float(data["alpha"][lung].min()), float(data["alpha"][lung].max())],
           "original_lung_db_cm_100k": [float(data["alpha"][lung].min() * 0.1 ** y),
                                        float(data["alpha"][lung].max() * 0.1 ** y)],
           "dt_limit_s": {}}
    for level in ["original"] + PATIENTS[subject]:
        d = data if level == "original" else with_lung_alpha(data, level, y)[0]
        medium = kWaveMedium(sound_speed=d["sound_speed"].astype(float), density=d["density"].astype(float),
                             alpha_coeff=d["alpha"].astype(float), alpha_power=y)
        row["dt_limit_s"][level] = float(check_stability(grid, medium))
    return row


def patient_forward(subject):
    exp.select_patient(subject)
    data, meta, _, allowed, _ = v3.fixed_context()
    y, tend = meta["alpha_power"], exp.t_end(data, meta)
    p0 = v2.template_doses(data, meta, ["e0"])["e0"]["p0"]
    stored = np.load(exp.ROOT / "mismatch_v3" / "fwd_nominal_e0.npz")
    peak_orig = np.abs(stored["traces"].astype(float)).max(1)
    rows = {}
    for level in PATIENTS[subject]:
        d, _ = with_lung_alpha(data, level, y)
        try:
            r = exp.forward(p0, d["sound_speed"].astype(float), d, meta, tend)
        except FloatingPointError as e:
            rows[level] = {"finite": False, "error": str(e)}
            continue
        pulsed = apply_temporal_pulse(r.traces[allowed].astype(float), r.dt, exp.CONFIG["crb"]["pulse_fwhm_s"])
        ratio = np.abs(pulsed).max(1) / peak_orig
        rows[level] = {"finite": True, "dt_s": r.dt, "n_detectors": int(len(ratio)),
                       "peak_ratio_percentiles_0_5_25_50_75_95_100": np.percentile(ratio, [0, 5, 25, 50, 75, 95, 100]).tolist(),
                       "n_peak_up_more_than_1pct": int((ratio > 1.01).sum()),
                       "n_peak_down_more_than_1pct": int((ratio < 0.99).sum())}
    return rows


def homogeneous_lung():
    y, dx, c, rho = 1.45, 0.000851562, 593.5, 222.0
    nx, ny, si, sj = 160, 96, 60, 48
    sens = np.array([[si + d, sj] for d in (12, 24)])
    ii, jj = np.mgrid[:nx, :ny]
    p0 = np.exp(-(((ii - si) ** 2 + (jj - sj) ** 2) * dx ** 2) / (2 * 0.0015 ** 2))
    cmap = np.full((nx, ny), c)
    cmap[0, 0] = 3400.0  # inside the PML; makes k-Wave's reference speed equal the patient maps'
    rmap = np.full((nx, ny), rho)
    cases = [("none", 0.0, 0.15), ("original_max", 41.69227, 0.15),
             ("a", lung_alpha0(40.0, y), 0.15), ("b", lung_alpha0(400.0, y), 0.15),
             ("a", lung_alpha0(40.0, y), 0.08), ("b", lung_alpha0(400.0, y), 0.008)]
    out, ref = [], None
    for name, a0, cfl in cases:
        row = {"case": name, "alpha0": a0, "cfl": cfl}
        try:
            r = run_kwave_forward_2d(cmap, rmap, p0, sens, dx, pml=20, cfl=cfl, t_end_s=80e-6, c_reference=3400.0,
                                     threads=4, attenuation=(np.full((nx, ny), a0) if a0 else None),
                                     attenuation_power=(y if a0 else None))
        except FloatingPointError as e:
            out.append({**row, "finite": False, "error": str(e)})
            continue
        tr = r.traces.astype(float)
        f = np.fft.rfftfreq(tr.shape[1], r.dt)
        k = int(np.argmin(abs(f - 1e5)))
        s = np.fft.rfft(tr, axis=1)[:, k]
        row.update(finite=True, dt_s=r.dt, f_bin_hz=float(f[k]), amp=np.abs(s).tolist(), phase=np.angle(s).tolist(),
                   peak_pa=np.abs(tr).max(1).tolist())
        if name == "none":
            ref = row
        else:
            d_m = 12 * dx
            row["atten_db_cm_100k"] = float(20 * np.log10((row["amp"][0] / row["amp"][1]) /
                                                         (ref["amp"][0] / ref["amp"][1])) / (d_m * 100))
            dphi = (row["phase"][0] - row["phase"][1]) - (ref["phase"][0] - ref["phase"][1])
            dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
            row["phase_speed_100k_m_s"] = float(1 / (1 / c + dphi / (2 * np.pi * row["f_bin_hz"] * d_m)))
        out.append(row)
    tan = float(np.tan(np.pi * y / 2))
    predicted = {lvl: 1 / (1 / c + (db / 8.685889638 * 100) * tan / (2 * np.pi * 1e5))
                 for lvl, db in [("original_max", 41.69227 * 0.1 ** y), ("a", 40.0), ("b", 400.0)]}
    return {"setup": {"c_m_s": c, "rho": rho, "dx_m": dx, "alpha_power": y, "sensor_spacing_mm": 12 * dx * 1e3,
                      "tan_pi_y_over_2": tan},
            "first_order_phase_speed_100k_m_s": predicted, "runs": out}


def homogeneous_lung_python_backend():
    """Same block, k-Wave python backend (the only path that honours alpha_mode='no_dispersion'),
    production CFL; the dispersive original case is the cross-check against the C++ run above."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    from kwave.options.simulation_options import SimulationOptions
    y, dx, c, rho = 1.45, 0.000851562, 593.5, 222.0
    nx, ny, si, sj = 160, 96, 60, 48
    ii, jj = np.mgrid[:nx, :ny]
    p0 = np.exp(-(((ii - si) ** 2 + (jj - sj) ** 2) * dx ** 2) / (2 * 0.0015 ** 2))
    cmap = np.full((nx, ny), c)
    cmap[0, 0] = 3400.0
    mask = np.zeros((nx, ny))
    mask[si + 12, sj] = mask[si + 24, sj] = 1.0
    cases = [("none", 0.0, None), ("original_max", 41.69227, None),
             ("a", lung_alpha0(40.0, y), "no_dispersion"), ("b", lung_alpha0(400.0, y), "no_dispersion")]
    out, ref = [], None
    for name, a0, mode in cases:
        grid = kWaveGrid(Vector([nx, ny]), Vector([dx, dx]))
        grid.makeTime(3400.0, 0.15, 80e-6)
        medium = kWaveMedium(sound_speed=cmap.copy(), density=np.full((nx, ny), rho),
                             alpha_coeff=(np.full((nx, ny), a0) if a0 else None), alpha_power=(y if a0 else None),
                             alpha_mode=mode)
        source = kSource()
        source.p0 = p0.copy()
        res = kspaceFirstOrder2D(kgrid=grid, source=source, sensor=kSensor(mask=mask.copy()), medium=medium,
                                 simulation_options=SimulationOptions(pml_inside=True, smooth_p0=False, pml_size=Vector([20, 20])),
                                 execution_options=SimulationExecutionOptions(backend="python"))
        tr = np.atleast_2d(np.asarray(res["p"], dtype=float))
        tr = tr if tr.shape[0] == 2 else tr.T
        row = {"case": name, "alpha0": a0, "alpha_mode": mode, "cfl": 0.15, "finite": bool(np.isfinite(tr).all()),
               "dt_s": float(grid.dt)}
        if row["finite"]:
            f = np.fft.rfftfreq(tr.shape[1], grid.dt)
            k = int(np.argmin(abs(f - 1e5)))
            s = np.fft.rfft(tr, axis=1)[:, k]
            row.update(f_bin_hz=float(f[k]), amp=np.abs(s).tolist(), phase=np.angle(s).tolist(),
                       peak_pa=np.abs(tr).max(1).tolist(),
                       max_abs_last_10pct=float(np.abs(tr[:, -tr.shape[1] // 10:]).max()))
            if name == "none":
                ref = row
            else:
                d_m = 12 * dx
                row["atten_db_cm_100k"] = float(20 * np.log10((row["amp"][0] / row["amp"][1]) /
                                                             (ref["amp"][0] / ref["amp"][1])) / (d_m * 100))
                dphi = (row["phase"][0] - row["phase"][1]) - (ref["phase"][0] - ref["phase"][1])
                dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
                row["phase_speed_100k_m_s"] = float(1 / (1 / c + dphi / (2 * np.pi * row["f_bin_hz"] * d_m)))
        out.append(row)
    return out


def main(stage):
    os.environ["DYLD_LIBRARY_PATH"] = str(exp.HDF5_SHIM)
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    if stage in ("all", "cpp"):
        result.update({"levels_db_cm_100k": LEVELS_DB_CM_100K,
                       "kwave_stability_estimate": {s: kwave_limits(s) for s in PATIENTS},
                       "patient_forward_e0": {"RIDER-1344011628": patient_forward("RIDER-1344011628")},
                       "homogeneous_lung": homogeneous_lung()})
    if stage in ("all", "python"):
        result["homogeneous_lung_python_backend"] = homogeneous_lung_python_backend()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    print(OUT)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
