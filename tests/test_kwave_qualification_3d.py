"""k-Wave 3D qualification gate (solver decision, 3D-readiness).

Small synthetic 48^3 domains only -- no patient data. Skips if the k-Wave binary/libs
are unavailable. Locks that the 2D physics transfers to 3D: matched Time Reversal
refocuses point / Gaussian / bone-slab sources, and power-law attenuation is applied in
3D (far-sensor amplitude decays). Reuses the N-D refocus_search_region.
"""
import numpy as np
import pytest

kwave = pytest.importorskip("kwave")
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
from kwave.reconstruction import TimeReversal
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.data import Vector

from src.recon.time_reversal import refocus_search_region
from src.forward.acoustic_interface import run_acoustic_forward

N, DX = 48, 1.5e-3
CTR = (24, 24, 24)
SO = dict(save_to_disk=True, pml_inside=True, smooth_p0=False)
EO = dict(is_gpu_simulation=False, num_threads=8)


def _kwave_ok():
    try:
        M = 40                                    # >= 2*PML so pml_inside=True fits
        kg = kWaveGrid(Vector([M, M, M]), Vector([DX, DX, DX])); kg.makeTime(1500.0)
        src = kSource(); p = np.zeros((M, M, M)); p[M//2, M//4, M//2] = 1.0; src.p0 = p
        sm = np.zeros((M, M, M)); sm[M//2, 3*M//4, M//2] = 1
        kspaceFirstOrder3D(kgrid=kg, source=src, sensor=kSensor(mask=sm),
                           medium=kWaveMedium(sound_speed=1500.0, density=1000.0),
                           simulation_options=SimulationOptions(**SO),
                           execution_options=SimulationExecutionOptions(**EO))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _kwave_ok(), reason="k-Wave 3D binary/libs unavailable")


def _shell(cx, n=200, radius=18):
    ga = np.pi * (3 - np.sqrt(5)); pts = []
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n; r = np.sqrt(max(1 - z * z, 0)); th = ga * i
        pts.append((cx + radius * np.cos(th) * r, cx + radius * np.sin(th) * r, cx + radius * z))
    return np.unique(np.clip(np.round(pts).astype(int), 2, N - 3), axis=0)


def _matched_tr_3d(c, rho, p0img, sidx):
    so = SimulationOptions(**SO); eo = SimulationExecutionOptions(**EO)
    mask = np.zeros((N, N, N)); mask[tuple(sidx.T)] = 1
    kg1 = kWaveGrid(Vector([N, N, N]), Vector([DX, DX, DX])); kg1.makeTime(float(np.max(c)))
    src = kSource(); src.p0 = p0img.copy()
    out = kspaceFirstOrder3D(kgrid=kg1, source=src, sensor=kSensor(mask=mask.copy()),
                             medium=kWaveMedium(sound_speed=c.copy(), density=rho.copy()),
                             simulation_options=so, execution_options=eo)
    rec = np.atleast_2d(np.asarray(out['p'])); n = int(mask.sum())
    rec = rec if rec.shape[0] == n else rec.T
    kg2 = kWaveGrid(Vector([N, N, N]), Vector([DX, DX, DX])); kg2.setTime(kg1.Nt, kg1.dt)
    st = kSensor(mask=mask.copy()); st.recorded_pressure = rec
    recon = np.asarray(TimeReversal(kg2, kWaveMedium(sound_speed=c.copy(), density=rho.copy()), st)(
        kspaceFirstOrder3D, so, eo))
    search = refocus_search_region((N, N, N), sidx, pml_size=6)
    est = np.unravel_index(int(np.argmax(np.where(search, np.abs(recon), -np.inf))), recon.shape)
    return np.array(est), search[est]


def test_3d_matched_tr_point_and_gaussian():
    sidx = _shell(24)
    yy, xx, zz = np.mgrid[0:N, 0:N, 0:N]
    c = np.full((N, N, N), 1500.0); rho = np.full((N, N, N), 1000.0)
    p0 = np.zeros((N, N, N)); p0[CTR] = 1.0
    est, inside = _matched_tr_3d(c, rho, p0, sidx)
    assert inside and np.linalg.norm(est - np.array(CTR)) <= 2.0, f"point 3D TR err {est}"
    g = np.exp(-((xx-CTR[0])**2+(yy-CTR[1])**2+(zz-CTR[2])**2)/(2*2.0**2))
    est, inside = _matched_tr_3d(c, rho, g, sidx)
    assert inside and np.linalg.norm(est - np.array(CTR)) <= 2.0, f"gaussian 3D TR err {est}"


def test_3d_matched_tr_through_bone_slab():
    sidx = _shell(24)
    yy, xx, zz = np.mgrid[0:N, 0:N, 0:N]
    c = np.full((N, N, N), 1500.0); rho = np.full((N, N, N), 1000.0)
    c[28:34] = 2410.5; rho[28:34] = 1900.0          # bone slab (Pichardo skull PROXY)
    g = np.exp(-((xx-CTR[0])**2+(yy-CTR[1])**2+(zz-CTR[2])**2)/(2*2.0**2))
    est, inside = _matched_tr_3d(c, rho, g, sidx)
    assert inside and np.linalg.norm(est - np.array(CTR)) <= 2.0, f"slab 3D TR err {est}"


def test_3d_attenuation_applies_via_interface():
    yy, xx, zz = np.mgrid[0:N, 0:N, 0:N]
    c = np.full((N, N, N), 1500.0); rho = np.full((N, N, N), 1000.0)
    p0 = np.exp(-((xx-10)**2+(yy-24)**2+(zz-24)**2)/(2*2.0**2))
    cols = np.arange(16, 40, 4)
    sens = np.stack([cols, np.full_like(cols, 24), np.full_like(cols, 24)], axis=1)
    L = run_acoustic_forward(p0, rho, c, sens, DX, solver="kwave")
    A = run_acoustic_forward(p0, rho, c, sens, DX, solver="kwave", attenuation=12.0, attenuation_power=1.5)
    assert A.grid["ndim"] == 3 and A.attenuation_convention != ""
    ampL = np.max(np.abs(L.traces), axis=1); ampA = np.max(np.abs(A.traces), axis=1)
    ratio = ampA / (ampL + 1e-30)
    assert ampA[-1] < ampL[-1]              # attenuation reduces far amplitude
    assert ratio[-1] < ratio[0]             # more decay at the far sensor
