"""k-Wave acoustic-physics qualification benchmarks (solver decision gate).

Small synthetic 2D domains only -- no patient data. Skips entirely if the k-Wave binary
or its runtime libs (fftw/hdf5/libomp/zlib) are unavailable, so CI without k-Wave stays
green. Where k-Wave runs, these lock the physics that qualifies it as forward truth:

  A  homogeneous lossless jWave<->kWave equivalence (arrival + waveform),
  B  homogeneous power-law attenuation decay law + unit convention,
  C  soft-tissue / physical-air near-total reflection (requires small CFL),
  D  water / bone-slab reflection + arrival advance,
  TR matched time-reversal refocus (point + Gaussian).
"""
import numpy as np
import pytest
import jax.numpy as jnp

kwave = pytest.importorskip("kwave")
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
from kwave.reconstruction import TimeReversal
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.data import Vector

from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis, Sensors
from jwave.acoustics import simulate_wave_propagation
from src.recon.time_reversal import refocus_search_region

_SO = dict(save_to_disk=True, pml_inside=False, smooth_p0=False)
_EO = dict(is_gpu_simulation=False, num_threads=4)


def _kwave_available():
    try:
        N, dx = 40, 1e-3
        kg = kWaveGrid(Vector([N, N]), Vector([dx, dx])); kg.makeTime(1500.0)
        med = kWaveMedium(sound_speed=1500.0, density=1000.0)
        src = kSource(); p0 = np.zeros((N, N)); p0[20, 15] = 1.0; src.p0 = p0
        sm = np.zeros((N, N)); sm[20, 28] = 1
        kspaceFirstOrder2D(kgrid=kg, source=src, sensor=kSensor(mask=sm), medium=med,
                           simulation_options=SimulationOptions(**_SO),
                           execution_options=SimulationExecutionOptions(**_EO))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _kwave_available(),
                                reason="k-Wave binary / runtime libs unavailable on this platform")


def _kwave(N, dx, c, rho, *, p0, sensor_mask, alpha_coeff=None, alpha_power=None,
           Nt=None, dt=None, smooth_medium=False):
    kg = kWaveGrid(Vector([N, N]), Vector([dx, dx]))
    kg.setTime(Nt, dt) if Nt else kg.makeTime(float(np.max(c)))
    if alpha_coeff is None:
        alpha_power = None
    med = kWaveMedium(sound_speed=c, density=rho, alpha_coeff=alpha_coeff, alpha_power=alpha_power)
    src = kSource(); src.p0 = p0
    so = SimulationOptions(**{**_SO, "smooth_c0": smooth_medium, "smooth_rho0": smooth_medium})
    out = kspaceFirstOrder2D(kgrid=kg, source=src, sensor=kSensor(mask=sensor_mask.copy()),
                             medium=med, simulation_options=so,
                             execution_options=SimulationExecutionOptions(**_EO))
    p = np.atleast_2d(np.asarray(out['p'] if isinstance(out, dict) else out))
    n = int(sensor_mask.sum())
    return (p if p.shape[0] == n else p.T), float(kg.dt)


def _jwave(N, dx, c, rho, p0img, si, sj):
    dom = Domain((N, N), (dx, dx))
    med = Medium(domain=dom, sound_speed=float(c), density=float(rho), pml_size=16)
    ta = TimeAxis.from_medium(med, cfl=0.3, t_end=1.3 * N * dx / float(c))
    p0f = FourierSeries(jnp.asarray(p0img[..., None]), dom)
    raw = np.squeeze(np.asarray(simulate_wave_propagation(
        med, ta, p0=p0f, sensors=Sensors(positions=(jnp.array([si]), jnp.array([sj]))))), -1)
    return np.atleast_1d(raw).ravel(), float(ta.dt)


def test_A_lossless_equivalence():
    N, dx, c = 128, 1e-3, 1500.0
    yy, xx = np.mgrid[0:N, 0:N]
    p0 = np.exp(-((xx - 40) ** 2 + (yy - 64) ** 2) / (2 * 3.0 ** 2))
    sm = np.zeros((N, N)); sm[64, 92] = 1
    trk, dtk = _kwave(N, dx, c * np.ones((N, N)), 1000.0 * np.ones((N, N)), p0=p0, sensor_mask=sm)
    trk = trk.ravel()
    trj, dtj = _jwave(N, dx, c, 1000.0, p0, 64, 92)
    tc = np.linspace(0, min(len(trj) * dtj, len(trk) * dtk), 1000)
    aj = np.interp(tc, np.arange(len(trj)) * dtj, trj); ak = np.interp(tc, np.arange(len(trk)) * dtk, trk)
    aj /= np.max(np.abs(aj)) + 1e-30; ak /= np.max(np.abs(ak)) + 1e-30
    if np.dot(aj, ak) < 0:
        ak = -ak
    corr = float(np.corrcoef(aj, ak)[0, 1])
    arr_j = np.argmax(np.abs(trj)) * dtj; arr_k = np.argmax(np.abs(trk)) * dtk
    cells = abs(arr_j - arr_k) * c / dx
    assert cells <= 1.0, f"arrival diff {cells:.2f} cells"
    assert corr > 0.98, f"waveform corr {corr:.3f}"


def test_B_attenuation_law_and_units():
    N, dx, c, y, a0 = 200, 5e-4, 1500.0, 1.5, 8.0     # a0 in dB/(MHz^y cm)
    yy, xx = np.mgrid[0:N, 0:N]
    p0 = np.exp(-((xx - 30) ** 2 + (yy - N // 2) ** 2) / (2 * 3.0 ** 2))
    cols = np.arange(60, 168, 12); sm = np.zeros((N, N)); sm[N // 2, cols] = 1
    r = (cols - 30) * dx
    Pl, dt = _kwave(N, dx, c * np.ones((N, N)), 1000.0 * np.ones((N, N)), p0=p0, sensor_mask=sm)
    Pa, _ = _kwave(N, dx, c * np.ones((N, N)), 1000.0 * np.ones((N, N)), p0=p0, sensor_mask=sm,
                   alpha_coeff=a0, alpha_power=y)
    freqs = np.fft.rfftfreq(Pl.shape[1], dt)
    k = int(np.argmin(np.abs(freqs - 0.25e6)))
    ratio = np.abs(np.fft.rfft(Pa, axis=1))[:, k] / (np.abs(np.fft.rfft(Pl, axis=1))[:, k] + 1e-30)
    a_fit = -np.polyfit(r, np.log(ratio), 1)[0]
    a_exp = a0 * (0.25 ** y) * 100.0 / 8.686            # dB/(MHz^y cm) -> Np/m at 0.25 MHz
    assert abs(a_fit - a_exp) / a_exp < 0.15, f"alpha fit {a_fit:.1f} vs {a_exp:.1f} Np/m"


def test_C_tissue_air_near_total_reflection():
    """Physical air reflection is near-total but only stable at small CFL (~0.05)."""
    N, dx = 260, 2.5e-4
    c_t, rho_t, c_a, rho_a = 1540.0, 1000.0, 353.0, 1.14
    x0, x_i, x_s = 40, 150, 105
    Z1, Z2 = rho_t * c_t, rho_a * c_a
    Rp_an = abs((Z2 - Z1) / (Z2 + Z1))
    dt = 0.05 * dx / c_t; Nt = int(3200 * 0.3 / 0.05)
    yy, xx = np.mgrid[0:N, 0:N]; p0 = np.exp(-((xx - x0) / 2.0) ** 2)
    ch = np.full((N, N), c_t); rh = np.full((N, N), rho_t)
    sm = np.zeros((N, N)); sm[N // 2, x_s] = 1
    ref, _ = _kwave(N, dx, ch, rh, p0=p0, sensor_mask=sm, Nt=Nt, dt=dt)
    ci = ch.copy(); ri = rh.copy(); ci[:, x_i:] = c_a; ri[:, x_i:] = rho_a
    itf, _ = _kwave(N, dx, ci, ri, p0=p0, sensor_mask=sm, Nt=Nt, dt=dt)
    assert np.isfinite(itf).all(), "physical-air interface unstable (NaN) at CFL 0.05"
    Rp = np.max(np.abs(itf[0] - ref[0])) / np.max(np.abs(ref[0]))
    assert Rp > 0.9, f"tissue-air reflection {Rp:.3f} not near-total (analytic {Rp_an:.4f})"


def test_D_bone_slab_reflection_and_arrival():
    N, dx = 300, 2.5e-4
    c_w, rho_w, c_b, rho_b = 1500.0, 1000.0, 2410.5, 1900.0   # Pichardo skull PROXY
    x0, x_s, x_t, s0, s1 = 40, 90, 250, 130, 170
    Z1, Z2 = rho_w * c_w, rho_b * c_b
    Rp_an = abs((Z2 - Z1) / (Z2 + Z1))
    dt = 0.3 * dx / c_b; Nt = 2600
    yy, xx = np.mgrid[0:N, 0:N]; p0 = np.exp(-((xx - x0) / 2.0) ** 2)
    sm = np.zeros((N, N)); sm[N // 2, x_s] = 1; sm[N // 2, x_t] = 1
    ch = np.full((N, N), c_w); rh = np.full((N, N), rho_w)
    ref, _ = _kwave(N, dx, ch, rh, p0=p0, sensor_mask=sm, Nt=Nt, dt=dt)
    c = ch.copy(); rho = rh.copy(); c[:, s0:s1] = c_b; rho[:, s0:s1] = rho_b
    slab, _ = _kwave(N, dx, c, rho, p0=p0, sensor_mask=sm, Nt=Nt, dt=dt)
    inc = ref[0]
    Rp = np.max(np.abs(slab[0] - inc)) / np.max(np.abs(inc))
    adv = (np.argmax(np.abs(ref[1])) - np.argmax(np.abs(slab[1]))) * dt   # bone faster -> >0
    assert abs(Rp - Rp_an) / Rp_an < 0.15, f"bone R_p {Rp:.3f} vs {Rp_an:.3f}"
    assert adv > 0, "transmitted pulse should arrive earlier through faster bone"


def test_TR_matched_refocus():
    N, dx, pml = 160, 1e-3, 20
    cx, cz, rr = 80, 80, 48
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    sm = np.zeros((N, N))
    for ang in a:
        sm[int(round(cx + rr * np.cos(ang))), int(round(cz + rr * np.sin(ang)))] = 1
    so = SimulationOptions(save_to_disk=True, pml_inside=True, smooth_p0=False)
    eo = SimulationExecutionOptions(**_EO)

    def matched_tr(p0img):
        c = np.full((N, N), 1500.0); rho = np.full((N, N), 1000.0)
        kg1 = kWaveGrid(Vector([N, N]), Vector([dx, dx])); kg1.makeTime(1500.0)
        src = kSource(); src.p0 = p0img.copy()
        out = kspaceFirstOrder2D(kgrid=kg1, source=src, sensor=kSensor(mask=sm.copy()),
                                 medium=kWaveMedium(sound_speed=c.copy(), density=rho.copy()),
                                 simulation_options=so, execution_options=eo)
        rec = np.atleast_2d(np.asarray(out['p'])); n = int(sm.sum())
        rec = rec if rec.shape[0] == n else rec.T
        kg2 = kWaveGrid(Vector([N, N]), Vector([dx, dx])); kg2.setTime(kg1.Nt, kg1.dt)
        st = kSensor(mask=sm.copy()); st.recorded_pressure = rec
        recon = np.asarray(TimeReversal(kg2, kWaveMedium(sound_speed=c.copy(), density=rho.copy()), st)(
            kspaceFirstOrder2D, so, eo))
        search = refocus_search_region((N, N), np.argwhere(sm > 0), pml_size=6)
        rr_, cc_ = np.unravel_index(int(np.argmax(np.where(search, np.abs(recon), -np.inf))), recon.shape)
        return np.hypot(rr_ - cx, cc_ - cz)

    p0 = np.zeros((N, N)); p0[cx, cz] = 1.0
    assert matched_tr(p0) <= 1.0, "point-source TR refocus > 1 cell"
    yy, xx = np.mgrid[0:N, 0:N]
    g = np.exp(-((xx - cz) ** 2 + (yy - cx) ** 2) / (2 * 2.0 ** 2))
    assert matched_tr(g) <= 2.0, "Gaussian TR refocus > 2 cells"
