"""jWave attenuation / air capability spike (Phase 3 -- solver capability).

Characterizes -- and LOCKS -- what the jWave time-domain solver we use for the forward
and time-reversal can and cannot do, with clearly synthetic values only. If any of these
assertions fails after a jWave upgrade, the solver's capabilities changed and the forward
model must be revisited.

Findings:
  1. simulate_wave_propagation (time domain) does NOT apply medium.attenuation -- the
     symplectic update is lossless. Attenuation (scalar OR spatially-varying field) is
     accepted but silently ignored. => bone/lung/chest-wall ATTENUATION is not modellable
     in the current time-domain forward without a solver change.
  2. Attenuation unit convention (for the frequency-domain path) is the k-Wave power law:
     alpha0 in dB/(MHz^y cm) -> Np/((rad/s)^y m) via conversion.db2neper.
  3. Physical air (c~353 m/s, rho~1.14 kg/m^3) embedded in tissue is numerically STABLE
     (finite) in the pseudospectral time-domain solver at our scale.
  4. Air's low sound speed does NOT shrink the timestep (dt is set by the MAX sound speed).
"""
import numpy as np
import jax.numpy as jnp
import pytest
from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis, Sensors
from jwave.acoustics import simulate_wave_propagation
from jwave.acoustics.conversion import db2neper

N, DX, PML = 80, 1.0e-3, 12


def _domain():
    return Domain((N, N), (DX, DX))


def _point_p0(dom):
    a = np.zeros((N, N)); a[40, 40] = 1.0
    return FourierSeries(jnp.asarray(a[..., None]), dom)


def _run(attenuation):
    dom = _domain()
    med = Medium(domain=dom, sound_speed=1500.0, density=1000.0,
                 attenuation=attenuation, pml_size=PML)
    ta = TimeAxis.from_medium(med, cfl=0.3, t_end=6e-5)
    sens = Sensors(positions=(jnp.array([40]), jnp.array([70])))
    d = np.squeeze(np.asarray(simulate_wave_propagation(med, ta, p0=_point_p0(dom), sensors=sens)), -1)
    return d


def test_time_domain_solver_ignores_medium_attenuation():
    """Scalar and spatially-varying attenuation are both silently ignored: the recorded
    traces are identical to the lossless (attenuation=0) run."""
    base = _run(0.0)
    huge_scalar = _run(1.0e4)
    dom = _domain()
    huge_field = _run(FourierSeries(jnp.full((N, N, 1), 1.0e4), dom))
    assert np.allclose(base, huge_scalar), "attenuation scalar unexpectedly changed the field"
    assert np.allclose(base, huge_field), "attenuation field unexpectedly changed the field"


def test_attenuation_unit_convention_is_kwave_db2neper():
    """Documents the k-Wave convention: input alpha0 in dB/(MHz^y cm), output Np in the
    angular-frequency power law. This is the convention any FUTURE attenuation wiring must
    honour (it is NOT plain Np/m)."""
    a, y = 0.75, 1.5
    expected = 100 * a * ((1e-6 / (2 * np.pi)) ** y) / (20 * np.log10(np.exp(1)))
    assert float(db2neper(a, y)) == pytest.approx(expected, rel=1e-9)
    assert float(db2neper(a, y)) > 0


def test_physical_air_region_is_numerically_stable():
    """A physical-air block (c=353 m/s, rho=1.14 kg/m^3) embedded in water stays finite
    (no NaN/blow-up) in the pseudospectral time-domain solver."""
    dom = _domain()
    c = np.full((N, N), 1500.0); rho = np.full((N, N), 1000.0)
    c[36:52, 46:64] = 353.0; rho[36:52, 46:64] = 1.14           # physical air @37C
    med = Medium(domain=dom,
                 sound_speed=FourierSeries(jnp.asarray(c[..., None]), dom),
                 density=FourierSeries(jnp.asarray(rho[..., None]), dom), pml_size=PML)
    ta = TimeAxis.from_medium(med, cfl=0.3, t_end=8e-5)
    fld = np.squeeze(np.asarray(
        simulate_wave_propagation(med, ta, p0=_point_p0(dom), sensors=None).on_grid), -1)
    assert np.isfinite(fld).all()


def test_timestep_is_set_by_max_soundspeed_not_air():
    """dt is inversely proportional to the MAX sound speed: adding a slow air region does
    not shrink dt, while a fast bone region does. So physical air does not force an
    impractical timestep; bone does."""
    dom = _domain()
    def dt_for(cmax_field):
        med = Medium(domain=dom, sound_speed=cmax_field, density=1000.0, pml_size=PML)
        ta = TimeAxis.from_medium(med, cfl=0.3, t_end=6e-5)
        return float(ta.dt)
    water = np.full((N, N), 1500.0)
    water_plus_air = water.copy(); water_plus_air[36:52, 46:64] = 353.0
    water_plus_bone = water.copy(); water_plus_bone[36:52, 46:64] = 3300.0
    ff = lambda a: FourierSeries(jnp.asarray(a[..., None]), dom)
    dt_water = dt_for(ff(water))
    assert dt_for(ff(water_plus_air)) == pytest.approx(dt_water)     # air: no change
    assert dt_for(ff(water_plus_bone)) < dt_water                    # bone: smaller dt
