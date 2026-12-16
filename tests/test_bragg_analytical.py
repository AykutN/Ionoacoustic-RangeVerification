import numpy as np
from src.dose.bragg_analytical import bragg_depth_dose

R0 = 0.025

def _curve():
    z = np.linspace(0.0, 0.035, 3501)  # 10 micron steps
    return z, bragg_depth_dose(z, R0)

def test_finite_and_nonneg():
    _, d = _curve()
    assert np.isfinite(d).all()
    assert (d >= 0).all()

def test_peak_localized_just_proximal_to_R0():
    z, d = _curve()
    peak_z = z[int(np.argmax(d))]
    # localized straggled Bragg peak: within 1 mm, on the proximal side of R0
    assert 0.0 < (R0 - peak_z) <= 0.001

def test_not_flat_top_or_step():
    z, d = _curve()
    pk = int(np.argmax(d)); peak = d[pk]
    i_dist = int(np.argmin(np.abs(z - (z[pk] + 0.001))))   # 1 mm distal of peak
    assert d[i_dist] < 0.5 * peak                          # spike, not flat top
    i_prox = int(np.argmin(np.abs(z - (z[pk] - 0.003))))   # 3 mm proximal of peak
    assert d[i_prox] < 0.7 * peak

def test_sharp_distal_falloff():
    z, d = _curve()
    peak = d.max()
    past = z > (R0 + 0.003)
    assert d[past].max() < 0.05 * peak

def test_entrance_below_peak():
    z, d = _curve()
    peak = d.max()
    i2 = int(np.argmin(np.abs(z - 0.002)))
    assert d[i2] < 0.6 * peak
