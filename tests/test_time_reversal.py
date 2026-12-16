import numpy as np
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium
from src.forward.jwave_forward import run_forward
from src.recon.time_reversal import run_time_reversal


def _source_peak_xz():
    p0, meta = make_p0_field()
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    return ix * meta["dx"], iz * meta["dx"], meta["dx"]


def _sensor_ring(peak_x, peak_z, radius=0.018, n=8):
    """A ring of sensors around the source, all inside the usable interior."""
    angles = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.stack([peak_x + radius * np.cos(angles), peak_z + radius * np.sin(angles)], axis=1)


def test_tr_refocuses_in_homogeneous_water():
    peak_x, peak_z, dx = _source_peak_xz()
    sensors = _sensor_ring(peak_x, peak_z)

    traces, t = run_forward(sensors)
    result = run_time_reversal(traces, t, sensors)

    # Matched homogeneous medium: the back-propagated field must refocus on the true
    # source to within a few grid cells (dx = 0.2 mm).
    assert result["recon_error_m"] < 2e-3
    assert result["field"].ndim == 3  # (nt, nx, nz)
    assert np.isfinite(result["refocus_env"]).all()


def test_tr_refocuses_in_matched_bone_slab():
    peak_x, peak_z, dx = _source_peak_xz()
    rho_field, c_field, _ = make_bone_slab_medium(peak_x, peak_z)
    sensors = _sensor_ring(peak_x, peak_z)

    # True forward through the bone slab; reconstruct through the SAME (matched) map.
    traces, t = run_forward(sensors, rho_field=rho_field, c_field=c_field)
    result = run_time_reversal(traces, t, sensors,
                               assumed_rho_field=rho_field, assumed_c_field=c_field)

    # When the assumed map equals the true map, TR still refocuses accurately even
    # through bone -- the known-map case. (The mismatched-map study is Section 1d.)
    assert result["recon_error_m"] < 2e-3


def test_tr_accepts_distinct_assumed_medium():
    """Architecture hook for Section 1d: the assumed back-propagation medium is a
    separate argument from the true forward medium. Here the true forward passes
    through bone but we reconstruct assuming homogeneous water -- the mechanism must
    run and return a well-formed field. NO accuracy assertion: mismatched-map physics
    is deliberately deferred to Section 1d."""
    peak_x, peak_z, dx = _source_peak_xz()
    rho_field, c_field, _ = make_bone_slab_medium(peak_x, peak_z)
    sensors = _sensor_ring(peak_x, peak_z)

    traces, t = run_forward(sensors, rho_field=rho_field, c_field=c_field)
    result = run_time_reversal(traces, t, sensors)  # assumed = homogeneous water != true

    assert result["field"].shape[1:] == (make_p0_field()[0].shape)
    assert np.isfinite(result["est_xz"]).all()
    assert result["recon_error_m"] >= 0.0
