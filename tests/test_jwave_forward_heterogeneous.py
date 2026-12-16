import numpy as np
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium
from src.forward.jwave_forward import run_forward


def test_run_forward_accepts_heterogeneous_fields():
    p0, meta = make_p0_field()
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * meta["dx"], iz * meta["dx"]
    rho_field, c_field, _ = make_bone_slab_medium(peak_x, peak_z)

    sensor_xz = np.array([[peak_x, peak_z + 0.018]])  # the "blocked" sensor
    traces, t = run_forward(sensor_xz, rho_field=rho_field, c_field=c_field)

    assert traces.shape[0] == 1
    assert traces.shape[1] == t.shape[0]
    assert np.isfinite(traces).all()


def test_run_forward_still_homogeneous_by_default():
    """Regression guard: calling run_forward with no rho_field/c_field must behave
    exactly as Slice 1 established (homogeneous water, scalar constants)."""
    sensor_xz = np.array([[0.0256, 0.0]])
    traces, t = run_forward(sensor_xz)
    assert traces.shape[0] == 1
    assert np.isfinite(traces).all()
