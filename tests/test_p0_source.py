import numpy as np
from src.source.p0_thermoacoustic import make_p0_field

def test_p0_field_properties():
    p0, meta = make_p0_field()
    # 1. Correct shape from sim.yaml grid
    assert p0.shape == (meta["nx"], meta["nz"])
    # 2. Peak of p0 lies on the beam axis at ~the Bragg range
    peak_ix, peak_iz = np.unravel_index(np.argmax(p0), p0.shape)
    assert abs(peak_ix * meta["dx"] - meta["entry_x"]) < 0.001
    assert abs(peak_iz * meta["dx"] - meta["R0"]) < 0.002
    # 3. p0 = Gamma*rho*D scaling is applied (peak equals Gamma*rho, since D peak=1)
    assert np.isclose(p0.max(), meta["gamma"] * meta["rho"], rtol=1e-6)
    # 4. Non-negative
    assert (p0 >= 0).all()
