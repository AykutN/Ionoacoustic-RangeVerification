import numpy as np
from src.source.p0_thermoacoustic import make_p0_field
from src.maps.material_regions import make_bone_slab_medium


def test_bone_slab_medium_shape_and_values():
    p0, meta = make_p0_field()
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * meta["dx"], iz * meta["dx"]

    rho_field, c_field, slab_bounds = make_bone_slab_medium(peak_x, peak_z)

    assert rho_field.shape == (meta["nx"], meta["nz"])
    assert c_field.shape == (meta["nx"], meta["nz"])

    # Background is water everywhere except inside the slab
    assert rho_field[0, 0] == 1000.0
    assert c_field[0, 0] == 1500.0

    # Inside the slab (center of the rectangle), values are bone
    (x0, x1), (z0, z1) = slab_bounds
    cix = int(round(((x0 + x1) / 2) / meta["dx"]))
    ciz = int(round(((z0 + z1) / 2) / meta["dx"]))
    assert rho_field[cix, ciz] == 1800.0
    assert c_field[cix, ciz] == 2400.0

    # The clear-sensor path (same z as peak) must be entirely outside the slab
    assert z0 > peak_z  # slab starts strictly distal to the peak's own depth
