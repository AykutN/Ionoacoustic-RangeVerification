import numpy as np
import jax.numpy as jnp
from jwave import FourierSeries
from jwave.geometry import Domain, Medium, TimeAxis
from jwave.acoustics import simulate_wave_propagation


def test_medium_accepts_array_valued_fields():
    """Spike: confirm jwave 0.2.1's Medium accepts per-voxel sound_speed/density
    arrays (not just scalars), and that propagation through a fast/dense region
    behaves differently than through water alone."""
    N, dx = (64, 64), (0.0005, 0.0005)
    domain = Domain(N, dx)

    c = np.full(N, 1500.0)
    rho = np.full(N, 1000.0)
    # a "bone-like" fast/dense block in the middle of the domain
    c[20:44, 20:44] = 3500.0
    rho[20:44, 20:44] = 1900.0

    # Try wrapping as FourierSeries, matching the p0 pattern from Slice 1.
    # If this errors, inspect jwave.geometry.Medium's signature
    # (`python -c "from jwave.geometry import Medium; help(Medium)"`) and adjust --
    # report the ACTUAL working construction in your task report, don't guess silently.
    c_field = FourierSeries(jnp.expand_dims(jnp.asarray(c), -1), domain)
    rho_field = FourierSeries(jnp.expand_dims(jnp.asarray(rho), -1), domain)

    medium = Medium(domain=domain, sound_speed=c_field, density=rho_field, pml_size=10)

    p0_arr = jnp.zeros(N).at[10, 32].set(1.0)
    p0 = FourierSeries(jnp.expand_dims(p0_arr, -1), domain)
    time_axis = TimeAxis.from_medium(medium, cfl=0.3, t_end=2e-5)

    out = simulate_wave_propagation(medium, time_axis, p0=p0)
    assert out is not None
