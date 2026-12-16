def test_imports():
    import jax, jwave, numpy, scipy, yaml, matplotlib  # noqa: F401


def test_jwave_trivial_2d_runs():
    import jax.numpy as jnp
    from jwave import FourierSeries
    from jwave.geometry import Domain, Medium, TimeAxis
    from jwave.acoustics import simulate_wave_propagation

    N, dx = (64, 64), (0.0005, 0.0005)
    domain = Domain(N, dx)
    medium = Medium(domain=domain, sound_speed=1500.0, density=1000.0)
    p0_arr = jnp.zeros(N).at[32, 32].set(1.0)
    p0 = FourierSeries(jnp.expand_dims(p0_arr, -1), domain)
    time_axis = TimeAxis.from_medium(medium, cfl=0.3, t_end=1e-5)
    out = simulate_wave_propagation(medium, time_axis, p0=p0)
    assert out.params is not None or out is not None
