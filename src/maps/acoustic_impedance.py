"""First-principles normal-incidence acoustic impedance mismatch physics.

Used to sanity-check the j-wave simulated bone-slab amplitude degradation
against a theoretical prediction, since no published benchmark exists for this
exact geometry (Jones et al. 2018 explicitly avoided bone directly blocking the
acoustic path -- see project docs).
"""


def acoustic_impedance(rho, c):
    """Z = rho * c, the specific acoustic impedance (Rayl, kg/(m^2 s))."""
    return rho * c


def reflection_coefficient(rho1, c1, rho2, c2):
    """Normal-incidence pressure reflection coefficient magnitude at an interface
    from medium 1 into medium 2. R = (Z2-Z1)/(Z2+Z1)."""
    z1, z2 = acoustic_impedance(rho1, c1), acoustic_impedance(rho2, c2)
    return abs((z2 - z1) / (z2 + z1))


def transmission_coefficient(rho1, c1, rho2, c2):
    """Normal-incidence pressure transmission coefficient from medium 1 into
    medium 2. T = 2*Z2/(Z1+Z2) (amplitude ratio; can exceed 1, this is expected
    for a pressure -- not power -- transmission coefficient)."""
    z1, z2 = acoustic_impedance(rho1, c1), acoustic_impedance(rho2, c2)
    return 2 * z2 / (z1 + z2)


def slab_transmission(rho_outer, c_outer, rho_slab, c_slab):
    """Net pressure-amplitude transmission through a slab of a different medium
    embedded in an outer medium (outer -> slab -> outer), from the TWO
    impedance-mismatch interfaces alone. Ignores intrinsic absorption and
    internal multiple reflections/resonance -- a first-order estimate, not an
    exact solution. Used only as an order-of-magnitude sanity check.
    """
    t_in = transmission_coefficient(rho_outer, c_outer, rho_slab, c_slab)
    t_out = transmission_coefficient(rho_slab, c_slab, rho_outer, c_outer)
    return t_in * t_out
