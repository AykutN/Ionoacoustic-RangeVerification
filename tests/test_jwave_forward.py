import numpy as np
import yaml
from pathlib import Path
from src.forward.jwave_forward import run_forward
from src.source.p0_thermoacoustic import make_p0_field

_CONST = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config/physical_constants.yaml").read_text()
)
_PHANTOM = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config/phantom.yaml").read_text()
)


def test_sensor_arrival_time_matches_geometry():
    p0, meta = make_p0_field()
    dx = meta["dx"]
    # actual acoustic source position = p0 peak (NOT nominal R0, which straggling shifts)
    ix, iz = np.unravel_index(int(np.argmax(p0)), p0.shape)
    peak_x, peak_z = ix * dx, iz * dx

    # Sensor offset laterally at the SAME depth as the peak. Moving purely in x at
    # fixed z=peak_z means every other point along the beam's depth axis is farther
    # away, so the peak is unambiguously the nearest source point -- this avoids the
    # beam's entrance-dose plateau (nonzero p0 all along z=0..R0) contaminating t=0.
    offset = 0.008  # 8 mm
    sensor_xz = np.array([[peak_x + offset, peak_z]])

    traces, t = run_forward(sensor_xz)
    assert traces.shape[0] == 1
    assert traces.shape[1] == t.shape[0]

    sig = np.abs(traces[0])
    t_arrival = t[int(np.argmax(sig))]

    c = _CONST["water"]["sound_speed_m_s"]
    lateral_sigma = _PHANTOM["beam"]["lateral_sigma_m"]
    expected = offset / c

    # Tolerance is physically motivated: the source's dominant lateral extent
    # (a few sigma) smears the effective nearest-point distance, not a numerical
    # discretization artifact. 3*sigma/c bounds that smear; it would NOT hide a
    # wrong wave speed, swapped axes, or a badly broken transpose (those produce
    # much larger discrepancies).
    tolerance = 3.0 * lateral_sigma / c
    assert abs(t_arrival - expected) < tolerance
