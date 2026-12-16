"""Optional k-Wave homogeneous forward for cross-validating j-wave.

On macOS the compiled binaries may be unavailable; run_forward_kwave raises
KwaveUnavailable in that case and callers should skip gracefully.
"""


class KwaveUnavailable(RuntimeError):
    pass


def run_forward_kwave(sensors_xz):
    try:
        from kwave.kgrid import kWaveGrid  # noqa: F401
    except Exception as e:
        raise KwaveUnavailable(str(e))
    # Full k-Wave 2D homogeneous forward not implemented in this slice -- the
    # analytical distance/c gate (Task 3/4) is the binding homogeneous validation.
    raise KwaveUnavailable("k-Wave forward not implemented in this slice")
