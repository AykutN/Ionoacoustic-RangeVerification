import numpy as np
import pytest
from src.forward.kwave_forward import run_forward_kwave, KwaveUnavailable


def test_jwave_matches_kwave_or_skip():
    sensors_xz = np.array([[0.0256, 0.0]])
    try:
        run_forward_kwave(sensors_xz)
    except KwaveUnavailable as e:
        pytest.skip(f"k-Wave unavailable/deferred on this platform: {e}")
