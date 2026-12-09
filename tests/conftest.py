import numpy as np
import pytest

try:
    import polymv

    HAS_POLYMV = True
except ImportError:
    HAS_POLYMV = False

needs_polymv = pytest.mark.skipif(not HAS_POLYMV, reason="polymv is not installed")


@pytest.fixture(scope="session")
def toy_cl():
    ell = np.arange(0, 31, dtype=float)
    cl = np.zeros_like(ell)
    cl[2:] = 1.0 / (ell[2:] * (ell[2:] + 1))
    return cl
