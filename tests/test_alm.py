import healpy as hp
import numpy as np
import pytest

from agnnostic import alm as A
from agnnostic.lcdm import lcdm_alms


def _healpy_to_lm_all(alm, lmax, lmin=2):
    """Independent helper: expand a HEALPix alm into the paper ordering (l-ordered, all m).

    Negative m follow from reality: a_{l,-m} = (-1)^m conj(a_{l,m}).
    """
    out = []
    for ell in range(lmin, lmax + 1):
        for m in range(-ell, ell + 1):
            v = alm[hp.Alm.getidx(lmax, ell, abs(m))]
            out.append(v if m >= 0 else (-1) ** (-m) * np.conj(v))
    return np.array(out)


@pytest.mark.parametrize("lmax", [4, 9])
def test_lm_all_to_healpy_roundtrip(lmax, toy_cl):
    alms = lcdm_alms(toy_cl, lmax, 5, seed=0)
    paper = np.stack([_healpy_to_lm_all(a, lmax) for a in alms])
    assert paper.shape == (5, A.lm_all_size(lmax))
    back = A.lm_all_to_healpy(paper)
    np.testing.assert_allclose(back, alms, atol=1e-14)       # l < 2 are zero in both
    one = A.lm_all_to_healpy(paper[0])
    assert one.shape == (A.healpy_size(lmax),)
    np.testing.assert_allclose(one, alms[0], atol=1e-14)


def test_lm_all_to_healpy_rejects_wrong_size():
    with pytest.raises(ValueError):
        A.lm_all_to_healpy(np.zeros(A.lm_all_size(6) + 1, dtype=complex), lmax=6)


def test_truncate_keeps_low_multipoles(toy_cl):
    big = lcdm_alms(toy_cl, 20, 3, seed=0)
    small = A.truncate_alm(big, 10)
    assert small.shape == (3, A.healpy_size(10))
    for m in range(11):
        for l in range(m, 11):
            np.testing.assert_array_equal(small[:, hp.Alm.getidx(10, l, m)], big[:, hp.Alm.getidx(20, l, m)])


def test_validation_errors():
    with pytest.raises(ValueError):
        A.validate_healpy_alm(np.zeros(11, dtype=complex))     # 11 is not a HEALPix size
    with pytest.raises(ValueError):
        A.validate_healpy_alm(np.zeros(21))                     # not complex
    with pytest.warns(UserWarning):
        bad = np.ones(hp.Alm.getsize(5), dtype=complex) * (1 + 1j)
        A.validate_healpy_alm(bad)                              # m=0 not real
