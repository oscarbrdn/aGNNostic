"""Handling of spherical-harmonic coefficients (a_lm).

Conventions
-----------
* The public interface of the package uses the **HEALPix ordering** (the one used by
  ``healpy``): for each ``m >= 0`` all ``l >= m`` are stored, from ``l = 0`` up to
  ``lmax``. An array has ``(lmax+1)(lmax+2)/2`` complex entries. Negative ``m`` are not
  stored (they follow from reality of the map).
* Entries with ``l < 2`` are ignored by the pipeline (monopole and dipole).
* ``C_ell`` is ``(1/(2l+1)) sum_m |a_lm|^2`` (as in ``healpy.alm2cl``).

The "paper ordering" (``l``-ordering, all ``m``, starting at
``l = 2``: ``[2,-2],[2,-1],...,[2,2],[3,-3],...``) is supported through
:func:`lm_all_to_healpy`.
"""

from __future__ import annotations

import warnings

import healpy as hp
import numpy as np


# Sizes and validation


def healpy_size(lmax: int) -> int:
    """Number of stored coefficients in HEALPix ordering."""
    return (lmax + 1) * (lmax + 2) // 2


def lm_all_size(lmax: int, lmin: int = 2) -> int:
    """Number of coefficients in the l-ordered, all-m convention (starting at ``lmin``)."""
    return (lmax + 1) ** 2 - lmin**2


def lmax_from_healpy_size(size: int) -> int:
    """Invert :func:`healpy_size`; raise if ``size`` is not a valid HEALPix alm length."""
    lmax = int(round((np.sqrt(8 * size + 1) - 3) / 2))
    if healpy_size(lmax) != size:
        raise ValueError(
            f"{size} is not a valid HEALPix a_lm length ((lmax+1)(lmax+2)/2). "
            "Is your array in HEALPix ordering? (see README, 'Input format')"
        )
    return lmax


def validate_healpy_alm(alm: np.ndarray) -> int:
    """Check an ``(n_alm,)`` or ``(N, n_alm)`` array and return its ``lmax``.

    Raises ``ValueError`` for impossible shapes or non-finite values and warns when the
    ``m = 0`` coefficients have a non-negligible imaginary part, which is the typical
    symptom of a wrong ordering.
    """
    a = np.asarray(alm)
    if a.ndim not in (1, 2):
        raise ValueError(f"a_lm must be 1-D or 2-D (N, n_alm); got shape {a.shape}")
    if not np.iscomplexobj(a):
        raise ValueError("a_lm must be a complex array (HEALPix alm)")
    if not np.isfinite(a).all():
        raise ValueError("a_lm contains NaN or inf")
    lmax = lmax_from_healpy_size(a.shape[-1])
    ell, m = hp.Alm.getlm(lmax)
    m0 = a[..., m == 0]
    scale = np.abs(a).mean() + 1e-300
    if np.abs(m0.imag).max() > 1e-6 * scale + 1e-12:
        warnings.warn(
            "The m=0 coefficients have a non-zero imaginary part: the array is probably "
            "not in HEALPix ordering.",
            stacklevel=2,
        )
    return lmax



# Ordering conversions


def lm_all_to_healpy(alm: np.ndarray, lmax: int | None = None, lmin: int = 2) -> np.ndarray:
    """Convert from the paper ordering to HEALPix ordering.

    Input: ``l``-ordering, all ``m`` in ``[-l, l]``, ``l`` from ``lmin``
    (``[2,-2],[2,-1],...,[2,2],[3,-3],...``), shape ``(n,)`` or ``(N, n)``.
    Output: HEALPix ordering, ``m >= 0``, ``l`` from 0 (entries with ``l < lmin`` are 0).
    """
    a = np.asarray(alm)
    single = a.ndim == 1
    a = np.atleast_2d(a)
    if lmax is None:
        lmax = int(round(np.sqrt(a.shape[1] + lmin**2))) - 1
    if a.shape[1] != lm_all_size(lmax, lmin):
        raise ValueError(
            f"Expected {lm_all_size(lmax, lmin)} coefficients for lmax={lmax}, lmin={lmin}; "
            f"got {a.shape[1]}"
        )
    out = np.zeros((a.shape[0], healpy_size(lmax)), dtype=np.complex128)
    for ell in range(lmin, lmax + 1):
        start = ell * ell - lmin**2  # position of m = -ell
        src = a[:, start + ell : start + 2 * ell + 1]  # m = 0..ell
        out[:, hp.Alm.getidx(lmax, ell, np.arange(ell + 1))] = src
    return out[0] if single else out


def truncate_alm(alm: np.ndarray, lmax_out: int) -> np.ndarray:
    """Keep only ``l <= lmax_out`` (HEALPix ordering in and out)."""
    a = np.asarray(alm)
    single = a.ndim == 1
    a = np.atleast_2d(a)
    lmax_in = lmax_from_healpy_size(a.shape[1])
    if lmax_out > lmax_in:
        raise ValueError(f"lmax_out={lmax_out} is larger than the input lmax={lmax_in}")
    if lmax_out == lmax_in:
        return alm
    out = np.zeros((a.shape[0], healpy_size(lmax_out)), dtype=a.dtype)
    for m in range(lmax_out + 1):
        ell = np.arange(m, lmax_out + 1)
        out[:, hp.Alm.getidx(lmax_out, ell, m)] = a[:, hp.Alm.getidx(lmax_in, ell, m)]
    return out[0] if single else out


def zero_low_multipoles(alm: np.ndarray, lmin: int = 2) -> np.ndarray:
    """Return a copy with all ``l < lmin`` coefficients set to zero."""
    a = np.array(alm, dtype=np.complex128, copy=True)
    lmax = lmax_from_healpy_size(a.shape[-1])
    ell, _ = hp.Alm.getlm(lmax)
    a[..., ell < lmin] = 0.0
    return a
