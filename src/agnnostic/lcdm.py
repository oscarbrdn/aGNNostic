"""LCDM reference (the "E18" class of the paper) for the cosmological parameters you choose."""

from __future__ import annotations

import healpy as hp
import numpy as np

# Parameters used in the paper
PAPER_COSMOLOGY = dict(H0=67.5, ombh2=0.022, omch2=0.122, ns=0.965, As=2e-9)


def camb_cl(
    lmax: int,
    H0: float = PAPER_COSMOLOGY["H0"],
    ombh2: float = PAPER_COSMOLOGY["ombh2"],
    omch2: float = PAPER_COSMOLOGY["omch2"],
    ns: float = PAPER_COSMOLOGY["ns"],
    As: float = PAPER_COSMOLOGY["As"],
    **set_cosmology_kwargs,
) -> np.ndarray:
    """Lensed-total TT ``C_ell`` in muK^2 from CAMB, length ``lmax+1`` (``C_0 = C_1 = 0``).

    Extra keyword arguments (``tau``, ``mnu``, ...) are forwarded to
    ``camb.CAMBparams.set_cosmology``. Requires the optional dependency ``camb``
    (``pip install "agnnostic[lcdm]"``).
    """
    try:
        import camb
    except ImportError as exc:
        raise ImportError("camb is required: pip install 'agnnostic[lcdm]'") from exc

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, **set_cosmology_kwargs)
    pars.InitPower.set_params(ns=ns, As=As)
    pars.set_for_lmax(lmax, lens_potential_accuracy=0)
    results = camb.get_results(pars)
    dl = results.get_cmb_power_spectra(pars, lmax, spectra=["total"], CMB_unit="muK")["total"][:, 0]
    ell = np.arange(lmax + 1, dtype=float)
    cl = np.zeros(lmax + 1)
    cl[2:] = 2 * np.pi * dl[2 : lmax + 1] / (ell[2:] * (ell[2:] + 1))
    return cl


def lcdm_alms(cl: np.ndarray, lmax: int, n: int, seed: int | None = None, lmin: int = 2) -> np.ndarray:
    """``n`` isotropic Gaussian realisations with power spectrum ``cl``, drawn with ``healpy.synalm``.

    ``cl`` is indexed by ``l`` (length ``>= lmax+1``; ``cl[0:2]`` are ignored). Returns an
    ``(n, (lmax+1)(lmax+2)/2)`` array in HEALPix ordering with ``l < lmin`` set to zero.
    ``healpy.synalm`` takes no seed, so ``seed`` (an integer in ``[0, 2**32)``) is applied to NumPy's
    global generator only while drawing; the global state is restored afterwards.
    """
    cl = np.asarray(cl, dtype=float)
    if cl.shape[0] < lmax + 1:
        raise ValueError(f"cl has length {cl.shape[0]}, need at least lmax+1 = {lmax + 1}")
    if (cl[lmin : lmax + 1] < 0).any():
        raise ValueError("cl must be non-negative")
    c = cl[: lmax + 1].copy()
    c[:lmin] = 0.0
    state = np.random.get_state()
    try:
        if seed is not None:
            np.random.seed(seed)
        return np.array([hp.synalm(c, lmax=lmax, new=True) for _ in range(n)])
    finally:
        np.random.set_state(state)
