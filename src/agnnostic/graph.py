"""From a_lm to a graph: multipole vectors -> k-NN graph.

Nodes are the multipole vectors (as *axes*, i.e. ``v ~ -v``) of every ``l`` in
``[lmin, lmax]``. Node features are ``[l_norm]`` or ``[l_norm, C_l / C_l^th]``.
Edges connect each node to its ``k_intra`` nearest neighbours of the same ``l`` and its
``k_inter`` nearest neighbours of ``l+1`` (added in both directions); edge features are
``[geodesic distance between axes, flag]`` with flag 0 (same l) or 1 (l -> l+1).

Only ``l``, the axis-to-axis angles and (optionally) the C_l enter, so the graph is
invariant under rotations and reflections of the sky by construction.
"""

from __future__ import annotations

import warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Sequence

import healpy as hp
import numpy as np
import torch
from torch_geometric.data import Data

from .alm import lmax_from_healpy_size, truncate_alm, validate_healpy_alm, zero_low_multipoles


def _import_polymv():
    try:
        from polymv import polymv, utils
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "polymv could not be imported (" + str(exc) + "). It is not on PyPI: install it from "
            "https://github.com/oliveirara/polymv (see 'Installation' in the README of this "
            "repository). If the message mentions libmps.so, run: "
            "export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH"
        ) from exc
    return polymv, utils



# Multipole vectors


def collapse_antipodal(vecs: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Collapse antipodal pairs ``v ~ -v``. ``polymv`` returns 2l roots per l (v and -v)."""
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    used = np.zeros(len(vecs), dtype=bool)
    unique = []
    for i, v in enumerate(vecs):
        if used[i]:
            continue
        matches = np.where(np.abs(vecs @ v) > 1 - tol)[0]
        used[matches] = True
        unique.append(v)
    return np.array(unique)


def multipole_vectors(alm: np.ndarray, lmax: int, lmin: int = 2, tol: float = 1e-6) -> dict[int, np.ndarray]:
    """Multipole vectors of one map as ``{l: (n_l, 3) unit vectors}`` (one sign per axis).

    ``alm`` is a single HEALPix-ordered array of length ``(lmax+1)(lmax+2)/2``.
    ``polymv`` always starts at ``l = 2``, so ``lmin`` must be >= 2.
    """
    if lmin < 2:
        raise ValueError("lmin must be >= 2 (monopole and dipole have no multipole vectors)")
    polymv, utils = _import_polymv()
    theta, phi = polymv.mvs(
        np.ascontiguousarray(alm.real, dtype=np.float64),
        np.ascontiguousarray(alm.imag, dtype=np.float64),
        lmax,
    )
    mvs_arr = np.stack([theta, phi], axis=1)
    out: dict[int, np.ndarray] = {}
    for ell in range(lmin, lmax + 1):
        mv = utils.get_mvs_from_many(mvs=mvs_arr, lin=2, lout=lmax, l=ell)
        th, ph = mv[:, 0], mv[:, 1]
        coords = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)
        coords = collapse_antipodal(coords, tol)
        if coords.shape[0] > 0:
            out[ell] = coords
    return out



# Graph


def graph_from_vectors(
    vectors: dict[int, np.ndarray],
    lmin: int,
    lmax: int,
    cl_norm: np.ndarray | None = None,
    k_intra: int = 8,
    k_inter: int = 8,
    label: int | None = None,
) -> Data:
    """Build the k-NN graph from the multipole vectors of every ``l``.

    ``cl_norm`` (indexed by ``l``, length ``>= lmax+1``) adds ``C_l/C_l^th`` as a second
    node feature; with ``None`` the only node feature is ``l_norm = (l-lmin)/(lmax-lmin)``.
    """
    coords_list, feats, span, offset = [], [], {}, 0
    for ell in range(lmin, lmax + 1):
        coords = vectors.get(ell)
        if coords is None or len(coords) == 0:
            continue
        n = len(coords)
        coords_list.append(coords)
        l_norm = (ell - lmin) / (lmax - lmin) if lmax > lmin else 0.0
        row = [l_norm] if cl_norm is None else [l_norm, float(cl_norm[ell])]
        feats.extend([row] * n)
        span[ell] = (offset, offset + n)
        offset += n

    coords = np.vstack(coords_list)
    # Geodesic distance between *axes*: arccos|v_i . v_j|
    dist = np.arccos(np.clip(np.abs(coords @ coords.T), -1.0, 1.0))

    src, dst, attr = [], [], []
    for ell, (i0, i1) in span.items():
        # k-NN within the same l
        d_in = dist[i0:i1, i0:i1].copy()
        np.fill_diagonal(d_in, np.inf)
        k = min(k_intra, (i1 - i0) - 1)
        if k > 0:
            nb = np.argsort(d_in, axis=1)[:, :k]
            rows = np.repeat(np.arange(i1 - i0), k)
            cols = nb.ravel()
            src.append(i0 + rows)
            dst.append(i0 + cols)
            attr.append(np.stack([d_in[rows, cols], np.zeros(rows.size)], axis=1))
        # k-NN l -> l+1 (bidirectional)
        if ell + 1 in span:
            j0, j1 = span[ell + 1]
            d_out = dist[i0:i1, j0:j1]
            k = min(k_inter, j1 - j0)
            if k > 0:
                nb = np.argsort(d_out, axis=1)[:, :k]
                rows = np.repeat(np.arange(i1 - i0), k)
                cols = nb.ravel()
                d = d_out[rows, cols]
                a, b = i0 + rows, j0 + cols
                src.append(np.stack([a, b], axis=1).ravel())
                dst.append(np.stack([b, a], axis=1).ravel())
                attr.append(np.repeat(np.stack([d, np.ones_like(d)], axis=1), 2, axis=0))

    edge_index = torch.tensor(np.stack([np.concatenate(src), np.concatenate(dst)]), dtype=torch.long)
    edge_attr = torch.tensor(np.concatenate(attr), dtype=torch.float)
    data = Data(x=torch.tensor(feats, dtype=torch.float), edge_index=edge_index, edge_attr=edge_attr)
    if label is not None:
        data.y = torch.tensor([label], dtype=torch.long)
    return data


def random_rotate_alm(alm: np.ndarray, seed: int | None = None) -> np.ndarray:
    """Rotate one HEALPix a_lm array by a uniformly random rotation (returns a copy)."""
    rng = np.random.default_rng(seed)
    psi, phi = rng.uniform(0, 2 * np.pi, 2)
    theta = np.arccos(rng.uniform(-1, 1))
    out = np.array(alm, dtype=np.complex128, copy=True)
    hp.rotate_alm(out, psi, theta, phi)
    return out


def alm_to_graph(
    alm: np.ndarray,
    lmax: int | None = None,
    label: int | None = None,
    *,
    lmin: int = 2,
    cl_th: np.ndarray | None = None,
    k_intra: int = 8,
    k_inter: int = 8,
    antipodal_tol: float = 1e-6,
    rotate_seed: int | None = None,
) -> Data:
    """Graph of one realisation.

    Parameters
    ----------
    alm : complex array, HEALPix ordering, length ``(lmax_in+1)(lmax_in+2)/2``.
    lmax : multipoles ``> lmax`` are dropped (default: use all of them).
    label : integer class label stored in ``data.y`` (omit for unlabeled data).
    cl_th : reference spectrum indexed by ``l`` (same units as the a_lm). If given, the node
        features are ``[l_norm, C_l/C_l^th]`` (the "C_l variant"); if ``None`` they are
        ``[l_norm]`` only (the baseline, which depends on the correlation structure only).
    k_intra, k_inter : neighbours within the same ``l`` and towards ``l+1``.
    rotate_seed : if not ``None``, rotate the a_lm by a random rotation first. This cannot
        change the graph (it is rotation invariant); it exists only to check that.
    """
    lmax_in = lmax_from_healpy_size(np.asarray(alm).shape[-1])
    lmax = lmax_in if lmax is None else lmax
    if lmax <= lmin:
        raise ValueError("lmax must be larger than lmin")
    a = np.asarray(alm, dtype=np.complex128)
    if lmax < lmax_in:
        a = truncate_alm(a, lmax)
    a = zero_low_multipoles(a, lmin=2)
    if rotate_seed is not None:
        a = random_rotate_alm(a, rotate_seed)

    cl_norm = None
    if cl_th is not None:
        cl_th = np.asarray(cl_th, dtype=float)
        if cl_th.shape[0] < lmax + 1:
            raise ValueError(f"cl_th has length {cl_th.shape[0]}, need at least {lmax + 1}")
        cl_norm = hp.alm2cl(a) / (cl_th[: lmax + 1] + 1e-30)

    vectors = multipole_vectors(a, lmax, lmin, antipodal_tol)
    return graph_from_vectors(vectors, lmin, lmax, cl_norm, k_intra, k_inter, label)


# Datasets


def _worker(args: tuple[np.ndarray, int, int | None, dict[str, Any]]) -> list[Data]:
    block, i0, label, kwargs = args
    out = []
    for i, alm in enumerate(block):
        kw = dict(kwargs)
        if kw.get("rotate_seed") is not None:
            kw["rotate_seed"] = kw["rotate_seed"] + i0 + i
        out.append(alm_to_graph(alm, label=label, **kw))
    return out


def build_graphs(
    alms: np.ndarray,
    lmax: int | None = None,
    label: int | None = None,
    *,
    n_jobs: int = 1,
    progress: bool = True,
    **kwargs,
) -> list[Data]:
    """Graphs for an ``(N, n_alm)`` array of a_lm. Extra kwargs go to :func:`alm_to_graph`.

    ``n_jobs > 1`` uses that many processes (``polymv`` itself is cheap, ~10 ms per map
    at lmax=20, so ``N = 1e5`` maps take roughly 20-40 min on one core).
    """
    alms = np.asarray(alms)
    if alms.ndim == 1:
        alms = alms[None]
    validate_healpy_alm(alms)
    cl_th = kwargs.get("cl_th")
    if cl_th is not None:
        _warn_if_units_mismatch(alms, cl_th, lmax)
    kwargs["lmax"] = lmax
    n = len(alms)
    block = max(1, min(500, -(-n // (4 * max(1, n_jobs)))))
    chunks = [(alms[i : i + block], i, label, kwargs) for i in range(0, n, block)]
    graphs: list[Data] = []
    if n_jobs <= 1:
        for k, c in enumerate(chunks):
            graphs.extend(_worker(c))
            if progress:
                print(f"\r  graphs: {len(graphs)}/{n}", end="", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
            for part in ex.map(_worker, chunks):
                graphs.extend(part)
                if progress:
                    print(f"\r  graphs: {len(graphs)}/{n}", end="", flush=True)
    if progress:
        print()
    return graphs


def _warn_if_units_mismatch(alms: np.ndarray, cl_th: np.ndarray, lmax: int | None) -> None:
    """Warn when the mean C_l / C_l^th is far from 1 (typical symptom of a units mismatch)."""
    lmax_in = lmax_from_healpy_size(alms.shape[-1])
    lm = lmax_in if lmax is None else min(lmax, lmax_in)
    sub = alms[: min(len(alms), 200)]
    cl_emp = np.mean([hp.alm2cl(a)[: lm + 1] for a in sub], axis=0)
    ratio = cl_emp[2 : lm + 1] / (np.asarray(cl_th)[2 : lm + 1] + 1e-30)
    if not (0.2 < float(np.median(ratio)) < 5.0):
        warnings.warn(
            f"The mean C_l/C_l^th of your a_lm is {np.median(ratio):.3g} (expected ~1 for data "
            "similar to the reference). Check units (e.g. muK vs K) and that cl_th is the "
            "spectrum you want to normalise by.",
            stacklevel=3,
        )


def save_dataset(graphs: Sequence[Data], path: str, **meta: Any) -> None:
    """Save graphs plus metadata (same layout as the datasets used in the paper)."""
    torch.save({"dataset": list(graphs), "N": len(graphs), **meta}, path)


def load_dataset(path: str) -> tuple[list[Data], dict[str, Any]]:
    """Load a dataset saved with :func:`save_dataset` (or the paper's ``.pt`` files).

    Uses ``weights_only=False`` because it unpickles ``torch_geometric`` objects: only load
    files you created or trust.
    """
    blob = torch.load(path, weights_only=False)
    meta = {k: v for k, v in blob.items() if k != "dataset"}
    return blob["dataset"], meta
