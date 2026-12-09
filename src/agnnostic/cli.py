"""Command line interface: ``agnnostic {lcdm,graphs,train}``."""

from __future__ import annotations

import argparse

import numpy as np

from . import alm as alm_mod
from .lcdm import PAPER_COSMOLOGY


def _cmd_lcdm(a: argparse.Namespace) -> None:
    from .lcdm import camb_cl, lcdm_alms

    cl = camb_cl(a.lmax, H0=a.H0, ombh2=a.ombh2, omch2=a.omch2, ns=a.ns, As=a.As)
    np.save(a.save_cl, cl)
    print(f"C_ell (muK^2) saved to {a.save_cl}")
    if a.n > 0:
        alms = lcdm_alms(cl, a.lmax, a.n, seed=a.seed)
        np.save(a.out, alms)
        print(f"{a.n} LCDM a_lm saved to {a.out}  shape={alms.shape}")


def _cmd_graphs(a: argparse.Namespace) -> None:
    from .graph import build_graphs, save_dataset

    alms = np.load(a.alm)
    if a.ordering == "lm_all":
        alms = alm_mod.lm_all_to_healpy(alms)
    if a.max_graphs:
        alms = alms[: a.max_graphs]
    lmax_in = alm_mod.validate_healpy_alm(alms)
    lmax = a.lmax or lmax_in
    cl_th = np.load(a.cl_th) if a.cl_th else None
    graphs = build_graphs(
        alms, lmax, a.label, lmin=2, cl_th=cl_th, k_intra=a.k_intra, k_inter=a.k_inter,
        rotate_seed=a.rotate_seed, n_jobs=a.n_jobs,
    )
    save_dataset(graphs, a.out, lmax=lmax, lmin=2, label=a.label, k_intra=a.k_intra,
                 k_inter=a.k_inter, has_cl=cl_th is not None, source=str(a.alm))
    print(f"{len(graphs)} graphs saved to {a.out} (node features: {graphs[0].x.shape[1]})")


def _cmd_train(a: argparse.Namespace) -> None:
    from .train import fit, load_config

    cfg = load_config(a.config)
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.output_dir is not None:
        cfg["output"]["dir"] = a.output_dir
    fit(cfg)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="agnnostic", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("lcdm", help="LCDM reference: C_ell from CAMB and isotropic a_lm realisations")
    s.add_argument("--lmax", type=int, required=True)
    s.add_argument("--n", type=int, default=0, help="number of a_lm realisations (0: only the C_ell)")
    s.add_argument("--out", default="data/lcdm_alm.npy")
    s.add_argument("--save-cl", default="data/lcdm_cl.npy")
    s.add_argument("--seed", type=int, default=None)
    for k, v in PAPER_COSMOLOGY.items():
        s.add_argument(f"--{k}", type=float, default=v)
    s.set_defaults(func=_cmd_lcdm)

    g = sub.add_parser("graphs", help="a_lm (.npy, HEALPix ordering) -> graph dataset (.pt)")
    g.add_argument("--alm", required=True, help=".npy with shape (N, n_alm), complex")
    g.add_argument("--out", required=True)
    g.add_argument("--label", type=int, default=None)
    g.add_argument("--lmax", type=int, default=None, help="default: lmax of the input")
    g.add_argument("--ordering", choices=["healpy", "lm_all"], default="healpy")
    g.add_argument("--k-intra", type=int, default=8)
    g.add_argument("--k-inter", type=int, default=8)
    g.add_argument("--cl-th", default=None, help=".npy with the reference C_ell; enables the C_l node feature")
    g.add_argument("--rotate-seed", type=int, default=None, help="rotate every map randomly first (graph is invariant anyway)")
    g.add_argument("--n-jobs", type=int, default=1)
    g.add_argument("--max-graphs", type=int, default=None)
    g.set_defaults(func=_cmd_graphs)

    t = sub.add_parser("train", help="train from a YAML config")
    t.add_argument("--config", required=True)
    t.add_argument("--epochs", type=int, default=None, help="overrides train.epochs of the config")
    t.add_argument("--output-dir", default=None, help="overrides output.dir of the config")
    t.set_defaults(func=_cmd_train)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
