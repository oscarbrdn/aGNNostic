"""Smoke test of the whole pipeline in about a minute (no CAMB, no external data).

Class 0: a toy anisotropic model, an isotropic realisation multiplied by a dipolar
         modulation, T(n) = T_iso(n) [1 + A cos(theta)].
Class 1: the isotropic reference with the same C_l.

This only checks that the pipeline runs end to end. It is NOT a result of the paper:
lmax and the sample size are far too small for that.

    python examples/quickstart.py
"""

import tempfile
from pathlib import Path

import healpy as hp
import numpy as np

import agnnostic as ag
from agnnostic.alm import zero_low_multipoles
from agnnostic.train import DEFAULTS, fit

LMAX, N, SEED = 8, 300, 0
A_DIP, NSIDE, LMAX_GEN = 0.6, 16, 24      # modulation amplitude, map resolution, lmax of the maps
workdir = Path(tempfile.mkdtemp(prefix="agnnostic_demo_"))

# 1) Reference power spectrum (with CAMB you would use agnnostic.lcdm.camb_cl(LMAX, ...))
def toy_cl(lmax):
    ell = np.arange(lmax + 1, dtype=float)
    cl = np.zeros(lmax + 1)
    cl[2:] = 1.0 / (ell[2:] * (ell[2:] + 1))
    return cl

cl = toy_cl(LMAX)

# 2) Class 1: isotropic reference realisations (HEALPix ordering)
alm_ref = ag.lcdm_alms(cl, LMAX, N, seed=SEED)

# 3) Class 0: isotropic maps (generated to a higher lmax so the modulation can couple to
#    l+-1) multiplied by the dipolar modulation; then back to a_lm up to LMAX.
#    You would put your own model's a_lm here.
alm_gen = ag.lcdm_alms(toy_cl(LMAX_GEN), LMAX_GEN, N, seed=SEED + 1)
theta, _ = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
alm_model = np.stack([
    zero_low_multipoles(
        hp.map2alm(hp.alm2map(a, NSIDE, lmax=LMAX_GEN) * (1 + A_DIP * np.cos(theta)), lmax=LMAX, iter=3)
    )
    for a in alm_gen
])                                                  # already in HEALPix ordering

# 4) Graphs (with the C_l node feature, normalised by the reference spectrum)
paths = []
for label, alm in enumerate([alm_model, alm_ref]):
    graphs = ag.build_graphs(alm, LMAX, label=label, cl_th=cl, k_intra=8, k_inter=8)
    path = workdir / f"graphs_{label}.pt"
    ag.save_dataset(graphs, str(path), lmax=LMAX, lmin=2)
    paths.append(str(path))

# 5) Train / test the classifier
cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
cfg["data"].update(datasets=paths, class_names=["toy anisotropic", "isotropic"])
cfg["train"].update(epochs=8)
cfg["output"].update(dir=str(workdir / "run"), save_every=0)
fit(cfg)
print(f"\nOutputs in {workdir / 'run'} (accuracies.tsv, model.pt, ...)")
