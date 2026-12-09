import numpy as np
import pytest

import healpy as hp

from agnnostic import alm as A
from agnnostic.lcdm import lcdm_alms
from conftest import needs_polymv


def test_camb_reference_spectrum():
    pytest.importorskip("camb")
    from agnnostic.lcdm import camb_cl

    cl = camb_cl(20)
    assert cl.shape == (21,) and np.all(cl[:2] == 0) and np.all(cl[2:] > 0)
    dl = cl[2:] * np.arange(2, 21) * np.arange(3, 22) / (2 * np.pi)     # D_l in muK^2
    assert 300 < dl.mean() < 2000                                       # plateau ~1e3 muK^2
    assert camb_cl(10, H0=60)[3] != camb_cl(10, H0=70)[3]               # parameters are used


@needs_polymv
def test_end_to_end_smoke(tmp_path, toy_cl):
    from agnnostic.graph import build_graphs, save_dataset
    from agnnostic.train import fit, load_config

    lmax = 6
    paths = []
    for i, seed in enumerate((0, 1)):
        a = lcdm_alms(toy_cl * (1 + 0.5 * i), lmax, 40, seed=seed)
        g = build_graphs(a, lmax, label=i, cl_th=toy_cl, progress=False)
        p = tmp_path / f"d{i}.pt"
        save_dataset(g, str(p), lmax=lmax, lmin=2)
        paths.append(str(p))
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        f"data:\n  datasets: [{paths[0]}, {paths[1]}]\n  class_names: [a, b]\n"
        f"train:\n  epochs: 2\n  batch_size: 16\noutput:\n  dir: {tmp_path / 'run'}\n  save_every: 1\n"
    )
    res = fit(load_config(cfg_file))
    run = tmp_path / "run"
    assert len(res["history"]) == 2
    for f in ("accuracies.tsv", "model.pt", "config_used.yaml", "cm_epoch_002.txt", "probs_epoch_002.txt"):
        assert (run / f).exists(), f


def test_config_rejects_unknown_keys(tmp_path):
    from agnnostic.train import load_config

    p = tmp_path / "c.yaml"
    p.write_text("train:\n  learning_rate: 1\n")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(p)


@needs_polymv
def test_mismatched_lmax_between_datasets_is_rejected(tmp_path, toy_cl):
    from agnnostic.graph import build_graphs, save_dataset
    from agnnostic.train import load_and_split, load_config

    paths = []
    for i, lmax in enumerate((6, 5)):
        a = lcdm_alms(toy_cl, lmax, 4, seed=i)
        p = tmp_path / f"d{i}.pt"
        save_dataset(build_graphs(a, lmax, label=i, progress=False), str(p), lmax=lmax, lmin=2)
        paths.append(str(p))
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(f"data:\n  datasets: [{paths[0]}, {paths[1]}]\n")
    with pytest.raises(ValueError, match="different lmax"):
        load_and_split(load_config(cfg_file))


def test_lcdm_alms_recover_cl_and_reality(toy_cl):
    lmax, n = 12, 4000
    alms = lcdm_alms(toy_cl, lmax, n, seed=0)
    assert alms.shape == (n, A.healpy_size(lmax))
    ell, m = hp.Alm.getlm(lmax)
    assert np.all(alms[:, ell < 2] == 0)
    assert np.all(alms[:, m == 0].imag == 0)
    cl = np.mean([hp.alm2cl(a) for a in alms[:1500]], axis=0)
    np.testing.assert_allclose(cl[2:], toy_cl[2 : lmax + 1], rtol=0.08)


def test_lcdm_alms_seed_validation_and_global_state(toy_cl):
    a = lcdm_alms(toy_cl, 6, 3, seed=7)
    b = lcdm_alms(toy_cl, 6, 3, seed=7)
    c = lcdm_alms(toy_cl, 6, 3, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.random.seed(123); x = np.random.rand()
    np.random.seed(123); lcdm_alms(toy_cl, 6, 2, seed=5); assert np.random.rand() == x
    with pytest.raises(ValueError):
        lcdm_alms(toy_cl[:5], 6, 1)              # cl too short
    with pytest.raises(ValueError):
        lcdm_alms(-toy_cl, 6, 1)                 # negative cl
