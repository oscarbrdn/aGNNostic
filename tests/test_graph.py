import healpy as hp
import numpy as np
import pytest
import torch

from agnnostic import alm as A
from agnnostic.lcdm import lcdm_alms
from agnnostic.graph import alm_to_graph, build_graphs, graph_from_vectors, multipole_vectors
from conftest import needs_polymv

pytestmark = needs_polymv
LMAX = 12


@pytest.fixture(scope="module")
def alms(toy_cl):
    return lcdm_alms(toy_cl, LMAX, 6, seed=42)


def _same(g1, g2):
    assert g1.x.shape == g2.x.shape
    torch.testing.assert_close(g1.x, g2.x)
    assert torch.equal(g1.edge_index, g2.edge_index)
    torch.testing.assert_close(g1.edge_attr, g2.edge_attr)


def _expected_edges(lmax, k_intra, k_inter, lmin=2):
    """Edge counts implied by the construction: k_intra out-edges per node inside each l
    (capped at l-1 other nodes), k_inter edges to l+1 (capped at the l+1 nodes), both directions."""
    intra = sum(l * min(k_intra, l - 1) for l in range(lmin, lmax + 1))
    inter = 2 * sum(l * min(k_inter, l + 1) for l in range(lmin, lmax))
    return intra, inter


@pytest.mark.parametrize("k_intra,k_inter", [(8, 8), (3, 5), (1, 1), (20, 20)])
def test_edge_counts_and_attributes(alms, toy_cl, k_intra, k_inter):
    g = alm_to_graph(alms[0], LMAX, cl_th=toy_cl[: LMAX + 1], k_intra=k_intra, k_inter=k_inter, label=1)
    n_intra, n_inter = _expected_edges(LMAX, k_intra, k_inter)
    flag = g.edge_attr[:, 1]
    assert int((flag == 0).sum()) == n_intra
    assert int((flag == 1).sum()) == n_inter
    assert g.edge_index.shape == (2, n_intra + n_inter)
    assert int(g.edge_index.max()) < g.num_nodes and int(g.edge_index.min()) >= 0
    d = g.edge_attr[:, 0]
    assert float(d.min()) >= 0.0 and float(d.max()) <= np.pi / 2 + 1e-6   # axes: distance <= 90 deg
    assert g.x.shape == (sum(range(2, LMAX + 1)), 2)
    assert float(g.x[:, 0].min()) == 0.0 and float(g.x[:, 0].max()) == 1.0
    assert int(g.y) == 1


def test_baseline_has_only_the_l_feature_and_same_edges(alms, toy_cl):
    base = alm_to_graph(alms[0], LMAX, cl_th=None)
    withcl = alm_to_graph(alms[0], LMAX, cl_th=toy_cl[: LMAX + 1])
    assert base.x.shape[1] == 1
    torch.testing.assert_close(base.x, withcl.x[:, :1])
    assert torch.equal(base.edge_index, withcl.edge_index)
    torch.testing.assert_close(base.edge_attr, withcl.edge_attr)


def test_reference_values_for_a_fixed_seed(alms, toy_cl):
    """Frozen numbers for a fixed seed (the graph construction was checked against the paper scripts).
    If this fails after an intentional change of the graph construction, update them."""
    g = alm_to_graph(alms[0], LMAX, cl_th=toy_cl[: LMAX + 1])
    assert g.edge_index.shape[1] == 1444
    assert float(g.edge_attr[:, 0].sum()) == pytest.approx(1377.089, rel=1e-4)
    assert float(g.x[:, 1].sum()) == pytest.approx(70.908, rel=1e-4)
    g = alm_to_graph(alms[0], LMAX, cl_th=toy_cl[: LMAX + 1], k_intra=3, k_inter=5)
    assert g.edge_index.shape[1] == 860
    assert float(g.edge_attr[:, 0].sum()) == pytest.approx(665.016, rel=1e-4)


def test_graph_is_deterministic(alms, toy_cl):
    _same(alm_to_graph(alms[0], LMAX, cl_th=toy_cl), alm_to_graph(alms[0], LMAX, cl_th=toy_cl))


def test_node_counts_are_ell(alms):
    g = alm_to_graph(alms[0], LMAX)
    ell = torch.round(g.x[:, 0] * (LMAX - 2) + 2).long()
    for l in range(2, LMAX + 1):
        assert int((ell == l).sum()) == l


def _multiset(g):
    d0 = np.sort(g.edge_attr[g.edge_attr[:, 1] == 0, 0].numpy())
    d1 = np.sort(g.edge_attr[g.edge_attr[:, 1] == 1, 0].numpy())
    return d0, d1


def test_rotation_invariance_of_the_graph(alms, toy_cl):
    """Rotating the sky (healpy.rotate_alm) leaves the graph unchanged up to node order."""
    for a in alms[:3]:
        g0 = alm_to_graph(a, LMAX, cl_th=toy_cl)
        b = a.copy()
        hp.rotate_alm(b, 0.7, 1.9, 4.1)
        g1 = alm_to_graph(b, LMAX, cl_th=toy_cl)
        for u, v in zip(_multiset(g0), _multiset(g1)):
            np.testing.assert_allclose(u, v, atol=2e-4)
        np.testing.assert_allclose(np.sort(g0.x[:, 1].numpy()), np.sort(g1.x[:, 1].numpy()), rtol=1e-4)
    # same through the public option
    g2 = alm_to_graph(alms[0], LMAX, rotate_seed=3)
    for u, v in zip(_multiset(alm_to_graph(alms[0], LMAX)), _multiset(g2)):
        np.testing.assert_allclose(u, v, atol=2e-4)


def test_reflection_and_axis_sign_invariance(alms):
    """Flipping the sign of any multipole vector (they are axes) cannot change the graph."""
    vecs = multipole_vectors(alms[0], LMAX)
    rng = np.random.default_rng(0)
    flipped = {l: v * rng.choice([-1.0, 1.0], size=(len(v), 1)) for l, v in vecs.items()}
    _same(graph_from_vectors(vecs, 2, LMAX), graph_from_vectors(flipped, 2, LMAX))
    mirrored = {l: v * np.array([1.0, 1.0, -1.0]) @ np.eye(3) for l, v in vecs.items()}  # z -> -z
    for u, v in zip(_multiset(graph_from_vectors(vecs, 2, LMAX)), _multiset(graph_from_vectors(mirrored, 2, LMAX))):
        np.testing.assert_allclose(u, v, atol=1e-6)


def test_lmax_truncation_equals_native_lmax(toy_cl):
    big = lcdm_alms(toy_cl, 16, 1, seed=1)[0]
    g_big = alm_to_graph(big, 10)
    g_small = alm_to_graph(A.truncate_alm(big, 10), 10)
    _same(g_big, g_small)


def test_low_multipoles_are_ignored(alms):
    a = alms[0].copy()
    ell, _ = hp.Alm.getlm(LMAX)
    b = a.copy()
    b[ell < 2] = 123.0
    b[ell == 0] = 5.0
    _same(alm_to_graph(a, LMAX), alm_to_graph(b, LMAX))


def test_build_graphs_parallel_equals_serial(alms):
    s = build_graphs(alms, LMAX, label=0, progress=False)
    p = build_graphs(alms, LMAX, label=0, progress=False, n_jobs=2)
    assert len(s) == len(p) == len(alms)
    for g, h in zip(s, p):
        _same(g, h)


def test_units_mismatch_warns(alms, toy_cl):
    with pytest.warns(UserWarning, match="C_l/C_l"):
        build_graphs(alms[:2], LMAX, cl_th=toy_cl * 1e6, progress=False)
