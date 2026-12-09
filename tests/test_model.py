import pytest
import torch
from torch_geometric.data import Batch, Data

from agnnostic.model import AGNNostic

LMIN, LMAX = 2, 8


def _toy_graph(n_extra=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    ells = torch.cat([torch.full((l,), l) for l in range(LMIN, LMAX + 1)])
    x = torch.stack([(ells - LMIN) / (LMAX - LMIN), 1 + 0.1 * (ells.float() % 3)], 1).float()
    n = len(ells)
    ei = torch.randint(0, n, (2, 4 * n), generator=g)
    ea = torch.rand(4 * n, 2, generator=g)
    return Data(x=x, edge_index=ei, edge_attr=ea, y=torch.tensor([0]))


def _batch():
    return Batch.from_data_list([_toy_graph(seed=s) for s in range(5)])


@pytest.mark.parametrize("use_cl,pooling", [(False, "global"), (False, "multipole"), (True, "global"), (True, "multipole")])
def test_forward_shapes(use_cl, pooling):
    m = AGNNostic(lmin=LMIN, lmax=LMAX, use_cl=use_cl, pooling=pooling, num_classes=3)
    assert m.eval()(_batch()).shape == (5, 3)


def test_baseline_multipole_is_the_cl_architecture_without_cl_inputs():
    h, num_l = 16, LMAX - LMIN + 1
    base = AGNNostic(lmin=LMIN, lmax=LMAX, use_cl=False, pooling="multipole")
    withcl = AGNNostic(lmin=LMIN, lmax=LMAX, use_cl=True, pooling="multipole")
    assert base.lin1.in_features == 2 * num_l * h
    assert withcl.lin1.in_features == 2 * num_l * h + num_l
    assert base.conv1.in_channels == 1 and withcl.conv1.in_channels == 2
    assert base.lin1.out_features == withcl.lin1.out_features == 4 * h


_LAYOUT = [
    (dict(use_cl=False, pooling="global"), 46, 31906,
     {"lin1.weight": (16, 32), "lin2.weight": (2, 16)}),
    (dict(use_cl=True, pooling="global"), 53, 33506,
     {"lin1.weight": (32, 39), "lin2.weight": (16, 32), "lin3.weight": (2, 16)}),
    (dict(use_cl=True, pooling="multipole"), 53, 47650,
     {"lin1.weight": (64, 231), "lin2.weight": (16, 64), "lin3.weight": (2, 16)}),
]


@pytest.mark.parametrize("kw,n_tensors,n_params,shapes", _LAYOUT)
def test_parameter_layout_is_the_one_of_the_paper_networks(kw, n_tensors, n_params, shapes):
    m = AGNNostic(lmin=LMIN, lmax=LMAX, **kw)
    sd = m.state_dict()
    assert len(sd) == n_tensors
    assert sum(p.numel() for p in m.parameters()) == n_params
    for name, shape in shapes.items():
        assert tuple(sd[name].shape) == shape
    for name in ("conv1.lin_key.weight", "conv3.lin_skip.weight", "bn1.running_mean"):
        assert name in sd


@pytest.mark.parametrize("pooling", ["global", "multipole"])
def test_baseline_ignores_the_cl_column(pooling):
    m = AGNNostic(lmin=LMIN, lmax=LMAX, use_cl=False, pooling=pooling).eval()
    b1, b2 = _batch(), _batch()
    b2.x[:, 1] += 5.0
    torch.testing.assert_close(m(b1), m(b2))


def test_invariant_to_node_relabelling():
    """Permuting node ids (an arbitrary choice of the graph) does not change the output."""
    for use_cl, pooling in [(False, "global"), (False, "multipole"), (True, "global"), (True, "multipole")]:
        m = AGNNostic(lmin=LMIN, lmax=LMAX, use_cl=use_cl, pooling=pooling).eval()
        g = _toy_graph()
        perm = torch.randperm(g.num_nodes, generator=torch.Generator().manual_seed(1))
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm))
        h = Data(x=g.x[perm], edge_index=inv[g.edge_index], edge_attr=g.edge_attr, y=g.y)
        a = m(Batch.from_data_list([g, g]))
        b = m(Batch.from_data_list([h, h]))
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
