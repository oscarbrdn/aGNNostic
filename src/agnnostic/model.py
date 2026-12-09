"""The GNN used in the paper: three ``TransformerConv`` layers with edge features, add+max
pooling and an MLP head. Attribute names match the original training scripts, so
checkpoints trained with them load into :class:`AGNNostic`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Dropout, Linear
from torch_geometric.nn import TransformerConv, global_add_pool, global_max_pool
from torch_geometric.utils import scatter


def _ell_from_x(x: torch.Tensor, lmin: int, lmax: int) -> torch.Tensor:
    return torch.round(x[:, 0] * (lmax - lmin) + lmin).long()


def cl_per_multipole(x: torch.Tensor, batch: torch.Tensor, ell: torch.Tensor, lmin: int, lmax: int) -> torch.Tensor:
    """``(num_graphs, num_l)`` matrix with the C_l/C_l^th of every multipole (node feature 1)."""
    num_graphs = int(batch.max().item()) + 1
    num_l = lmax - lmin + 1
    combined = batch * num_l + (ell - lmin)
    flat = scatter(x[:, 1], combined, dim=0, dim_size=num_graphs * num_l, reduce="max")
    return flat.view(num_graphs, num_l)


def per_multipole_pool(x: torch.Tensor, batch: torch.Tensor, ell: torch.Tensor, lmin: int, lmax: int) -> torch.Tensor:
    """Add and max pooling separately for every multipole, concatenated."""
    num_graphs = int(batch.max().item()) + 1
    num_l = lmax - lmin + 1
    combined = batch * num_l + (ell - lmin)
    dim = num_graphs * num_l
    add = scatter(x, combined, dim=0, dim_size=dim, reduce="sum").view(num_graphs, -1)
    mx = scatter(x, combined, dim=0, dim_size=dim, reduce="max").view(num_graphs, -1)
    return torch.cat([add, mx], dim=1)


class AGNNostic(torch.nn.Module):
    """Graph classifier.

    Parameters
    ----------
    use_cl : if ``False`` (baseline) only ``l_norm`` is used as node feature, and the network
        sees the multipole-vector correlation structure only. If ``True`` the node feature
        ``C_l/C_l^th`` is also used and the per-multipole C_l vector is concatenated to the
        pooled representation (the "C_l variant").
    pooling : ``"global"`` (add+max over the whole graph) or ``"multipole"`` (add+max
        separately for every l, concatenated).

    MLP heads (``h`` = hidden_dim):

    * baseline + global (original baseline script):
      ``Linear(2h, h) -> leaky_relu -> dropout -> Linear(h, classes)``;
    * every other combination (C_l variant of the original scripts, and the baseline with
      ``pooling="multipole"``): ``Linear(., w) -> BatchNorm -> leaky_relu -> dropout ->
      Linear(w, h) -> leaky_relu -> Linear(h, classes)`` with ``w = 2h`` (global) or ``4h``
      (multipole). The C_l vector (one value per l) is concatenated to the pooled features
      only when ``use_cl=True``.

    ``use_cl=False, pooling="multipole"`` has no counterpart in the original scripts: it is the
    multipole-pooling C_l architecture with the C_l inputs removed.
    """

    def __init__(
        self,
        num_edge_features: int = 2,
        hidden_dim: int = 16,
        num_classes: int = 2,
        lmin: int = 2,
        lmax: int = 20,
        use_cl: bool = False,
        pooling: str = "global",
        heads: int = 4,
        dropout: float = 0.5,
    ):
        super().__init__()
        if pooling not in ("global", "multipole"):
            raise ValueError("pooling must be 'global' or 'multipole'")
        self.lmin, self.lmax, self.use_cl, self.pooling = lmin, lmax, use_cl, pooling
        self.node_dim = 2 if use_cl else 1
        num_l = lmax - lmin + 1
        h = hidden_dim

        self.conv1 = TransformerConv(self.node_dim, h, edge_dim=num_edge_features, heads=heads, concat=True)
        self.bn1 = BatchNorm1d(h * heads)
        self.conv2 = TransformerConv(h * heads, h, edge_dim=num_edge_features, heads=heads, concat=True)
        self.bn2 = BatchNorm1d(h * heads)
        self.conv3 = TransformerConv(h * heads, h, edge_dim=num_edge_features, heads=heads, concat=False)
        self.bn3 = BatchNorm1d(h)

        self.simple_head = (not use_cl) and pooling == "global"
        if not self.simple_head:
            pooled = 2 * h if pooling == "global" else 2 * num_l * h
            width = 2 * h if pooling == "global" else 4 * h
            self.lin1 = Linear(pooled + (num_l if use_cl else 0), width)
            self.bn_cl = BatchNorm1d(width)
            self.lin2 = Linear(width, h)
            self.lin3 = Linear(h, num_classes)
        else:
            self.lin1 = Linear(2 * h, h)
            self.lin2 = Linear(h, num_classes)
        self.drop = Dropout(p=dropout)

    def forward(self, data) -> torch.Tensor:
        edge_index, edge_attr = data.edge_index, data.edge_attr
        batch = data.batch if data.batch is not None else torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        x_in = data.x[:, : self.node_dim]
        if self.use_cl and data.x.size(1) < 2:
            raise ValueError("use_cl=True needs graphs with node features [l_norm, C_l/C_l^th]")
        ell = _ell_from_x(data.x, self.lmin, self.lmax)

        x = F.leaky_relu(self.bn1(self.conv1(x_in, edge_index, edge_attr)))
        x = F.leaky_relu(self.bn2(self.conv2(x, edge_index, edge_attr)))
        x = F.leaky_relu(self.bn3(self.conv3(x, edge_index, edge_attr)))

        if self.pooling == "global":
            g = torch.cat([global_add_pool(x, batch), global_max_pool(x, batch)], dim=1)
        else:
            g = per_multipole_pool(x, batch, ell, self.lmin, self.lmax)

        if self.simple_head:
            out = F.leaky_relu(self.lin1(g))
            out = self.drop(out)
            return self.lin2(out)

        if self.use_cl:
            g = torch.cat([g, cl_per_multipole(data.x, batch, ell, self.lmin, self.lmax)], dim=1)
        out = F.leaky_relu(self.bn_cl(self.lin1(g)))
        out = self.drop(out)
        out = F.leaky_relu(self.lin2(out))
        return self.lin3(out)
