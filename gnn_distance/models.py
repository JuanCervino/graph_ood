"""Randomly-initialized message-passing GNN used to embed graphs."""

import torch
import torch.nn as nn

from torch_geometric.nn import global_add_pool


class RandomMPNNLayer(nn.Module):
    """A single mean-aggregation message-passing layer.

    Messages are the neighbour features, mean-aggregated per node, then
    concatenated with the node's own features and passed through a small
    MLP. The layer is never trained; weights are left at their random
    initialization.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()

        self.phi = nn.Sequential(
            nn.Linear(2 * in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        row, col = edge_index

        agg = torch.zeros_like(x)
        agg.index_add_(0, row, x[col])

        deg = torch.bincount(
            row,
            minlength=x.size(0),
        ).float().unsqueeze(1)

        deg = deg.clamp(min=1.0)

        agg = agg / deg

        h = torch.cat([x, agg], dim=-1)

        return self.phi(h)


class RandomGNN(nn.Module):
    """Stack of :class:`RandomMPNNLayer` blocks with a final projection.

    For ``task_type="graph"`` the per-node outputs are sum-pooled into a
    single graph-level embedding.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims,
        output_dim: int,
        task_type: str = "graph",
    ):
        super().__init__()

        self.task_type = task_type

        dims = [input_dim] + list(hidden_dims)

        self.layers = nn.ModuleList()

        for i in range(len(hidden_dims)):
            self.layers.append(
                RandomMPNNLayer(
                    dims[i],
                    dims[i + 1],
                )
            )

        self.final_proj = nn.Linear(
            hidden_dims[-1],
            output_dim,
        )

    def forward(self, data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index

        for layer in self.layers:
            x = layer(x, edge_index)

        x = self.final_proj(x)

        if self.task_type == "graph":
            batch = data.batch
            x = global_add_pool(x, batch)

        return x
