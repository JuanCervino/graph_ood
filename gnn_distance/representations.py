"""Compute normalized embeddings for a dataset under several random GNNs."""

from typing import List

import numpy as np
import torch

from torch_geometric.loader import DataLoader


@torch.no_grad()
def compute_representations(
    dataset: List,
    gnn_models: List[torch.nn.Module],
    task_type: str = "graph",
    batch_size: int = 32,
    device: str = "cpu",
) -> List[np.ndarray]:
    """Run every model over the dataset and collect L2-normalized outputs.

    Args:
        dataset: List of PyG ``Data`` objects.
        gnn_models: List of (random) GNN models to evaluate.
        task_type: Passed through to the models.
        batch_size: Mini-batch size for the loader.
        device: Torch device string.

    Returns:
        A list with one ``(N, output_dim)`` array per model, where ``N`` is
        the number of graphs in ``dataset``.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
    )

    all_outputs = [[] for _ in range(len(gnn_models))]

    for model in gnn_models:
        model.eval()

    for batch in loader:

        batch = batch.to(device)

        for j, model in enumerate(gnn_models):

            out = model(batch)
            out = out / (out.norm(dim=-1, keepdim=True) + 1e-12)

            all_outputs[j].append(out.cpu())

    all_outputs = [
        torch.cat(x, dim=0).numpy()
        for x in all_outputs
    ]

    return all_outputs
