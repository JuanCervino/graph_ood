"""Randomized-GNN distance between two graph datasets.

The pipeline is:

1. (optionally) align node features across the two datasets via joint PCA;
2. embed every graph with several randomly-initialized GNNs;
3. build a worst-over-models pairwise distance matrix on the merged set;
4. greedily cover the merged set into epsilon-balls;
5. refine each ball by class label to obtain a product partition;
6. compare the two datasets' empirical distributions over partition cells
   with an L1 distance.
"""

from typing import Dict, List, Tuple

import numpy as np

from sklearn.metrics import pairwise_distances

from .covering import greedy_covering_number
from .models import RandomGNN
from .preprocessing import apply_joint_pca, apply_joint_pca_energy
from .representations import compute_representations


def construct_distance_matrix(reprs_list: List[np.ndarray]) -> np.ndarray:
    """Worst-case (elementwise max) pairwise Euclidean distance over models.

    Args:
        reprs_list: One ``(N, d)`` embedding array per model.

    Returns:
        ``(N, N)`` matrix whose ``(i, j)`` entry is the maximum distance
        between graphs ``i`` and ``j`` across all models.
    """
    M = len(reprs_list)
    N = reprs_list[0].shape[0]

    dist_mat = np.zeros((N, N))

    for j in range(M):
        d = pairwise_distances(
            reprs_list[j],
            metric="euclidean",
        )

        dist_mat = np.maximum(dist_mat, d)

    return dist_mat


def build_product_partition(
    partitions_X: List[List[int]],
    labels: np.ndarray,
    num_classes: int,
) -> Tuple[Dict[int, int], int]:
    """Refine a covering partition by class label.

    Each covering cell is split into ``num_classes`` sub-cells, producing a
    map from point index to a flat product-cell id.

    Args:
        partitions_X: Covering partition (list of index lists).
        labels: Per-point integer class labels.
        num_classes: Number of label classes.

    Returns:
        ``(partition_map, total_partitions)``.
    """
    partition_map: Dict[int, int] = {}

    current_idx = 0

    for subset in partitions_X:

        for y in range(num_classes):

            for idx in subset:

                if labels[idx] == y:
                    partition_map[idx] = current_idx

            current_idx += 1

    return partition_map, current_idx


def compute_dataset_distance(
    partition_map: Dict[int, int],
    N1: int,
    N2: int,
    total_partitions: int,
) -> float:
    """L1 distance between the two datasets' distributions over cells.

    Args:
        partition_map: Map from global point index to product-cell id.
        N1: Number of points belonging to the first dataset (indices ``0..N1-1``).
        N2: Number of points belonging to the second dataset.
        total_partitions: Number of product cells.

    Returns:
        Total-variation-style L1 distance between the empirical histograms.
    """
    counts_D1 = np.zeros(total_partitions)
    counts_D2 = np.zeros(total_partitions)

    for i in range(N1):
        pid = partition_map[i]
        counts_D1[pid] += 1

    for i in range(N1, N1 + N2):
        pid = partition_map[i]
        counts_D2[pid] += 1

    counts_D1 /= N1
    counts_D2 /= N2

    distance = np.abs(counts_D1 - counts_D2).sum()

    return float(distance)


def randomized_gnn_dataset_distance(
    D1: List,
    D2: List,
    num_classes: int,
    epsilon: float,
    M: int = 10,
    hidden_dims: List[int] = [32, 32],
    output_dim: int = 16,
    pca_energy: float = None,
    task_type: str = "graph",
    batch_size: int = 32,
    device: str = "cpu",
) -> float:
    """Compute the randomized-GNN distance between two graph datasets.

    Args:
        D1: First dataset (list of PyG ``Data`` objects).
        D2: Second dataset (list of PyG ``Data`` objects).
        num_classes: Number of label classes (shared across datasets).
        epsilon: Covering radius.
        M: Number of random GNNs to average over.
        hidden_dims: Hidden dimensions for each GNN.
        output_dim: Embedding dimension.
        pca_energy: If given, joint-PCA the node features to retain this fraction of total variance.
        task_type: Task type passed to the models (currently ``"graph"``).
        batch_size: Mini-batch size.
        device: Torch device string.

    Returns:
        The scalar dataset distance.
    """
    if pca_energy is not None:
        D1, D2, pca_dim = apply_joint_pca_energy(D1, D2, pca_energy)

    input_dim = D1[0].x.shape[1]

    gnn_models = []

    for _ in range(M):
        model = RandomGNN(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            task_type=task_type,
        ).to(device)

        gnn_models.append(model)

    merged_dataset = D1 + D2

    labels = []

    if task_type == "graph":
        for d in merged_dataset:
            labels.append(int(d.y.item()))

    labels = np.array(labels)

    reprs_list = compute_representations(
        merged_dataset,
        gnn_models,
        task_type=task_type,
        batch_size=batch_size,
        device=device,
    )

    dist_mat = construct_distance_matrix(reprs_list)

    K_eps, partitions_X = greedy_covering_number(dist_mat, epsilon)

    partition_map, total_partitions = build_product_partition(
        partitions_X,
        labels,
        num_classes,
    )

    N1 = len(D1)
    N2 = len(D2)

    distance = compute_dataset_distance(
        partition_map,
        N1,
        N2,
        total_partitions,
    )

    return distance
