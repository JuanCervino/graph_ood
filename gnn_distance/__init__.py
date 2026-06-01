"""gnn_distance: a randomized-GNN distance between graph datasets."""

from .covering import greedy_covering_number
from .models import RandomGNN, RandomMPNNLayer
from .preprocessing import apply_joint_pca
from .representations import compute_representations
from .distance import (
    build_product_partition,
    compute_dataset_distance,
    construct_distance_matrix,
    randomized_gnn_dataset_distance,
)

__version__ = "0.1.0"

__all__ = [
    "greedy_covering_number",
    "RandomGNN",
    "RandomMPNNLayer",
    "apply_joint_pca",
    "compute_representations",
    "construct_distance_matrix",
    "build_product_partition",
    "compute_dataset_distance",
    "randomized_gnn_dataset_distance",
]
