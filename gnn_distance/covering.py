"""Greedy covering of a metric space defined by a distance matrix."""

from typing import List, Tuple

import numpy as np


def greedy_covering_number(
    dist_mat: np.ndarray,
    radius: float,
) -> Tuple[int, List[List[int]]]:
    """Greedily cover the points by balls of a given radius.

    At each step the point whose radius-ball covers the most currently
    uncovered points is selected, and all points it covers are marked as
    covered. This yields an upper bound on the covering number along with
    the resulting partition of point indices.

    Args:
        dist_mat: ``(n, n)`` symmetric matrix of pairwise distances.
        radius: Covering radius (epsilon).

    Returns:
        A tuple ``(covering_number, partitions)`` where ``partitions`` is a
        list of index lists, one per selected ball.
    """
    n = dist_mat.shape[0]

    cover_mat = dist_mat <= radius

    not_covered_indices = np.ones(shape=(n,), dtype=np.bool_)

    partitions: List[List[int]] = []

    covering_number = 0

    while not_covered_indices.sum() > 0:

        max_covered = 0
        best_partition = None

        for i in range(n):

            if not_covered_indices[i]:

                partition = np.where(
                    np.logical_and(
                        cover_mat[i],
                        not_covered_indices,
                    )
                )[0].tolist()

                if len(partition) > max_covered:
                    max_covered = len(partition)
                    best_partition = partition

        not_covered_indices[np.array(best_partition)] = False

        covering_number += 1

        partitions.append(best_partition)

    return covering_number, partitions
