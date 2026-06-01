"""Feature-space alignment of two datasets via padding and joint PCA."""

from typing import List, Tuple
from sklearn.decomposition import PCA

import numpy as np
import torch

def apply_joint_pca(
    D1,
    D2,
    target_dim
):

    d1_dim = D1[0].x.shape[1]
    d2_dim = D2[0].x.shape[1]

    max_dim = max(d1_dim, d2_dim)

    def pad_features(x, target):

        if x.shape[1] == target:
            return x

        pad_size = target - x.shape[1]

        pad = torch.zeros(
            (x.shape[0], pad_size),
            dtype=x.dtype
        )

        return torch.cat([x, pad], dim=1)

    for d in D1:
        d.x = pad_features(d.x, max_dim)

    for d in D2:
        d.x = pad_features(d.x, max_dim)

    all_x = []

    for d in D1:
        all_x.append(d.x.numpy())

    for d in D2:
        all_x.append(d.x.numpy())

    all_x = np.concatenate(all_x, axis=0)

    pca = PCA(n_components=target_dim)

    pca.fit(all_x)

    for d in D1:

        d.x = torch.tensor(
            pca.transform(d.x.numpy()),
            dtype=torch.float
        )

    for d in D2:

        d.x = torch.tensor(
            pca.transform(d.x.numpy()),
            dtype=torch.float
        )

    return D1, D2


def apply_joint_pca_energy(
    D1,
    D2,
    target_energy
):

    d1_dim = D1[0].x.shape[1]
    d2_dim = D2[0].x.shape[1]

    max_dim = max(d1_dim, d2_dim)

    def pad_features(x, target):

        if x.shape[1] == target:
            return x

        pad_size = target - x.shape[1]

        pad = torch.zeros(
            (x.shape[0], pad_size),
            dtype=x.dtype
        )

        return torch.cat([x, pad], dim=1)

    for d in D1:
        d.x = pad_features(d.x, max_dim)

    for d in D2:
        d.x = pad_features(d.x, max_dim)

    all_x = []

    for d in D1:
        all_x.append(d.x.numpy())

    for d in D2:
        all_x.append(d.x.numpy())

    all_x = np.concatenate(all_x, axis=0)

    curr_energy = 0
    curr_dim = 0
    
    while curr_energy < target_energy and curr_dim < max_dim:

        pca = PCA(n_components=max_dim)

        pca.fit(all_x)

        cumulative_energy = np.cumsum(pca.explained_variance_ratio_)

        if cumulative_energy[curr_dim] >= target_energy:
            break

        curr_dim += 1

    n_dim = curr_dim + 1 if curr_dim < max_dim else max_dim
    pca = PCA(n_components=n_dim)

    pca.fit(all_x)

    for d in D1:

        d.x = torch.tensor(
            pca.transform(d.x.numpy()),
            dtype=torch.float
        )

    for d in D2:

        d.x = torch.tensor(
            pca.transform(d.x.numpy()),
            dtype=torch.float
        )

    return D1, D2, n_dim

