# gnn-dataset-distance

A method for computing a **distance between two graph datasets** using
randomly-initialized Graph Neural Networks (no training required).

## Idea

1. Optionally align node features across both datasets with a joint PCA.
2. Embed every graph with `M` randomly-initialized message-passing GNNs.
3. Build a *worst-over-models* pairwise distance matrix on the merged set
   (the elementwise maximum of each model's Euclidean distance matrix).
4. Greedily cover the merged set with `epsilon`-balls.
5. Refine each ball by class label to get a product partition.
6. Compare the two datasets' empirical distributions over partition cells
   with an L1 distance.

The result is a single scalar: small means the two datasets occupy similar
regions of the (random) embedding space with similar label structure.

## Install

```bash
pip install -r requirements.txt
# or, to install the package itself:
pip install -e .
```

`torch-geometric` may require matching your installed PyTorch / CUDA build;
see the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Usage

```python
from torch_geometric.datasets import TUDataset
from gnn_distance import randomized_gnn_dataset_distance

D1 = list(TUDataset(root=".", name="NCI109"))
D2 = list(TUDataset(root=".", name="NCI1"))

distance = randomized_gnn_dataset_distance(
    D1=D1,
    D2=D2,
    num_classes=2,
    epsilon=1.0,
    M=20,
    hidden_dims=[64, 64],
    output_dim=32,
    pca_dim=6,
)
print(distance)
```

Or run the bundled example:

```bash
python examples/run_nci.py
```

## Layout

```
gnn_distance/
  covering.py         greedy_covering_number
  models.py           RandomMPNNLayer, RandomGNN
  preprocessing.py    apply_joint_pca
  representations.py  compute_representations
  distance.py         distance matrix, product partition, dataset distance
examples/
  run_nci.py          reproduces the NCI109 vs NCI1 experiment
notebooks/
  test_distance.ipynb original exploratory notebook
```

## Notes

- The GNNs are **never trained** — embeddings come from random weights, so
  results vary run to run. Increase `M` for more stable estimates, or set a
  manual seed before calling.
- Node-level (`task_type` other than `"graph"`) tasks are stubbed but not
  yet wired through label collection; the WebKB path in the original
  notebook was a work in progress.

## License

MIT
# graph_ood
