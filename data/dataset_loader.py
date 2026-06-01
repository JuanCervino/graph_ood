from torch_geometric.datasets import TUDataset
import numpy as np

def load_tu_dataset(name: str) -> TUDataset:
    """Load a TUDataset by name."""
    return TUDataset(root="./data/", name=name)    

def load_mutag_dataset() -> TUDataset:
    """Load the MUTAG dataset."""
    return TUDataset(root="./data/", name="MUTAG")

def load_proteins_dataset() -> TUDataset:
    """Load the PROTEINS dataset."""
    return TUDataset(root="./data/", name="PROTEINS")

def load_ptc_dataset(name: str) -> TUDataset:
    """Load the PTC MM dataset."""
    return TUDataset(root="./data/", name=name)

def dataset_loader(name: str) -> TUDataset:
    """Load a dataset by name."""
    " Mutag/ NCI1/ NCI109/Proteins/PTC MR/PTC MM/PTC MM/ PTC FM"

    if name not in ["TU-NCI109", "TU-NCI1", "MUTAG", "PROTEINS", "PTC_MM", "PTC_MR", "PTC_FM"]:
        raise ValueError(f"Unknown dataset name: {name}")
    
    if name.startswith("TU-"):
        return load_tu_dataset(name[3:])
    elif name.startswith("ogbg-"):
        raise NotImplementedError("OGBG datasets not implemented yet.")
    elif name.startswith("ogbl-"):
        raise NotImplementedError("OGBL datasets not implemented yet.")
    elif name.startswith("ogbn-"):
        raise NotImplementedError("OGBN datasets not implemented yet.")
    elif name.startswith("ogbg-molhiv"):
        raise NotImplementedError("OGBG-MOLHIV dataset not implemented yet.")
    elif name.startswith("MUTAG"):
        return load_mutag_dataset() 
    elif name.startswith("PROTEINS"):
        return load_proteins_dataset()
    elif name.startswith("PTC"):
        return load_ptc_dataset(name)
    else:
        raise ValueError(f"Unknown dataset name: {name}")


def dataset_information(dataset) -> None:
    """Print basic information about a dataset."""
    print("D2 labels:", np.unique([int(dataset[i].y) for i in range(len(dataset))]))
    
    total_nodes = sum(dataset[i].num_nodes for i in range(len(dataset)))
    total_edges = sum(dataset[i].num_edges for i in range(len(dataset)))
    print("D2 total nodes:", total_nodes)
    print("D2 total edges:", total_edges)    

    labels = np.unique([int(dataset[i].y) for i in range(len(dataset))])
    print("D2 labels:", labels)
    print("D2 dimension of node features, number of labels:",
        dataset[0].x.shape[1],
        len(labels))
    