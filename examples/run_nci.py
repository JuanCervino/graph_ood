import numpy as np

from gnn_distance import randomized_gnn_dataset_distance
from data.dataset_loader import dataset_loader, dataset_information
from output.output_writer import write_distance_to_csv
from typing import Dict, List

def main(arguments) -> None:
    
    # datasets = ["TU-NCI109", "TU-NCI1", "MUTAG", "PROTEINS", "PTC_MM", "PTC_MR", "PTC_FM"]
    
    # for name in datasets:
    #     print(f"Loading dataset: {name}")
    #     dataset = dataset_loader(name)
    #     dataset_information(dataset)
    #     print("-" * 50) 
    
    # dataset1 = dataset_loader(datasets[0])
    # dataset2 = dataset_loader(datasets[1])

    D1 = list(dataset_loader(arguments["dataset1"]))
    D2 = list(dataset_loader(arguments["dataset2"]))

    distance = randomized_gnn_dataset_distance(
        D1=D1,
        D2=D2,
        num_classes=arguments["num_classes"],
        epsilon=arguments["epsilon"],
        M=arguments["M"],
        hidden_dims=arguments["hidden_dims"],
        output_dim=arguments["output_dim"],
        pca_energy=arguments["pca_energy"],
        task_type=arguments["task_type"],
        batch_size=arguments["batch_size"],
        device=arguments["device"],
    )

    print("Dataset distance:", distance)
    write_distance_to_csv(distance, arguments)

if __name__ == "__main__":
    
    arguments = {
        "dataset1": "TU-NCI109",
        "dataset2": "PROTEINS",
        "num_classes": 3,
        "epsilon": 1.0,
        "M": 20,
        "hidden_dims": [32, 32],
        "output_dim": 32,
        "pca_energy": 0.95,
        "task_type": "graph",
        "batch_size": 32,
        "device": "cpu",
    }
    
    
    main(arguments)
