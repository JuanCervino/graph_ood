import csv
import os  

def write_distance_to_csv(distance: float, arguments: dict, filename: str = "distance_results.csv") -> None:
    # write the distance and arguments to a CSV file
    # Write it in the folder output/ if it exists, otherwise in the current directory
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    filepath = os.path.join(output_dir, filename)
    
    fieldnames = list(arguments.keys()) + ["distance"]
    with open(filepath, mode="a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if file.tell() == 0:
            writer.writeheader()
        row = {**arguments, "distance": distance}
        writer.writerow(row)
