import json
from pathlib import Path
import sys
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from domain import BenchmarkResult, SubsetTrainArgs

def visualize_benchmark_boxplot(models_location: Path):
    with open(f"{models_location}/benchmark_results.json", 'r') as f:
        grouped_results: Dict[str, List[BenchmarkResult]] = json.load(f)
    
    plt.figure(figsize=(10, 6))

    names: List[str] = []
    for train_name in grouped_results.keys():
        train_name = train_name+"0" #for simplicity just get 0, since all trainings with that name have the same hyperparams
        with open(f"{models_location}/{train_name}/train_args.json", 'r') as f:
            training_args: SubsetTrainArgs = json.load(f)
            temp_name = f"lr={training_args['learn_rate']:.0e}\nbs={training_args["batch_size"]}"
            names.append(temp_name)

    data: Dict[str, List[float]] = {}
    for entries, name in zip(grouped_results.values(), names):
        data[name] = [entry["accuracy"] for entry in entries]
    df = pd.DataFrame(data)
        
    ax = df.boxplot(
        column=names,  
        patch_artist=True,  
        boxprops=dict(facecolor='lightblue', color='black'),     
        medianprops=dict(color='red', linewidth=2),               
        flierprops=dict(marker='o', color='black', alpha=0.5) 
    )

    for i, name in enumerate(names, start=1):
        mean = df[name].mean()
        ax.plot(i, mean, marker='D', color='green', markersize=7, zorder=3)

    new_labels = []
    for name in names:
        median = df[name].median()
        mean = df[name].mean()
        new_labels.append(f"{name}\nmed={median*100:.2f}\navg={mean*100:.2f}")
    ax.set_xticklabels(new_labels, fontsize=8)

    plt.title('Boxplot of Multiple Experiments')
    plt.ylabel('Values')
    plt.grid(True, alpha=0.3)

    output_path = f"{models_location}/benchmark_distribution.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    


def get_avg_for_each_hyperparams(models_location: Path) -> Dict[str, Dict[str, float]]:

    with open(f"{models_location}/benchmark_results.json", 'r') as f:
        grouped_results: Dict[str, List[BenchmarkResult]] = json.load(f)

    aggregated: Dict[str, Dict[str, float]] = {}

    for train_name, results in grouped_results.items():
        values = np.asarray([r["accuracy"] for r in results], dtype=np.float64)
        aggregated[train_name] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        
    header = f"{'Training':<30}  {'accuracy μ':>12}  {'accuracy σ':>12}"
    print(header)
    print("-" * len(header))
    for name, stats in aggregated.items():
        print(f"{name:<30}  {stats['mean']:>12.4f}  {stats['std']:>12.4f}")

    return aggregated

    
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("please provide a path to the models-repo")
        sys.exit(1)
    models_location = Path(sys.argv[1])
    get_avg_for_each_hyperparams(models_location)
    visualize_benchmark_boxplot(models_location)
    