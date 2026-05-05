import json
from pathlib import Path
import sys
from typing import Dict, List

from benchmark import benchmark_model
from domain import BenchmarkResult



def benchmark_shuffle_models(models_location : Path, eval_data_location: Path, skip_size=True, skip_latency=True):
    grouped_results: Dict[str, List[BenchmarkResult]] = {}
    
    model_dirs = [d for d in models_location.iterdir() if d.is_dir()]
    total_models = len(model_dirs)
    
    for idx, model_dir in enumerate(model_dirs, 1):
        print(f"Benchmark model {idx}/{total_models}")
        single_result = benchmark_model(model_dir, eval_data_location, skip_size=True, skip_latency=True)
        cleaned_train_name = single_result["name"][:-1]
        if cleaned_train_name not in grouped_results:
            grouped_results[cleaned_train_name] = []
        grouped_results[cleaned_train_name].append(single_result)
    
    with open(f"{models_location}/benchmark_results.json", "w") as f:
        json.dump(grouped_results, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("please provide a path to the models-repo and the eval. data!")
        sys.exit(1)
    models_location = Path(sys.argv[1])
    eval_data_location = Path(sys.argv[2])
    benchmark_shuffle_models(models_location, eval_data_location)
