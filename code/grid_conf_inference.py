from pathlib import Path
import sys

from inference import benchmark, LabelConfusionMatrix, LabelStatMap
from text_visu import print_confusion_matrix, print_results
from domain import LabelStats


def _average_confusion_matrices(matrices: list[LabelConfusionMatrix]) -> LabelConfusionMatrix:
    avg: LabelConfusionMatrix = {}
    n = len(matrices)
    for actual in matrices[0]:
        avg[actual] = {}
        for predicted in matrices[0][actual]:
            avg[actual][predicted] = round(sum(m[actual][predicted] for m in matrices) / n)
    return avg


def _average_label_stat_maps(stat_maps: list[LabelStatMap]) -> LabelStatMap:
    avg: LabelStatMap = {}
    n = len(stat_maps)
    for label in stat_maps[0]:
        stats = LabelStats()
        avg_all = sum(s[label].get_all_sum() for s in stat_maps) / n
        avg_correct = sum(s[label].get_correct_sum() for s in stat_maps) / n
        stats._all_sum = round(avg_all)
        stats._correct_sum = round(avg_correct)
        avg[label] = stats
    return avg


def grid_inference(model_source: Path, eval_data_location: Path):
    base_path = str(model_source)[:-1]  # cut off last digit
    all_confusion_matrices: list[LabelConfusionMatrix] = []
    all_label_stat_maps: list[LabelStatMap] = []

    for i in range(5):
        model_path = Path(f"{base_path}{i}")
        print(f"Benchmarking {model_path}")
        confusion_matrix, label_stat_map = benchmark(model_path, eval_data_location)
        all_confusion_matrices.append(confusion_matrix)
        all_label_stat_maps.append(label_stat_map)

    print("\n=== Averaged Results ===")
    avg_conf = _average_confusion_matrices(all_confusion_matrices)
    avg_stats = _average_label_stat_maps(all_label_stat_maps)
    print_results(avg_stats)
    print_confusion_matrix(avg_conf)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("please provide a path to one of the models and the eval. data!")
        sys.exit(1)
    model_location = Path(sys.argv[1])
    eval_data_location = Path(sys.argv[2])
    grid_inference(model_location, eval_data_location)