from typing import Any, TypedDict
from enum import Enum
from datasets import Dataset # type: ignore
from numpy import floating


#TODO: Change this to online sources
class PretrainedModels(Enum):
    DISTILBERT = "distilbert/distilbert-base-uncased" 
    ROBERTA_BASE = "FacebookAI/roberta-base"
    ELECTRA_BASE = "google/electra-base-discriminatorr"
    DEBERTA = "microsoft/deberta-v3-base"
    XLM_ROBERTA = "FacebookAI/xlm-roberta-base"
    ALBERT = "albert/albert-base-v2"

class TrainingData(TypedDict):
    test_set: Dataset
    train_set: Dataset
    label_to_id: dict[str, int]
    id_to_label: dict[int, str]

class LabelStats:
    
    def __init__(self): 
        self._all_sum = 0
        self._correct_sum = 0
    
    def increase_count(self):
        self._all_sum +=1

    def increase_correct(self):
        self._correct_sum +=1
        
    def get_all_sum(self):
        return self._all_sum
    
    def get_correct_sum(self):
        return self._correct_sum
    
class SingleShuffleResult(TypedDict):
    lowest: float
    average: float
    highest: float
    
class SingleTrainingResult(TypedDict):
    model_name: str
    accuracy: float
    f1_score: float
    seed: int
    
class ShuffleParamStats(TypedDict):
    learning_rate: float
    batch_size: int
    epochs: int
    weight_decay: float
    f1_score: SingleShuffleResult | None
    accuracy: SingleShuffleResult | None
    training_name: str
    all_iterations: list[SingleTrainingResult]

class ParamValueRange(TypedDict):
    lower: int | float
    upper: int | float
    splits: int

class ValidationData(TypedDict):
    texts: list[str]
    true_labels: list[str]


class ShuffleTrainingParameter(TypedDict):
    model_id: str
    only_keep_best: bool
    output_dir: str
    train_data_location: str 
    per_param_n: int
    epochs: int | ParamValueRange 
    learning_rate: float | ParamValueRange
    batch_size: int | ParamValueRange
    weight_decay: float | ParamValueRange 
    
class BenchmarkResult(TypedDict):
    name: str
    f1: float
    accuracy: float
    size: float
    mean_latency: floating[Any]
    std_latency: floating[Any]

class SubsetTrainArgs(TypedDict):
    learn_rate: float
    batch_size: int
    epochs: int
    weight_decay: float
    seed: int