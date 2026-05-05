from pathlib import Path
import sys
from typing import List
from transformers import TrainingArguments

from failsave_training import start_failsave_training
from domain import ParamValueRange, ShuffleParamStats, ShuffleTrainingParameter, SingleShuffleResult, SingleTrainingResult
import json
import uuid
from datetime import datetime

TRAINING_NAME = datetime.now().strftime('%d-%m-%y-%H:%M:%S')
TMP_SHUFFLE_DIR = f"shufflemodels/{TRAINING_NAME}"

def get_train_args(shuffle_param: ShuffleParamStats, iteration_tag: str = "0", output_dir: None | str = None) -> TrainingArguments:
    iteration_name = shuffle_param["training_name"]+f"-{iteration_tag}"
    output_dir = output_dir or TMP_SHUFFLE_DIR

    return TrainingArguments(
        run_name= iteration_name,
        output_dir=f"{output_dir}/{iteration_name}",
        learning_rate=shuffle_param["learning_rate"],
        per_device_train_batch_size=shuffle_param["batch_size"],
        per_device_eval_batch_size=shuffle_param["batch_size"],
        num_train_epochs=10, 
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        torch_empty_cache_steps=1,
        push_to_hub=False,
        gradient_checkpointing=True,
    )
   
def get_values_for_parameter(parameter: int | float | ParamValueRange)-> List[int] | List[float]:
    if isinstance(parameter, dict):
        return get_values_in_range(parameter["lower"], parameter["upper"], parameter["splits"])   
    return[parameter]


def get_values_in_range(lower: float | int, upper: float | int, split: int):
    step = (upper - lower) / (split - 1) if split > 1 else 0
    values = [lower + step * i for i in range(split)]
    return [int(v) for v in values] if isinstance(lower, int) and isinstance(upper, int) else values


def get_shuffle_param_list(train_param_config: ShuffleTrainingParameter):
    learning_rate_values = get_values_for_parameter(train_param_config["learning_rate"])
    batch_size_values = get_values_for_parameter(train_param_config["batch_size"])
    epoch_values = get_values_for_parameter(train_param_config["epochs"])
    weight_decay_values = get_values_for_parameter(train_param_config["weight_decay"])
    
    shuffle_params: List[ShuffleParamStats] = []
    for lr_value in learning_rate_values:
        for batch_value in batch_size_values:
            for epoch_value in epoch_values:
                for weight_decay in weight_decay_values:
                    name = str(uuid.uuid4())[:10]
                    shuffle_param: ShuffleParamStats = {
                        "learning_rate" : lr_value,
                        "batch_size" : int(batch_value),
                        "epochs": int(epoch_value),
                        "training_name": name,
                        "weight_decay": weight_decay,
                        "accuracy": None,
                        "f1_score": None,
                        "all_iterations": []
                    }
                    shuffle_params.append(shuffle_param)
    
    return shuffle_params


def get_f1_results_for_param(param_results: list[dict[str, float]]) -> SingleShuffleResult:
    f1_scores = [result["eval_f1"] for result in param_results]
    sorted_scores = sorted(f1_scores)
    lowest = sorted_scores[0]
    highest = sorted_scores[-1]
    average = sum(sorted_scores) / len(sorted_scores)
    return {"lowest": lowest, "highest": highest, "average": average}
    

def get_acc_results_for_param(param_results: list[dict[str, float]]) -> SingleShuffleResult:
    acc_scores = [result["eval_accuracy"] for result in param_results]
    sorted_scores = sorted(acc_scores)
    lowest = sorted_scores[0]
    highest = sorted_scores[-1]
    average = sum(sorted_scores) / len(sorted_scores)
    return {"lowest": lowest, "highest": highest, "average": average}

    
    
    
def start_shuffle(training_parameter:ShuffleTrainingParameter, shuffle_params: List[ShuffleParamStats], continue_outer_iteration=-1, continue_inner_repeat_iteration=-1):
    train_data_location = Path(training_parameter["train_data_location"])
    current_iteration_file_location = training_parameter["output_dir"]+"/last_training.txt"
    
    for i in range(len(shuffle_params)):
        if i < continue_outer_iteration:
            #skip already finished trainings
            print("skipping!! outer")
            continue
        
        param_results = [] 
        shuffle_param = shuffle_params[i]
        for iteration in range(training_parameter["per_param_n"]):
            if i == continue_outer_iteration and iteration < continue_inner_repeat_iteration:
                print(f"skipping!! inner (skipped:{(i+1)+(iteration+1)})")
                #skip already finished trainings
                continue
            
            training_args = get_train_args(shuffle_param, str(iteration), training_parameter.get("output_dir"))
            
            print(f"outputdir: {training_args.output_dir}")
            
            seed = 42 + (i+1) * (iteration+1)
            result = start_failsave_training(train_data_location=train_data_location, model_id=training_parameter["model_id"], training_args=training_args, seed=seed)
            param_results.append(result)
            scores:SingleTrainingResult = {
                "model_name": training_args.output_dir or "unknown",
                "accuracy": result["eval_accuracy"],
                "f1_score": result["eval_f1"],
                "seed": seed
            }
            shuffle_params[i]["all_iterations"].append(scores)
            
            with open(current_iteration_file_location, "w") as f:
                iteration_information = {
                    "outer_param_iteration" : i,
                    "inner_param_repeat_iteration" : iteration,
                    "epochs" : training_args.num_train_epochs,
                    "learning_rate": training_args.learning_rate,
                    "batch_size": training_args.per_device_train_batch_size
                }
                json.dump(iteration_information, f, indent=2)
        
        shuffle_params[i]["f1_score"] = get_f1_results_for_param(param_results)
        shuffle_params[i]["accuracy"] = get_acc_results_for_param(param_results)
        
    return shuffle_params

    
def from_config_file(config_path: Path):
    with open(config_path, 'r') as f:
        config_file: ShuffleTrainingParameter = json.load(f)
    shuffle_params = get_shuffle_param_list(config_file)
    shuffle_params = start_shuffle(config_file, shuffle_params)
    for sp in shuffle_params:
        print("-----------")
        print(sp["training_name"])
        print(f"f1: {sp["f1_score"]['average']} acc: {sp["accuracy"]['average']}")
    
    output_dir = config_file["output_dir"] or TMP_SHUFFLE_DIR
    with open(f"{output_dir}/result.json", "w") as f:
        json.dump(shuffle_params, f, indent=2)
        
    
if __name__ == "__main__":
    if len(sys.argv) < 2:
      print("please provide a path to the training data!")
      sys.exit(1)
    data_location = Path(sys.argv[1])
    from_config_file(data_location)