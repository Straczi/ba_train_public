import multiprocessing
from pathlib import Path
import sys
import inquirer # type: ignore
import torch

from domain import PretrainedModels
from util import build_random_name
from training import train
import os

def _train_and_add_result_to_queue(queue: multiprocessing.Queue, train_data_location: Path, model_id: str, output_dir: str | None = None, training_args = None, seed=42, test_size=0.25):
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    result = train(train_data_location=train_data_location, model_id=model_id, output_dir=output_dir, training_args=training_args, seed=seed, test_size=test_size)
    queue.put(result)

def monitor_and_manage(target_func, max_retries=15, *args, **kwargs):
    retries = 0
    queue = multiprocessing.Queue()
    
    while retries < max_retries:
        print(f"\n[Manager] Starting Attempt {retries + 1}/{max_retries}")
        
        p = multiprocessing.Process(target=target_func, args=(queue, *args), kwargs=kwargs)
        p.start()
        p.join()
        
        if p.exitcode == 0:
            print("[Manager] Task finished successfully!")
            if not queue.empty():
                result = queue.get()
                return result
            break
        else:
            retries += 1
            if retries <= max_retries:
                print(f"[Manager] Crash detected (Code {p.exitcode}). Restarting...")
                torch.mps.empty_cache() 
            else:
                print(f"[Manager] Failed after {max_retries} attempts. Exiting.")
                sys.exit(1)

def start_failsave_training(train_data_location: Path, model_id: str, output_dir: str | None = None, training_args = None,  seed=42, test_size=0.25, max_retries=15):
    return monitor_and_manage(
        _train_and_add_result_to_queue,
        max_retries=max_retries,
        train_data_location=train_data_location,
        model_id=model_id,
        output_dir=output_dir,
        training_args=training_args,
        seed=seed,
        test_size=test_size,
    )
    
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("please provide a path to the training data!")
        sys.exit(1)
    data_location = Path(sys.argv[1])

    possible_models = [model.name for model in PretrainedModels]
    model_name = inquirer.list_input("Chosse pretrained model", choices=possible_models)
    model_id = PretrainedModels[model_name].value

    output_name = input("Output dir (leave empty for random name):")
    if not output_name:
        output_name = build_random_name()
    output_dir = f"trained_models/{output_name}"
    start_failsave_training(train_data_location=data_location, model_id=model_id, output_dir=output_dir)