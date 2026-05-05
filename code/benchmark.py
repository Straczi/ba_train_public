
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import evaluate # type: ignore
import numpy as np
from peft import PeftConfig, PeftModel
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, TextClassificationPipeline

from domain import BenchmarkResult, ValidationData


accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def _labels2ids(true_labels: list[str], predicted_labels: list[str]):
    #this conversion is needed, since compute needs ids to compare
    unique_labels = set(true_labels + predicted_labels)
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    true_labels_id = [label2id[label] for label in true_labels] 
    predicted_labels_id = [label2id[label] for label in predicted_labels]
    return true_labels_id, predicted_labels_id
   

def compute_performance(pipe: TextClassificationPipeline, val_data: ValidationData):
    results = pipe(val_data["texts"])
    predicted_labels = [result['label'] for result in results]
    true_labels_id, predicted_labels_id = _labels2ids(val_data["true_labels"], predicted_labels)
    f1 = f1_metric.compute(predictions=predicted_labels_id, references=true_labels_id, average="weighted")
    acc = accuracy_metric.compute(predictions=predicted_labels_id, references=true_labels_id)
    return f1, acc

def compute_size(pipe: TextClassificationPipeline):
    with  TemporaryDirectory() as tempdirname:
        temp_model_path = Path(tempdirname + '/model.pt')
        state_dict = pipe.model.state_dict()
        torch.save(state_dict, temp_model_path)
        size_mb = temp_model_path.stat().st_size / (1024 * 1024)
        return size_mb    
    return -1
    

def compute_latency(pipe: TextClassificationPipeline, queries: list[str], n=1, warmup_n = 10):
    warmup_n = min(len(queries), warmup_n)    
    
    latencies = []
    
    #warmup 
    for i in range(warmup_n):
        _ = pipe(queries[i])
    
    #actual benchmark
    for _ in range(n):
        for query in queries:
            start_time = perf_counter()
            _ = pipe(query)
            latency = perf_counter() - start_time
            latencies.append(latency)
    
    mean_latency = np.mean(latencies)
    latency_std = np.std(latencies)
    return mean_latency, latency_std

def _is_lora_model(model_source: Path):
    adapter_config = model_source / "adapter_config.json"
    return adapter_config.exists()


def _load_pipeline(model_source: Path) -> TextClassificationPipeline:
    config = AutoConfig.from_pretrained(str(model_source))

    tokenizer = AutoTokenizer.from_pretrained(str(model_source))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if _is_lora_model(model_source): # currently there are no LORA models used, but this is kept just in case
        peft_config = PeftConfig.from_pretrained(str(model_source))
        print("LORA DETECTED")
        model = AutoModelForSequenceClassification.from_pretrained(
            peft_config.base_model_name_or_path,
            num_labels=len(config.id2label),
            id2label=config.id2label,
            label2id=config.label2id
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model = PeftModel.from_pretrained(model, str(model_source))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_source))
        
        
    # prefer MPS or CUDA over CPU: 0=> MPS/CUDA, -1 => CPU
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        device_ind = 0
    else:
        device_ind = -1

    return TextClassificationPipeline(model=model, tokenizer=tokenizer, device=device_ind, truncation=True)

def _load_validation_data(eval_data_location: Path) -> ValidationData:
    with open(eval_data_location, 'r') as f:
        data = json.load(f)
    texts = [item["content"] for item in data]
    labels = [item["sentiment"] for item in data]
    return {
        "texts": texts,
        "true_labels": labels
    }

def benchmark_model(model_location: Path, eval_data_location:Path, skip_size=True, skip_latency=True) -> BenchmarkResult:
    pipe = _load_pipeline(model_location)
    val_data = _load_validation_data(eval_data_location)
    
    f1, acc= compute_performance(pipe, val_data)
    size = compute_size(pipe) if not skip_size else 0
    mean_latency, latency_std = compute_latency(pipe, val_data["texts"], n=10, warmup_n=100) if not skip_latency else (0,0)
    
    return {
        "f1" : f1["f1"],
        "accuracy" : acc['accuracy'],
        "size": size,
        "mean_latency": mean_latency,
        "std_latency": latency_std,
        "name": model_location.name 
    }

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("please provide a path to the model and the eval. data!")
        sys.exit(1)
    model_location = Path(sys.argv[1])
    eval_data_location = Path(sys.argv[2])
    
    result = benchmark_model(model_location, eval_data_location)
    print(result)
    