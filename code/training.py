from __future__ import annotations
import gc
import json
from pathlib import Path
import sys
import inquirer  # type: ignore
import numpy as np
import evaluate  # type: ignore
import torch
from transformers import (
   AutoTokenizer,
   DataCollatorWithPadding,
   Trainer,
   TrainingArguments,
)

from util import build_random_name, delete_checkpoints, enable_determinism
from domain import PretrainedModels, SubsetTrainArgs
from data_prep_util import get_model, get_training_data
from train_configs import get_default_train_args

#load this once, so they don't have to be loaded every epoch
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def train(train_data_location: Path, model_id: str, output_dir: str | None = None, training_args = None, seed=42, test_size=0.25):
   enable_determinism(seed)
   tokenizer = AutoTokenizer.from_pretrained(model_id)
   
   if tokenizer.pad_token is None:
   # models that don't have a pad token by default, set it to eos_token
      tokenizer.pad_token = tokenizer.eos_token
   
   training_data = get_training_data(train_data_location, tokenizer, dataset_split_seed=seed, test_size=test_size)
   model = get_model(model_id, training_data, tokenizer) 
   
   if not training_args:
      training_args = get_default_train_args()
   
   if output_dir:
      training_args.output_dir = output_dir
   
   
   trainer = Trainer(
      model=model,
      args=training_args,
      train_dataset=training_data["train_set"],
      eval_dataset=training_data["test_set"],
      data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
      compute_metrics=_compute_metrics,
      optimizers=(torch.optim.AdamW(model.parameters(), lr=4e-5), None)
   )
   
   resume_from_checkpoint = False
   # Resume if output_dir already contains checkpoints
   if output_dir and Path(training_args.output_dir).exists():
      checkpoint_dirs = [
         p for p in Path(training_args.output_dir).iterdir()
         if p.is_dir() and p.name.startswith("checkpoint-")
      ]
      if checkpoint_dirs:
         resume_from_checkpoint = True

   trainer.train(resume_from_checkpoint=resume_from_checkpoint)
   trainer.save_model()
   _save_training_args(training_args, seed)

   eval_results = trainer.evaluate()
   print("Eval:", eval_results)

   delete_checkpoints(training_args.output_dir)

   if torch.backends.mps.is_available():
      torch.mps.empty_cache()
   gc.collect()

   return eval_results

def _save_training_args(training_args: TrainingArguments, seed):
   subset_train_args: SubsetTrainArgs = {
      "learn_rate": training_args.learning_rate,
      "batch_size": training_args.train_batch_size,
      "epochs": int(training_args.num_train_epochs),
      "weight_decay": training_args.weight_decay,
      "seed": seed
   }
   
   with open(f"{training_args.output_dir}/train_args.json", "w") as f:
      json.dump(subset_train_args, f, indent=2)

def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="weighted")["f1"]
    return {"accuracy": acc, "f1": f1}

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
   train(data_location, model_id, output_dir=output_dir)