import json
from pathlib import Path
from datasets import Dataset  # type: ignore
from transformers import AutoModelForSequenceClassification

from domain import TrainingData

def get_training_data(data_location: Path, tokenizer, test_size = 0.25, dataset_split_seed= 42) -> TrainingData:
   dataset = _build_dataset(data_location)
   label_to_id, id_to_label = _get_label_id_maps(dataset)
   
   dataset = dataset.map(lambda x: {"label": label_to_id[x["label"]]})
   split_dataset = dataset.train_test_split(test_size=test_size, seed=dataset_split_seed)
   
   train_ds = split_dataset['train']
   test_ds = split_dataset['test']

   train_ds = _tokenize_dataset(train_ds, tokenizer)
   test_ds = _tokenize_dataset(test_ds, tokenizer)
   return {
      "test_set": test_ds,
      "train_set": train_ds,
      "id_to_label": id_to_label,
      "label_to_id": label_to_id
   }


def _tokenize_dataset(dataset, tokenizer):
   def preprocess_function(examples):
      return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
   return dataset.map(preprocess_function, batched=True)

def get_model(model_id: str, training_data: TrainingData, tokenizer):
   num_labels = len(training_data["id_to_label"])
   model = AutoModelForSequenceClassification.from_pretrained(
      model_id, num_labels=num_labels, id2label=training_data["id_to_label"], label2id=training_data["label_to_id"],  ignore_mismatched_sizes=True
   )
   model.to("mps")
   model.float()
   # Set model's pad_token_id to match tokenizer -> was needed for some models
   model.config.pad_token_id = tokenizer.pad_token_id
      
   return model

def _prepare_data(json_data):
   data_list = []
   for data_entry in json_data:
      data_list.append({
         'label' : data_entry['sentiment'],
         'text' : data_entry["content"]
      })
   return data_list


def _build_dataset(train_data_location: Path):
   with open(train_data_location, 'r') as f:
      json_data = json.load(f)
   data_list = _prepare_data(json_data)
   processed_dataset = Dataset.from_list(data_list)
   return processed_dataset


def _get_label_id_maps(dataset: Dataset):
   unique_labels = dataset.unique("label")
   label2id = {label: idx for idx, label in enumerate(sorted(unique_labels))}
   id2label = {idx: label for label, idx in label2id.items()}
   return label2id, id2label