from peft import LoraConfig, TaskType
from transformers import TrainingArguments

def get_default_train_args(seed = 42) -> TrainingArguments:
   return TrainingArguments(
        output_dir="model-output",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=10, 
        weight_decay=0.01, 
        eval_strategy="epoch",
        save_strategy="best",
        load_best_model_at_end=True,
        push_to_hub=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        use_cpu=False,
        full_determinism=True,
        seed=seed
        
    )
   
def get_lora_config():
   return LoraConfig(
      task_type=TaskType.SEQ_CLS, inference_mode=False, r=8, lora_alpha=16, lora_dropout=0.1
   )
