# ba_train_inference

## code/

Training, benchmarking and utility scripts used for data preprocessing, fine-tuning and model eval.

- **training.py**: Core training loop: fine-tunes a pretrained model with HuggingFace Trainer
- **failsave_training.py**: Wraps training in a separate process with automatic retry to recover from OOM or crashes.
- **train_arg_shuffler.py**: Contains an implementation for grid search.
- **train_configs.py**: Default TrainingArguments and LoRA (PeftConfig) presets.
- **data_pre_pro.py**: Preprocesses raw JSON data: cleans whitespace and deduplicates entries.
- **data_prep_util.py**: Builds Datasets from JSON, handles label mapping, tokenization and train/test splitting.
- **benchmark.py**: Benchmarks a trained model on validation data and computes accuracy metrics.
- **shuffle_benchmark.py**: Iterates over all model directories, benchmarks each, and saves grouped results to benchmark_results.json.
- **grid_conf_inference.py**: Loads all models from with the same gridsearch hyperparameter-configuration, benchmarks each, averages confusion matrices and per-label stats.
- **shuf_bench_eval.py**: Visualizes benchmark results as box plots (accuracy by hyperparameter config).
- **text_visu.py**: Contains util functions for Terminal pretty-printing: colored text and formatted confusion-matrix / results tables.
- **domain.py**: Contains used data classes.
- **util.py**: General utilities: checkpoint cleanup, deterministic seeding, random name generator for training runs.

## processed_additional_data/

Additional labeled datasets split by task category, used to augment the base training data.

- **RELABELED_ALL_CHAT.json**: General chat/conversation samples.
- **RELABELED_ALL_CODING_TASK.json**: Coding task related samples.
- **RELABELED_ALL_DATA_ANALYSIS.json**: Data analysis related samples.
- **RELABELED_ALL_PLOT_OTHER_VISU.json**: Plot and visualization related samples.
- **RELABELED_ALL_TABLE_VISU.json**: Table visualization related samples.

## naming_lists/

Word lists used by the random name generator (`util.py`) to create unique, human-readable training run names.

- **adjectives.json**: List of adjectives.
- **animals.json**: List of animal names.

