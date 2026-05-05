import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from transformers import set_seed

def delete_checkpoints(output_location: str):
   output_path = Path(output_location)
   for checkpoint_dir in output_path.glob("checkpoint-*"):
      if checkpoint_dir.is_dir():
         shutil.rmtree(checkpoint_dir)
         print(f"Deleted checkpoint: {checkpoint_dir}")


def enable_determinism(seed = 42):
   random.seed(seed)
   np.random.seed(seed)
   torch.manual_seed(seed)
   torch.use_deterministic_algorithms(True)
   #so all of the above should be set in set_seed, but still are here just in case
   set_seed(seed)

def build_random_name() -> str:
   script_dir = Path(__file__).parent.parent
   adj_file = script_dir / "naming_lists" / "adjectives.json"
   animal_file = script_dir / "naming_lists" / "animals.json"
   
   with open(adj_file, 'r') as f:
      adjectives = json.load(f)
   with open(animal_file, 'r') as f:
      animals = json.load(f)
   
   workspace_root = script_dir.parent
   
   # Keep trying until we find a unique name
   max_attempts = 1000
   for _ in range(max_attempts):
      adjective = random.choice(adjectives)
      animal = random.choice(animals)
      name = f"{adjective}-{animal}"
      
      folder_path = workspace_root / name
      if not folder_path.exists():
         print(f"Generated unique name: {name}")
         return name
   
   # Fallback if somehow all combinations exist
   raise ValueError(f"Could not generate unique name after {max_attempts} attempts")