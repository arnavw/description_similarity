"""Training configuration"""

import yaml
from pydantic_settings import BaseSettings


class Config(BaseSettings):
    bsize: int = None
    epochs: int = None
    hard_negatives_weight: float = 0.1
    hard_negatives_margin: float = 1.0
    temperature: float = 0.1
    seed: int = None
    dataset_name: str = None
    dataset_split: str = "train"
    model_name: str = None
    anchor_prefix_token: str = "[unused1]"
    doc_prefix_token: str = "[unused2]"
    anchor_max_len: int = 128
    doc_max_len: int = 256
    proj_dim: int = 768
    dtype: str = "bfloat16"
    learning_rate: float = None
    weight_decay: float = None
    use_wandb: bool = False
    wandb_project: str = None
    wandb_run_name: str = None
    hf_repo_id: str = None

    @classmethod
    def from_yaml(cls, path) -> "Config":
        with open(path) as f:
            cfg = yaml.safe_load(f)

        return cls.model_validate(cfg)
