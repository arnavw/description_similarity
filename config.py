from pathlib import Path
import torch
from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    rank: int = 0
    use_gpu: bool = torch.cuda.is_available()
    nranks: int = torch.cuda.device_count()
    total_visible_gpus: int = torch.cuda.device_count()

    # training
    bsize: int = 908
    epochs: int = 10
    pooling: str = "mean"
    linear_is_unit: bool = True
    late_interaction: bool = False
    hard_negatives_weight: float = 0.1
    hard_negatives_margin: float = 1.0
    gating: bool = False
    one_encoder: bool = False
    bitfit: int = 0
    update_last_layer: int = 0
    update_embeddings_in_bitfit: bool = False
    freeze_sentence_encoder: bool = False
    update_only_last_layers: bool = False
    freeze_all: bool = False
    freeze_embeddings: bool = False

    # mixed precision
    amp: bool = True
    amp_dtype: torch.dtype = torch.bfloat16

    # optimizer
    learning_rate: float = 0.25 * 1e-4
    weight_decay: float = 1e-6

    # paths
    checkpoint_dir: str
    save_dir: str
    cache_path: str

    # wandb
    wandb_project: str = "abstract-mpnet"
    wandb_run_name: str = "default"

    @property
    def gpus(self) -> list[int]:
        value = list(range(self.total_visible_gpus))

        value = list(map(int, value))
        value = sorted(list(set(value)))

        assert all(
            device_idx in range(0, self.total_visible_gpus) for device_idx in value
        ), value

        return value
