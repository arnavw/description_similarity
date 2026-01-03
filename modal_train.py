import os
import shutil
import time

import torch
from config import Config
from datasets import load_dataset, load_from_disk
from launcher import Launcher
from modal import App, Image, Secret, Volume, gpu
from training import add_special_tokens, load_model, train

GPU_CONFIG = gpu.A100(count=4, size="80GB")
CHECKPOINT_VOLUME = Volume.from_name("checkpoints")
MODEL = "microsoft/mpnet-base"
CHECKPOINT_DIR = "/checkpoints"
CACHE_PATH = "/cache"
SAVE_DIR = f"{CHECKPOINT_DIR}/triplets-mpnet"

DATASET_NAME = "triplets_dataset"
DATASET_DIR = "/data"
DATASET_VOLUME = Volume.from_name("dataset-testing")

WANDB_PROJECT = f"{MODEL}-finetune"
WANDB_RUN = f"{MODEL}-finetune-{time.strftime('%Y%m%d-%H%M%S')}"

app = App("mpnet-base-finetune")


def download_model():
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    add_special_tokens(tokenizer)

    model = AutoModel.from_pretrained(MODEL)
    model.resize_token_embeddings(len(tokenizer))

    tokenizer.save_pretrained(CACHE_PATH, safe_serialization=True)
    model.save_pretrained(CACHE_PATH, safe_serialization=True)


image = (
    Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.10")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system --compile-bytecode pydantic==2.7.2 fastapi==0.111.0 wandb datasets torch pytorch_metric_learning transformers sentencepiece tqdm"
    )
    .run_function(download_model)
    # .env({"NCCL_DEBUG": "INFO"})
)


@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={CHECKPOINT_DIR: CHECKPOINT_VOLUME, DATASET_DIR: DATASET_VOLUME},
    secrets=[Secret.from_name("wandb")],
    timeout=86400,
)
def run_train():
    config = Config(
        checkpoint_dir=CHECKPOINT_DIR, cache_path=CACHE_PATH, save_dir=SAVE_DIR
    )
    train_dataset = load_from_disk(f"{DATASET_DIR}/{DATASET_NAME}")

    launcher = Launcher(train, config)
    launcher.launch(train_dataset)


@app.function(
    image=image,
    volumes={CHECKPOINT_DIR: CHECKPOINT_VOLUME},
    timeout=600,
)
def convert_to_hf():
    config = Config(
        checkpoint_dir=CHECKPOINT_DIR, cache_path=CACHE_PATH, save_dir=SAVE_DIR
    )

    save_dir = f"{config.save_dir}/hf"

    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    model, tokenizer = load_model(config.cache_path)

    state_dict = torch.load(f"{config.save_dir}/model.pt")
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    print("saved")

    CHECKPOINT_VOLUME.commit()



@app.local_entrypoint()
def main():
    run_train.remote()
    convert_to_hf.remote()
