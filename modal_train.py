import asyncio
import subprocess

import modal

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.12")
    .uv_sync(groups=["flash-attn"])
    .add_local_python_source("train")
    .add_local_dir("train/jobs", "/root/train/jobs")
)

app = modal.App(
    "similarity-experiments",
    image=image,
    secrets=[
        modal.Secret.from_name("arnav-hf-secret"),
        modal.Secret.from_name("wandb"),
    ],
)

GPU_COUNT = 4
GPU = f"H100:{GPU_COUNT}"
JOBS = ["abstract-sim-paper"]


@app.function(gpu=GPU, timeout=24 * 60 * 60)
async def train(job: str):
    process = subprocess.Popen(
        [
            "torchrun",
            f"--nproc_per_node={GPU_COUNT}",
            "train/main.py",
            f"train/jobs/{job}.yaml",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    for line in process.stdout:
        print(line, end="")
    process.wait()

    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, process.args)


@app.local_entrypoint()
async def main():
    await asyncio.gather(*[train.remote.aio(config) for config in JOBS])
