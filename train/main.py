"""Training entrypoint.

Single/multi-GPU training with DeviceMesh DDP and wandb logging.
"""

import os
import time

import torch
import torch.distributed as dist
import wandb
from config import Config
from dataloader import build_dataloader
from modeling import build_model
from torch.amp import autocast
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR


def get_grad_norm(model: torch.nn.Module) -> float:
    """Compute total gradient L2 norm across all parameters."""
    total_norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm_sq += p.grad.data.float().pow(2).sum().item()
    return total_norm_sq**0.5


def get_memory_stats(device: torch.device) -> tuple[float, float]:
    """Return (reserved_gib, reserved_pct)."""
    if device.type != "cuda":
        return 0.0, 0.0
    reserved = torch.cuda.memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory
    return reserved / (1024**3), (reserved / total) * 100


def train(cfg: Config):
    """Train model. init → forward → loss → backward → step → log → checkpoint."""
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1

    if distributed:
        mesh = init_device_mesh("cuda", (world_size,))
        rank = mesh.get_local_rank()
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if rank == 0 and cfg.use_wandb:
        wandb.init(
            project=cfg.wandb_project, name=cfg.wandb_run_name, config=cfg.model_dump()
        )

    model = build_model(cfg).to(device)

    if rank == 0:
        w = model.proj.weight.data.float()
        print(
            f"proj.weight: shape={tuple(w.shape)} mean={w.mean():.6f} std={w.std():.6f} min={w.min():.6f} max={w.max():.6f}"
        )

    if distributed:
        model = DDP(model, device_ids=[rank])

    if rank == 0:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters: {total:,d} total, {trainable:,d} trainable")

    dataloader = build_dataloader(cfg, world_size)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=len(dataloader) * cfg.epochs,
    )

    amp_dtype = getattr(torch, cfg.dtype)
    step = 0
    last_log_time = time.perf_counter()
    samples_since_log = 0
    log_interval = 1

    for epoch in range(cfg.epochs):
        model.train()

        for batch in dataloader:
            step_start = time.perf_counter()
            batch = {k: v.to(device) for k, v in batch.items()}
            batch_size = batch["anchor_ids_BS"].size(0)

            optimizer.zero_grad()

            with autocast(device_type="cuda", dtype=amp_dtype):
                loss: torch.Tensor = model(**batch)

            loss.backward()
            grad_norm = get_grad_norm(model)
            optimizer.step()
            scheduler.step()
            step += 1
            samples_since_log += batch_size

            step_time_ms = (time.perf_counter() - step_start) * 1000

            if rank == 0 and step % log_interval == 0:
                now = time.perf_counter()
                elapsed = now - last_log_time
                sps = samples_since_log / elapsed  # samples per second
                reserved_gib, reserved_pct = get_memory_stats(device)

                print(
                    f"step: {step:5d}  "
                    f"loss: {loss.item():7.4f}  "
                    f"grad_norm: {grad_norm:7.4f}  "
                    f"memory: {reserved_gib:5.2f}GiB({reserved_pct:5.2f}%)  "
                    f"sps: {sps:,.0f}  "
                    f"ms/step: {step_time_ms:.1f}"
                )

                if cfg.use_wandb:
                    wandb.log(
                        {
                            "train/loss": loss.item(),
                            "train/grad_norm": grad_norm,
                            "train/lr": scheduler.get_last_lr()[0],
                            "throughput/samples_per_sec": sps,
                            "throughput/ms_per_step": step_time_ms,
                            "memory/reserved_gib": reserved_gib,
                            "memory/reserved_pct": reserved_pct,
                        },
                        step=step,
                    )

                last_log_time = now
                samples_since_log = 0

    if rank == 0:
        base_model = model.module if distributed else model
        if cfg.hf_repo_id:
            base_model.push_to_hub(cfg.hf_repo_id, commit_message="final")

    if rank == 0 and cfg.use_wandb:
        wandb.finish()

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    import sys

    cfg_path = sys.argv[1]
    cfg = Config.from_yaml(cfg_path)
    train(cfg)
