import os
import random
import time
from typing import Callable

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from config import Config

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ALREADY_INITALIZED = False


def init(rank):
    nranks = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"])
    nranks = max(1, nranks)
    is_distributed = (nranks > 1) or ("WORLD_SIZE" in os.environ)

    global ALREADY_INITALIZED
    if ALREADY_INITALIZED:
        return nranks, is_distributed

    ALREADY_INITALIZED = True

    if is_distributed and torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"nranks = {nranks} \t num_gpus = {num_gpus} \t device={rank % num_gpus}")

        torch.cuda.set_device(rank % num_gpus)
        dist.init_process_group(backend="nccl", init_method="env://")

    return nranks


class Launcher:
    def __init__(self, callee: Callable, config: Config, return_all: bool = False):
        self.callee: Callable = callee
        self.return_all: bool = return_all
        self.config: Config = config

    def launch(self, *args):
        return_value_queue = mp.Queue()
        rng = random.Random(time.time())
        port = str(12355 + rng.randint(0, 1000))
        all_procs = []

        for new_rank in range(0, self.config.nranks):
            new_config = self.config.model_copy(deep=True, update={"rank": new_rank})
            args_ = (self.callee, port, return_value_queue, new_config, *args)
            all_procs.append(mp.Process(target=setup_new_process, args=args_))

        torch.cuda.empty_cache()

        for proc in all_procs:
            print("Starting...")
            proc.start()

        return_values = sorted([return_value_queue.get() for _ in all_procs])
        return_values = [val for rank, val in return_values]

        if not self.return_all:
            return_values = return_values[0]

        for proc in all_procs:
            proc.join()
            print("Joined...")

        return return_values


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_new_process(
    callee: Callable, port: str, return_value_queue: mp.Queue, config: Config, *args
):
    set_seed(12345)

    rank, nranks = config.rank, config.nranks

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = port
    os.environ["WORLD_SIZE"] = str(config.nranks)
    os.environ["RANK"] = str(config.rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, config.gpus[:nranks]))

    nranks_ = init(rank)
    assert nranks_ == nranks

    return_val = callee(config, *args)

    return_value_queue.put((rank, return_val))
