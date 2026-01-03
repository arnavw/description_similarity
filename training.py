import os
import random
import sys
from typing import Any

import numpy as np
import torch
import wandb
from config import Config
from info_nce import info_nce_loss
from precision_manager import MixedPrecisionManager
from pytorch_metric_learning import miners
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def encode_batch(model, device, input_ids, pooling: str = "mean") -> torch.Tensor:
    input_ids = input_ids.to(device)
    features = model(**input_ids)[0]

    if pooling == "mean":
        features = torch.sum(
            features[:, 1:, :] * input_ids["attention_mask"][:, 1:].unsqueeze(-1), dim=1
        ) / torch.clamp(
            torch.sum(input_ids["attention_mask"][:, 1:], dim=1, keepdim=True),
            min=1e-9,
        )
    elif pooling == "cls":
        features = features[:, 0, :]
    elif pooling == "mean+cls":
        # concatenate the mean and cls features. when calcualting the mean, ignore the cls token.
        mean_features = torch.sum(
            features[:, 1:, :] * input_ids["attention_mask"][:, 1:].unsqueeze(-1), dim=1
        ) / torch.clamp(
            torch.sum(input_ids["attention_mask"][:, 1:], dim=1, keepdim=True),
            min=1e-9,
        )
        cls_features = features[:, 0, :]
        features = torch.cat([mean_features, cls_features], dim=1)

    return features


def add_special_tokens(tokenizer):
    special_tokens_dict = {
        "additional_special_tokens": ["[query]", "[text]", "[title]"]
    }
    tokenizer.add_special_tokens(special_tokens_dict)
    return tokenizer


def load_model(cache_path: str) -> tuple[torch.nn.Module, Any]:
    encoder = AutoModel.from_pretrained(cache_path)
    tokenizer = AutoTokenizer.from_pretrained(cache_path, use_fast=True)

    tokenizer = add_special_tokens(tokenizer)
    encoder.resize_token_embeddings(len(tokenizer))

    return encoder, tokenizer


def record_negatives(anchors, positives, negative_idx):
    pos2neg = []
    for i, neg_ind in enumerate(negative_idx):
        pos2neg.append((anchors[i], positives[i], positives[neg_ind]))
    random.shuffle(pos2neg)
    # for i in range(10):
    #     print(f"sentence: {pos2neg[i][0]}")
    #     print(f"positive: {pos2neg[i][1]}")
    #     print(f"negative: {pos2neg[i][2]}")
    #     print("---------------------")


def collate_fn_wrapper(tokenizer):
    def collate_fn(batch):
        return custom_collate(batch, tokenizer)

    return collate_fn


def custom_collate(batch, tokenizer):
    sentences = [
        (
            f"[title] {item['title'][:200]} [text] {item['textcontent'][:2000]}"
            if item["title"]
            else f"[text] {item['textcontent'][:2000]}"
        )
        for item in batch
    ]
    good_examples = [f"[query] {random.choice(item['good'])}" for item in batch]
    bad_examples = [f"[query] {random.choice(item['bad'])}" for item in batch]

    sentences_tokenized = tokenizer(
        sentences,
        padding=True,
        max_length=368,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    good_tokenized = tokenizer(
        good_examples,
        max_length=368,
        padding=True,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    bad_tokenized = tokenizer(
        bad_examples,
        max_length=368,
        padding=True,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    )

    return {
        "sentence": sentences_tokenized,
        "good": good_tokenized,
        "bad": bad_tokenized,
    }


def train(config: Config, dataset):
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    torch.cuda.manual_seed_all(12345)

    assert config.bsize % config.nranks == 0, (config.bsize, config.nranks)
    config.bsize = config.bsize // config.nranks

    print(f"bsize: {config.bsize} per process", flush=True)

    device = torch.device(device="cuda")
    is_main: bool = config.rank == 0
    model, tokenizer = load_model(config.cache_path)

    embedding_shape = model.config.hidden_size
    linear_projection = torch.nn.Linear(embedding_shape, embedding_shape)

    model.to(device)
    linear_projection.to(device)

    model.train()

    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[config.rank],
        output_device=config.rank,
        find_unused_parameters=True,
    )

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(linear_projection.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    amp = MixedPrecisionManager(activated=config.amp)
    print(f"amp: {config.amp}, amp_dtype: {config.amp_dtype}", flush=True)

    os.makedirs(config.save_dir, exist_ok=True)

    train_dataset = dataset

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=config.nranks,
        rank=config.rank,
        shuffle=False,
        drop_last=False,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.bsize,
        sampler=train_sampler,
        collate_fn=collate_fn_wrapper(tokenizer),
        pin_memory=True,
        num_workers=0,
        drop_last=False,
    )
    print(f"training on {len(train_dataset)} examples", flush=True)  # type: ignore

    if config.linear_is_unit:
        linear_projection.weight.data = torch.eye(embedding_shape)
        linear_projection.bias.data = torch.zeros(embedding_shape)
        linear_projection.requires_grad = False  # type: ignore
    else:
        linear_projection.requires_grad = True  # type: ignore

    if config.update_only_last_layers:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.encoder.layer[-1].parameters():
            param.requires_grad = True

    if config.bitfit:  # update only bias terms
        params_and_names = [(name, param) for name, param in model.named_parameters()]
        for name, p in params_and_names:
            # freeze parameters which are not bias terms and not embeddings
            # check if embedding
            vocab_size = tokenizer.vocab_size
            if len(p.shape) > 1 and (
                (not config.update_embeddings_in_bitfit)
                or (
                    config.update_embeddings_in_bitfit
                    and (not p.shape[0] == vocab_size)
                )
            ):
                p.requires_grad = False
            else:
                p.requires_grad = True

            # if it's layer 11, then freeze all parameters
            if config.update_last_layer and "layer.11" in name:
                print("Updating last layer", flush=True)
                p.requires_grad = True

    if config.freeze_embeddings:  # feeze the word embeddings
        for p in model.parameters():
            # freeze parameters which are not bias terms and not embeddings
            # check if embedding
            vocab_size = tokenizer.vocab_size
            if len(p.shape) > 1 and (p.shape[0] == vocab_size):
                p.requires_grad = False
                print("Freezed word embedddings", flush=True)
            else:
                p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = True

    best_loss = 1000
    mean_loss = []
    miner = miners.BatchHardMiner()
    triplet_loss = torch.nn.TripletMarginLoss(margin=config.hard_negatives_margin, p=2)

    # if is_main:
    #     wandb_run = wandb.init(
    #         project=config.wandb_project,
    #         name=config.wandb_run_name,
    #         config=config.model_dump(
    #             mode="json", exclude={"wandb_project", "wandb_run_name", "amp_dtype"}
    #         ),
    #     )

    for epoch in tqdm(range(config.epochs), desc="epochs", file=sys.stdout):
        train_sampler.set_epoch(epoch)
        for i, batch in enumerate(
            tqdm(train_dataloader, desc=f"rank {config.rank} batches", file=sys.stdout)
        ):
            optimizer.zero_grad()

            anchors = batch["sentence"].to(device)
            positives = batch["good"].to(device)
            gold_negatives = batch["bad"].to(device)

            with amp.context(dtype=config.amp_dtype):
                positive_features = encode_batch(
                    model=model,
                    device=device,
                    input_ids=positives,
                    pooling=config.pooling,
                )
                sentence_features = encode_batch(
                    model=model,
                    device=device,
                    input_ids=anchors,
                    pooling=config.pooling,
                )
                negative_features = encode_batch(
                    model=model,
                    device=device,
                    input_ids=gold_negatives,
                    pooling=config.pooling,
                )

                if config.late_interaction:
                    cls_part = sentence_features[:, 768:]
                    cls_part = cls_part * positive_features

                    if not config.gating:
                        sentence_features = torch.cat(
                            [sentence_features[:, :768], cls_part], dim=1
                        )
                        sentence_features = sentence_features.reshape(
                            sentence_features.shape[0], 2, 768
                        )
                        sentence_features, _ = torch.max(sentence_features, dim=1)
                    else:
                        cls_part = torch.sigmoid(cls_part)
                        mean_part = sentence_features[:, :768]
                        mean_part = mean_part * cls_part
                        sentence_features = mean_part

                # embeddings = torch.cat([sentence_features, positive_features], dim=0)

                # with torch.no_grad():
                #     labels = torch.arange(config.bsize).to(device)
                #     batch_labels = torch.cat([labels, labels]).to(device)
                #     hard_pairs = miner(embeddings, batch_labels)
                #     hard_pairs_idx = hard_pairs[-1][len(sentence_features) :] - len(
                #         sentence_features
                #     )

                loss = info_nce_loss(positive_features, sentence_features)
                loss += config.hard_negatives_weight * triplet_loss(
                    sentence_features, positive_features, negative_features
                )

            amp.backward(loss)
            amp.step(model, optimizer)

            # mean_loss.append(loss.detach().cpu().numpy().item())

            # if is_main and i % 10 == 0:
            #     mean_loss_val = np.mean(mean_loss)

            #     # print(f"epoch: {epoch}, batch: {i}, loss: {mean_loss_val}", flush=True)
            #     wandb.log(
            #         {
            #             "loss": mean_loss_val,
            #             "epoch": epoch,
            #             "batch": i,
            #         }
            #     )

            #     mean_loss = []
            #     # record_negatives(
            #     #     positives, anchors, hard_pairs_idx.detach().cpu().numpy()
            #     # )

            #     # update if not none and better
            #     if mean_loss_val < best_loss:
            #         best_loss = mean_loss_val
            #         print("saving model", flush=True)
            #         torch.save(
            #             model.cpu().state_dict(),
            #             f"{config.save_dir}/model.pt",
            #         )
            #         torch.save(
            #             linear_projection.cpu().state_dict(),
            #             f"{config.save_dir}/linear_projection.pt",
            #         )

            #         model.to(device)
            #         linear_projection.to(device)

    if is_main:
        torch.save(
            model.cpu().state_dict(),
            f"{config.save_dir}/model.pt",
        )
        torch.save(
            linear_projection.cpu().state_dict(),
            f"{config.save_dir}/linear_projection.pt",
        )

        wandb.finish()
