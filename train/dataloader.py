"""Data loading for contrastive training.

StreamingDataset which handles DDP sharding

Dimension key: B=batch, P=positives, N=negatives, S=seq_len
"""

import functools

import torch
from streaming import StreamingDataset
from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from train.config import Config


def make_tok(tok: PreTrainedTokenizerFast, prefix: str, prefix_id: int):
    backend = Tokenizer.from_str(tok.backend_tokenizer.to_str())
    backend.post_processor = TemplateProcessing(
        single=f"{tok.cls_token} {prefix} $A {tok.sep_token}",
        special_tokens=[
            (tok.cls_token, tok.cls_token_id),
            (tok.sep_token, tok.sep_token_id),
            (prefix, prefix_id),
        ],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        cls_token=tok.cls_token,
        sep_token=tok.sep_token,
        pad_token=tok.pad_token,
        unk_token=tok.unk_token,
        mask_token=tok.mask_token,
    )


class ContrastiveTokenizer:
    def __init__(
        self,
        model_name: str,
        anchor_max_len: int,
        doc_max_len: int,
        anchor_prefix: str,
        doc_prefix: str,
    ):
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        self.anchor_max_len = anchor_max_len
        self.anchor_prefix_id = self.tok.convert_tokens_to_ids(anchor_prefix)
        assert isinstance(self.anchor_prefix_id, int), self.anchor_prefix_id

        self.doc_max_len = doc_max_len
        self.doc_prefix_id = self.tok.convert_tokens_to_ids(doc_prefix)
        assert isinstance(self.doc_prefix_id, int), self.doc_prefix_id

        self.anchor_tokenizer = make_tok(self.tok, anchor_prefix, self.anchor_prefix_id)
        self.doc_tokenizer = make_tok(self.tok, doc_prefix, self.doc_prefix_id)

    def tokenize_anchors(self, anchors: list[str]):
        return self.anchor_tokenizer(
            anchors,
            padding=True,
            truncation=True,
            max_length=self.anchor_max_len,
            return_tensors="pt",
        )

    def tokenize_docs(self, docs: list[str]) -> dict[str, torch.Tensor]:
        return self.doc_tokenizer(
            docs,
            padding=True,
            truncation=True,
            max_length=self.doc_max_len,
            return_tensors="pt",
        )


def collate(batch: list[dict], tokenizer: ContrastiveTokenizer):
    """Collate with all positives and negatives per anchor.

    Returns flattened tensors plus indices mapping each positive/negative back to its anchor.
    """
    anchors = [item["sentence"] for item in batch]

    all_positives = []
    all_negatives = []
    positive_to_anchor = []
    negative_to_anchor = []

    for anchor_idx, item in enumerate(batch):
        for pos in item["good"]:
            all_positives.append(pos)
            positive_to_anchor.append(anchor_idx)
        for neg in item["bad"]:
            all_negatives.append(neg)
            negative_to_anchor.append(anchor_idx)

    anchor_tokens = tokenizer.tokenize_anchors(anchors)
    positive_tokens = tokenizer.tokenize_docs(all_positives)
    negative_tokens = tokenizer.tokenize_docs(all_negatives)

    return {
        "anchor_ids_BS": anchor_tokens["input_ids"],
        "anchor_mask_BS": anchor_tokens["attention_mask"],
        "positive_ids_PS": positive_tokens["input_ids"],
        "positive_mask_PS": positive_tokens["attention_mask"],
        "negative_ids_NS": negative_tokens["input_ids"],
        "negative_mask_NS": negative_tokens["attention_mask"],
        "positive_to_anchor_P": torch.tensor(positive_to_anchor, dtype=torch.long),
        "negative_to_anchor_N": torch.tensor(negative_to_anchor, dtype=torch.long),
    }


def build_dataloader(config: Config, world_size: int) -> DataLoader:
    tokenizer = ContrastiveTokenizer(
        config.model_name,
        anchor_max_len=config.anchor_max_len,
        doc_max_len=config.doc_max_len,
        anchor_prefix=config.anchor_prefix_token,
        doc_prefix=config.doc_prefix_token,
    )
    collate_fn = functools.partial(collate, tokenizer=tokenizer)

    dataset = StreamingDataset(
        remote=f"hf://datasets/{config.dataset_name}/{config.dataset_split}/",
        local=f"/tmp/mds_cache/{config.dataset_name.replace('/', '_')}/{config.dataset_split}",
        shuffle=True,
        shuffle_seed=config.seed,
        batch_size=config.bsize // world_size,
        allow_unsafe_types=True,
    )

    return DataLoader(
        dataset,
        batch_size=config.bsize // world_size,
        collate_fn=collate_fn,
        num_workers=8,
        prefetch_factor=2,
        pin_memory=True,
        persistent_workers=True,
    )


if __name__ == "__main__":
    cfg = Config.from_yaml("train/jobs/abstract-sim-paper.yaml")
    dataloader = build_dataloader(cfg)
    for batch in dataloader:
        print(batch)
        break
