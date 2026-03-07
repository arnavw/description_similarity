"""Contrastive model built on ModernBERT. InfoNCE + TripletMarginLoss.

Dimension key: B=batch, P=positives, N=negatives, S=seq_len, H=hidden, E=embed
"""

import torch
from transformers import ModernBertConfig, ModernBertModel, ModernBertPreTrainedModel

from train.config import Config


class ContrastiveModernBert(ModernBertPreTrainedModel):
    def __init__(self, model_config: ModernBertConfig, cfg: Config):
        super().__init__(model_config)
        self.model = ModernBertModel(model_config)

        self.temperature = cfg.temperature
        self.triplet_weight = cfg.hard_negatives_weight
        self.triplet_loss_fn = torch.nn.TripletMarginLoss(
            margin=cfg.hard_negatives_margin
        )

        self.proj = torch.nn.Linear(
            model_config.hidden_size,
            cfg.proj_dim,
            bias=False,
            dtype=getattr(torch, cfg.dtype),
        )

        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, torch.nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(
        self,
        anchor_ids_BS,
        anchor_mask_BS,
        positive_ids_PS,
        positive_mask_PS,
        negative_ids_NS,
        negative_mask_NS,
        positive_to_anchor_P,
        negative_to_anchor_N,
    ) -> torch.Tensor:
        anchor_BE = self.embed(anchor_ids_BS, anchor_mask_BS)
        positive_PE = self.embed(positive_ids_PS, positive_mask_PS)
        negative_NE = self.embed(negative_ids_NS, negative_mask_NS)

        # Embeddings are already L2 normalized
        sim_to_anchors_PB = positive_PE @ anchor_BE.T / self.temperature
        sim_to_pos_PP = positive_PE @ positive_PE.T / self.temperature
        mask_PP = torch.eye(
            positive_PE.size(0), dtype=torch.bool, device=positive_PE.device
        )
        sim_to_pos_PP = sim_to_pos_PP.masked_fill(mask_PP, float("-inf"))
        sim_PX = torch.cat([sim_to_anchors_PB, sim_to_pos_PP], dim=1)
        info_nce = torch.nn.functional.cross_entropy(sim_PX, positive_to_anchor_P)

        anchor_for_pos_PE = anchor_BE[positive_to_anchor_P]
        anchor_for_neg_NE = anchor_BE[negative_to_anchor_N]

        min_len = min(positive_PE.size(0), negative_NE.size(0))
        triplet_loss = self.triplet_loss_fn(
            anchor_for_pos_PE[:min_len],
            positive_PE[:min_len],
            negative_NE[:min_len],
        )

        return info_nce + self.triplet_weight * triplet_loss

    def embed(self, ids_BS, mask_BS):
        h_BSH = self.model(ids_BS, mask_BS).last_hidden_state
        h_BSE = self.proj(h_BSH)

        # Mean pool all tokens
        mask_BS1 = mask_BS.unsqueeze(-1).float()
        h_BE = (h_BSE * mask_BS1).sum(dim=1) / mask_BS1.sum(dim=1).clamp(min=1e-9)

        return torch.nn.functional.normalize(h_BE, p=2, dim=-1)


def build_model(cfg: Config):
    model_config = ModernBertConfig.from_pretrained(
        cfg.model_name,
        tie_word_embeddings=False,
        reference_compile=torch.cuda.is_available(),
        revision="main",
    )
    model = ContrastiveModernBert.from_pretrained(
        cfg.model_name,
        config=model_config,
        cfg=cfg,
        # attn_implementation="flash_attention_2",
        dtype=getattr(torch, cfg.dtype),
        use_safetensors=True,
        revision="main",
    )

    print(f"Loaded {cfg.model_name} from HF")
    print(f"Model dtype: {model.dtype}")

    return model
