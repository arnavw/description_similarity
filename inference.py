from typing import Any, Literal
import numpy
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer
from colbert.modeling.colbert import colbert_score


def load_finetuned_model(
    repo_id: str,
) -> tuple[torch.nn.Module, Any]:
    encoder = AutoModel.from_pretrained(repo_id)
    tokenizer = AutoTokenizer.from_pretrained(repo_id)

    return encoder, tokenizer


# def load_finetuned_model():
#     sentence_encoder = AutoModel.from_pretrained("biu-nlp/abstract-sim-sentence")
#     query_encoder = AutoModel.from_pretrained("biu-nlp/abstract-sim-query")
#     tokenizer = AutoTokenizer.from_pretrained("biu-nlp/abstract-sim-sentence")

#     return tokenizer, query_encoder, sentence_encoder


def encode_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    sentences: list[str],
    device: str,
    pooling: str,
    type: str,
) -> torch.Tensor:
    if type == "query":
        prefix = "[query]"
    elif type == "text":
        prefix = "[title]"
    else:
        raise ValueError(f"Invalid type: {type}")

    sentences = [f"{prefix} {s}" for s in sentences]

    input_ids = tokenizer(
        sentences,
        padding=True,
        max_length=128,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    ).to(device)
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


model, tokenizer = load_finetuned_model(
    repo_id="/labeled-triplets-mpnet-fintetune"
)

relevant_sentences = [
    "Fingersoft's parent company is the Finger Group.",
    "WHIRC – a subsidiary company of Wright-Hennepin",
    "CK Life Sciences International (Holdings) Inc. (), or CK Life Sciences, is a subsidiary of CK Hutchison Holdings",
    "EM Microelectronic-Marin (subsidiary of The Swatch Group).",
    "The company is currently a division of the corporate group Jam Industries.",
    "Volt Technical Resources is a business unit of Volt Workforce Solutions, a subsidiary of Volt Information Sciences (currently trading over-the-counter as VISI.).",
]

irrelevant_sentences = [
    "The second company is deemed to be a subsidiary of the parent company.",
    "The company has gone through more than one incarnation.",
    "The company is owned by its employees.",
    "Larger companies compete for market share by acquiring smaller companies that may own a particular market sector.",
    "A parent company is a company that owns 51% or more voting stock in another firm (or subsidiary).",
    "It is a holding company that provides services through its subsidiaries in the following areas: oil and gas, industrial and infrastructure, government and power.",
    "RXVT Technologies is no longer a subsidiary of the parent company.",
]

all_sentences = relevant_sentences + irrelevant_sentences
query = "Here's a company that is a part of a larger company:"


# # NOTE: colbert scoring
# embeddings = encode_batch(
#     model=model,
#     tokenizer=tokenizer,
#     sentences=all_sentences,
#     device="cpu",
#     pooling="none",
#     type="text",
# )
# query_embedding = encode_batch(
#     model=model,
#     tokenizer=tokenizer,
#     sentences=[query],
#     device="cpu",
#     pooling="none",
#     type="query",
# )

# D_mask = torch.ones(embeddings.shape[:2], dtype=torch.long)

# scores = colbert_score(query_embedding, embeddings, D_mask).flatten().tolist()
# ranking = torch.argsort(torch.tensor(scores), descending=True).tolist()

# for i, rank in enumerate(ranking):
#     print(all_sentences[rank], scores[rank])


# NOTE: cosine similarity
embeddings = (
    encode_batch(
        model=model,
        tokenizer=tokenizer,
        sentences=all_sentences,
        device="cpu",
        pooling="mean",
        type="text",
    )
    .detach()
    .cpu()
    .numpy()
)
query_embedding = (
    encode_batch(
        model=model,
        tokenizer=tokenizer,
        sentences=[query],
        device="cpu",
        pooling="mean",
        type="query",
    )
    .detach()
    .cpu()
    .numpy()
)

sims = cosine_similarity(query_embedding, embeddings)[0]
sentences_sims = list(zip(all_sentences, sims))
sentences_sims.sort(key=lambda x: x[1], reverse=True)

for s, sim in sentences_sims:
    print(s, sim)
