import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from train.dataloader import ContrastiveTokenizer
from train.modeling import Config, build_model

RELEVANT = [
    "Fingersoft's parent company is the Finger Group.",
    "WHIRC – a subsidiary company of Wright-Hennepin",
    "CK Life Sciences International (Holdings) Inc. (), or CK Life Sciences, is a subsidiary of CK Hutchison Holdings",
    "EM Microelectronic-Marin (subsidiary of The Swatch Group).",
    "The company is currently a division of the corporate group Jam Industries.",
    "Volt Technical Resources is a business unit of Volt Workforce Solutions, a subsidiary of Volt Information Sciences (currently trading over-the-counter as VISI.).",
]

IRRELEVANT = [
    "The second company is deemed to be a subsidiary of the parent company.",
    "The company has gone through more than one incarnation.",
    "The company is owned by its employees.",
    "Larger companies compete for market share by acquiring smaller companies that may own a particular market sector.",
    "A parent company is a company that owns 51% or more voting stock in another firm (or subsidiary).",
    "It is a holding company that provides services through its subsidiaries in the following areas: oil and gas, industrial and infrastructure, government and power.",
    "RXVT Technologies is no longer a subsidiary of the parent company.",
]

QUERY = "a company that is a part of a larger company:"


def load_my_model(
    repo_id: str = "arnavw/abstract-sim-model",
) -> tuple[torch.nn.Module, ContrastiveTokenizer]:
    cfg = Config.from_yaml("train/jobs/abstract-sim-paper.yaml")
    base_model_name = cfg.model_name
    cfg.model_name = repo_id
    model = build_model(cfg)
    tokenizer = ContrastiveTokenizer(
        base_model_name,
        anchor_max_len=cfg.anchor_max_len,
        doc_max_len=cfg.doc_max_len,
        anchor_prefix=cfg.anchor_prefix_token,
        doc_prefix=cfg.doc_prefix_token,
    )
    return model, tokenizer


def load_biu_model():
    sentence_encoder = AutoModel.from_pretrained("biu-nlp/abstract-sim-sentence")
    query_encoder = AutoModel.from_pretrained("biu-nlp/abstract-sim-query")
    tokenizer = AutoTokenizer.from_pretrained("biu-nlp/abstract-sim-sentence")
    return tokenizer, query_encoder, sentence_encoder


def cosine_similarity(embeddings: np.ndarray, query: np.ndarray) -> np.ndarray:
    return (embeddings @ query.T).flatten() / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query)
    )


def encode_biu(model, tokenizer, texts: list[str], prefix: str) -> np.ndarray:
    texts = [f"{prefix} {t}" for t in texts]
    inputs = tokenizer(
        texts,
        padding=True,
        max_length=128,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    with torch.no_grad():
        features = model(**inputs)[0]
    mask = inputs["attention_mask"][:, 1:].unsqueeze(-1)
    pooled = torch.sum(features[:, 1:, :] * mask, dim=1) / torch.clamp(
        torch.sum(inputs["attention_mask"][:, 1:], dim=1, keepdim=True), min=1e-9
    )
    return pooled.numpy()


def run_my_model(model, tokenizer, query: str, docs: list[str]) -> list[float]:
    query_ids = tokenizer.tokenize_anchors([query])
    doc_ids = tokenizer.tokenize_docs(docs)
    with torch.no_grad():
        query_emb = model.embed(query_ids["input_ids"], query_ids["attention_mask"])
        doc_emb = model.embed(doc_ids["input_ids"], doc_ids["attention_mask"])
        # Embeddings are already L2 normalized
    return cosine_similarity(doc_emb.numpy(), query_emb.numpy()).tolist()


def run_biu_model(
    query_encoder, sentence_encoder, tokenizer, query: str, docs: list[str]
) -> list[float]:
    query_emb = encode_biu(query_encoder, tokenizer, [query], "[query]")
    doc_emb = encode_biu(sentence_encoder, tokenizer, docs, "[title]")
    return cosine_similarity(doc_emb, query_emb).tolist()


def print_results(
    name: str, docs: list[str], scores: list[float], relevant_set: set[str]
):
    print(f"\n{'=' * 80}")
    print(f" {name}")
    print(f"{'=' * 80}")
    print(f" Query: {QUERY!r}\n")

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    print(f" {'Rank':<5} {'Score':<8} {'Type':<12} Sentence")
    print(f" {'-' * 4:<5} {'-' * 6:<8} {'-' * 10:<12} {'-' * 50}")

    for i, (doc, score) in enumerate(ranked, 1):
        label = "RELEVANT" if doc in relevant_set else "irrelevant"
        truncated = doc[:55] + "..." if len(doc) > 55 else doc
        print(f" {i:<5} {score:<8.4f} {label:<12} {truncated}")

    relevant_ranks = [i for i, (doc, _) in enumerate(ranked, 1) if doc in relevant_set]
    avg_relevant_rank = sum(relevant_ranks) / len(relevant_ranks)
    top_3_relevant = sum(1 for r in relevant_ranks if r <= 3)
    top_6_relevant = sum(1 for r in relevant_ranks if r <= 6)

    print(f"\n Metrics:")
    print(f"   Relevant in top 3: {top_3_relevant}/6")
    print(f"   Relevant in top 6: {top_6_relevant}/6")
    print(f"   Avg rank of relevant: {avg_relevant_rank:.1f}")


def main():
    all_docs = RELEVANT + IRRELEVANT
    relevant_set = set(RELEVANT)

    print("\nLoading models...")

    print("  Loading arnavw/abstract-sim-model...")
    my_model, my_tokenizer = load_my_model()

    print("  Loading biu-nlp/abstract-sim models...")
    biu_tokenizer, biu_query_encoder, biu_sentence_encoder = load_biu_model()

    print("\nRunning inference...")

    my_scores = run_my_model(my_model, my_tokenizer, QUERY, all_docs)
    biu_scores = run_biu_model(
        biu_query_encoder, biu_sentence_encoder, biu_tokenizer, QUERY, all_docs
    )

    print_results(
        "arnavw/abstract-sim-model (My Model)", all_docs, my_scores, relevant_set
    )
    print_results(
        "biu-nlp/abstract-sim (Reference)", all_docs, biu_scores, relevant_set
    )

    print(f"\n{'=' * 80}")
    print(" Summary")
    print(f"{'=' * 80}")
    print(" Lower avg rank = better (relevant docs ranked higher)")
    print()


if __name__ == "__main__":
    main()
