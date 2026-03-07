Contrastive training of modernbert on the abstract similarity retrieval dataset from [Description-Based Text Similarity](https://arxiv.org/pdf/2305.12517)

This dataset contains high-level descriptions (anchors), matching sentences from wikipedia (positives), and text-davinci-003 generated sentences as hard negatives.

The model has to learn to match an abstract concept to concrete documents that instantiate it, not documents that look lexically or semantically similar.

## Training

single GPU:

```bash
uv run train/main.py
```

data parallel multi gpu:

```bash
torchrun --nproc_per_node=4 train/main.py
```

launch on modal:

```bash
uv run modal run --detach modal_train.py
```

todo:
- push evaluation script
- push checkpoints to HF
