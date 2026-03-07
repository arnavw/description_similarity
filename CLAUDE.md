# Code Style Guidelines

## Minimal Module Structure

Each module should be self-contained with a single responsibility. If it doesn't fit on one screen, split it.

## Docstrings as Contracts

Top-of-file docstrings define module purpose and invariants:

```python
"""Train model. One clear path: init → forward → loss → backward → step → log → checkpoint."""
```

## Explicit Dtype Everywhere

Never rely on defaults — always specify dtype:

```python
self.w1 = nn.Linear(dim, inter_dim, bias=False, dtype=torch.bfloat16)
self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
```

## Training Loop

Single clear path: `init → forward → loss → backward → step → log → checkpoint`

## Shape Suffixes

Tensor names end with dimension letters. Document dimension key at file/project level:

```python
"""Dimension key: B=batch, L=seq_len, D=model_dim, H=heads, K=head_dim, V=vocab"""

def attention(input_BLD, params):
    query_BLHK = torch.einsum('BLD,DHK->BLHK', input_BLD, params.w_q_DHK)
    key_BLHK = torch.einsum('BLD,DHK->BLHK', input_BLD, params.w_k_DHK)
    logits_BHLL = torch.einsum('BLHK,BMHK->BHLM', query_BLHK, key_BLHK)
    logits_BHLL /= K ** 0.5
    weights_BHLL = torch.softmax(logits_BHLL, dim=-1)
```
