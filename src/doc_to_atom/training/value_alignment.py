"""Experimental value alignment; not enabled by production training configs."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def frozen_value_target(weight: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
    """Mean frozen output-embedding vector of all answer tokens, not newline."""
    if weight.ndim != 2 or not token_ids:
        raise ValueError("embedding matrix and nonempty answer token IDs required")
    if min(token_ids) < 0 or max(token_ids) >= weight.shape[0]:
        raise ValueError("answer token ID outside embedding vocabulary")
    indices = torch.tensor(token_ids, dtype=torch.long, device=weight.device)
    return weight.detach().index_select(0, indices).float().mean(0, keepdim=True)


def token_value_alignment_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cosine loss; target never sends gradients into frozen LM embeddings."""
    if prediction.ndim != 2 or prediction.shape != target.shape or not prediction.numel():
        raise ValueError("nonempty matching [batch, embedding_dim] tensors required")
    cosine = F.cosine_similarity(prediction.float(), target.detach().float(), dim=-1)
    return (1-cosine.clamp(-1, 1)).mean()
