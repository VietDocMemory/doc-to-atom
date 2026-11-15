"""Gauge-invariant effective-LoRA diagnostics and explicit scale interventions."""
from __future__ import annotations

import math

import torch

from doc_to_atom.composer.model import ComposedMemory


def scaled_memory(memory: ComposedMemory, multiplier: float) -> ComposedMemory:
    """Scale effective delta once through gates, not quadratically via A and B."""
    if not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("memory multiplier must be finite and nonnegative")
    if memory.micro_kv is not None:
        raise ValueError("gate-only scale control does not cover micro-KV")
    return ComposedMemory(
        factors_a=memory.factors_a, factors_b=memory.factors_b,
        gates={key: gate*multiplier for key, gate in memory.gates.items()}, micro_kv=None,
    )


def effective_delta_gram(memories: list[ComposedMemory], injector_scale: float) -> torch.Tensor:
    """Exact Gram of concatenated effective weight updates without dense BA.

    Uses <B1 A1, B2 A2> = sum((B1.T B2) * (A1 A2.T)).
    Includes each target's gate and injector alpha/rank exactly once per delta.
    Unlike factor-coordinate sketches, this is invariant to LoRA basis changes.
    """
    if not memories or not math.isfinite(injector_scale):
        raise ValueError("nonempty memories and finite injector scale required")
    keys = set(memories[0].factors_a)
    if not keys or any(
        set(m.factors_a) != keys or set(m.factors_b) != keys or set(m.gates) != keys
        for m in memories
    ):
        raise ValueError("all memories must have matching nonempty target keys")
    if any(m.micro_kv is not None for m in memories):
        raise ValueError("effective-LoRA Gram does not include micro-KV")
    gram = None
    for key in sorted(keys):
        a = torch.stack([m.factors_a[key].float() for m in memories])
        b = torch.stack([m.factors_b[key].float() for m in memories])
        gates = torch.stack([m.gates[key].float().reshape(()) for m in memories])
        cross_a = torch.einsum("nri,msi->nmrs", a, a)
        cross_b = torch.einsum("ndr,mds->nmrs", b, b)
        contribution = (cross_a*cross_b).sum((-1, -2))
        contribution = contribution * gates[:, None] * gates[None, :] * injector_scale**2
        gram = contribution if gram is None else gram+contribution
    if not torch.isfinite(gram).all():
        raise ValueError("effective-LoRA Gram contains nonfinite values")
    return gram


def gram_prototype_probe(
    gram: torch.Tensor, labels: list[str], prototypes: list[int], queries: list[int],
) -> dict:
    """Labeled identity retrieval in effective-update space, not QA generation."""
    gram = gram.detach().cpu().float()
    if gram.shape != (len(labels), len(labels)) or not torch.isfinite(gram).all():
        raise ValueError("finite square case Gram required")
    if not prototypes or not queries or set(prototypes) & set(queries):
        raise ValueError("nonempty disjoint prototype/query rows required")
    values = sorted({labels[i] for i in prototypes})
    if not {labels[i] for i in queries}.issubset(values):
        raise ValueError("query value absent from prototype inventory")
    similarities = []
    query_norms = gram.diag()[queries].clamp_min(0).sqrt().clamp_min(1e-12)
    for value in values:
        indices = [i for i in prototypes if labels[i] == value]
        norm = gram[indices][:, indices].mean().clamp_min(0).sqrt().clamp_min(1e-12)
        similarities.append(gram[queries][:, indices].mean(-1)/(query_norms*norm))
    scores = torch.stack(similarities, dim=-1)
    predictions = [values[i] for i in scores.argmax(-1).tolist()]
    return {
        "count": len(queries), "candidate_values": values,
        "uses_labeled_prototypes": True,
        "accuracy": sum(p == labels[i] for p,i in zip(predictions, queries, strict=True))/len(queries),
        "predictions": predictions, "gold": [labels[i] for i in queries],
        "not_an_open_vocabulary_generation_metric": True,
    }
