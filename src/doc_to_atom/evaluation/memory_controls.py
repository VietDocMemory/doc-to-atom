"""Explicit text-memory controls and post-hoc representation diagnostics."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from doc_to_atom.atomization.models import StructuredRecord
from doc_to_atom.evaluation.counterfactual import CounterfactualCase
from doc_to_atom.inference.atom_text import selected_atom_context


def atom_text_context(
    record: StructuredRecord, atom_ids: list[str], *,
    tokenizer=None, max_atom_tokens: int | None = None,
) -> str:
    """Record-oriented wrapper around the reusable explicit text reader."""
    return selected_atom_context(
        record.atoms, atom_ids, tokenizer=tokenizer, max_atom_tokens=max_atom_tokens,
    )


def _prototype_accuracy(
    features: torch.Tensor, labels: list[str], prototype_indices: list[int],
    query_indices: list[int], center: torch.Tensor,
) -> dict:
    if not prototype_indices or not query_indices:
        raise ValueError("prototype and query sets must be nonempty")
    if set(prototype_indices) & set(query_indices):
        raise ValueError("prototype and query rows must be distinct")
    values = sorted({labels[i] for i in prototype_indices})
    if not {labels[i] for i in query_indices}.issubset(values):
        raise ValueError("query value absent from prototype inventory")
    prototypes = torch.stack([
        features[[i for i in prototype_indices if labels[i] == value]].mean(0)
        for value in values
    ])
    queries = features[query_indices]
    output = {"count": len(query_indices), "candidate_values": values,
              "chance_accuracy": 1/len(values)}
    for name, offset in (("raw_cosine", torch.zeros_like(center)), ("train_centered_cosine", center)):
        scores = F.normalize(queries-offset, dim=-1) @ F.normalize(prototypes-offset, dim=-1).T
        predictions = [values[i] for i in scores.argmax(-1).tolist()]
        output[name] = {
            "accuracy": sum(p == labels[i] for p, i in zip(predictions, query_indices, strict=True))/len(query_indices),
            "predictions": predictions,
            "gold": [labels[i] for i in query_indices],
        }
    return output


def representation_retention(
    features: torch.Tensor, cases: list[CounterfactualCase],
) -> dict:
    """Post-hoc probes, not open-vocabulary generation or pipeline QA scores.

    The unseen-value probe intentionally uses labeled prototypes from one
    evaluation entity. This tests retained value identity across entities, not
    leakage-free learning of new values by the trained model.
    """
    features = features.detach().cpu().float()
    if features.ndim != 2 or features.shape[0] != len(cases) or not torch.isfinite(features).all():
        raise ValueError("finite [case_count, feature_dim] matrix required")
    train = [i for i, c in enumerate(cases) if c.split == "train"]
    seen_queries = [i for i, c in enumerate(cases) if c.split == "heldout_entity"]
    unseen = [i for i, c in enumerate(cases) if c.split == "heldout_value"]
    if not train or not unseen:
        raise ValueError("train and heldout_value cases required")
    prototype_entity = cases[unseen[0]].entity
    prototypes = [i for i in unseen if cases[i].entity == prototype_entity]
    queries = [i for i in unseen if cases[i].entity != prototype_entity]
    center = features[train].mean(0)
    labels = [c.answer for c in cases]
    pairs: dict[str, list[int]] = {}
    for i, case in enumerate(cases):
        pairs.setdefault(case.pair_id, []).append(i)
    if any(len(indices) != 2 for indices in pairs.values()):
        raise ValueError("representation retention requires complete pairs")
    pair_cosines, pair_relative_l2 = [], []
    for a, b in pairs.values():
        left, right = features[a], features[b]
        pair_cosines.append(float(F.cosine_similarity(left, right, dim=0)))
        pair_relative_l2.append(float(
            (left-right).norm() / ((left.norm()+right.norm())/2).clamp_min(1e-12)
        ))
    return {
        "feature_dim": features.shape[1],
        "known_value_cross_entity": _prototype_accuracy(features, labels, train, seen_queries, center),
        "unseen_value_labeled_prototype_probe": {
            "uses_evaluation_labels_for_prototypes": True,
            "prototype_entity": prototype_entity,
            **_prototype_accuracy(features, labels, prototypes, queries, center),
        },
        "conflicting_pair_cosine_median": float(torch.tensor(pair_cosines).median()),
        "conflicting_pair_relative_l2_median": float(torch.tensor(pair_relative_l2).median()),
        "limitations": [
            "Cosine distance alone does not prove loss or preservation of answer semantics.",
            "Labeled prototype identity retrieval is not a trained open-vocabulary decoder.",
            "Differences between stages are not a causal localization of generation failure.",
        ],
    }
