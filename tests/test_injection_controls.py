import pytest
import torch

from doc_to_atom.composer.model import ComposedMemory
from doc_to_atom.evaluation.injection_controls import (
    scaled_memory, effective_delta_gram, gram_prototype_probe,
)


def _memory(seed=1):
    generator = torch.Generator().manual_seed(seed)
    return ComposedMemory(
        {"t": torch.randn(2, 4, generator=generator)},
        {"t": torch.randn(3, 2, generator=generator)},
        {"t": torch.tensor(0.3)}, None,
    )


def test_scale_changes_effective_delta_linearly_and_preserves_source():
    original = _memory()
    altered = scaled_memory(original, 2)
    assert original.gates["t"] == pytest.approx(0.3)
    assert altered.factors_a is original.factors_a
    assert altered.factors_b is original.factors_b
    assert altered.gates["t"] == pytest.approx(0.6)
    gram = effective_delta_gram([original, altered], 2)
    assert gram[1, 1] == pytest.approx(4*float(gram[0, 0]), rel=1e-5)


@pytest.mark.parametrize("scale", [-1, float("nan"), float("inf")])
def test_invalid_scales_are_rejected(scale):
    with pytest.raises(ValueError):
        scaled_memory(_memory(), scale)


def test_effective_gram_matches_explicit_dense_updates():
    memories = [_memory(i) for i in range(4)]
    dense = torch.stack([
        (2*m.gates["t"]*(m.factors_b["t"] @ m.factors_a["t"])).flatten()
        for m in memories
    ])
    assert torch.allclose(effective_delta_gram(memories, 2), dense @ dense.T, atol=1e-5)


def test_effective_geometry_is_invariant_to_factor_basis_change():
    first = _memory()
    change = torch.diag(torch.tensor([2.0, 0.5]))
    second = ComposedMemory(
        {"t": change @ first.factors_a["t"]},
        {"t": first.factors_b["t"] @ torch.linalg.inv(change)},
        first.gates, None,
    )
    gram = effective_delta_gram([first, second], 2)
    assert torch.allclose(gram, gram[0, 0].expand(2, 2), atol=1e-5)


def test_empty_or_mismatched_target_sets_are_rejected():
    with pytest.raises(ValueError):
        effective_delta_gram([], 2)
    with pytest.raises(ValueError):
        effective_delta_gram([_memory(), ComposedMemory({}, {}, {}, None)], 2)


def test_labeled_gram_probe_matches_direct_identity_retrieval():
    features = torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]])
    probe = gram_prototype_probe(features @ features.T, ["a", "b", "a", "b"], [0, 1], [2, 3])
    assert probe["accuracy"] == 1
    assert probe["uses_labeled_prototypes"] is True


def test_probe_rejects_overlapping_prototypes_and_queries():
    with pytest.raises(ValueError):
        gram_prototype_probe(torch.eye(2), ["a", "b"], [0], [0])
