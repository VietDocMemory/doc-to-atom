import pytest
import torch
from torch import nn

from doc_to_atom.evaluation.alignment_cases import build_alignment_cases
from doc_to_atom.evaluation.counterfactual import build_counterfactual_cases, counterfactual_training_units
from doc_to_atom.training.value_alignment import frozen_value_target, token_value_alignment_loss


def test_fresh_holdout_is_disjoint_from_training_and_previous_holdout():
    cases = build_alignment_cases()
    assert len(cases) == 72
    assert len({c.case_id for c in cases}) == 72
    train_values = {c.answer for c in cases if c.split == "train"}
    fresh_values = {c.answer for c in cases if c.split == "heldout_value"}
    previous_values = {c.answer for c in build_counterfactual_cases("value_diverse")}
    assert len(train_values) == 12
    assert fresh_values == {"plum", "salmon", "khaki", "azure"}
    assert fresh_values.isdisjoint(previous_values)
    train_entities = {c.entity for c in cases if c.split == "train"}
    fresh_entities = {c.entity for c in cases if c.split == "heldout_entity"}
    assert fresh_entities == {"Kelrin", "Dovath"}
    assert fresh_entities.isdisjoint(train_entities)
    assert len(counterfactual_training_units(
        [c for c in cases if c.split == "train"], "conflicting_pair",
    )) == 18
    for pair_id in {c.pair_id for c in cases}:
        pair = [c for c in cases if c.pair_id == pair_id]
        assert len(pair) == 2
        assert pair[0].answer == pair[1].alternative
        assert pair[0].question == pair[1].question


def test_value_target_uses_all_answer_tokens_and_detaches_embedding():
    weight = torch.arange(20., requires_grad=True).reshape(5, 4)
    target = frozen_value_target(weight, [1, 3])
    assert torch.equal(target, weight[[1, 3]].detach().mean(0, keepdim=True))
    assert not target.requires_grad


@pytest.mark.parametrize("ids", [[], [-1], [5]])
def test_invalid_target_token_ids_are_rejected(ids):
    with pytest.raises(ValueError):
        frozen_value_target(torch.zeros(5, 4), ids)


def test_alignment_loss_is_zero_for_matching_directions():
    value = torch.tensor([[1., 2., 3.]])
    assert float(token_value_alignment_loss(2*value, value)) == pytest.approx(0, abs=1e-6)


def test_alignment_updates_latent_and_head_but_not_target():
    latent = torch.randn(2, 4, requires_grad=True)
    head = nn.Linear(4, 6, bias=False)
    target = torch.randn(2, 6, requires_grad=True)
    loss = token_value_alignment_loss(head(latent), target)
    loss.backward()
    assert latent.grad is not None and latent.grad.norm() > 0
    assert head.weight.grad is not None and head.weight.grad.norm() > 0
    assert target.grad is None


def test_alignment_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        token_value_alignment_loss(torch.zeros(2, 3), torch.zeros(2, 4))
