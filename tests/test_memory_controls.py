import pytest
import torch

from doc_to_atom.evaluation.counterfactual import build_counterfactual_cases
from doc_to_atom.evaluation.memory_controls import atom_text_context, representation_retention


def test_text_context_contains_content_only_not_question_or_labels():
    case = build_counterfactual_cases()[0]
    record = case.record()
    assert atom_text_context(record, ["atom_1"]) == record.atoms[0].content
    assert case.question not in atom_text_context(record, ["atom_1"])


class _Tokenizer:
    def __call__(self, text, truncation, max_length):
        assert truncation
        return {"input_ids": text.split()[:max_length]}

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(ids)


def test_text_context_matches_per_atom_token_truncation():
    record = build_counterfactual_cases()[0].record()
    result = atom_text_context(record, ["atom_1"], tokenizer=_Tokenizer(), max_atom_tokens=3)
    assert result == "The access code"


@pytest.mark.parametrize("ids", [[], ["missing"], ["atom_1", "atom_1"]])
def test_invalid_atom_selections_are_rejected(ids):
    with pytest.raises(ValueError):
        atom_text_context(build_counterfactual_cases()[0].record(), ids)


def test_truncation_requires_tokenizer_and_positive_budget():
    record = build_counterfactual_cases()[0].record()
    with pytest.raises(ValueError):
        atom_text_context(record, ["atom_1"], max_atom_tokens=3)
    with pytest.raises(ValueError):
        atom_text_context(record, ["atom_1"], tokenizer=_Tokenizer(), max_atom_tokens=0)


def test_value_identity_probe_is_correct_and_explicitly_labeled():
    cases = build_counterfactual_cases("value_diverse")
    vocabulary = sorted({c.answer for c in cases})
    features = torch.eye(len(vocabulary))[[vocabulary.index(c.answer) for c in cases]]
    metric = representation_retention(features, cases)
    assert metric["known_value_cross_entity"]["raw_cosine"]["accuracy"] == 1
    probe = metric["unseen_value_labeled_prototype_probe"]
    assert probe["uses_evaluation_labels_for_prototypes"] is True
    assert probe["count"] == 8
    assert probe["raw_cosine"]["accuracy"] == 1
    assert metric["conflicting_pair_relative_l2_median"] > 0


def test_identical_features_do_not_pass_identity_probe():
    cases = build_counterfactual_cases("value_diverse")
    metric = representation_retention(torch.ones(len(cases), 4), cases)
    probe = metric["unseen_value_labeled_prototype_probe"]
    assert probe["raw_cosine"]["accuracy"] == 0.25
    assert metric["conflicting_pair_relative_l2_median"] == 0


@pytest.mark.parametrize("kind", ["wrong_count", "nan", "wrong_rank"])
def test_invalid_feature_arrays_are_rejected(kind):
    cases = build_counterfactual_cases()
    features = torch.ones(len(cases), 4)
    if kind == "wrong_count":
        features = features[:-1]
    elif kind == "nan":
        features[0, 0] = float("nan")
    else:
        features = features.flatten()
    with pytest.raises(ValueError):
        representation_retention(features, cases)
