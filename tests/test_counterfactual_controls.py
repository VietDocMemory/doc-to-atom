import pytest

from doc_to_atom.evaluation.counterfactual import (
    build_counterfactual_cases, score_counterfactual_rows, counterfactual_training_units,
)


def test_conflicts_have_identical_questions_and_different_answers():
    cases = build_counterfactual_cases()
    assert len(cases) == 16
    assert len({c.case_id for c in cases}) == 16
    for split in {c.split for c in cases}:
        selected = [c for c in cases if c.split == split]
        for entity in {c.entity for c in selected}:
            pair = [c for c in selected if c.entity == entity]
            assert len(pair) == 2
            assert pair[0].question == pair[1].question
            assert pair[0].answer != pair[1].answer
            assert pair[0].swapped().answer == pair[1].answer


def test_holdouts_are_disjoint_in_the_claimed_dimension():
    cases = build_counterfactual_cases()
    train = [c for c in cases if c.split == "train"]
    unseen_entities = [c for c in cases if c.split == "heldout_entity"]
    unseen_values = [c for c in cases if c.split == "heldout_value"]
    assert {c.entity for c in train}.isdisjoint(c.entity for c in unseen_entities)
    assert {c.answer for c in train}.isdisjoint(c.answer for c in unseen_values)
    assert all(c.paraphrase != c.question for c in cases)


def test_records_have_valid_synthetic_spans_and_no_source_claim():
    for case in build_counterfactual_cases():
        record = case.record()
        assert record.atoms[0].source_span in record.context
        assert case.answer in record.atoms[0].content
        assert record.qa_pairs[0].answer_provenance != "source"
        assert record.qa_pairs[0].answers == (case.answer,)


def _rows():
    return [
        {"entity": c.entity, "original_gold": c.answer,
         "supplied_gold": c.alternative, "prediction": c.alternative}
        for c in build_counterfactual_cases() if c.split == "train"
    ]


def test_swapped_memory_is_scored_against_supplied_answer_separately():
    metric = score_counterfactual_rows(_rows())
    assert metric["original_em"] == 0
    assert metric["supplied_memory_em"] == 1
    assert metric["pair_supplied_memory_em"] == 1


def test_constant_query_answer_cannot_pass_pair_accuracy():
    rows = _rows()
    for row in rows:
        row["prediction"] = "copper"
    metric = score_counterfactual_rows(rows)
    assert metric["original_em"] == 0.5
    assert metric["pair_original_em"] == 0


def test_no_memory_has_no_supplied_gold_score():
    rows = _rows()
    for row in rows:
        row["supplied_gold"] = None
    metric = score_counterfactual_rows(rows)
    assert metric["supplied_memory_em"] is None
    assert metric["pair_supplied_memory_em"] is None


@pytest.mark.parametrize("rows", [[], _rows()[:1], _rows()+_rows()[:1]])
def test_invalid_or_incomplete_pairs_are_rejected(rows):
    with pytest.raises(ValueError):
        score_counterfactual_rows(rows)


def test_diverse_variant_has_balanced_pairs_and_answer_value_holdout():
    cases = build_counterfactual_cases("value_diverse")
    assert len(cases) == 72
    assert len({c.case_id for c in cases}) == 72
    assert {s: sum(c.split == s for c in cases) for s in {c.split for c in cases}} == {
        "train": 36, "heldout_entity": 24, "heldout_value": 12,
    }
    train_values = {c.answer for c in cases if c.split == "train"}
    heldout_values = {c.answer for c in cases if c.split == "heldout_value"}
    assert len(train_values) == 12
    assert len(heldout_values) == 4
    assert train_values.isdisjoint(heldout_values)
    assert heldout_values.isdisjoint({"silver", "amber"})
    for pair_id in {c.pair_id for c in cases}:
        pair = [c for c in cases if c.pair_id == pair_id]
        assert len(pair) == 2
        assert pair[0].question == pair[1].question
        assert pair[0].swapped().answer == pair[1].answer
        assert pair[0].swapped().pair_id == pair_id


def test_scoring_handles_multiple_value_pairs_for_the_same_entity():
    rows = [
        {"entity": c.entity, "pair_id": c.pair_id, "question": c.question,
         "original_gold": c.answer, "supplied_gold": c.answer, "prediction": c.answer}
        for c in build_counterfactual_cases("value_diverse") if c.split == "train"
    ]
    assert score_counterfactual_rows(rows)["pair_original_em"] == 1


def test_unknown_dataset_variant_is_rejected():
    with pytest.raises(ValueError):
        build_counterfactual_cases("typo")


def test_mixed_memory_conditions_are_rejected():
    rows = _rows()
    rows[0]["supplied_gold"] = None
    with pytest.raises(ValueError):
        score_counterfactual_rows(rows)


def test_pair_with_different_questions_is_rejected():
    rows = _rows()
    for row in rows:
        row["question"] = "question"
    rows[0]["question"] = "different question"
    with pytest.raises(ValueError):
        score_counterfactual_rows(rows)


def test_paired_training_units_cover_all_training_cases_once():
    train = [c for c in build_counterfactual_cases("value_diverse") if c.split == "train"]
    units = counterfactual_training_units(train, "conflicting_pair")
    assert len(units) == 18
    assert sorted(c.case_id for unit in units for c in unit) == sorted(c.case_id for c in train)
    assert all(len(unit) == 2 and unit[0].question == unit[1].question for unit in units)
    assert len(counterfactual_training_units(train)) == 36


def test_paired_training_rejects_holdout_cases():
    with pytest.raises(ValueError):
        counterfactual_training_units(build_counterfactual_cases(), "conflicting_pair")


def test_paired_training_rejects_incomplete_pairs():
    train = [c for c in build_counterfactual_cases() if c.split == "train"]
    with pytest.raises(ValueError):
        counterfactual_training_units(train[:-1], "conflicting_pair")


def test_training_rejects_unknown_update_unit():
    train = [c for c in build_counterfactual_cases() if c.split == "train"]
    with pytest.raises(ValueError):
        counterfactual_training_units(train, "typo")
