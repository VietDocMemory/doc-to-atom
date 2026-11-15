from contextvars import ContextVar
from types import SimpleNamespace

import pytest

from doc_to_atom.evaluation.counterfactual import build_counterfactual_cases
from doc_to_atom.inference.atom_text import AtomTextReader, selected_atom_context


class _Tokenizer:
    def __call__(self, text, **kwargs):
        ids = text.split()
        return {"input_ids": ids[:kwargs["max_length"]] if kwargs.get("truncation") else ids}

    def decode(self, ids, **kwargs):
        return " ".join(ids)


def _reader():
    return AtomTextReader(
        SimpleNamespace(training=False), _Tokenizer(),
        SimpleNamespace(_active=ContextVar("test_atom_text_active", default=None)),
    )


def test_reader_uses_explicit_token_context_without_changing_source(monkeypatch):
    reader = _reader()
    record = build_counterfactual_cases()[0].record()
    before = record.model_dump()
    observed = {}

    def generate(model, tokenizer, prompt, **kwargs):
        observed.update(prompt=prompt, **kwargs)
        return {"prediction": "copper", "generation_protocol": "short_answer_v1"}

    monkeypatch.setattr("doc_to_atom.inference.atom_text.generate_short_answer", generate)
    result = reader.answer("What is the code?", record.atoms, ["atom_1"], max_atom_tokens=96)
    assert record.context in observed["prompt"]
    assert record.qa_pairs[0].question not in observed["prompt"]
    assert result["reader_mode"] == "atom_text"
    assert result["compiled_memory_used"] is False
    assert result["evidence_mode"] == "token_context"
    assert record.model_dump() == before


def test_reader_refuses_active_compiled_memory():
    reader = _reader()
    token = reader.injector._active.set(object())
    try:
        with pytest.raises(RuntimeError, match="no active compiled"):
            reader.answer("q", [], [])
    finally:
        reader.injector._active.reset(token)


def test_reader_refuses_training_mode():
    reader = _reader()
    reader.model.training = True
    with pytest.raises(RuntimeError, match="eval"):
        reader.answer("q", [], [])


def test_reader_refuses_nonpositive_generation_budget():
    with pytest.raises(ValueError, match="positive"):
        _reader().answer("q", [], [], max_new_tokens=0)


def test_context_preserves_selection_order_and_excludes_unselected_atoms():
    atom = build_counterfactual_cases()[0].record().atoms[0]
    second = atom.model_copy(update={"atom_id": "atom_2", "content": "Second."})
    third = atom.model_copy(update={"atom_id": "atom_3", "content": "Never selected."})
    assert selected_atom_context([atom, second, third], ["atom_2", "atom_1"]) == (
        "Second.\n\n"+atom.content
    )


def test_context_rejects_duplicate_bank_ids():
    atom = build_counterfactual_cases()[0].record().atoms[0]
    with pytest.raises(ValueError, match="duplicate"):
        selected_atom_context([atom, atom], ["atom_1"])
