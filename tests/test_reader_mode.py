from contextvars import ContextVar
from types import SimpleNamespace
import json

import pytest
import torch

from doc_to_atom.evaluation import cli
from doc_to_atom.inference.query import QueryEngine
from test_evaluation_cli import _record
from test_query_generation import _Model, _Tokenizer


def test_query_text_reader_uses_router_selection_without_composing_adapter(monkeypatch):
    record = _record()
    bank = SimpleNamespace(keys=torch.zeros(1, 2), atoms=record.atoms)
    route = SimpleNamespace(
        stage1_scores=torch.tensor([1.]), reranker_scores=torch.tensor([0.]),
        metadata_biases=torch.tensor([0.]), stage1_indices=torch.tensor([0]),
        selected_indices=torch.tensor([0]), routing_weights=torch.tensor([0.1]),
        no_memory_weight=torch.tensor(0.9), candidate_final_scores=torch.tensor([1.]),
    )
    seen = {}

    class Reader:
        def __init__(self, *args):
            pass

        def answer(self, question, atoms, ids, **kwargs):
            seen.update(question=question, ids=ids, **kwargs)
            return {"prediction": "Copper statue", "reader_protocol": "selected_atom_text_v1"}

    def forbidden(*args):
        raise AssertionError("text mode must not compose or inject a LoRA")

    monkeypatch.setattr("doc_to_atom.inference.query.AtomTextReader", Reader)
    engine = QueryEngine(
        _Model([]).eval(), _Tokenizer(),
        SimpleNamespace(encode_queries=lambda **kwargs: torch.zeros(1, 2)),
        lambda *args: route, forbidden,
        SimpleNamespace(activate=forbidden, _active=ContextVar("reader_test", default=None)),
    )
    result = engine.answer("What?", bank, reader_mode="atom_text", max_atom_tokens=7)
    assert seen == {"question": "What?", "ids": ["a1"], "max_atom_tokens": 7, "max_new_tokens": 128}
    assert result["compiled_memory_used"] is False
    assert result["null_weight_applied_to_generation"] is False
    assert result["no_memory_weight"] == pytest.approx(0.9)
    assert result["composed_adapter_norm"] == 0
    assert result["evidence_mode"] == "token_context"


def test_query_rejects_unknown_reader_before_touching_model():
    engine = QueryEngine(None, None, None, None, None, None)
    with pytest.raises(ValueError, match="reader_mode"):
        engine.answer("q", None, reader_mode="typo")


def test_generate_rows_passes_text_budget_and_labels_evidence():
    seen = []

    class Engine:
        def __init__(self, *args):
            pass

        def answer(self, question, bank, **kwargs):
            seen.append(kwargs)
            return {
                "prediction": "unanswerable" if question.startswith("Who") else "Copper statue",
                "selected_atom_ids": ["a1"], "ranked_atom_ids": ["a1"],
                "routing_weights": [0.1], "no_memory_weight": 0.9,
                "composed_adapter_norm": 0, "reader_protocol": "selected_atom_text_v1",
                "context_token_count": 2,
            }

    system = SimpleNamespace(
        base_model=object(), encoder=object(), router=object(), composer=object(), injector=object(),
    )
    rows = cli.generate_rows(
        system, object(), [_record()],
        {"data": {"max_atom_tokens": 7}, "evaluation": {"max_new_tokens": 8}},
        reader_mode="atom_text", engine_factory=Engine, memory_builder=lambda *args: object(),
    )
    assert len(rows) == 2
    assert all(options["reader_mode"] == "atom_text" and options["max_atom_tokens"] == 7 for options in seen)
    assert all(r["compiled_memory_used"] is False for r in rows)
    assert all(r["context_token_count"] == 2 for r in rows)
    assert cli.score_rows(rows)["refusal_f1"] == 1


def test_score_only_rejects_mixed_reader_provenance(tmp_path, monkeypatch):
    rows = [
        {"prediction": "Paris", "gold": ["Paris"], "is_irrelevant": False,
         "reader_mode": mode}
        for mode in ("compiled", "atom_text")
    ]
    path = tmp_path/"mixed.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    monkeypatch.setattr("sys.argv", ["doc2atom-evaluate", "--predictions", str(path)])
    with pytest.raises(ValueError, match="reader_mode"):
        cli.main()


def test_score_only_preserves_saved_text_reader_metadata(tmp_path, monkeypatch, capsys):
    path = tmp_path/"text.jsonl"
    path.write_text(json.dumps({
        "prediction": "Paris", "gold": ["Paris"], "is_irrelevant": False,
        "reader_mode": "atom_text", "evidence_mode": "token_context", "compiled_memory_used": False,
        "null_weight_applied_to_generation": False,
    })+"\n")
    monkeypatch.setattr("sys.argv", ["doc2atom-evaluate", "--predictions", str(path)])
    cli.main()
    metric = json.loads(capsys.readouterr().out)
    assert metric["reader_mode"] == "atom_text"
    assert metric["compiled_memory_used"] is False


def test_score_only_does_not_relabel_with_reader_flag(tmp_path, monkeypatch):
    path = tmp_path/"text.jsonl"
    path.write_text("{}\n")
    monkeypatch.setattr("sys.argv", ["doc2atom-evaluate", "--predictions", str(path),
                                  "--reader-mode", "atom_text"])
    with pytest.raises(ValueError, match="generation only"):
        cli.main()
