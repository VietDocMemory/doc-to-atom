from types import SimpleNamespace
from test_query_generation import _Model, _Tokenizer
from doc_to_atom.inference.answer_format import generate_short_answer

def test_model_end_of_turn_is_classified_as_eos_without_changing_output():
    tokenizer = _Tokenizer()
    tokenizer.pieces = dict(tokenizer.pieces)
    tokenizer.pieces[107] = "<end_of_turn>"
    original = tokenizer.decode
    tokenizer.decode = lambda ids, skip_special_tokens=True: original(
        [i for i in ids if not (skip_special_tokens and int(i) == 107)], skip_special_tokens
    )
    model = _Model([4, 107])
    model.generation_config = SimpleNamespace(eos_token_id=[9,107])
    result = generate_short_answer(model,tokenizer,"q",max_new_tokens=2)
    assert result["prediction"] == ""
    assert result["stop_reason"] == "eos"
    diag=result["generation_diagnostics"]
    assert diag["generated_token_ids"] == [4,107]
    assert diag["effective_eos_token_ids"] == [9,107]
    assert "<end_of_turn>" in diag["decoded_with_special_tokens"]
    assert diag["empty_prediction"] is True
