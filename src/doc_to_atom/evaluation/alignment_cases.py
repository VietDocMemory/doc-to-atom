"""Fresh development holdout for a predeclared two-arm alignment ablation."""
from __future__ import annotations

from dataclasses import replace

from doc_to_atom.evaluation.counterfactual import CounterfactualCase, build_counterfactual_cases


def build_alignment_cases() -> list[CounterfactualCase]:
    # Fixed before running the ablation. Do not tune this list from results.
    fresh_values = {"ochre": "plum", "teal": "salmon", "maroon": "khaki", "sienna": "azure"}
    fresh_entities = {"Pevrin": "Kelrin", "Zorath": "Dovath"}
    cases = []
    for case in build_counterfactual_cases("value_diverse"):
        entity = fresh_entities.get(case.entity, case.entity)
        answer = fresh_values[case.answer] if case.split == "heldout_value" else case.answer
        alternative = fresh_values[case.alternative] if case.split == "heldout_value" else case.alternative
        cases.append(replace(
            case, case_id=f"alignment_v1_{case.split}_{entity}_{answer}",
            entity=entity, answer=answer, alternative=alternative,
        ))
    return cases
