"""Synthetic conflicting-document controls, not a natural QA benchmark."""
from __future__ import annotations

from dataclasses import dataclass, replace

from doc_to_atom.atomization.models import Atom, QuestionAnnotation, StructuredRecord
from doc_to_atom.evaluation.metrics import exact_match, word_f1


@dataclass(frozen=True)
class CounterfactualCase:
    case_id: str
    split: str
    entity: str
    answer: str
    alternative: str

    @property
    def pair_id(self) -> str:
        values = "|".join(sorted((self.answer, self.alternative)))
        return f"{self.split}:{self.entity}:{values}"

    @property
    def question(self) -> str:
        return f"What is the access code for archive {self.entity}?"

    @property
    def paraphrase(self) -> str:
        return f"Which code grants access to the {self.entity} archive?"

    def record(self) -> StructuredRecord:
        content = f"The access code for archive {self.entity} is {self.answer}."
        return StructuredRecord(
            record_id=self.case_id, dataset="synthetic_counterfactual_v1", split=self.split,
            context=content,
            atoms=[Atom(
                atom_id="atom_1", semantic_type="entity_attribute", content=content,
                source_span=content, retrieval_text=content, is_answer_bearing=True,
                abstraction_level="evidence", confidence=1.0,
            )],
            qa_pairs=[QuestionAnnotation(
                question_id=self.case_id, question=self.question, answers=(self.answer,),
                # Synthetic provenance must not masquerade as authoritative source QA.
                answer_provenance="legacy_unverified", question_type="field_lookup",
                gold_atom_ids=["atom_1"], relevant_atom_ids=["atom_1"],
            )],
        )

    def swapped(self) -> CounterfactualCase:
        return replace(self, answer=self.alternative, alternative=self.answer)


def build_counterfactual_cases(variant: str = "minimal") -> list[CounterfactualCase]:
    if variant not in {"minimal", "value_diverse"}:
        raise ValueError(f"unknown counterfactual variant: {variant}")
    cases = []
    training_pairs = [
        ("copper", "violet"),
        ("scarlet", "emerald"),
        ("indigo", "ivory"),
        ("crimson", "cobalt"),
        ("magenta", "olive"),
        ("coral", "beige"),
    ]
    if variant == "minimal":
        training_pairs = training_pairs[:1]
    heldout_pairs = (
        [("silver", "amber")] if variant == "minimal"
        else [("ochre", "teal"), ("maroon", "sienna")]
    )
    groups = [
        ("train", ("Neral", "Veska", "Tolun"), training_pairs),
        ("heldout_entity", ("Pevrin", "Zorath"), training_pairs),
        ("heldout_value", ("Neral", "Veska", "Tolun"), heldout_pairs),
    ]
    for split, entities, pairs in groups:
        for entity in entities:
            for pair_index, values in enumerate(pairs):
                for index, answer in enumerate(values):
                    case_id = (
                        f"{split}_{entity}_{index}" if variant == "minimal"
                        else f"{split}_{entity}_pair{pair_index}_{index}"
                    )
                    cases.append(CounterfactualCase(
                        case_id, split, entity, answer, values[1-index],
                    ))
    return cases


def score_counterfactual_rows(rows: list[dict]) -> dict:
    """Score original-document and supplied-memory answers separately.

    With swapped memory the desired memory-following answer is the alternative,
    not the original document's answer. Pair EM requires both conflicting
    instances to be correct, ruling out a constant answer to an identical query.
    """
    if not rows:
        raise ValueError("counterfactual rows must not be empty")
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row.get("pair_id", row["entity"]), []).append(row)
    if any(len(group) != 2 or len({r["original_gold"] for r in group}) != 2
           for group in grouped.values()):
        raise ValueError("each pair must have exactly two conflicting instances")
    if any(len({r["entity"] for r in group}) != 1 or
           ("question" in group[0] and len({r.get("question") for r in group}) != 1)
           for group in grouped.values()):
        raise ValueError("conflicting pair must use the same entity and question")
    count = len(rows)
    supplied = [r for r in rows if r["supplied_gold"] is not None]
    if supplied and len(supplied) != count:
        raise ValueError("cannot mix supplied-memory and no-memory conditions")
    return {
        "count": count,
        "original_em": sum(exact_match(r["prediction"], r["original_gold"]) for r in rows) / count,
        "original_f1": sum(word_f1(r["prediction"], r["original_gold"]) for r in rows) / count,
        "supplied_memory_em": (
            sum(exact_match(r["prediction"], r["supplied_gold"]) for r in supplied) / len(supplied)
            if supplied else None
        ),
        "pair_original_em": sum(
            all(exact_match(r["prediction"], r["original_gold"]) for r in group)
            for group in grouped.values()
        ) / len(grouped),
        "pair_supplied_memory_em": (
            sum(all(r["supplied_gold"] is not None and
                    exact_match(r["prediction"], r["supplied_gold"]) for r in group)
                for group in grouped.values()) / len(grouped) if supplied else None
        ),
        "empty_count": sum(not r["prediction"].strip() for r in rows),
    }


def counterfactual_training_units(
    cases: list[CounterfactualCase], unit: str = "example",
) -> list[tuple[CounterfactualCase, ...]]:
    """Construct train-only update units; never merge evaluation cases."""
    if not cases or any(c.split != "train" for c in cases):
        raise ValueError("training units require nonempty train-only cases")
    if unit == "example":
        return [(case,) for case in cases]
    if unit != "conflicting_pair":
        raise ValueError(f"unknown training update unit: {unit}")
    groups: dict[str, list[CounterfactualCase]] = {}
    for case in cases:
        groups.setdefault(case.pair_id, []).append(case)
    if any(len(pair) != 2 or pair[0].question != pair[1].question or
           pair[0].answer != pair[1].alternative or pair[1].answer != pair[0].alternative
           for pair in groups.values()):
        raise ValueError("training units require complete reciprocal conflicting pairs")
    return [tuple(pair) for pair in groups.values()]
