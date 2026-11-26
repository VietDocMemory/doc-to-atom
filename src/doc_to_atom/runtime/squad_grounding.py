"""Literal grounding and source-question validation for Molab SQuAD atomization."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from doc_to_atom.atomization.local import LocalQwenAtomizer, LocalQwenConfig
from doc_to_atom.atomization.models import QuestionAnnotation, TransformationEvent
from doc_to_atom.atomization.validation import source_span_matches, validate_record
from doc_to_atom.data.semantic_validation import audit_record


def source_question_annotation(question):
    value = question.get("answers", [])
    answers = (
        list(value.get("text", []))
        if isinstance(value, dict)
        else ([value] if isinstance(value, str) else list(value))
    )
    impossible = bool(question.get("is_impossible", question.get("is_irrelevant", False)))
    if impossible and answers:
        raise ValueError(
            "Source unanswerable must have answers=[]; plausible_answers are not gold."
        )
    if "is_impossible" in question and not impossible and not answers:
        raise ValueError("Source answerable question is missing gold answers.")
    return QuestionAnnotation(
        question_id=str(question.get("question_id", question.get("id", ""))),
        question=question["question"],
        answers=answers,
        answer_provenance="source",
        question_type="irrelevant" if impossible else question.get("question_type", "single_hop"),
        is_irrelevant=impossible,
        is_generated_irrelevant=False,
    )


def audit_source_qa_contract(record, raw):
    originals = {str(q.get("id", q.get("question_id", ""))): q for q in raw.get("questions", [])}
    actual = {q.question_id: q for q in record.qa_pairs if not q.is_generated_irrelevant}
    if len(actual) != sum(not q.is_generated_irrelevant for q in record.qa_pairs):
        raise ValueError("Duplicate source QA IDs in atomized record")
    if set(originals) != set(actual):
        raise ValueError("Atomized record missing/adding source question IDs: " + record.record_id)
    if record.context != raw["context"]:
        raise ValueError("Source context changed: " + record.record_id)
    for qid, source in originals.items():
        expected = source_question_annotation(source)
        qa = actual[qid]
        if (
            qa.question != expected.question
            or qa.answers != expected.answers
            or qa.answer_provenance != "source"
        ):
            raise ValueError("Source QA text/answers/provenance changed: " + qid)
        if "is_impossible" in source and qa.is_irrelevant != expected.is_irrelevant:
            raise ValueError("Official is_impossible label changed: " + qid)
        if expected.is_irrelevant and (
            not qa.is_irrelevant
            or qa.is_generated_irrelevant
            or qa.gold_atom_ids
            or qa.supporting_atom_ids
            or qa.relevant_atom_ids
        ):
            raise ValueError("Invalid native unanswerable roles: " + qid)
    return True


ANNOTATION_GROUNDING_PROTOCOL = "grounded_xml_v3_prebank_literal_and_source_roles"


def recover_literal_source_span(span, context):
    if span in context:
        return span, "unchanged"
    candidates = [(span, "unique_case_only")]
    stripped = re.sub(r"^(?:and|but|or)\s+", "", span, count=1, flags=re.IGNORECASE)
    if stripped != span and len(stripped) >= 12 and len(re.findall(r"\w+", stripped)) >= 3:
        candidates.append((stripped, "unique_literal_after_added_leading_conjunction"))
    for candidate, method in candidates:
        matches = list(re.finditer(re.escape(candidate), context, flags=re.IGNORECASE))
        if len(matches) == 1 and matches[0].group().casefold() == candidate.casefold():
            return matches[0].group(), method
    raise ValueError("No unique literal source span; no general fuzzy/paraphrase repair")


def guard_annotation_xml(stage, xml, user, meta):
    root = ET.fromstring(xml)

    def _input(tag):
        start = user.index("<" + tag + ">")
        end = user.index("</" + tag + ">", start) + len(tag) + 3
        return ET.fromstring(user[start:end])

    def _event(code, details, atom_id=None, question_id=None):
        meta.transformations.append(
            TransformationEvent(
                code=code,
                stage="notebook_prebank_grounding",
                message=code + ": " + str(atom_id or question_id),
                atom_id=atom_id,
                question_id=question_id,
                details=details,
            )
        )

    if stage == "decomposition":
        if root.tag != "atoms":
            raise ValueError("Expected atoms XML")
        context = _input("document").text or ""
        for node in root.findall("atom"):
            span_node = node.find("source_span")
            if span_node is None:
                raise ValueError("Missing source_span")
            before = span_node.text or ""
            exact, method = recover_literal_source_span(before, context)
            if method != "unchanged":
                span_node.text = exact
                _event(
                    "RESTORE_PREBANK_LITERAL_SOURCE_SPAN",
                    {"before": before, "after": exact, "method": method},
                    atom_id=node.findtext("atom_id"),
                )
    elif stage == "question_annotation":
        if root.tag != "question_annotations":
            raise ValueError("Expected question_annotations XML")
        bank = {
            n.attrib["id"]: n.findtext("source_span", "") for n in _input("atoms").findall("atom")
        }
        sources = {n.attrib["id"]: n for n in _input("questions").findall("question")}
        for node in root.findall("question_annotation"):
            qid = node.findtext("question_id")
            if qid not in sources:
                continue  # Shared strict parser/join rejects unknown IDs.
            source = sources[qid]
            answers = [a.text or "" for a in source.findall("source_answers/answer")]
            is_irrelevant = (
                node.findtext("is_irrelevant", "").lower() == "true"
                or node.findtext("question_type") == "irrelevant"
            )
            must_refuse = source.attrib.get("is_irrelevant") == "true"
            before = ET.tostring(node, encoding="unicode")

            def _set_text(tag, value):
                child = node.find(tag)
                if child is None:
                    child = ET.SubElement(node, tag)
                child.text = value

            def _set_ids(tag, values):
                child = node.find(tag)
                if child is None:
                    child = ET.SubElement(node, tag)
                child.clear()
                for value in values:
                    ET.SubElement(child, "atom_id").text = value

            if must_refuse:
                _set_text("is_irrelevant", "true")
                _set_text("question_type", "irrelevant")
                _set_ids("gold_atom_ids", [])
                _set_ids("supporting_atom_ids", [])
            elif answers:
                gold = [n.text for n in node.findall("gold_atom_ids/atom_id")]
                covered = all(any(a in bank.get(i, "") for i in gold) for a in answers)
                if is_irrelevant or not covered:
                    candidates = [i for i, span in bank.items() if all(a in span for a in answers)]
                    if len(candidates) == 1 and node.findtext("question_type") in {
                        "single_hop",
                        "field_lookup",
                        "irrelevant",
                    }:
                        selected = candidates[0]
                        _set_text("is_irrelevant", "false")
                        _set_text("question_type", "single_hop")
                        _set_ids("gold_atom_ids", [selected])
                        for tag in ("supporting_atom_ids", "distractor_atom_ids"):
                            _set_ids(
                                tag,
                                [
                                    n.text
                                    for n in node.findall(tag + "/atom_id")
                                    if n.text != selected
                                ],
                            )
            after = ET.tostring(node, encoding="unicode")
            if before != after:
                _event(
                    "ENFORCE_AUTHORITATIVE_SOURCE_ROLE",
                    {
                        "before_xml": before,
                        "after_xml": after,
                        "policy": "supervised unique extractive answer alignment / immutable source refusal label",
                    },
                    question_id=qid,
                )
    return ET.tostring(root, encoding="unicode")


class GroundedAtomizerMixin:
    def _call_for_stage(self, stage, system, user, meta):
        if stage == "decomposition":
            system += (
                "\nCopy source_span exactly, including case and punctuation. "
                "Do not add conjunctions ('and', 'but', 'or') before a copied clause. "
                "content/retrieval_text should name the subject, not orphan pronoun fragments."
            )
        elif stage == "question_annotation":
            system += (
                "\nGold for a single-hop extractive question must contain the source answer in "
                "its source_span. Never label a source answerable irrelevant. "
                "Native source unanswerables and generated probes must remain irrelevant."
            )
        xml = super()._call_for_stage(stage, system, user, meta)
        if stage in {"decomposition", "question_annotation"}:
            return guard_annotation_xml(stage, xml, user, meta)
        return xml

    def _stamp_provenance(self, meta):
        super()._stamp_provenance(meta)
        meta.prompt_provenance += "; notebook_prompt=" + ANNOTATION_GROUNDING_PROTOCOL


class GroundedLocalQwenAtomizer(GroundedAtomizerMixin, LocalQwenAtomizer):
    pass


def repair_and_validate_annotation(record, raw):
    result = record.model_copy(deep=True)
    events = []
    for atom in result.atoms:
        if source_span_matches(atom.source_span, result.context):
            continue
        exact, method = recover_literal_source_span(atom.source_span, result.context)
        events.append(
            TransformationEvent(
                code="RESTORE_UNIQUE_LITERAL_SOURCE_SPAN",
                stage="notebook_grounding",
                message=f"{atom.atom_id}: restored one unique literal source quotation",
                atom_id=atom.atom_id,
                details={"before": atom.source_span, "after": exact, "method": method},
            )
        )
        atom.source_span = exact
        atom.span_valid = True
    valid_atoms = {
        a.atom_id: a for a in result.atoms if source_span_matches(a.source_span, result.context)
    }
    for qa in result.qa_pairs:
        if qa.is_irrelevant or not qa.answers:
            continue

        def _covers(ids):
            return all(
                any(answer in valid_atoms[i].source_span for i in ids if i in valid_atoms)
                for answer in qa.answers
            )

        if _covers(qa.gold_atom_ids):
            continue
        if qa.question_type not in {"single_hop", "field_lookup"}:
            raise ValueError(
                f"{qa.question_id}: gold not grounded; multi-hop roles not auto-repaired"
            )
        candidates = [i for i in valid_atoms if _covers([i])]
        if len(candidates) != 1:
            raise ValueError(
                f"{qa.question_id}: {len(candidates)} unique-answer candidates; manual review required"
            )
        old = list(qa.gold_atom_ids)
        chosen = candidates[0]
        qa.gold_atom_ids = [chosen]
        qa.supporting_atom_ids = [i for i in qa.supporting_atom_ids if i != chosen]
        qa.distractor_atom_ids = [i for i in qa.distractor_atom_ids if i != chosen]
        events.append(
            TransformationEvent(
                code="REASSIGN_SINGLEHOP_GOLD_UNIQUE_ANSWER",
                stage="notebook_grounding",
                message=f"{qa.question_id}: assigned the only valid atom covering every source reference",
                question_id=qa.question_id,
                details={
                    "before": old,
                    "after": [chosen],
                    "policy": "supervised deterministic alignment; not an independent annotation-quality score",
                },
            )
        )
    result.annotation_meta.transformations.extend(events)
    if events:
        result.annotation_meta.prompt_provenance += (
            "; deterministic_repair=" + ANNOTATION_GROUNDING_PROTOCOL
        )
        result.annotation_meta.warnings.extend(e.message for e in events)
    result = validate_record(result)
    if any(
        not a.span_valid or not source_span_matches(a.source_span, result.context)
        for a in result.atoms
    ):
        raise ValueError("Source span check failed")
    audit_source_qa_contract(result, raw)
    issues = audit_record(result, raw)
    errors = [i for i in issues if i["severity"] == "error"]
    if errors:
        raise ValueError("Annotation audit failed: " + json.dumps(errors, ensure_ascii=False))
    return result, events


def validate_annotation_cache(record, raw):
    # A cache record is accepted as-is, never silently repaired during resume.
    audit_source_qa_contract(record, raw)
    if any(
        not a.span_valid or not source_span_matches(a.source_span, record.context)
        for a in record.atoms
    ):
        raise ValueError("Cache has invalid source spans; recover into a new Annotation ID first")
    errors = [i for i in audit_record(record, raw) if i["severity"] == "error"]
    if errors:
        raise ValueError("Cache audit failed: " + json.dumps(errors, ensure_ascii=False))
    by_id = {a.atom_id: a for a in record.atoms}
    for qa in record.qa_pairs:
        if not qa.is_irrelevant and qa.answers:
            if not all(
                any(answer in by_id[i].source_span for i in qa.gold_atom_ids if i in by_id)
                for answer in qa.answers
            ):
                raise ValueError(
                    "Cache gold source spans do not contain source answers: " + qa.question_id
                )
    return True


class AnnotationRecordError(ValueError):
    def __init__(self, message, record):
        super().__init__(message)
        self.record = record


def quarantine_record(path, rid, error, record, atomizer, batch_id):
    value = {
        "record_id": rid,
        "batch_id": batch_id,
        "error": str(error),
        "error_type": type(error).__name__,
        "protocol": ANNOTATION_GROUNDING_PROTOCOL,
        "record": record.model_dump() if record is not None else None,
        "annotation_meta": atomizer.last_annotation_meta.model_dump(),
    }
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    return value


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def make_squad_atomizer(model, token_budget):
    return GroundedLocalQwenAtomizer(
        LocalQwenConfig(model=model, max_completion_tokens=token_budget)
    )
