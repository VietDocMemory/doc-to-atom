"""Run and validate the checkpoint-compatible Molab SQuAD v2 annotation pipeline."""

import hashlib
import json
import os
import re
import shutil
import time
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from doc_to_atom.atomization.models import StructuredRecord
from doc_to_atom.atomization.provenance import write_raw_response_jsonl
from doc_to_atom.data.io import read_canonical_jsonl, validate_jsonl
from doc_to_atom.data.semantic_validation import load_source_records
from doc_to_atom.runtime.squad_grounding import (
    AnnotationRecordError,
    make_squad_atomizer,
    quarantine_record,
    repair_and_validate_annotation,
    source_question_annotation,
    validate_annotation_cache,
    write_new_json,
)

from doc_to_atom.atomization.models import TransformationEvent as GroundingEvent


def repair_squad_source_quotes(record, source):
    result = record.model_copy(deep=True)
    context = source["context"]
    questions = {str(q["id"]): q for q in source["questions"]}
    atoms = {atom.atom_id: atom for atom in result.atoms}
    if len(atoms) != len(result.atoms) or any(not atom_id for atom_id in atoms):
        raise ValueError("Empty or duplicate atom IDs")
    for atom in result.atoms:
        for relation in atom.relations:
            for key, value in relation.model_dump().items():
                if key.endswith("atom_id") and (value not in atoms or value == atom.atom_id):
                    raise ValueError(f"Invalid relation {atom.atom_id}: {key}={value}")

    for qa in result.qa_pairs:
        original = questions.get(qa.question_id)
        if (
            original is None
            or original["is_impossible"]
            or qa.question_type not in {"single_hop", "field_lookup"}
        ):
            continue
        for answer, offset in zip(original["answers"], original["answer_starts"], strict=True):
            if (
                not answer
                or type(offset) is not int
                or offset < 0
                or context[offset : offset + len(answer)] != answer
            ):
                raise ValueError(f"{qa.question_id}: invalid authoritative answer offset")
            selected = [atoms[i] for i in qa.gold_atom_ids if i in atoms]
            if any(answer in atom.source_span for atom in selected):
                continue
            candidates = []
            for atom in selected:
                quote = atom.source_span
                start = context.find(quote)
                if not quote or start < 0 or context.find(quote, start + 1) >= 0:
                    continue
                end, answer_end = start + len(quote), offset + len(answer)
                gap = context[min(end, answer_end) : max(start, offset)]
                expanded = context[min(start, offset) : max(end, answer_end)]
                punctuation_only = (
                    offset >= start
                    and answer_end > end
                    and offset < end
                    and all(ch in '.,;:!?"’”)]' for ch in context[end:answer_end])
                )
                in_claim = re.search(
                    r"(?<!\w)" + re.escape(answer.rstrip(".,;:!?")) + r"(?!\w)",
                    atom.content,
                    flags=re.IGNORECASE,
                )
                if not punctuation_only and (
                    not in_claim or len(gap) > 110 or re.search(r"[.!?]\s+\w", gap)
                ):
                    continue
                candidates.append((atom, quote, expanded))
            if len(candidates) == 1:
                atom, before, after = candidates[0]
                atom.source_span = after
                atom.span_valid = True
                result.annotation_meta.transformations.append(
                    GroundingEvent(
                        code="EXTEND_SELECTED_EVIDENCE_TO_SOURCE_OFFSET",
                        stage="notebook_grounding",
                        message=f"{qa.question_id}: extended the model-selected evidence to the official answer span",
                        atom_id=atom.atom_id,
                        question_id=qa.question_id,
                        details={
                            "before": before,
                            "after": after,
                            "answer_start": offset,
                            "answer_end": offset + len(answer),
                        },
                    )
                )
    validated, _ = repair_and_validate_annotation(result, source)
    validate_annotation_cache(validated, source)
    return validated, validated.annotation_meta.transformations[
        len(record.annotation_meta.transformations) :
    ]


def is_squad_missing_evidence(error):
    message = str(error)
    return "0 unique-answer candidates" in message or "No unique literal source span" in message


def annotate_squad_with_offsets(atomizer, rid, source, evidence_retry=False):
    questions = [source_question_annotation(q) for q in source["questions"]]
    if evidence_retry:
        stage_call = atomizer._call_for_stage
        response_sink = atomizer.response_sink

        def retry_stage(stage, system, user, meta):
            if stage == "decomposition":
                system += (
                    "\nCompleteness check: read every clause again and retain facts from relative clauses, "
                    "including which entity did what, when it happened, and qualifying time ranges. "
                    "Keep date ranges and their event or subject together in an atomic claim, with one exact source quote. "
                    "Do not leave a time phrase out merely because another atom already names the entity."
                )
            return stage_call(stage, system, user, meta)

        atomizer._call_for_stage = retry_stage
        if response_sink is not None:
            atomizer.response_sink = lambda reply: response_sink(
                reply.model_copy(update={"stage": "evidence_retry_" + reply.stage})
            )
    record = None
    try:
        record = atomizer.atomize(
            rid, source["context"], questions, source.get("dataset"), source.get("split")
        )
        if record is None:
            raise ValueError("Annotator failed: " + "; ".join(atomizer.last_annotation_meta.errors))
        checked, edits = finalize_squad_annotation(atomizer, record, source)
        if evidence_retry:
            checked.annotation_meta.transformations.append(
                GroundingEvent(
                    code="RETRY_FOR_UNCOVERED_SOURCE_EVIDENCE",
                    stage="notebook_grounding",
                    message="Repeated decomposition with explicit coverage of modifiers and time ranges",
                )
            )
        return checked, edits
    except ValueError as error:
        if not evidence_retry and is_squad_missing_evidence(error):
            print(f"RETRY {rid}: {error}", flush=True)
            return annotate_squad_with_offsets(atomizer, rid, source, evidence_retry=True)
        if record is not None:
            raise AnnotationRecordError(str(error), record) from error
        raise
    finally:
        if evidence_retry:
            atomizer._call_for_stage = stage_call
            atomizer.response_sink = response_sink


def apply_squad_evidence_prompt(annotator):
    revision = "squad-literal-relations-v2"
    if getattr(annotator, "_squad_evidence_prompt_revision", None) == revision:
        return
    call_stage = annotator._call_for_stage

    def grounded_stage(stage, system, user, meta):
        if stage == "decomposition":
            system += (
                "\nSOURCE QUOTE RULE: verify each source_span as one contiguous exact substring of <document>."
                " Keep the original pronoun or relative clause marker in source_span. Never copy the resolved subject from content into the quote."
                ' For example, if the text says "Link, who tries to prevent Hyrule", the exact quote is "Link, who tries to prevent Hyrule",'
                ' while content may say "Link tries to prevent Hyrule". Preserve punctuation inside the quote.'
                " For a resolved pronoun, include its antecedent in the quote when nearby, while keeping content atomic."
                "\nRELATION RULE: a part_of edge points from a literal component of a whole or subevent of an explicitly described event to that whole or event."
                " A school attribute is not part of a student enrollment event; actions at the same location are not automatically subevents."
                " Only add an edge when the relation and its direction follow from the two source quotations. Leave relations empty for topical association or uncertainty."
            )
        elif stage == "question_annotation":
            system += (
                "\nChoose gold from the clause that establishes the answer to this question."
                " A repeated name, date, or string in an unrelated event does not establish the answer."
                " Distractors must be plausible confusions for this question; leave the list empty if no atom qualifies."
            )
        return call_stage(stage, system, user, meta)

    annotator._call_for_stage = grounded_stage
    annotator._squad_evidence_prompt_revision = revision


def squad_gold_offset_alternatives(record, source):
    atoms = {atom.atom_id: atom for atom in record.atoms}
    source_qa = {str(q["id"]): q for q in source["questions"]}
    context = source["context"]
    alternatives = []
    for qa in record.qa_pairs:
        if qa.is_irrelevant or qa.question_id not in source_qa:
            continue
        original = source_qa[qa.question_id]
        offsets = {}
        for answer, start in zip(original["answers"], original["answer_starts"], strict=True):
            if (
                not answer
                or type(start) is not int
                or start < 0
                or context[start : start + len(answer)] != answer
            ):
                raise ValueError(f"{qa.question_id}: invalid authoritative answer offset")
            offsets.setdefault(answer, []).append(start)
        gold = [atoms[atom_id] for atom_id in qa.gold_atom_ids]
        exact_spans = [
            (m.start(), m.end())
            for atom in gold
            for m in re.finditer(re.escape(atom.source_span), context)
        ]
        for answer, starts in offsets.items():
            if any(
                left <= start and start + len(answer) <= right
                for left, right in exact_spans
                for start in starts
            ):
                continue
            alternatives.append(
                {
                    "question_id": qa.question_id,
                    "question": qa.question,
                    "answer": answer,
                    "official_starts": starts,
                    "official_contexts": [
                        context[max(0, p - 80) : p + len(answer) + 80] for p in starts
                    ],
                    "gold": [
                        {"atom_id": a.atom_id, "claim": a.content, "quote": a.source_span}
                        for a in gold
                    ],
                }
            )
    return alternatives


def validate_squad_answer_offsets(record, source):
    verified = {
        (e.question_id, e.details.get("answer"))
        for e in record.annotation_meta.transformations
        if e.code == "VERIFY_ALTERNATE_GOLD_OCCURRENCE"
    }
    for item in squad_gold_offset_alternatives(record, source):
        if (item["question_id"], item["answer"]) not in verified:
            raise ValueError(
                f"{item['question_id']}: alternate gold occurrence needs semantic review"
            )


def verify_squad_generated_annotations(annotator, record, source):
    result = record.model_copy(deep=True)
    atoms = {atom.atom_id: atom for atom in result.atoms}
    edges = [(atom, relation) for atom in result.atoms for relation in atom.relations]
    probes = [qa for qa in result.qa_pairs if qa.is_generated_irrelevant]
    alternatives = (
        []
        if getattr(annotator, "_squad_fixed_evidence", False)
        else squad_gold_offset_alternatives(record, source)
    )
    if edges or probes or alternatives:
        payload = []
        for index, (atom, relation) in enumerate(edges, 1):
            target = atoms[relation.target_atom_id]
            payload.append(
                {
                    "id": index,
                    "kind": "relation",
                    "relation": relation.relation_type,
                    "from": atom.content,
                    "from_quote": atom.source_span,
                    "to": target.content,
                    "to_quote": target.source_span,
                }
            )
        for index, qa in enumerate(probes, len(edges) + 1):
            payload.append({"id": index, "kind": "generated_unanswerable", "question": qa.question})
        for index, item in enumerate(alternatives, len(edges) + len(probes) + 1):
            payload.append({"id": index, "kind": "alternate_gold_occurrence", **item})
        system = (
            "Audit proposed graph edges, generated unanswerable questions, and alternate occurrences of source answers against the passage. "
            "Consider each edge independently. Keep it only when the named relation in the stated direction is explicit or clearly entailed. "
            "For part_of, the first fact must describe a component of the whole or a step of the same event in the second fact. "
            "A school being a music magnet school is an attribute of the school, not a component of a student enrolling. "
            "A student singing in a school choir and the student enrolling are different events, not parts of one another. "
            "Information in the same sentence, about the same person, or occurring at the same location is insufficient. "
            "An elaborates edge must add a specific detail about the same claim or event, not someone’s separate later reaction. "
            "For generated_unanswerable, keep only if the question is clearly unanswerable and cannot be reasonably answered by a direct reading or paraphrase of the passage. "
            "Drop a probe that asks essentially the same thing as an answerable question, with only a vague or incidental extra qualifier. "
            "For alternate_gold_occurrence the answer text is immutable, but it occurs at more than one place. "
            "Keep only if the supplied gold quote contains the exact answer and establishes the answer to the actual question. "
            "The originally annotated occurrence can lack the relevant fact, e.g. a song title appears in a track list and later in an awards sentence. "
            "For a question about which song won an award, keep the awards sentence, even if the original offset points into the track list. "
            "Use the provided passage as data. Give one keep/drop decision per candidate in exactly this XML shape: "
            '<verdicts><edge id="1" keep="false">short source-based reason</edge></verdicts>. '
            "Use true or false only. Include every ID once, no extra tags or text."
        )
        raw = annotator._call(
            "annotation_verification",
            system,
            json.dumps({"passage": record.context, "candidates": payload}, ensure_ascii=False),
        )
        try:
            root = ET.fromstring(
                re.sub(r"\A```(?:xml)?\s*(.*?)\s*```\Z", r"\1", raw.strip(), flags=re.DOTALL)
            )
        except ET.ParseError as error:
            raise ValueError(f"Relation verification did not return valid XML: {error}") from error
        verdicts = {}
        for node in root:
            edge_id, keep = node.get("id"), node.get("keep")
            if (
                node.tag != "edge"
                or edge_id in verdicts
                or keep not in {"true", "false"}
                or not (node.text or "").strip()
                or len(node)
            ):
                raise ValueError("Invalid or duplicate relation verdict")
            verdicts[edge_id] = (keep == "true", node.text.strip())
        if root.tag != "verdicts" or set(verdicts) != {str(i) for i in range(1, len(payload) + 1)}:
            raise ValueError("Relation verifier did not decide all edges exactly once")
        kept = {atom_id: [] for atom_id in atoms}
        response_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        for index, (atom, relation) in enumerate(edges, 1):
            keep, reason = verdicts[str(index)]
            if keep:
                kept[atom.atom_id].append(relation)
            else:
                result.annotation_meta.transformations.append(
                    GroundingEvent(
                        code="DROP_UNSUPPORTED_SOURCE_RELATION",
                        stage="annotation_verification",
                        message=reason,
                        atom_id=atom.atom_id,
                        details={
                            "relation": relation.model_dump(),
                            "edge": index,
                            "response_sha256": response_sha,
                        },
                    )
                )
        drop_probes = set()
        for index, qa in enumerate(probes, len(edges) + 1):
            keep, reason = verdicts[str(index)]
            if not keep:
                drop_probes.add(qa.question_id)
                result.annotation_meta.transformations.append(
                    GroundingEvent(
                        code="DROP_AMBIGUOUS_GENERATED_PROBE",
                        stage="annotation_verification",
                        message=reason,
                        question_id=qa.question_id,
                        details={"question": qa.question, "response_sha256": response_sha},
                    )
                )
        for index, item in enumerate(alternatives, len(edges) + len(probes) + 1):
            keep, reason = verdicts[str(index)]
            if not keep:
                raise ValueError(
                    f"{item['question_id']}: alternate gold occurrence does not answer the question: {reason}"
                )
            result.annotation_meta.transformations.append(
                GroundingEvent(
                    code="VERIFY_ALTERNATE_GOLD_OCCURRENCE",
                    stage="annotation_verification",
                    message=reason,
                    question_id=item["question_id"],
                    details={**item, "response_sha256": response_sha},
                )
            )
        for atom_id, atom in atoms.items():
            atom.relations = kept[atom_id]
        result.qa_pairs = [qa for qa in result.qa_pairs if qa.question_id not in drop_probes]
    result.annotation_meta.prompt_provenance += (
        "; annotation_verification=squad-source-annotation-review-v1"
    )
    return result


def finalize_squad_annotation(annotator, record, source):
    previous_events = len(record.annotation_meta.transformations)
    if getattr(annotator, "_squad_fixed_evidence", False):
        record = resolve_squad_evidence(annotator, record, source)
        for edit in annotator._squad_xml_repairs:
            record.annotation_meta.transformations.append(
                GroundingEvent(
                    code="ESCAPE_BARE_XML_AMPERSAND",
                    stage=edit["stage"],
                    message="Escaped bare ampersands in XML text nodes",
                    details=edit,
                )
            )
        annotator._squad_xml_repairs.clear()
    checked, _ = repair_squad_source_quotes(record, source)
    checked = verify_squad_generated_annotations(annotator, checked, source)
    checked = preserve_squad_reader_evidence(apply_squad_source_only_policy(checked))
    validate_annotation_cache(checked, source)
    validate_squad_answer_offsets(checked, source)
    checked.annotation_meta.prompt_provenance += "; notebook_prompt=squad-literal-relations-v2"
    return checked, checked.annotation_meta.transformations[previous_events:]


def squad_annotation_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_squad_offset_pilot(source_path, repo, runtime, model, token_budget, pilot_ids=None):
    if runtime["busy"]:
        raise RuntimeError("Atomization is already running")
    if runtime.get("bundle") and not runtime["bundle"].get("released", True):
        raise RuntimeError("Reader model is already using the GPU")
    sources = load_source_records(source_path)
    if pilot_ids is None:
        pilot_ids = [f"squad_full_v2_0_train_{i}" for i in (281, 4, 2, 6, 7)]
        pilot_ids.append("squad_full_v2_0_validation_0")
    selected = [sources[rid] for rid in pilot_ids]
    root = (
        repo
        / "outputs"
        / "annotation_runs"
        / ("squad_offsets_v5_pilot_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    root.mkdir(parents=True, exist_ok=False)
    subset, target = root / "source.jsonl", root / "atoms.jsonl"
    with subset.open("x", encoding="utf-8") as stream:
        for rid, source in zip(pilot_ids, selected, strict=True):
            stream.write(json.dumps(dict(source, id=rid), ensure_ascii=False) + "\n")
    runtime["busy"] = True
    try:
        signature = (model, token_budget)
        if runtime.get("annotator") is None:
            runtime["annotator"] = make_squad_atomizer(model, token_budget)
            runtime["squad_offset_annotator_signature"] = signature
        if runtime.get("squad_offset_annotator_signature") != signature:
            raise RuntimeError("The existing annotator configuration differs from this pilot")
        annotator = runtime["annotator"]
        apply_squad_evidence_prompt(annotator)
        annotator.response_sink = lambda reply: write_raw_response_jsonl(
            reply, root / "responses.jsonl"
        )
        print("Pilot output:", root, flush=True)
        metrics = {
            "scheduled": len(selected),
            "accepted": 0,
            "rejected": 0,
            "atoms": 0,
            "relations": 0,
            "repairs": 0,
            "answerable": 0,
            "native_unanswerable": 0,
            "generated_probes": 0,
            "multi_reference": 0,
        }
        for index, (rid, source) in enumerate(zip(pilot_ids, selected, strict=True), 1):
            print(f"[{index}/{len(selected)}] {rid}", flush=True)
            started = time.monotonic()
            try:
                record, edits = annotate_squad_with_offsets(annotator, rid, source)
            except ValueError as error:
                quarantine_record(
                    root / "rejected.jsonl",
                    rid,
                    error,
                    getattr(error, "record", None),
                    annotator,
                    "offset-pilot",
                )
                metrics["rejected"] += 1
                print(f"REJECTED {rid}: {error}", flush=True)
                continue
            with target.open("a", encoding="utf-8") as stream:
                stream.write(record.model_dump_json() + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            metrics["accepted"] += 1
            metrics["repairs"] += len(edits)
            metrics["atoms"] += len(record.atoms)
            metrics["relations"] += sum(len(atom.relations) for atom in record.atoms)
            metrics["answerable"] += sum(not q.is_irrelevant for q in record.qa_pairs)
            metrics["native_unanswerable"] += sum(
                q.is_irrelevant and not q.is_generated_irrelevant for q in record.qa_pairs
            )
            metrics["generated_probes"] += sum(q.is_generated_irrelevant for q in record.qa_pairs)
            metrics["multi_reference"] += sum(len(set(q.answers)) > 1 for q in record.qa_pairs)
            print(
                f"ACCEPTED {rid}: {len(record.atoms)} atoms, {len(edits)} repairs, {time.monotonic() - started:.1f}s",
                flush=True,
            )
        qc = (
            validate_jsonl(target, source_path=subset, reject_span_mismatch=True)
            if target.is_file()
            else {}
        )
        metrics["structural_gate"] = (
            metrics["accepted"] == metrics["scheduled"]
            and metrics["native_unanswerable"] > 0
            and metrics["multi_reference"] > 0
            and metrics["generated_probes"] == 0
            and qc.get("answer_preservation_rate") == 1
            and not any(
                qc.get(k, 0)
                for k in ("errors", "invalid_spans", "source_answer_mismatches", "parse_errors")
            )
        )
        write_new_json(
            root / "qc.json",
            {
                "metrics": metrics,
                "qc": qc,
                "model": model,
                "token_budget": token_budget,
                "prompt_revision": "squad-literal-relations-v5",
                "source_path": str(source_path),
                "raw_sha256": squad_annotation_sha256(source_path),
                "pilot_ids": pilot_ids,
            },
        )
        print(json.dumps({"metrics": metrics, "qc": qc}, ensure_ascii=False, indent=2), flush=True)
        return root
    finally:
        runtime["busy"] = False


def normalize_squad_answer_text(value):
    return " ".join(re.findall(r"\w+", value.casefold())) or value.casefold()


def preserve_squad_reader_evidence(record):
    checked = record.model_copy(deep=True)
    atoms = {atom.atom_id: atom for atom in checked.atoms}
    for qa in checked.qa_pairs:
        if qa.is_irrelevant:
            continue
        gold = [atoms[atom_id] for atom_id in qa.gold_atom_ids]
        for answer in dict.fromkeys(qa.answers):
            normalized = normalize_squad_answer_text(answer)
            matching = [atom for atom in gold if answer in atom.source_span]
            for field in ("content", "retrieval_text"):
                if any(
                    normalized in normalize_squad_answer_text(getattr(atom, field) or "")
                    for atom in gold
                ):
                    continue
                atom = min(matching, key=lambda candidate: len(candidate.source_span))
                before = getattr(atom, field)
                setattr(
                    atom,
                    field,
                    f"{before}\nSource: {atom.source_span}" if before else atom.source_span,
                )
                checked.annotation_meta.transformations.append(
                    GroundingEvent(
                        code="PRESERVE_GOLD_QUOTE_IN_READER_TEXT",
                        stage="source_only_policy",
                        message=f"{qa.question_id}: preserve the literal gold quote in {field}",
                        atom_id=atom.atom_id,
                        question_id=qa.question_id,
                        details={"field": field, "before": before, "answer": answer},
                    )
                )
        eligible = atoms.keys() - set(qa.relevant_atom_ids)
        if len(eligible) >= 3 and set(qa.distractor_atom_ids) == eligible:
            checked.annotation_meta.transformations.append(
                GroundingEvent(
                    code="ARCHIVE_BLANKET_DISTRACTOR_LABELS",
                    stage="source_only_policy",
                    message="The provider labeled every non-relevant atom as a distractor without selecting plausible confusions",
                    question_id=qa.question_id,
                    details={"atom_ids": list(qa.distractor_atom_ids)},
                )
            )
            qa.distractor_atom_ids = []
    checked.annotation_meta.prompt_provenance += "; reader_evidence=squad-gold-quotes-v1"
    return checked


def apply_squad_source_only_policy(record):
    checked = record.model_copy(deep=True)
    atoms = {atom.atom_id: atom for atom in checked.atoms}
    for atom in checked.atoms:
        kept = []
        for relation in atom.relations:
            if relation.relation_type != "part_of":
                kept.append(relation)
                continue
            parent = atoms[relation.target_atom_id]
            if atom.source_span != parent.source_span and atom.source_span in parent.source_span:
                kept.append(relation)
            else:
                checked.annotation_meta.transformations.append(
                    GroundingEvent(
                        code="DROP_PART_OF_WITHOUT_CONTAINED_SOURCE",
                        stage="source_only_policy",
                        message="No quoted parent event contains the proposed component quote",
                        atom_id=atom.atom_id,
                        details={
                            "relation": relation.model_dump(),
                            "component_quote": atom.source_span,
                            "parent_quote": parent.source_span,
                        },
                    )
                )
        atom.relations = kept
    for qa in checked.qa_pairs:
        if qa.is_generated_irrelevant:
            checked.annotation_meta.transformations.append(
                GroundingEvent(
                    code="ARCHIVE_GENERATED_PROBE",
                    stage="source_only_policy",
                    message="Auxiliary generated probe preserved for review outside official SQuAD QA",
                    question_id=qa.question_id,
                    details={"probe": qa.model_dump(mode="json")},
                )
            )
    checked.qa_pairs = [qa for qa in checked.qa_pairs if not qa.is_generated_irrelevant]
    checked.annotation_meta.prompt_provenance += "; canonical_policy=squad-source-only-v1"
    return checked


def finalize_squad_pilot_reader_evidence(pilot_root):
    qc_path = pilot_root / "qc.json"
    original = json.loads(qc_path.read_text(encoding="utf-8"))
    if (
        original["prompt_revision"] != "squad-literal-relations-v4"
        or not original["metrics"]["structural_gate"]
    ):
        raise ValueError("Expected a completed and structurally valid v4 pilot")
    root = pilot_root.with_name(pilot_root.name.replace("_v4_", "_v5_"))
    root.mkdir(exist_ok=False)
    shutil.copyfile(pilot_root / "source.jsonl", root / "source.jsonl")
    sources = load_source_records(root / "source.jsonl")
    metrics = dict(original["metrics"], reader_quote_repairs=0, blanket_distractor_rows=0)
    with (root / "atoms.jsonl").open("x", encoding="utf-8") as stream:
        for record in read_canonical_jsonl(pilot_root / "atoms.jsonl"):
            checked = preserve_squad_reader_evidence(record)
            validate_annotation_cache(checked, sources[record.record_id])
            validate_squad_answer_offsets(checked, sources[record.record_id])
            edits = checked.annotation_meta.transformations[
                len(record.annotation_meta.transformations) :
            ]
            metrics["reader_quote_repairs"] += sum(
                e.code == "PRESERVE_GOLD_QUOTE_IN_READER_TEXT" for e in edits
            )
            metrics["blanket_distractor_rows"] += sum(
                e.code == "ARCHIVE_BLANKET_DISTRACTOR_LABELS" for e in edits
            )
            stream.write(checked.model_dump_json() + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    qc = validate_jsonl(
        root / "atoms.jsonl", source_path=root / "source.jsonl", reject_span_mismatch=True
    )
    metrics["structural_gate"] = (
        qc["records"] == len(sources)
        and qc.get("answer_preservation_rate") == 1
        and not metrics["generated_probes"]
        and not any(
            qc.get(k, 0)
            for k in ("errors", "invalid_spans", "source_answer_mismatches", "parse_errors")
        )
    )
    write_new_json(
        root / "qc.json",
        dict(
            original,
            metrics=metrics,
            qc=qc,
            prompt_revision="squad-literal-relations-v5",
            parent_pilot=str(pilot_root),
        ),
    )
    print(
        "FINAL PILOT",
        root,
        json.dumps({"metrics": metrics, "qc": qc}, ensure_ascii=False, indent=2),
    )
    return root


# Full atomization uses the same Qwen model and a durable checkpoint per source record.


def run_squad_offset_full(
    source_path,
    canonical_path,
    repo,
    runtime,
    model,
    token_budget,
    pilot_root,
    span_compaction_report=None,
    evidence_repair_pilot=None,
    *,
    on_run_start=None,
):
    settings = {
        "protocol": "squad-literal-relations-v5",
        "provider": "local_qwen",
        "model": model,
        "token_budget": token_budget,
        "raw_sha256": squad_annotation_sha256(source_path),
    }
    if runtime["busy"]:
        raise RuntimeError("Atomization is already running")
    if runtime.get("bundle") and not runtime["bundle"].get("released", True):
        raise RuntimeError("Reader model is already using the GPU")
    if canonical_path.exists():
        raise FileExistsError(f"Preserving existing canonical output: {canonical_path}")
    review = json.loads((pilot_root / "semantic_review.json").read_text(encoding="utf-8"))
    pilot_qc = json.loads((pilot_root / "qc.json").read_text(encoding="utf-8"))
    same_pilot_setup = (
        pilot_qc["prompt_revision"],
        pilot_qc["model"],
        pilot_qc["token_budget"],
        pilot_qc["raw_sha256"],
    ) == (settings["protocol"], model, token_budget, settings["raw_sha256"])
    if (
        not same_pilot_setup
        or not pilot_qc["metrics"]["structural_gate"]
        or review["settings"] != settings
        or not review["passed"]
    ):
        raise ValueError(
            "The pilot must pass structural QC and evidence review on this source/model"
        )
    if review["atoms_sha256"] != squad_annotation_sha256(pilot_root / "atoms.jsonl"):
        raise ValueError("Pilot atoms changed after the evidence review")
    sources = load_source_records(source_path)
    root = (
        repo
        / "outputs"
        / "annotation_runs"
        / ("squad_v2_literal_relations_v5_" + settings["raw_sha256"][:12])
    )
    checkpoints = root / "records"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if span_compaction_report is not None:
        span_qc = validate_squad_span_pilot(span_compaction_report, checkpoints)
        print(
            f"Span compaction pilot verified: {span_qc['records']} records; applied at canonical export",
            flush=True,
        )
    recovered = (
        load_squad_evidence_repair_pilot(
            evidence_repair_pilot, settings["raw_sha256"], model, token_budget
        )
        if evidence_repair_pilot is not None
        else []
    )
    if recovered:
        print(f"XML and evidence repair pilot verified: {len(recovered)}/6 records", flush=True)
    with (root / "run.lock").open("a") as lock:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "session.json"
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf-8"))["settings"] != settings:
                raise ValueError("Source, model, or repair protocol changed since checkpoint")
        else:
            write_new_json(
                manifest,
                {"settings": settings, "source": str(source_path), "pilot": str(pilot_root)},
            )
        runtime["busy"] = True
        started = time.monotonic()
        try:
            if on_run_start is not None:
                on_run_start(root)

            def persist(record):
                target = checkpoints / (record.record_id + ".jsonl")
                if target.exists():
                    return
                temp = target.with_suffix(".partial-" + uuid.uuid4().hex)
                with temp.open("x", encoding="utf-8") as stream:
                    stream.write(record.model_dump_json() + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, target)

            for record in [*read_canonical_jsonl(pilot_root / "atoms.jsonl"), *recovered]:
                validate_annotation_cache(record, sources[record.record_id])
                validate_squad_answer_offsets(record, sources[record.record_id])
                persist(record)
            done = {path.stem for path in checkpoints.glob("*.jsonl")}
            if done - sources.keys():
                raise ValueError("Checkpoint has record IDs outside the source dataset")
            pending = [(rid, source) for rid, source in sources.items() if rid not in done]
            print(
                f"Full SQuAD v2: {len(done)}/{len(sources)} checkpointed, {len(pending)} pending | {root}",
                flush=True,
            )
            signature = (model, token_budget)
            if runtime.get("annotator") is None:
                runtime["annotator"] = make_squad_atomizer(model, token_budget)
                runtime["squad_offset_annotator_signature"] = signature
            if runtime.get("squad_offset_annotator_signature") != signature:
                raise RuntimeError(
                    "The resident annotator configuration differs from the verified pilot"
                )
            annotator = runtime["annotator"]
            apply_squad_evidence_prompt(annotator)
            annotator.response_sink = lambda reply: write_raw_response_jsonl(
                reply, root / "responses.jsonl"
            )
            run_id = uuid.uuid4().hex[:10]
            batch_size = 16
            evidence_scope = squad_evidence_repair_scope(annotator) if recovered else nullcontext()
            with evidence_scope, (root / "progress.jsonl").open("a", encoding="utf-8") as log:
                for start in range(0, len(pending), batch_size):
                    batch = pending[start : start + batch_size]
                    for index, (rid, source) in enumerate(batch, start + 1):
                        print(f"Full [{index}/{len(pending)}] {rid}", flush=True)
                        before = time.monotonic()
                        event = {
                            "run_id": run_id,
                            "record_id": rid,
                            "batch": start // batch_size + 1,
                        }
                        if recovered:
                            annotator._squad_xml_repairs.clear()
                        try:
                            record, edits = annotate_squad_with_offsets(annotator, rid, source)
                        except ValueError as error:
                            quarantine_record(
                                root / "rejected.jsonl",
                                rid,
                                error,
                                getattr(error, "record", None),
                                annotator,
                                run_id,
                            )
                            event.update(status="rejected", error=str(error))
                        else:
                            persist(record)
                            done.add(rid)
                            event.update(
                                status="accepted", atoms=len(record.atoms), repairs=len(edits)
                            )
                        event.update(
                            seconds=round(time.monotonic() - before, 2),
                            checkpointed=len(done),
                            total=len(sources),
                        )
                        log.write(json.dumps(event, ensure_ascii=False) + "\n")
                        log.flush()
                        print(
                            f"{event['status']} | {len(done)}/{len(sources)} checkpointed | {event['seconds']:.1f}s",
                            flush=True,
                        )
            if len(done) != len(sources):
                print(
                    f"Full pass ended with {len(sources) - len(done)} unaccepted records. Resume retries only missing IDs.",
                    flush=True,
                )
                return root
            canonical_path.parent.mkdir(parents=True, exist_ok=True)
            candidate = canonical_path.with_suffix(".candidate-" + run_id + ".jsonl")
            with candidate.open("x", encoding="utf-8") as export:
                span_summary = write_squad_span_export(
                    export, checkpoints, sources, span_compaction_report is not None
                )
                export.flush()
                os.fsync(export.fileno())
            qc = validate_jsonl(candidate, source_path=source_path, reject_span_mismatch=True)
            if span_summary is not None:
                qc["source_span_compaction"] = {
                    "pilot": str(span_compaction_report),
                    **span_summary,
                }
            write_new_json(root / ("full-qc-" + run_id + ".json"), qc)
            if (
                qc["records"] != len(sources)
                or qc["answer_preservation_rate"] != 1
                or any(
                    qc.get(k, 0)
                    for k in ("errors", "invalid_spans", "source_answer_mismatches", "parse_errors")
                )
            ):
                raise ValueError(f"Full QC failed. Preserved candidate and checkpoints in {root}")
            os.link(candidate, canonical_path)
            candidate.unlink()
            print(
                f"Full dataset complete: {canonical_path} | {time.monotonic() - started:.0f}s",
                flush=True,
            )
            return root
        finally:
            runtime["busy"] = False


import re as _span_re
from itertools import combinations as _span_pairs


def squad_span_locations(text, quote):
    if not quote:
        return []
    pattern = "(?=" + _span_re.escape(quote) + ")"
    return [(m.start(), m.start() + len(quote)) for m in _span_re.finditer(pattern, text)]


def squad_span_metrics(record):
    groups = [squad_span_locations(record.context, a.source_span) for a in record.atoms]
    overlaps = [
        max((min(b, d) - max(a, c) for a, b in left for c, d in right), default=0)
        for left, right in _span_pairs(groups, 2)
    ]
    return sum(v > 0 for v in overlaps), sum(max(v, 0) for v in overlaps)


def compact_squad_source_spans(record):
    """Remove a redundant suffix only when the retained quote still grounds the claim."""
    result = record.model_copy(deep=True)
    context = result.context
    locations = {a.atom_id: squad_span_locations(context, a.source_span) for a in result.atoms}
    protected = {
        atom_id
        for a in result.atoms
        for edge in a.relations
        for atom_id in (a.atom_id, edge.target_atom_id)
    }
    for atom in sorted(result.atoms, key=lambda a: (-len(a.source_span), a.atom_id)):
        position = locations[atom.atom_id]
        if atom.atom_id in protected or len(position) != 1:
            continue
        start, stop = position[0]
        old = atom.source_span
        core = atom.content.partition("\nSource:")[0].strip().rstrip(".!?")
        tokens = core.split()
        if len(tokens) < 4:
            continue
        alternatives = [tokens]
        # Keep the pronoun and original context before it in the source quote.
        if len(tokens) >= 5 and tokens[0][0].isupper():
            alternatives.extend([pronoun, *tokens[1:]] for pronoun in ("she", "he", "they", "it"))
        for phrase in alternatives:
            pattern = (
                r"(?<!\w)" + r"\s+".join(_span_re.escape(token) for token in phrase) + r"(?!\w)"
            )
            matches = list(_span_re.finditer(pattern, old, flags=_span_re.IGNORECASE))
            if len(matches) != 1:
                continue
            end = matches[0].end()
            if old[end : end + 1] == ".":
                end += 1
            if not _span_re.match(
                r"^\s*[,;]?\s*and\s+(?!(?:only|not|never|if|unless|even)\b)",
                old[end:],
                flags=_span_re.IGNORECASE,
            ):
                continue
            trimmed = old[:end].rstrip()
            end_at = start + len(trimmed)
            if squad_span_locations(context, trimmed) != [(start, end_at)]:
                continue
            # Every removed nonspace character must still be covered by another uniquely anchored quote.
            covered = set()
            for other_id, spans in locations.items():
                if other_id != atom.atom_id and len(spans) == 1:
                    left, right = spans[0]
                    covered.update(range(max(left, end_at), min(right, stop)))
            if any(i not in covered for i in range(end_at, stop) if not context[i].isspace()):
                continue
            # Preserve each answer occurrence inside every assigned gold or supporting quote.
            if any(
                last > len(trimmed)
                for qa in result.qa_pairs
                if atom.atom_id in qa.gold_atom_ids or atom.atom_id in qa.supporting_atom_ids
                for answer in set(qa.answers)
                for _, last in squad_span_locations(old, answer)
            ):
                continue
            atom.source_span = trimmed
            locations[atom.atom_id] = [(start, end_at)]
            result.annotation_meta.transformations.append(
                GroundingEvent(
                    code="TRIM_REDUNDANT_SOURCE_SUFFIX",
                    stage="span_compaction",
                    message="Trimmed a literal suffix already covered elsewhere in the atom bank",
                    atom_id=atom.atom_id,
                    details={
                        "before": old,
                        "after": trimmed,
                        "source_start": start,
                        "source_end_before": stop,
                        "source_end_after": end_at,
                    },
                )
            )
            break
    return result


def validate_squad_span_pilot(report_path, checkpoints):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    before, after = report["before_pairs_chars"], report["after_pairs_chars"]
    if (
        report["policy"] != "literal-source-suffix-v1"
        or report["records"] < 1
        or report["answer_preservation_rate"] != 1
        or after[0] > before[0]
        or after[1] >= before[1]
        or any(
            report["qc"].get(k)
            for k in ("errors", "invalid_spans", "parse_errors", "grounding_failures")
        )
    ):
        raise ValueError("The source span compaction pilot did not pass")
    inputs = report["input_checkpoint_sha256"]
    if len(inputs) != report["records"]:
        raise ValueError("Incomplete source span pilot input manifest")
    for name, expected in inputs.items():
        if Path(name).name != name or not name.endswith(".jsonl"):
            raise ValueError("Invalid source span pilot input name")
        if squad_annotation_sha256(checkpoints / name) != expected:
            raise ValueError(f"Source span pilot input changed: {name}")
    return report


def write_squad_span_export(export, checkpoints, sources, compact_spans):
    before_pairs = before_chars = after_pairs = after_chars = trimmed_atoms = 0
    for rid, source in sources.items():
        original = (checkpoints / (rid + ".jsonl")).read_text(encoding="utf-8")
        if not compact_spans:
            export.write(original)
            continue
        record = StructuredRecord.model_validate_json(original)
        revised = compact_squad_source_spans(record)
        validate_annotation_cache(revised, source)
        validate_squad_answer_offsets(revised, source)
        pairs, chars = squad_span_metrics(record)
        before_pairs += pairs
        before_chars += chars
        revised_pairs, revised_chars = squad_span_metrics(revised)
        if revised_pairs > pairs or revised_chars > chars:
            raise ValueError(f"Source span overlap increased: {rid}")
        after_pairs += revised_pairs
        after_chars += revised_chars
        trimmed_atoms += sum(
            a.source_span != b.source_span for a, b in zip(record.atoms, revised.atoms, strict=True)
        )
        export.write(revised.model_dump_json() + "\n")
    return (
        {
            "before_pairs_chars": [before_pairs, before_chars],
            "after_pairs_chars": [after_pairs, after_chars],
            "trimmed_atoms": trimmed_atoms,
        }
        if compact_spans
        else None
    )


def safe_squad_xml_text(xml):
    try:
        ET.fromstring(xml)
        return xml
    except ET.ParseError:
        if "<!" in xml or "<?" in xml:
            return xml
    parts = re.split(r"(<[^<>]*>)", xml)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"&(?!amp;|lt;|gt;|apos;|quot;|#\d+;|#x[0-9A-Fa-f]+;)", "&amp;", parts[i])
    candidate = "".join(parts)
    if candidate != xml:
        try:
            ET.fromstring(candidate)
        except ET.ParseError:
            return xml
    return candidate


def squad_evidence_cases(record, source):
    atoms = {a.atom_id: a for a in record.atoms}
    originals = {q["id"]: q for q in source["questions"]}
    alternates = {v["question_id"] for v in squad_gold_offset_alternatives(record, source)}
    cases = []
    boundaries = [
        0,
        *[m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", record.context)],
        len(record.context),
    ]
    for qa in record.qa_pairs:
        if (
            qa.is_irrelevant
            or not qa.answers
            or qa.question_id not in originals
            or not qa.gold_atom_ids
        ):
            continue
        gold = [atoms[i] for i in qa.gold_atom_ids]
        uncovered = [
            ans for ans in dict.fromkeys(qa.answers) if not any(ans in a.source_span for a in gold)
        ]
        if not uncovered and qa.question_id not in alternates:
            continue
        candidates = []
        for atom in gold:
            span = atom.source_span
            loc = squad_span_locations(record.context, span)
            if len(loc) != 1:
                continue
            start, end = loc[0]
            options = {span} if not uncovered else set()
            for ans in uncovered:
                for low, high in squad_span_locations(record.context, ans):
                    left, right = min(start, low), max(end, high)
                    context_left = max(b for b in boundaries if b <= left)
                    context_right = min(b for b in boundaries if b >= right)
                    for lo, hi in ((left, right), (context_left, context_right)):
                        if hi - lo <= len(span) + 400:
                            quote = record.context[lo:hi].strip()
                            if all(
                                a in quote
                                or any(
                                    a in other.source_span
                                    for other in gold
                                    if other.atom_id != atom.atom_id
                                )
                                for a in qa.answers
                            ):
                                options.add(quote)
            candidates.extend(
                {"atom_id": atom.atom_id, "quote": q}
                for q in sorted(options, key=lambda q: (len(q), q))
            )
        if not candidates:
            raise ValueError(
                f"{qa.question_id}: no bounded evidence containing the source answer and selected evidence"
            )
        original = originals[qa.question_id]
        cases.append(
            {
                "question_id": qa.question_id,
                "question": qa.question,
                "answers": list(qa.answers),
                "original_answer_offsets": original["answer_starts"],
                "alternate": qa.question_id in alternates,
                "candidates": candidates[:8],
            }
        )
    return cases


def resolve_squad_evidence(annotator, record, source):
    cases = squad_evidence_cases(record, source)
    if not cases:
        return record
    system = (
        "Validate evidence for extractive reading comprehension. The answer labels are fixed. "
        "Choose the shortest candidate quotation which independently answers the exact question using its predicate and the named answer. "
        "If one candidate spans a reference such as the song, the video, or she and its antecedent, count it when the preceding sentences clearly name the same entity or work. Use the fullest candidate if the shorter one omits a qualifier in the question. "
        "A reference offset may point at an earlier mention in a different event. Judge the candidate quotation itself. "
        "Copy a contiguous phrase from the chosen candidate locating the event or fact asked about. The exact answer must occur elsewhere in the same candidate if it is outside this phrase. "
        "If none supports the answer, set choice to 0 and proof to an empty string. Number candidates from 1 in the given order. "
        'Return only JSON with one row per question: {"verdicts":[{"question_id":"...","choice":1,"proof":"exact substring"}]}.'
    )
    raw = annotator._call("evidence_verification", system, json.dumps(cases, ensure_ascii=False))
    data = json.loads(
        re.sub(
            r"\A\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60\Z", r"\1", raw.strip(), flags=re.DOTALL
        )
    )
    verdicts = data.get("verdicts", []) if isinstance(data, dict) else []
    if not isinstance(verdicts, list) or any(not isinstance(v, dict) for v in verdicts):
        raise ValueError("Evidence verifier returned invalid verdicts")
    expected = {c["question_id"] for c in cases}
    if len(verdicts) != len(cases) or {v.get("question_id") for v in verdicts} != expected:
        raise ValueError("Evidence verifier did not decide all questions exactly once")
    decisions = {v["question_id"]: v for v in verdicts}
    result = record.model_copy(deep=True)
    atoms = {a.atom_id: a for a in result.atoms}
    for case in cases:
        qid = case["question_id"]
        decision = decisions[qid]
        i, proof = decision.get("choice"), decision.get("proof")
        if (
            type(i) is not int
            or not (1 <= i <= len(case["candidates"]))
            or not isinstance(proof, str)
            or not proof
        ):
            raise ValueError(f"{qid}: no grounded evidence accepted by dedicated verifier")
        candidate = case["candidates"][i - 1]
        atom = atoms[candidate["atom_id"]]
        quote = candidate["quote"]
        qa = next(q for q in result.qa_pairs if q.question_id == qid)
        sibling_quotes = [
            atoms[atom_id].source_span for atom_id in qa.gold_atom_ids if atom_id != atom.atom_id
        ]
        if (
            proof not in quote
            or quote not in result.context
            or not all(
                any(answer in span for span in [quote, *sibling_quotes])
                for answer in case["answers"]
            )
        ):
            raise ValueError(
                f"{qid}: verifier phrase or source answer is missing from grounded evidence"
            )
        before = atom.source_span
        # Multiple questions can expand one atom. Preserve both previously approved spans.
        if before not in quote:
            if quote not in before:
                raise ValueError(f"{qid}: evidence expansions disagree")
            quote = before
        atom.source_span = quote
        atom.span_valid = True
        result.annotation_meta.transformations.append(
            GroundingEvent(
                code="VERIFY_SOURCE_EVIDENCE_QUOTE",
                stage="evidence_verification",
                atom_id=atom.atom_id,
                question_id=qid,
                message="Dedicated verifier selected a literal answer-bearing candidate",
                details={
                    "before": before,
                    "after": quote,
                    "proof": proof,
                    "response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                },
            )
        )
    reviewed = {c["question_id"] for c in cases}
    for item in squad_gold_offset_alternatives(result, source):
        if item["question_id"] not in reviewed:
            continue
        result.annotation_meta.transformations.append(
            GroundingEvent(
                code="VERIFY_ALTERNATE_GOLD_OCCURRENCE",
                stage="evidence_verification",
                question_id=item["question_id"],
                message="Dedicated verifier confirmed the answer in the relevant event quotation",
                details=item,
            )
        )
    return result


@contextmanager
def squad_evidence_repair_scope(annotator):
    prior_call = annotator._call
    prior_flag = getattr(annotator, "_squad_fixed_evidence", False)
    prior_edits = getattr(annotator, "_squad_xml_repairs", [])
    annotator._squad_xml_repairs = []

    def call(stage, system, user):
        raw = prior_call(stage, system, user)
        if stage not in {
            "decomposition",
            "irrelevant_probe",
            "question_annotation",
            "annotation_verification",
        }:
            return raw
        cleaned = safe_squad_xml_text(raw)
        if cleaned != raw:
            annotator._squad_xml_repairs.append(
                {"stage": stage, "raw_sha256": hashlib.sha256(raw.encode()).hexdigest()}
            )
        return cleaned

    annotator._call = call
    annotator._squad_fixed_evidence = True
    try:
        yield
    finally:
        annotator._call = prior_call
        annotator._squad_fixed_evidence = prior_flag
        annotator._squad_xml_repairs = prior_edits


def run_squad_rejected_pilot(source_path, root, runtime, model, budget, previous_pilot=None):
    ids = [f"squad_full_v2_0_train_{i}" for i in (8, 14, 21, 24, 26, 28)]
    expected = {rid for rid in ids}
    digest = squad_annotation_sha256(source_path)
    existing = root / ("squad_v2_literal_relations_v5_" + digest[:12])
    if runtime["busy"] or runtime.get("annotator") is None or runtime["annotator"]._model is None:
        raise RuntimeError("The resident Qwen annotator must be idle for the pilot")
    if runtime.get("squad_offset_annotator_signature") != (model, budget):
        raise ValueError("The resident model configuration differs from the full job")
    sources = {rid: src for rid, src in load_source_records(source_path).items() if rid in expected}
    with (existing / "rejected.jsonl").open(encoding="utf-8") as stream:
        rejections = {
            r["record_id"]: r for l in stream if (r := json.loads(l))["record_id"] in expected
        }
    if sources.keys() != expected or rejections.keys() != expected:
        raise ValueError("Some required pilot records are missing from source or rejection log")
    out = root / (
        "squad_evidence_repair_pilot_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    out.mkdir(exist_ok=False)
    with (out / "source.jsonl").open("x", encoding="utf-8") as stream:
        for rid in ids:
            stream.write(json.dumps(dict(sources[rid], id=rid), ensure_ascii=False) + "\n")
    print("REPAIR PILOT:", out, flush=True)
    previous_records = {}
    if previous_pilot is not None:
        old = json.loads((previous_pilot / "qc.json").read_text(encoding="utf-8"))
        if (old["raw_sha256"], old["model"], old["budget"]) != (digest, model, budget):
            raise ValueError("Previous pilot source or model configuration differs")
        if old["atoms_sha256"] != squad_annotation_sha256(previous_pilot / "atoms.jsonl"):
            raise ValueError("Previous pilot atoms changed after validation")
        previous_records = {
            r.record_id: r for r in read_canonical_jsonl(previous_pilot / "atoms.jsonl")
        }
    accepted = []
    runtime["busy"] = True
    annotator = runtime["annotator"]
    previous_sink = annotator.response_sink
    try:
        annotator.response_sink = lambda reply: write_raw_response_jsonl(
            reply, out / "responses.jsonl"
        )
        with (
            squad_evidence_repair_scope(annotator),
            (out / "atoms.jsonl").open("x", encoding="utf-8") as sink,
        ):
            for rid in ids:
                annotator._begin_record(rid)
                annotator._squad_xml_repairs.clear()
                pending = rejections[rid].get("record")
                print(
                    "PILOT",
                    rid,
                    "recheck archived atoms" if pending else "rerun Qwen XML stages",
                    flush=True,
                )
                try:
                    if rid in previous_records:
                        record = previous_records[rid]
                        validate_annotation_cache(record, sources[rid])
                        validate_squad_answer_offsets(record, sources[rid])
                    elif pending is None:
                        record, _ = annotate_squad_with_offsets(annotator, rid, sources[rid])
                    else:
                        record, _ = finalize_squad_annotation(
                            annotator, StructuredRecord.model_validate(pending), sources[rid]
                        )
                except ValueError as error:
                    quarantine_record(
                        out / "rejected.jsonl",
                        rid,
                        error,
                        getattr(error, "record", None),
                        annotator,
                        "evidence-pilot",
                    )
                    print("PILOT REJECTED", rid, error, flush=True)
                    continue
                sink.write(record.model_dump_json() + "\n")
                sink.flush()
                os.fsync(sink.fileno())
                accepted.append(rid)
                print("PILOT ACCEPTED", rid, len(record.atoms), len(record.qa_pairs), flush=True)
    finally:
        annotator.response_sink = previous_sink
        runtime["busy"] = False
    qc = validate_jsonl(
        out / "atoms.jsonl", source_path=out / "source.jsonl", reject_span_mismatch=True
    )
    passed = (
        set(accepted) == expected
        and qc["answer_preservation_rate"] == 1
        and not any(
            qc.get(k)
            for k in (
                "errors",
                "invalid_spans",
                "parse_errors",
                "grounding_failures",
                "canonical_unknown_atom_references",
            )
        )
    )
    summary = {
        "policy": "xml-text-and-evidence-quote-v1",
        "raw_sha256": digest,
        "model": model,
        "budget": budget,
        "ids": ids,
        "accepted": accepted,
        "qc": qc,
        "passed": passed,
        "atoms_sha256": squad_annotation_sha256(out / "atoms.jsonl"),
    }
    write_new_json(out / "qc.json", summary)
    print(
        "REPAIR PILOT COMPLETE",
        out,
        "accepted",
        len(accepted),
        "questions",
        qc["source_questions"],
        "pass",
        passed,
        flush=True,
    )
    return out


def load_squad_evidence_repair_pilot(path, source_digest, model, budget):
    report = json.loads((path / "qc.json").read_text(encoding="utf-8"))
    review = json.loads((path / "review.json").read_text(encoding="utf-8"))
    targets = {f"squad_full_v2_0_train_{i}" for i in (8, 14, 21, 24, 26, 28)}
    digest = squad_annotation_sha256(path / "atoms.jsonl")
    if (
        report.get("policy") != "xml-text-and-evidence-quote-v1"
        or not report.get("passed")
        or (report["raw_sha256"], report["model"], report["budget"])
        != (source_digest, model, budget)
        or set(report["accepted"]) != targets
        or report["atoms_sha256"] != digest
        or not review.get("passed")
        or review.get("atoms_sha256") != digest
    ):
        raise ValueError("The XML and evidence repair pilot does not qualify for this run")
    records = read_canonical_jsonl(path / "atoms.jsonl")
    if len(records) != len(targets) or {r.record_id for r in records} != targets:
        raise ValueError("Evidence repair pilot record IDs do not match the six test cases")
    return records
