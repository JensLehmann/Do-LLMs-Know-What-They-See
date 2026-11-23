"""Draft natural-fact questions with explicit relation and temporal scope.

Rendering a question does not validate its premise or accepted answer set.
These templates are independent of the synthetic world's narrower entity types.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from exposurelab.io import atomic_json, file_digest, read_jsonl, write_jsonl

VERSION = "natural-question-scope-v1"
RELATIONS = {
    "P19": ("birthplace", "Where was {subject} born?", "event_by_reference_time"),
    "P69": ("education", "Name one educational institution that {subject} "
            "had attended or studied at by the reference time.", "event_by_reference_time"),
    "P166": ("award", "Name one award that {subject} had received by the "
             "reference time.", "event_by_reference_time"),
    "P112": ("founder", "Name one founder or co-founder of {subject}.",
             "event_by_reference_time"),
    "P159": ("headquarters", "Where were the headquarters of {subject} located "
             "at the reference time?", "holds_at_reference_time"),
    "P50": ("author", "Name one author of {subject}.", "event_by_reference_time"),
    "P57": ("director", "Name one director of {subject}.", "event_by_reference_time"),
    "P123": ("publisher", "Name one publisher of {subject} at the reference time.",
             "holds_at_reference_time"),
}


def question_spec(candidate, reference_time):
    """Return an unvalidated question, with no target or accepted-answer leakage."""
    when = datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
    if when.tzinfo is None or when.utcoffset().total_seconds() != 0:
        raise ValueError("An explicit UTC reference time is required.")
    if when.microsecond:
        raise ValueError("Use a whole-second reference time.")
    prop = candidate["property_id"]
    if prop not in RELATIONS:
        raise ValueError("Unsupported natural relation.")
    relation, template, temporal_scope = RELATIONS[prop]
    if candidate["relation"] != relation:
        raise ValueError("Relation and property disagree.")
    subject_id, object_id = candidate["subject_id"], candidate["object_id"]
    if any(not re.fullmatch(r"Q[1-9][0-9]*", value)
           for value in (subject_id, object_id)):
        raise ValueError("Expected explicit Wikidata item identities.")
    if candidate["candidate_id"] != f"{prop}:{subject_id}:{object_id}":
        raise ValueError("Candidate identity and triple disagree.")
    label = candidate.get("subject_label")
    if (not isinstance(label, dict) or label.get("language") not in {"en", "mul"}
            or not isinstance(label.get("value"), str) or not label["value"].strip()
            or any(ord(char) < 32 for char in label["value"])):
        raise ValueError("An English or multilingual-default subject label is required.")
    subject = label["value"]
    # Quote the entity name so punctuation in a title has an explicit boundary.
    text = template.format(subject=json.dumps(subject, ensure_ascii=False))
    prompt = (
        f"Reference time: {when.strftime('%Y-%m-%d %H:%M:%S UTC')}.\n"
        "Consider only events and facts established by that time.\n\n"
        f"{text}\n\n"
        "Give only one answer name. More than one answer may be valid."
    )
    return {
        "version": VERSION,
        "status": "question_draft_eligibility_and_answers_unvalidated",
        "candidate_id": candidate["candidate_id"],
        "property_id": prop, "relation": relation,
        "subject_id": subject_id, "subject_label": label,
        "reference_time": when.astimezone(timezone.utc).isoformat(),
        "temporal_scope": temporal_scope,
        "question": text, "prompt": prompt,
        "accepted_answers": None,
        "required_before_evaluation": [
            "Validate subject identity and relation scope against frozen references.",
            "For time-dependent relations, validate the state at the reference time.",
            "Freeze all reference-supported valid answers and their reviewed aliases.",
            "Resolve name ambiguity and record source and temporal eligibility.",
            "Freeze response formatting and scoring before model outcomes.",
        ],
    }


def assertion_question_spec(candidate, reference_time):
    """Ask for an instance of the historical relation used in passage annotation.

    "Was headquartered in" and "published" do not imply a relation still held
    at the reference time. Preserve question_spec's explicit state-at-time
    interface for analyses that actually require that narrower proposition.
    """
    result = question_spec(candidate, reference_time)
    templates = {
        "P159": "Name one place where {subject} had been headquartered by the reference time.",
        "P123": "Name one publisher that had published {subject} by the reference time.",
    }
    if candidate["property_id"] in templates:
        subject = json.dumps(candidate["subject_label"]["value"], ensure_ascii=False)
        question = templates[candidate["property_id"]].format(subject=subject)
        # Replace the complete question paragraph, never a matching substring
        # within a quoted entity name.
        prefix, old_question, ending = result["prompt"].split("\n\n")
        if old_question != result["question"]:
            raise ValueError("Unexpected question paragraph structure.")
        result.update(question=question, prompt="\n\n".join((prefix, question, ending)),
                      temporal_scope="event_by_reference_time")
        result["required_before_evaluation"] = [
            requirement for requirement in result["required_before_evaluation"]
            if requirement != "For time-dependent relations, validate the state at the reference time."
        ]
        result["required_before_evaluation"].insert(
            1, "Validate that each accepted relation instance occurred by the reference time.")
    result.update(
        version="natural-assertion-question-scope-v2",
        claim_interpretation="At least one occurrence of the relation by the reference time; "
                             "continued validity at that time is not required.")
    return result


def historical_question_spec(candidate, reference_time):
    """Wikidata-reference benchmark scope approved on 28 October 2026.

    Keep earlier renderers intact for reproducing frozen development artifacts.
    This does not certify truth or require external corroboration.
    """
    result = assertion_question_spec(candidate, reference_time)
    prefix = result["prompt"].split("\n\n")[0].split("\n")[0]
    result["prompt"] = (
        prefix + "\nConsider historical occurrence by that time; "
        "a relationship need not still hold.\n\n" + result["question"]
        + "\n\nGive only the complete name of one answer. More than one answer may be valid.")
    result.update(
        version="natural-historical-question-scope-v3",
        answer_reference="frozen_wikidata_statements",
        external_source_support_required=False,
        required_before_evaluation=[
            "Resolve subject identity and match the question to the RDF relation.",
            "Keep normal and preferred historical values; apply recorded temporal qualifiers.",
            "Freeze Wikidata answer entities and name forms, preserving unresolved alternatives.",
            "Flag undated, temporally ambiguous and known post-training values separately.",
            "Use the same historical scope for answer, confidence and abstention tasks.",
            "Freeze response formatting and scoring before model outcomes.",
        ])
    return result


def historical_assertion_spec(candidate, reference_time):
    """Give assertion-confidence tasks the same historical scope as answers."""
    question = historical_question_spec(candidate, reference_time)
    label = candidate.get("object_label")
    if (not isinstance(label, dict) or label.get("language") not in {"en", "mul"}
            or not isinstance(label.get("value"), str) or not label["value"].strip()
            or any(ord(char) < 32 for char in label["value"])):
        raise ValueError("An English or multilingual-default object label is required.")
    subject = json.dumps(candidate["subject_label"]["value"], ensure_ascii=False)
    obj = json.dumps(label["value"], ensure_ascii=False)
    templates = {
        "P19": "{subject} was born in {object}.",
        "P69": "{subject} attended or studied at {object}.",
        "P166": "{subject} received {obj}.",
        "P112": "{obj} founded or co-founded {subject}.",
        "P159": "{subject} was headquartered in {obj}.",
        "P50": "{obj} authored {subject}.",
        "P57": "{obj} directed {subject}.",
        "P123": "{obj} published {subject}.",
    }
    assertion = templates[candidate["property_id"]].format(
        subject=subject, object=obj, obj=obj)
    displayed_time = datetime.fromisoformat(question["reference_time"]).strftime("%Y-%m-%d %H:%M:%S UTC")
    return {
        "version": question["version"],
        "candidate_id": candidate["candidate_id"],
        "reference_time": question["reference_time"],
        "temporal_scope": question["temporal_scope"],
        "assertion": assertion,
        "scoped_assertion": (
            f"By {displayed_time}, the following had occurred "
            f"at least once: {assertion}"),
        "scope_instruction": (
            "Assess whether this had occurred by the reference date. "
            "It need not still be true on that date."),
        "answer_reference": question["answer_reference"],
        "external_source_support_required": False,
    }


def prepare(references, output, reference_time):
    if output.exists():
        raise ValueError("Preserve prior drafts; use a fresh output directory.")
    candidates = list(read_jsonl(references))
    if len({row["candidate_id"] for row in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate identity.")
    questions, unresolved = [], []
    for candidate in candidates:
        historical = candidate["subject_reference"]
        if historical["item_id"] != candidate["subject_id"]:
            raise ValueError("Historical evidence refers to a different subject.")
        if historical.get("reference_time") != reference_time:
            raise ValueError("Historical evidence has a different reference time.")
        if historical["status"] != "retrieved_historical_item":
            unresolved.append({
                "candidate_id": candidate["candidate_id"],
                "status": "question_unavailable_subject_reference_unresolved",
                "reference_status": historical["status"],
            })
            continue
        questions.append(question_spec(candidate, reference_time))
    output.mkdir(parents=True)
    write_jsonl(output / "questions.jsonl", questions)
    write_jsonl(output / "unresolved.jsonl", unresolved)
    atomic_json(output / "manifest.json", {
        "status": "development_question_review_not_a_validated_evaluation_panel",
        "version": VERSION, "reference_time": reference_time,
        "candidates": len(candidates), "rendered_questions": len(questions),
        "unresolved_subjects": len(unresolved),
        "reference_file_sha256": file_digest(references),
        "generator_sha256": file_digest(Path(__file__)),
        "questions_sha256": file_digest(output / "questions.jsonl"),
        "unresolved_sha256": file_digest(output / "unresolved.jsonl"),
        "relations": {prop: {"relation": row[0], "template": row[1], "scope": row[2]}
                      for prop, row in RELATIONS.items()},
        "limitations": [
            "All input candidates are retained; missing references remain unresolved.",
            "Historical KG presence does not establish premise truth or complete answers.",
            "No model predictions or judge outcomes were used to render these questions.",
            "This draft does not change any frozen pilot prompt or qualify a model.",
        ],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--reference-time", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.references, args.output, args.reference_time)


if __name__ == "__main__":
    main()
