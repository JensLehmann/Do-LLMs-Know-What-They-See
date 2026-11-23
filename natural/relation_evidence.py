"""Narrow relation-pattern candidates for a blinded extraction audit.

These rules identify text to review. They do not validate entity identity,
reference truth, or extraction accuracy.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl


PATTERNS = {
    "birthplace": [
        r"{s},?\s+(?:was\s+)?born\s+(?:in|at)\s+{o}",
        r"{o}\s+(?:is|was)\s+the\s+birthplace\s+of\s+{s}",
    ],
    "education": [
        r"{s}\s+(?:studied\s+at|attended|graduated\s+from|was\s+educated\s+at)\s+{o}",
        r"{s}\s+(?:is|was)\s+(?:a|an)\s+(?:graduate|alumnus|alumna)\s+of\s+{o}",
    ],
    "award": [
        r"{s}\s+(?:won|received|was\s+awarded)\s+(?:the\s+)?{o}",
        r"{s}\s+(?:is|was)\s+(?:a|the)\s+recipient\s+of\s+(?:the\s+)?{o}",
        r"(?:the\s+)?{o}\s+was\s+awarded\s+to\s+{s}",
    ],
    "founder": [
        r"{s}\s+was\s+(?:co-?)?founded\s+by\s+{o}",
        r"{o}\s+(?:co-?)?founded\s+{s}",
        r"{o}\s+(?:is|was)\s+(?:a|the)\s+(?:co-?)?founder\s+of\s+{s}",
    ],
    "headquarters": [
        r"{s}\s+(?:is|was)\s+headquartered\s+in\s+{o}",
        r"{s}\s+has\s+(?:its\s+)?headquarters\s+in\s+{o}",
        r"(?:the\s+)?headquarters\s+of\s+{s}\s+(?:are|were|is|was)\s+(?:located\s+)?in\s+{o}",
    ],
    "author": [
        r"{s}\s+was\s+(?:written|authored)\s+by\s+{o}",
        r"{o}\s+(?:wrote|authored)\s+(?:the\s+(?:book|novel)\s+)?{s}",
        r"{o}\s+(?:is|was)\s+the\s+author\s+of\s+{s}",
        r"{s}\s+is\s+(?:a|an)\s+[^.!?\n]{0,60}?\b(?:novel|book|novella|short\s+story)\s+(?:written\s+)?by\s+{o}",
    ],
    "director": [
        r"{s}\s+was\s+(?:co-?)?directed\s+by\s+{o}",
        r"{o}\s+(?:co-?)?directed\s+(?:the\s+film\s+)?{s}",
        r"{o}\s+(?:is|was)\s+the\s+director\s+of\s+{s}",
        r"{s}\s+is\s+(?:a|an)\s+[^.!?\n]{0,60}?\bfilm\s+(?:written\s+and\s+)?directed\s+by\s+{o}",
    ],
    "publisher": [
        r"{s}\s+was\s+published\s+by\s+{o}",
        r"{o}\s+published\s+(?:the\s+(?:book|novel)\s+)?{s}",
        r"{o}\s+(?:is|was)\s+the\s+publisher\s+of\s+{s}",
    ],
}
CAUTION = re.compile(
    r"\b(?:not|never|neither|nor|alleged|allegedly|rumou?r|false|falsely|"
    r"claims?|claimed|denies|denied|whether|if|might|could|would)\b", re.I)


def phrase_pattern(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("An explicit endpoint surface is required.")
    return r"(?<!\w)" + r"\s+".join(re.escape(word) for word in name.split()) + r"(?!\w)"


def relation_matches(text, subject, obj, relation):
    if relation not in PATTERNS:
        raise ValueError("Unknown relation family.")
    if subject.casefold() == obj.casefold():
        return []
    s, o = phrase_pattern(subject), phrase_pattern(obj)
    output = []
    for index, pattern in enumerate(PATTERNS[relation]):
        regex = re.compile(pattern.replace("{s}", s).replace("{o}", o), re.I)
        for match in regex.finditer(text):
            # Context guards are deliberately reported rather than interpreted
            # as proof that the relation is false.
            left = max(0, match.start() - 120, text.rfind("\n", 0, match.start()) + 1,
                       text.rfind(".", 0, match.start()) + 1)
            boundary = re.search(r"[.!?\n]", text[match.end():match.end() + 120])
            right = match.end() + boundary.end() if boundary else min(len(text), match.end() + 120)
            context = text[left:right]
            flags = []
            if CAUTION.search(context):
                flags.append("negation_or_uncertainty_context")
            if "?" in context:
                flags.append("question_context")
            if any(char in context for char in ('"', "“", "”")):
                flags.append("quotation_context")
            output.append({
                "rule": f"{relation}:{index}", "start": match.start(), "end": match.end(),
                "matched_text": match.group(), "context": context, "review_flags": flags,
                "status": "guarded_rule_match" if flags else "unflagged_rule_match",
            })
    return output


def display_text(spans):
    # API spans were decoded independently and may lose boundary whitespace.
    # Preserve originals separately; the display inserts explicit separators.
    return " ".join(span[0] for span in spans)


def annotate_candidate(candidate):
    rows = []
    for window in candidate["windows"]:
        identity = {
            "candidate_id": candidate["candidate_id"], "relation": candidate["relation"],
            "subject": candidate["surfaces"]["subject"]["surface"],
            "object": candidate["surfaces"]["object"]["surface"],
            "shard": window["shard"], "rank": window["rank"],
            "sample_order": window["sample_order"],
            "inclusion_probability": window["inclusion_probability"],
            "population_occurrences": window["population_occurrences"],
            "sample_size": window["sample_size"],
            "availability": window["availability"], "doc_ix": window["doc_ix"],
            "response_sha256": window["response_sha256"],
            "anchor_role": candidate["anchor_role"],
        }
        if window["availability"] != "retrieved":
            rows.append({**identity, "status": "unavailable", "human_annotation": None})
            continue
        text = display_text(window["spans"])
        matches = relation_matches(text, identity["subject"], identity["object"], identity["relation"])
        state = ("unflagged_rule_match" if any(not m["review_flags"] for m in matches)
                 else "guarded_rule_match" if matches else "no_rule_match")
        rows.append({
            **identity, "status": state, "text": text, "raw_spans": window["spans"],
            "matches": matches, "human_annotation": None,
            "text_representation": "Space-separated API spans for review; not a lossless token reconstruction",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh extraction directory.")
    complete = read_json(args.rank_sample / "complete.json")
    source = args.rank_sample / "windows.jsonl"
    if (complete["status"] != "occurrence_feasibility_complete_unannotated"
            or complete["windows_sha256"] != file_digest(source)):
        raise ValueError("Occurrence sample is incomplete or changed.")
    rows = [result for candidate in read_jsonl(source) for result in annotate_candidate(candidate)]
    write_jsonl(args.output / "evidence.jsonl", rows)
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["relation"]][row["status"]] += 1
    atomic_json(args.output / "manifest.json", {
        "status": "rule_candidates_prepared_for_audit_not_validated",
        "rank_sample_complete_sha256": file_digest(args.rank_sample / "complete.json"),
        "windows_sha256": file_digest(source), "processor_sha256": file_digest(Path(__file__)),
        "evidence_sha256": file_digest(args.output / "evidence.jsonl"),
        "by_relation": dict(counts), "windows": len(rows),
        "limitations": [
            "Rule matches are provisional, not human-confirmed affirmative evidence.",
            "No-match windows can contain valid evidence expressed in other ways.",
            "Entity identity, alias ambiguity, relation scope and reference truth need review.",
            "Quoted, uncertain and question contexts are separately flagged.",
            "Do not extrapolate rule matches to corpus totals before the extraction audit.",
        ],
    })
    print(f"Prepared {len(rows)} occurrence windows for extraction review.")


if __name__ == "__main__":
    main()
