"""Development revision of relation-evidence rules; human validation is pending.

Adds bibliographic/credit forms and limited grammatical variants observed in the
64-candidate development panel. Coreference, possession and generic location
remain review candidates rather than accepted affirmative assertions.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from natural.relation_evidence import (
    CAUTION, display_text, phrase_pattern, relation_matches as original_matches)


DIRECT = {
    "author": [
        r"{s}\s+(?:\([^()\n]{1,40}\)\s*)?(?:series\s+)?by\s+{o}",
    ],
    "director": [
        r"{s}\s+(?:\((?:18|19|20)\d{2}\)\s*)?(?:co-?)?directed\s+by\s+{o}",
    ],
    "founder": [
        r"{s}\s+was\s+(?:a|an)\s+[^.!?\n]{0,80}?\b(?:company|organization|organisation|studio|charity)\s+(?:founded|established)\s+by\s+{o}",
        r"{s}\s+was\s+(?:co-?)?founded\s+in\s+(?:18|19|20)\d{2}\s+by\s+{o}",
        r"{o}\s+(?:co-?)?founded\s+(?:the\s+)?(?:company|organization|organisation|studio|charity)\s+{s}",
    ],
    "birthplace": [
        r"{s}\s*(?:\([^()\n]{1,100}\)\s*)?,?\s*(?:was\s+)?born\s+in\s+the\s+[^.!?\n]{0,35}?\b(?:town|city|village)\s+of\s+{o}",
    ],
    "education": [
        r"{s}\s+(?:earned|obtained|received)\s+(?:a|an|his|her)\s+(?:degree|doctorate|Ph\.?D\.?|master['’]s(?:\s+degree)?|bachelor['’]s(?:\s+degree)?)\s+(?:at|from)\s+{o}",
    ],
    "award": [
        r"{s}\s+(?:won|received|was\s+awarded)\s+the\s+(?:18|19|20)\d{2}\s+{o}",
    ],
    "headquarters": [
        r"{s},\s+headquartered\s+in\s+{o}",
    ],
    "publisher": [
        r"{s}\s+(?:was|is)\s+published\s+(?:in\s+(?:18|19|20)\d{2}\s+)?by\s+{o}",
    ],
}

HINT = {
    "author": [r"{o}['’]s\s+{s}"],
    "director": [r"(?:writer-)?director(?:-star)?\s+{o}"],
    "founder": [
        r"\b(?:he|she)\s+(?:has\s+)?founded\s+(?:the\s+company\s+)?{s}",
        r"\b(?:he|she)\s+is\s+(?:the\s+)?founder\s+of\s+(?:the\s+social\s+enterprise\s+)?{s}",
    ],
    "birthplace": [
        r"\b(?:he|she)\s+was\s+born\s+(?:in|at)\s+(?:the\s+[^.!?\n]{0,35}?\b(?:town|city|village)\s+of\s+)?{o}",
    ],
    "education": [r"{o}\s+[^.!?\n]{0,50}?\bwhere\s+(?:he|she)\s+(?:got|earned|obtained)"],
    "award": [],
    "headquarters": [r"\bbased\s+in\s+{o}"],
    "publisher": [r"\bpublished\s+by:\s+(?:the\s+)?{o}"],
}


def matches(text, subject, obj, relation):
    if relation not in DIRECT:
        raise ValueError("Unknown relation.")
    if subject.casefold() == obj.casefold():
        return []
    # Substring containment does not establish two entity mentions.
    overlap = bool(re.search(phrase_pattern(subject), obj, re.I)
                   or re.search(phrase_pattern(obj), subject, re.I))
    output = [{**row, "rule": f"v1:{row['rule']}", "kind": "direct_lexical"}
              for row in original_matches(text, subject, obj, relation)]
    s, o = phrase_pattern(subject), phrase_pattern(obj)
    both = all(re.search(pattern, text, re.I) for pattern in (s, o))
    for kind, patterns in (("direct_lexical", DIRECT[relation]), ("context_hint", HINT[relation])):
        if kind == "context_hint" and not both:
            continue
        for index, pattern in enumerate(patterns):
            regex = re.compile(pattern.replace("{s}", s).replace("{o}", o), re.I)
            for match in regex.finditer(text):
                left = max(0, match.start() - 120, text.rfind("\n", 0, match.start()) + 1,
                           text.rfind(".", 0, match.start()) + 1)
                boundary = re.search(r"[.!?\n]", text[match.end():match.end() + 120])
                right = match.end() + boundary.end() if boundary else min(len(text), match.end() + 120)
                context = text[left:right]
                flags = []
                if CAUTION.search(context) or re.search(r"\b\w+n['’]t\b", context, re.I):
                    flags.append("negation_or_uncertainty_context")
                if "?" in context:
                    flags.append("question_context")
                if any(char in context for char in ('"', "“", "”")):
                    flags.append("quotation_context")
                if kind == "context_hint":
                    flags.append("coreference_or_relation_scope_requires_review")
                output.append({
                    "rule": f"v2:{relation}:{kind}:{index}", "kind": kind,
                    "start": match.start(), "end": match.end(), "matched_text": match.group(),
                    "context": context, "review_flags": flags,
                    "status": "guarded_rule_match" if flags else "unflagged_rule_match",
                })
    for row in output:
        if re.search(r"\b\w+n['’]t\b", row["context"], re.I):
            if "negation_or_uncertainty_context" not in row["review_flags"]:
                row["review_flags"] = [*row["review_flags"], "negation_or_uncertainty_context"]
            row["status"] = "guarded_rule_match"
        if overlap:
            row["review_flags"] = [*row["review_flags"], "overlapping_endpoint_surfaces"]
            row["status"] = "guarded_rule_match"
    return output


def classify(text, subject, obj, relation):
    found = matches(text, subject, obj, relation)
    status = ("unflagged_rule_match" if any(not row["review_flags"] for row in found)
              else "guarded_or_context_candidate" if found else "no_rule_match")
    return status, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-sample", type=Path, required=True)
    parser.add_argument("--corpus-sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh development extraction directory.")
    inputs = {}
    for root, name, key in ((args.rank_sample, "windows", "windows_sha256"),
                            (args.corpus_sample, "observations", "observations_sha256")):
        complete = read_json(root / "complete.json")
        source = root / f"{name}.jsonl"
        if complete[key] != file_digest(source):
            raise ValueError("Retrieval input checksum mismatch.")
        inputs[name] = file_digest(source)
    rows = []
    for frame, root, filename in (("occurrence_rank", args.rank_sample, "windows"),
                                  ("pair_retrieval", args.corpus_sample, "observations")):
        for candidate in read_jsonl(root / f"{filename}.jsonl"):
            windows = (candidate["windows"] if frame == "occurrence_rank"
                       else candidate["queries"].get("pair_passages", {}).get("documents", []))
            for index, window in enumerate(windows):
                row = {
                    "frame": frame, "candidate_id": candidate["candidate_id"],
                    "relation": candidate["relation"], "window_index": index,
                    "doc_ix": window["doc_ix"], "availability": window["availability"],
                    "subject": candidate["surfaces"]["subject"]["surface"],
                    "object": candidate["surfaces"]["object"]["surface"],
                    "human_annotation": None,
                }
                if window["availability"] != "retrieved":
                    rows.append({**row, "status": "unavailable"})
                    continue
                text = display_text(window["spans"])
                status, found = classify(text, row["subject"], row["object"], row["relation"])
                rows.append({**row, "text": text, "raw_spans": window["spans"],
                             "status": status, "matches": found})
    counts = defaultdict(Counter)
    for row in rows:
        counts[f"{row['frame']}/{row['relation']}"][row["status"]] += 1
    write_jsonl(args.output / "evidence.jsonl", rows)
    atomic_json(args.output / "manifest.json", {
        "status": "development_rules_not_independently_validated",
        "inputs_sha256": inputs, "processor_sha256": file_digest(Path(__file__)),
        "base_rule_source_sha256": file_digest(Path(__file__).with_name("relation_evidence.py")),
        "evidence_sha256": file_digest(args.output / "evidence.jsonl"), "by_frame_relation": dict(counts),
        "limitations": [
            "These 64 candidates informed rule development and cannot provide an independent precision audit.",
            "Unflagged lexical matches remain provisional; no human annotations are supplied.",
            "Context hints are not accepted assertions and cannot contribute affirmative counts.",
            "Generic location does not establish headquarters; possession does not establish authorship.",
            "No corpus-total expansion or natural-hypothesis inference from these outputs.",
        ],
    })
    print(f"Prepared development rule diagnostics for {len(rows)} windows.")


if __name__ == "__main__":
    main()
