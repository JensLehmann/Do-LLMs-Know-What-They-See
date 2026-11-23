"""Inspect relation coverage in a pinned DBpedia release before sampling.

This audits the line-oriented, IRI-only serialization of mapping-based object
files. It rejects any other RDF syntax rather than partially parsing it. Counts
do not establish semantic equivalence to Wikidata properties or fact validity.
"""

import argparse
import bz2
from collections import Counter, defaultdict
from pathlib import Path
import re

from exposurelab.io import atomic_json, file_digest, read_json

# RDF IRIREF excludes ASCII controls/space, not every Unicode whitespace code
# point. The published release contains U+00A0 in an external IRI.
IRI = r'([^\x00-\x20<>"{}|^`]+)'
IRI_TRIPLE = re.compile(rf"^<{IRI}> <{IRI}> <{IRI}> \.$")
INSPECT = (
    "birthPlace", "almaMater", "education", "award", "founder", "headquarter",
    "location", "locationCity", "author", "director", "publisher",
)
ONTOLOGY = "http://dbpedia.org/ontology/"


def scan(lines):
    counts = Counter()
    subjects = defaultdict(set)
    examples = defaultdict(list)
    total = 0
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = IRI_TRIPLE.fullmatch(line)
        if match is None:
            raise ValueError(f"Unsupported object-triple syntax at line {number}.")
        subject, predicate, obj = match.groups()
        # URI escapes require a real RDF parser before identity-based sampling.
        if any("\\" in term for term in (subject, predicate, obj)):
            raise ValueError(f"Escaped IRI requires explicit RDF decoding at line {number}.")
        total += 1
        counts[predicate] += 1
        if predicate.startswith(ONTOLOGY) and predicate[len(ONTOLOGY):] in INSPECT:
            subjects[predicate].add(subject)
            if len(examples[predicate]) < 3:
                examples[predicate].append([subject, obj])
    return {
        "total_triples": total,
        "distinct_predicates": len(counts),
        "inspected_relations": {
            name: {"triples": counts[ONTOLOGY + name],
                   "unique_subjects": len(subjects[ONTOLOGY + name]),
                   "first_examples_in_source_order": examples[ONTOLOGY + name]}
            for name in INSPECT
        },
        "all_predicate_triple_counts": dict(sorted(counts.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--files", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a new coverage report.")
    metadata = read_json(args.manifest)
    reports = {}
    for part in metadata["@graph"]:
        if part.get("@type") != "Part" or part.get("dcv:lang") != "en":
            continue
        path = args.files / part["downloadURL"].rsplit("/", 1)[-1]
        if (file_digest(path) != part["sha256sum"]
                or path.stat().st_size != part["dcat:byteSize"]):
            raise ValueError("Release file does not match published identity.")
        variant = part.get("dcv:tag") or "cleaned"
        with bz2.open(path, "rt", encoding="utf-8") as source:
            reports[variant] = {
                "path": str(path), "sha256": part["sha256sum"], **scan(source),
            }
        print(f"{variant}: {reports[variant]['total_triples']:,} triples.", flush=True)
    if set(reports) != {"cleaned", "disjointDomain", "disjointRange"}:
        raise ValueError("Expected all three documented quality variants.")
    atomic_json(args.output, {
        "status": "coverage_feasibility_only",
        "manifest_sha256": file_digest(args.manifest),
        "analyzer_sha256": file_digest(Path(__file__)),
        "variants": reports,
        "cautions": [
            "Property names alone do not establish semantic equivalence.",
            "Source-order examples are inspection aids, not a random sample.",
            "No candidates or model outcomes were selected in this audit.",
            "Type-filtered variants are retained to assess selection effects.",
            "A release label is not an independently verified Wikipedia dump timestamp.",
        ],
    })


if __name__ == "__main__":
    main()
