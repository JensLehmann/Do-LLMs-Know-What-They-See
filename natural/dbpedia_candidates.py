"""Bounded, subject-balanced candidate sampling from a pinned DBpedia release."""

import argparse
import bz2
from collections import Counter
import hashlib
import heapq
from pathlib import Path

from natural.dbpedia_coverage import IRI_TRIPLE, ONTOLOGY
from exposurelab.io import atomic_json, file_digest, read_json, stable_seed, write_jsonl


class LargestFirst:
    def __init__(self, key):
        self.key = key

    def __lt__(self, other):
        return self.key > other.key


class CandidateSample:
    def __init__(self, properties, count, seed):
        if count < 1 or len({p for ps in properties.values() for p in ps}) != sum(
                len(ps) for ps in properties.values()):
            raise ValueError("Need positive sample size and nonoverlapping property mappings.")
        self.properties, self.count, self.seed = properties, count, seed
        self.lookup = {ONTOLOGY + prop: relation for relation, props in properties.items()
                       for prop in props}
        self.selected = {relation: {} for relation in properties}
        self.heaps = {relation: [] for relation in properties}
        self.counts = Counter()

    def add(self, subject, predicate, obj):
        relation = self.lookup.get(predicate)
        if relation is None:
            return
        self.counts[predicate] += 1
        selected, heap = self.selected[relation], self.heaps[relation]
        if subject not in selected:
            key = (stable_seed(self.seed, "subject", relation, subject), subject)
            if len(heap) >= self.count and key >= heap[0].key:
                return
            if len(heap) >= self.count:
                del selected[heapq.heappop(heap).key[1]]
            selected[subject] = set()
            heapq.heappush(heap, LargestFirst(key))
        selected[subject].add((predicate, obj))

    def rows(self):
        for relation in sorted(self.selected):
            for subject, assertions in sorted(self.selected[relation].items()):
                objects = sorted({obj for _, obj in assertions})
                chosen = min(objects, key=lambda obj: (
                    stable_seed(self.seed, "object", relation, subject, obj), obj))
                identity = hashlib.sha256(
                    f"{relation}\0{subject}\0{chosen}".encode()).hexdigest()[:24]
                yield {
                    "candidate_id": f"dbpedia:{relation}:{identity}",
                    "relation": relation, "subject_iri": subject, "object_iri": chosen,
                    "source_objects": objects,
                    "source_assertions": [{"predicate": predicate, "object": obj}
                                          for predicate, obj in sorted(assertions)],
                    "source_variant": "cleaned",
                    "status": "pending_metadata_reference_and_eligibility",
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--definitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh candidate directory.")
    policy = read_json(args.policy)
    if (file_digest(args.source) != policy["source"]["sha256"]
            or args.source.stat().st_size != policy["source"]["bytes"]
            or file_digest(args.definitions) != policy["definition_provenance_sha256"]):
        raise ValueError("Pinned source or normalization-definition identity differs.")
    for definition in read_json(args.definitions)["definitions"]:
        if file_digest(Path(definition["file"])) != definition["sha256"]:
            raise ValueError("A property definition changed.")
    sample = CandidateSample(
        policy["relation_properties"], policy["subjects_per_relation"], policy["seed"])
    total = 0
    with bz2.open(args.source, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = IRI_TRIPLE.fullmatch(line)
            if match is None or any("\\" in term for term in match.groups()):
                raise ValueError(f"Unsupported RDF serialization at line {number}.")
            total += 1
            sample.add(*match.groups())
    rows = list(sample.rows())
    if len({row["candidate_id"] for row in rows}) != len(rows):
        raise ValueError("Candidate ID collision.")
    counts = Counter(row["relation"] for row in rows)
    if counts != {relation: policy["subjects_per_relation"]
                  for relation in policy["relation_properties"]}:
        raise ValueError("Insufficient source subjects for the frozen sampling policy.")
    write_jsonl(args.output / "candidates.jsonl", rows)
    atomic_json(args.output / "manifest.json", {
        "status": "candidate_frame_only", "source_sha256": policy["source"]["sha256"],
        "source_version": policy["source"]["version"], "source_triples": total,
        "policy_sha256": file_digest(args.policy),
        "definitions_sha256": file_digest(args.definitions),
        "generator_sha256": file_digest(Path(__file__)),
        "rdf_reader_sha256": file_digest(Path(__file__).with_name("dbpedia_coverage.py")),
        "candidates_sha256": file_digest(args.output / "candidates.jsonl"),
        "candidates": len(rows), "subjects_per_relation": dict(counts),
        "source_property_triples": dict(sample.counts),
        "reference_time": policy["reference_time"],
        "required_next": policy["eligibility_after_candidate_selection"],
        "limitations": policy["limitations"],
    })
    print(f"Selected {len(rows)} candidate records from {total:,} source triples.")


if __name__ == "__main__":
    main()
