"""Stream a pinned Wikidata5M archive into a bounded, subject-balanced frame."""

import argparse
from collections import Counter
import heapq
from pathlib import Path
import re
import tarfile

from exposurelab.io import atomic_json, file_digest, read_json, stable_seed, write_jsonl


class SubjectSample:
    def __init__(self, properties, per_relation, seed):
        self.properties = properties
        self.per_relation = per_relation
        self.seed = seed
        self.heaps = {prop: [] for prop in properties}
        self.selected = {prop: {} for prop in properties}
        self.triples = Counter()
        if per_relation <= 0:
            raise ValueError("Candidate count must be positive.")

    def add(self, subject, prop, obj):
        if prop not in self.properties:
            return
        if not re.fullmatch(r"Q[1-9][0-9]*", subject) or not re.fullmatch(r"Q[1-9][0-9]*", obj):
            raise ValueError("Expected Wikidata entity identifiers.")
        self.triples[prop] += 1
        selected, heap = self.selected[prop], self.heaps[prop]
        if subject in selected:
            selected[subject].add(obj)
            return
        priority = stable_seed(self.seed, "subject", prop, subject)
        numeric_id = int(subject[1:])
        if len(heap) >= self.per_relation and (priority, numeric_id) >= (-heap[0][0], -heap[0][1]):
            return
        if len(heap) >= self.per_relation:
            _, _, evicted = heapq.heappop(heap)
            del selected[evicted]
        heapq.heappush(heap, (-priority, -numeric_id, subject))
        selected[subject] = {obj}

    def rows(self):
        for prop in sorted(self.properties):
            for subject, objects in sorted(self.selected[prop].items()):
                ordered = sorted(objects, key=lambda obj: (
                    stable_seed(self.seed, "object", prop, subject, obj), obj))
                yield {
                    "candidate_id": f"{prop}:{subject}:{ordered[0]}",
                    "subject_id": subject, "property_id": prop, "object_id": ordered[0],
                    "relation": self.properties[prop], "source_objects": sorted(objects),
                    "status": "pending_historical_reference_and_eligibility",
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh candidate-frame directory.")
    policy, source = read_json(args.policy), read_json(args.source_manifest)
    if (source["revision"] != policy["source"]["revision"] or
            source["sha256"] != file_digest(args.archive)):
        raise SystemExit("Downloaded source does not match the pinned candidate policy.")
    sample = SubjectSample(policy["properties"], policy["subjects_per_relation"], policy["seed"])
    members, total = [], 0
    allowed = {"wikidata5m_transductive_train.txt", "wikidata5m_transductive_valid.txt",
               "wikidata5m_transductive_test.txt"}
    with tarfile.open(args.archive, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name not in allowed or name in members:
                raise ValueError(f"Unexpected or repeated source member: {name}")
            members.append(name)
            stream = archive.extractfile(member)
            for raw in stream:
                if not raw.strip():
                    continue
                parts = raw.rstrip(b"\r\n").split(b"\t")
                if len(parts) != 3:
                    raise ValueError("Malformed source triple.")
                total += 1
                prop = parts[1].decode("ascii")
                if prop in policy["properties"]:
                    sample.add(parts[0].decode("ascii"), prop, parts[2].decode("ascii"))
    if set(members) != allowed:
        raise ValueError("Source did not contain every expected benchmark split.")
    rows = list(sample.rows())
    write_jsonl(args.output / "candidates.jsonl", rows)
    atomic_json(args.output / "manifest.json", {
        "status": "candidate_frame_only", "candidates": len(rows),
        "source_sha256": source["sha256"], "source_revision": source["revision"],
        "policy_sha256": file_digest(args.policy), "generator_sha256": file_digest(Path(__file__)),
        "candidates_sha256": file_digest(args.output / "candidates.jsonl"),
        "source_members": members, "source_triples": total,
        "source_relation_triples": dict(sample.triples),
        "selected_subjects_per_property": {prop: len(values) for prop, values in sample.selected.items()},
        "unique_subject_count_in_source": "Not computed; sampling hashes unique subject IDs, not triples",
        "reference_time": policy["reference_time"], "limitations": policy["limitations"],
        "required_next": policy["eligibility_after_candidate_selection"],
    })
    print(f"Selected {len(rows)} candidates from {total:,} source triples.")


if __name__ == "__main__":
    main()
