"""Audit metadata coverage and entity overlap before freezing a natural panel."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import unicodedata

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl

# These are diagnostics, not an automatic eligibility or truth decision.
BROAD_ROLES = {
    "birthplace": ("Person", "Place"),
    "education": ("Person", "EducationalInstitution"),
    "award": ("Person", "Award"),
    "founder": ("Organisation", "Agent"),
    "headquarters": ("Organisation", "Place"),
    "author": ("Work", "Person"),
    "director": ("Film", "Person"),
    "publisher": ("Work", "Agent"),
}
CONTROLLED_ROLES = {
    **BROAD_ROLES, "birthplace": ("Person", "City"),
    "education": ("Person", "University"), "founder": ("Organisation", "Person"),
    "headquarters": ("Organisation", "City"), "author": ("Book", "Person"),
    "publisher": ("Book", "Organisation"),
}


def components(candidates, all_answers=False):
    parents = {}
    def root(iri):
        parents.setdefault(iri, iri)
        node = iri
        while parents[node] != node:
            node = parents[node]
        while parents[iri] != iri:
            next_iri = parents[iri]
            parents[iri] = node
            iri = next_iri
        return node
    def union(left, right):
        a, b = root(left), root(right)
        if a != b:
            parents[max(a, b)] = min(a, b)
    for row in candidates:
        objects = row["canonical_source_objects"] if all_answers else [row["canonical_object_iri"]]
        for obj in objects:
            union(row["canonical_subject_iri"], obj)
    grouped = defaultdict(list)
    for row in candidates:
        grouped[root(row["canonical_subject_iri"])].append(row["candidate_id"])
    sizes = sorted((len(rows) for rows in grouped.values()), reverse=True)
    return {
        "components": len(sizes), "candidate_count": len(candidates),
        "largest_component_candidates": sizes[0] if sizes else 0,
        "largest_component_fraction": sizes[0] / len(candidates) if candidates else None,
        "largest_20_component_sizes": sizes[:20],
        "sum_component_candidate_counts": sum(sizes),
    }


def name_key(label):
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a new audit path.")
    manifest = read_json(args.metadata / "manifest.json")
    for name in ("entities", "candidates"):
        if file_digest(args.metadata / f"{name}.jsonl") != manifest[f"{name}_sha256"]:
            raise ValueError("Metadata artifacts changed.")
    candidates = list(read_jsonl(args.metadata / "candidates.jsonl"))
    entities = {row["iri"]: row for row in read_jsonl(args.metadata / "entities.jsonl")}
    names = defaultdict(set)
    for iri, entity in entities.items():
        for label in entity["english_labels"] + entity["english_alias_labels"]:
            names[name_key(label)].add(iri)
    ambiguous = {name: sorted(iris) for name, iris in sorted(names.items()) if len(iris) > 1}
    counters = defaultdict(Counter)
    broad_compatible = []
    for candidate in candidates:
        subject, obj = (entities[candidate[key]]
                        for key in ("canonical_subject_iri", "canonical_object_iri"))
        relation = candidate["relation"]
        counts = counters[relation]
        counts["candidates"] += 1
        labels = bool(subject["english_labels"] and obj["english_labels"])
        counts["both_have_english_labels"] += labels
        counts["both_have_source_revisions"] += bool(
            subject["source_wikipedia_revision_ids"] and obj["source_wikipedia_revision_ids"])
        counts["either_is_disambiguation"] += subject["is_disambiguation"] or obj["is_disambiguation"]
        counts["primary_label_collision_within_frame"] += any(
            name_key(label) in ambiguous
            for entity in (subject, obj) for label in entity["english_labels"])
        types = [
            set(entity["specific_types"]) | set(entity["inherited_types"])
            for entity in (subject, obj)]
        for label, role_table in (("broad_roles", BROAD_ROLES), ("controlled_roles", CONTROLLED_ROLES)):
            compatible = all(f"http://dbpedia.org/ontology/{role}" in actual
                             for role, actual in zip(role_table[relation], types, strict=True))
            counts[label + "_compatible"] += compatible
            if label == "broad_roles" and compatible and labels:
                broad_compatible.append(candidate)
    atomic_json(args.output, {
        "status": "metadata_and_split_feasibility_only",
        "metadata_manifest_sha256": file_digest(args.metadata / "manifest.json"),
        "analysis_sha256": file_digest(Path(__file__)),
        "by_relation": {name: dict(counts) for name, counts in sorted(counters.items())},
        "all_candidates_primary_entity_components": components(candidates),
        "all_candidates_all_answer_entity_components": components(candidates, all_answers=True),
        "broad_role_and_label_subset_primary_components": components(broad_compatible),
        "ambiguous_names_within_frame": ambiguous,
        "ambiguous_name_count": len(ambiguous),
        "roles": {"broad": BROAD_ROLES, "controlled": CONTROLLED_ROLES},
        "interpretation": [
            "No candidate is declared valid, eligible or excluded by this descriptive audit.",
            "Missing type assertions are unknown, not proof of an incorrect entity type.",
            "Named-entity components measure exact canonical-IRI sharing; alias sharing is separate.",
            "No absence of name collisions outside this candidate frame is established.",
            "Historical reference, multi-answer semantics and corpus extraction require validation.",
            "Source objects have not yet been checked for valid alternative-answer semantics.",
        ],
    })
    print(f"Audited {len(candidates):,} candidates; {len(ambiguous):,} name collisions within frame.")


if __name__ == "__main__":
    main()
