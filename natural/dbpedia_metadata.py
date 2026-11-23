"""Attach pinned labels, aliases, types and page revisions to DBpedia candidates.

Metadata coverage is not historical fact validation or the final eligibility
decision. No model outcomes or corpus frequencies enter this step.
"""

import argparse
import bz2
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from natural.rdf import parse_line
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl

PREDICATES = {
    "redirects": "http://dbpedia.org/ontology/wikiPageRedirects",
    "labels": "http://www.w3.org/2000/01/rdf-schema#label",
    "revisions": "http://dbpedia.org/ontology/wikiPageRevisionID",
    "disambiguations": "http://dbpedia.org/ontology/wikiPageDisambiguates",
    "instance-types": "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
}


def stream_records(path, predicate):
    with bz2.open(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = parse_line(line)
                if row is None:
                    continue
                if row["predicate"] != predicate:
                    raise ValueError("Unexpected predicate in metadata artifact.")
                yield row
            except ValueError as error:
                raise ValueError(f"{path.name}, line {number}: {error}") from error


def redirect_map(records, requested):
    mapping = {}
    for row in records:
        if row["kind"] != "iri":
            raise ValueError("Redirect must name an IRI.")
        if row["subject"] in requested:
            previous = mapping.setdefault(row["subject"], row["value"])
            if previous != row["value"]:
                raise ValueError("Ambiguous redirect target.")
    if any(mapping.get(target, target) != target for target in mapping.values()):
        raise ValueError("Documented transitive redirect file still contains redirect chains.")
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh metadata output directory.")
    manifest = read_json(args.candidates / "manifest.json")
    if file_digest(args.candidates / "candidates.jsonl") != manifest["candidates_sha256"]:
        raise ValueError("Candidate frame changed.")
    candidates = list(read_jsonl(args.candidates / "candidates.jsonl"))
    requested = {row["subject_iri"] for row in candidates}
    requested.update(obj for row in candidates for obj in row["source_objects"])
    inputs = read_json(args.inputs)
    paths, identities = {}, {}
    for item in inputs:
        path = args.inputs.parent / item["url"].rsplit("/", 1)[-1]
        if file_digest(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError("Pinned metadata file identity differs.")
        key = item["artifact"]
        if key == "instance-types":
            key += "-transitive" if "_transitive." in path.name else "-specific"
        if key in paths:
            raise ValueError("Repeated metadata artifact.")
        paths[key] = path
        identities[key] = item["sha256"]
    expected = {"redirects", "labels", "disambiguations", "revisions",
                "instance-types-specific", "instance-types-transitive"}
    if set(paths) != expected:
        raise ValueError("Missing required metadata input.")
    started = time.monotonic()
    print(f"Resolving redirects for {len(requested):,} requested IRIs.", flush=True)
    redirects = redirect_map(
        stream_records(paths["redirects"], PREDICATES["redirects"]), requested)
    canonical = {iri: redirects.get(iri, iri) for iri in requested}
    canonical_ids = set(canonical.values())
    aliases = defaultdict(set)
    for row in stream_records(paths["redirects"], PREDICATES["redirects"]):
        if row["subject"] in canonical_ids and row["value"] != row["subject"]:
            raise ValueError("Canonical target redirects again; do not trust transitive input.")
        if row["value"] in canonical_ids and row["subject"] != row["value"]:
            aliases[row["value"]].add(row["subject"])
    needed_labels = canonical_ids | {alias for values in aliases.values() for alias in values}
    print(f"Scanning metadata for {len(canonical_ids):,} canonical IRIs and "
          f"{len(needed_labels - canonical_ids):,} redirect aliases.", flush=True)

    def select(key):
        artifact = "instance-types" if key.startswith("instance-types") else key
        wanted = needed_labels if key == "labels" else canonical_ids
        values = defaultdict(set)
        for row in stream_records(paths[key], PREDICATES[artifact]):
            if row["subject"] not in wanted:
                continue
            if key == "labels":
                if row["kind"] != "literal":
                    raise ValueError("Expected a literal label.")
                if row["language"] and row["language"].lower().startswith("en"):
                    values[row["subject"]].add(row["value"])
            elif key == "revisions":
                if (row["kind"] != "literal" or not row["value"].isdigit()
                        or row["datatype"] != "http://www.w3.org/2001/XMLSchema#integer"):
                    raise ValueError("Unexpected revision identifier.")
                values[row["subject"]].add(int(row["value"]))
            else:
                if row["kind"] != "iri":
                    raise ValueError("Expected IRI metadata.")
                values[row["subject"]].add(row["value"])
        print(f"Finished {key}: metadata for {len(values):,} IRIs.", flush=True)
        return key, values

    keys = sorted(expected - {"redirects"})
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = dict(pool.map(select, keys))
    entities = []
    for iri in sorted(canonical_ids):
        labels = sorted(data["labels"].get(iri, set()))
        alias_iris = sorted(aliases.get(iri, set()))
        alias_labels = sorted({label for alias in alias_iris
                               for label in data["labels"].get(alias, set())} - set(labels))
        entities.append({
            "iri": iri, "english_labels": labels, "alias_iris": alias_iris,
            "english_alias_labels": alias_labels,
            "specific_types": sorted(data["instance-types-specific"].get(iri, set())),
            "inherited_types": sorted(data["instance-types-transitive"].get(iri, set())),
            "source_wikipedia_revision_ids": sorted(data["revisions"].get(iri, set())),
            "is_disambiguation": iri in data["disambiguations"],
            "status": "release_metadata_only_historical_reference_unverified",
        })
    enriched = [
        {**row, "canonical_subject_iri": canonical[row["subject_iri"]],
         "canonical_object_iri": canonical[row["object_iri"]],
         "canonical_source_objects": sorted({canonical[obj] for obj in row["source_objects"]}),
         "status": "release_metadata_attached_reference_and_eligibility_pending"}
        for row in candidates]
    coverage = Counter()
    for entity in entities:
        for key in ("english_labels", "specific_types", "inherited_types",
                    "source_wikipedia_revision_ids"):
            coverage[key] += bool(entity[key])
        coverage["disambiguation_entities"] += entity["is_disambiguation"]
        coverage["multiple_revision_ids"] += len(entity["source_wikipedia_revision_ids"]) > 1
    write_jsonl(args.output / "entities.jsonl", entities)
    write_jsonl(args.output / "candidates.jsonl", enriched)
    atomic_json(args.output / "manifest.json", {
        "status": "metadata_only_not_validated_facts",
        "candidate_manifest_sha256": file_digest(args.candidates / "manifest.json"),
        "input_registry_sha256": file_digest(args.inputs),
        "input_files_sha256": identities, "requested_iris": len(requested),
        "canonical_iris": len(canonical_ids), "resolved_redirects": len(redirects),
        "metadata_coverage": dict(coverage),
        "entities_sha256": file_digest(args.output / "entities.jsonl"),
        "candidates_sha256": file_digest(args.output / "candidates.jsonl"),
        "processor_sha256": file_digest(Path(__file__)),
        "rdf_parser_sha256": file_digest(Path(__file__).with_name("rdf.py")),
        "elapsed_seconds": time.monotonic() - started,
        "remaining": ["Reference-time fact validation", "Semantic role and multi-answer checks",
                      "Alias ambiguity and entity-component split audit",
                      "Corpus evidence retrieval and blinded extraction audit"],
    })
    print(f"Attached metadata to {len(candidates):,} candidates; historical validity remains pending.")


if __name__ == "__main__":
    main()
