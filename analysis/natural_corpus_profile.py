"""Descriptive coverage and source provenance; no inferred consumption counts."""
from collections import Counter, defaultdict
from pathlib import PurePosixPath


def count_bin(value):
    if value is None:
        return "unknown"
    if type(value) is not int or value < 0:
        raise ValueError("Corpus counts must be nonnegative integers or unknown.")
    if value == 0:
        return "0"
    for upper in (10, 100, 1000, 10000):
        if value < upper:
            return f"{upper // 10}–{upper - 1}"
    return "10000+"


def source_label(document):
    metadata = document.get("metadata")
    if not isinstance(metadata, dict):
        return "unknown"
    nested = metadata.get("metadata")
    if isinstance(nested, dict) and isinstance(nested.get("source"), str):
        return nested["source"]
    if isinstance(nested, dict) and isinstance(nested.get("meta"), dict):
        pile_set = nested["meta"].get("pile_set_name")
        if isinstance(pile_set, str):
            return "pile:" + pile_set
    if isinstance(metadata.get("source"), str):
        return metadata["source"]
    path = metadata.get("path")
    if isinstance(path, str):
        # A path is recorded provenance, not an inferred training stage.
        return "path:" + PurePosixPath(path).name
    return "unknown"


def corpus_profile(observations, units):
    if len({r["candidate_id"] for r in observations}) != len(observations):
        raise ValueError("Repeated candidate observations.")
    cohort = {u["candidate_id"] for u in units}
    if len(cohort) != len(units) or not cohort <= {r["candidate_id"] for r in observations}:
        raise ValueError("The measurement cohort must be unique and covered.")
    summary = Counter(observation_candidates=len(observations), measurement_candidates=len(units))
    relations, sources = defaultdict(Counter), defaultdict(Counter)
    documents, unidentified = defaultdict(set), Counter()
    for row in observations:
        queries = row["queries"]
        counts = {k: q.get("count") for k, q in queries.items()}
        docs = queries.get("pair_passages", {}).get("documents", [])
        accessible = [d for d in docs if d["availability"] == "retrieved"]
        for counter in (summary, relations[row["relation"]]):
            counter["candidates"] += 1
            counter["completed_queries"] += len(queries)
            counter["approximate_queries"] += sum(q.get("approx") is True for q in queries.values())
            for name in ("subject_phrase", "object_phrase", "pair_proximity_count"):
                counter[name + ":query_present"] += name in queries
                counter[name + ":positive"] += counts.get(name) is not None and counts[name] > 0
            counter["candidates_with_accessible_context"] += bool(accessible)
            counter["returned_document_records"] += len(docs)
            counter["accessible_document_records"] += len(accessible)
            counter["inaccessible_document_records"] += len(docs) - len(accessible)
        for doc in docs:
            label = source_label(doc)
            sources[label]["document_records"] += 1
            sources[label]["accessible_records"] += doc["availability"] == "retrieved"
            index = doc.get("index", queries.get("pair_passages", {}).get("index"))
            if index is not None and doc.get("doc_ix") is not None:
                documents[index, doc["doc_ix"]].add(label)
            else:
                unidentified[label] += 1
    for labels in documents.values():
        label = next(iter(labels)) if len(labels) == 1 else "inconsistent_source_metadata"
        sources[label]["unique_identified_documents"] += 1
    for label, count in unidentified.items():
        sources[label]["records_without_document_identity"] = count
    frequency = {}
    for split in ("all", "test"):
        for role, field in (("subject", "subject_phrase"), ("object", "object_phrase")):
            bins = defaultdict(Counter)
            for unit in units:
                if split == "test" and unit["split"] != "test":
                    continue
                count = unit["corpus_counts"].get(field)
                group = bins[count_bin(count)]
                annotations = unit["source_annotation_counts"]
                group["candidates"] += 1
                group["with_annotated_context"] += annotations.get("annotation_inputs", 0) > 0
                group["with_detected_assertion"] += bool(unit["detected_affirmative_evidence"])
                group["with_uncertain_context"] += any(annotations.get(k, 0) > 0 for k in (
                    "label:uncertain", "label:not_assessable", "label:conflicting",
                    "unresolved_missing_judgment"))
                group["approximate_count"] += unit["corpus_approximation"].get(field) is True
            frequency[split + "/" + role] = {k: dict(v) for k, v in bins.items()}
    return {
        "coverage": dict(summary),
        "by_relation": {k: dict(v) for k, v in relations.items()},
        "document_sources": {k: dict(v) for k, v in sorted(sources.items())},
        "unique_identified_documents": len(documents),
        "frequency_coverage": frequency,
        "interpretation": [
            "Fixed decimal count bands are descriptive, with unknown counts separate from zero.",
            "Counts are index-tokenizer occurrences; metadata source labels are not optimizer-stage labels.",
            "A retrieved or annotated context is not necessarily an affirmative assertion.",
            "Nondetection does not establish corpus absence. These bins are not a recall or annotation-accuracy estimate.",
            "No document-to-annealing-branch membership or live-index checksum map was verified; branch-weighted per-fact consumption is not identified.",
        ],
    }
