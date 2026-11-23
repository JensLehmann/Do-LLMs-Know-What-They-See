"""Bind each cross-family readout to its own complete corpus observations."""
from collections import Counter, defaultdict
from copy import deepcopy

from exposurelab.io import digest

COUNT_QUERIES = ("subject_phrase", "object_phrase", "pair_proximity_count")


def assemble_units(original_units, model, plans, observations, annotations):
    original = {u["candidate_id"]: u for u in original_units}
    planned = {r["candidate_id"]: r for r in plans}
    observed = {r["candidate_id"]: r for r in observations}
    if (len(original) != len(original_units) or len(planned) != len(plans)
            or len(observed) != len(observations)
            or set(original) != set(planned) or set(original) != set(observed)):
        raise ValueError("Require the complete unchanged candidate frame for this index.")
    documents, expected_occurrences = {}, set()
    for cid, unit in original.items():
        plan, row = planned[cid], observed[cid]
        if (row["status"] != "corpus_retrieved_semantic_validation_pending"
                or row["candidate_plan_sha256"] != digest(plan)
                or row["relation"] != unit["relation"]
                or row["subject_iri"].rsplit("/", 1)[-1] != unit["subject_id"]
                or row["object_iri"].rsplit("/", 1)[-1] != unit["target_id"]
                or set(row["queries"]) != set(plan["requests"])
                or not set(COUNT_QUERIES) | {"pair_passages"} <= set(row["queries"])):
            raise ValueError("Corpus observation identity or complete query coverage differs.")
        for name, request in plan["requests"].items():
            query = row["queries"][name]
            if query["request"] != request or query["request_sha256"] != digest(request):
                raise ValueError("Observed query does not match the frozen plan.")
        docs = row["queries"]["pair_passages"]["documents"]
        for position, doc in enumerate(docs):
            documents[cid, position] = doc
            if doc["availability"] == "retrieved":
                expected_occurrences.add((cid, position))
    counters, annotation_ids = defaultdict(Counter), set()
    actual_occurrences = set()
    for annotation in annotations:
        aid = annotation["audit_id"]
        if aid in annotation_ids:
            raise ValueError("Repeated annotation input.")
        annotation_ids.add(aid)
        occurrences = [o for o in annotation["occurrences"] if o["model"] == model]
        if not occurrences:
            continue
        ids = {o["candidate_id"] for o in occurrences}
        if len(ids) != 1:
            raise ValueError("An annotation crosses candidate identities.")
        cid = next(iter(ids))
        counter = counters[cid]
        counter["annotation_inputs"] += 1
        counter["retrieved_records"] += len(occurrences)
        counter["route:" + annotation["decision_route"]] += 1
        judgment = annotation["judgment"]
        if judgment is not None:
            label = judgment["passage_evidence"]["label"]
            if label == "asserted" and any(
                    judgment[role + "_identity"]["label"] != "mentioned"
                    for role in ("subject", "object")):
                raise ValueError("An affirmative claim has unresolved entity grounding.")
            counter["label:" + label] += 1
        else:
            counter["unresolved_missing_judgment"] += 1
        for occurrence in occurrences:
            key = cid, occurrence["document_position"]
            if key not in expected_occurrences or key in actual_occurrences:
                raise ValueError("Missing, duplicated or unexpected annotated occurrence.")
            doc = documents[key]
            expected_aid = "A" + digest([cid, doc["text_sha256"]])[:24]
            request = planned[cid]["requests"]["pair_passages"]
            if (aid != expected_aid or occurrence["document_record_sha256"] != digest(doc)
                    or occurrence["request_sha256"] != digest(request)
                    or occurrence["index"] != request["index"]):
                raise ValueError("Annotation is not bound to this index's retrieved text.")
            actual_occurrences.add(key)
    if actual_occurrences != expected_occurrences:
        raise ValueError("Accessible corpus occurrences remain unannotated.")
    units = []
    for original_unit in original_units:
        unit = deepcopy(original_unit)
        cid = unit["candidate_id"]
        queries = observed[cid]["queries"]
        unit.update(
            corpus_model=model,
            corpus_index=planned[cid]["requests"]["pair_passages"]["index"],
            corpus_counts={name: queries[name]["count"] for name in COUNT_QUERIES},
            corpus_approximation={name: queries[name]["approx"] for name in COUNT_QUERIES},
            source_annotation_counts=dict(counters[cid]),
            detected_affirmative_evidence=int(counters[cid]["label:asserted"] > 0),
            observation_sha256=digest(observed[cid]),
            inaccessible_corpus_records=sum(
                d["availability"] != "retrieved" for d in queries["pair_passages"]["documents"]),
        )
        units.append(unit)
    return units
