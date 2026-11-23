"""Sample distinct claim/passage contexts from a completed retrieval frame.

The sampling population is the archived, accessible retrieval frame, not the
corpus. Occurrence multiplicities remain separate from annotation inputs.
"""

from collections import Counter, defaultdict
import random

from exposurelab.io import digest, stable_seed
from natural.current_passage_packet import judge_item, review_item
from natural.wikidata_query import ENTITY


def sample_audit(candidates, entities, observations, allowed_candidate_ids, *,
                 per_relation, seed):
    """Draw an SRS of unique contexts within each relation, before judgments.

    ``allowed_candidate_ids`` must come from separately verified development
    exclusions and metadata checks. It does not certify claim truth. Each
    relation contributes min(per_relation, frame size) contexts; shortfalls
    are reported without reallocating them to other relations.
    """
    if type(per_relation) is not int or per_relation < 1 or type(seed) is not int:
        raise ValueError("Require a positive relation allocation and an integer seed.")
    by_id = {row["candidate_id"]: row for row in candidates}
    allowed = set(allowed_candidate_ids)
    if (len(by_id) != len(candidates) or len(allowed) != len(allowed_candidate_ids)
            or allowed - by_id.keys()):
        raise ValueError("Repeated or unknown candidate identities.")
    if len({row["candidate_id"] for row in observations}) != len(observations):
        raise ValueError("Repeated candidate observations.")

    contexts, memberships, strata = {}, defaultdict(list), defaultdict(set)
    exclusions, availability = [], Counter()
    for row in observations:
        cid = row["candidate_id"]
        if cid not in by_id:
            raise ValueError("Observation is outside the candidate frame.")
        candidate = by_id[cid]
        if (row["relation"] != candidate["relation"]
                or row["subject_iri"] != ENTITY + candidate["subject_id"]
                or row["object_iri"] != ENTITY + candidate["object_id"]):
            raise ValueError("Observation and candidate identities disagree.")
        if row["status"] != "corpus_retrieved_semantic_validation_pending":
            raise ValueError("Use completed observations without semantic labels.")
        relation = candidate["relation"]
        strata[relation]  # Preserve relations with no accessible contexts.
        if cid not in allowed:
            exclusions.append(cid)
            continue
        documents = row["queries"].get("pair_passages", {}).get("documents", [])
        for position, passage in enumerate(documents):
            availability[passage["availability"]] += 1
            if passage["availability"] != "retrieved":
                continue
            human = review_item(candidate, entities, passage)
            model = judge_item(candidate, entities, passage)
            audit_id = model["audit_id"]
            context = {"human": human, "model": model}
            if audit_id in contexts and contexts[audit_id] != context:
                raise ValueError("A repeated annotation identity has different content.")
            contexts[audit_id] = context
            strata[relation].add(audit_id)
            memberships[audit_id].append({
                "candidate_id": cid, "document_position": position,
                "document_record_sha256": digest(passage),
                "observation_sha256": digest(row),
            })

    selected, sampling = set(), []
    for relation, ids in sorted(strata.items()):
        ids = sorted(ids)
        count = min(per_relation, len(ids))
        chosen = set(random.Random(stable_seed(seed, relation)).sample(ids, count))
        selected.update(chosen)
        sampling.append({
            "relation": relation, "population_contexts": len(ids),
            "sampled_contexts": count, "unfilled_allocation": per_relation - count,
            "inclusion_probability": count / len(ids) if ids else None,
            "selected_ids": sorted(chosen),
        })
    order = sorted(selected, key=lambda key: (digest([seed, "display_order", key]), key))
    frame = [{
        "audit_id": key,
        "relation": contexts[key]["human"]["relation"],
        "context_sha256": digest(contexts[key]["model"]),
        "occurrences": memberships[key], "selected": key in selected,
    } for key in sorted(contexts)]
    plan = {
        "version": "current-retrieval-context-audit-v1",
        "seed": seed, "per_relation": per_relation,
        "observed_candidates": len(observations),
        "allowed_candidate_ids_sha256": digest(sorted(allowed)),
        "excluded_observed_candidate_ids": sorted(exclusions),
        "passage_availability": dict(availability),
        "frame": frame, "strata": sampling, "selected_ids": order,
        "interpretation": [
            "Uniform sampling without replacement of distinct claim/passage contexts within each relation.",
            "Probabilities are conditional on this completed, accessible retrieval frame.",
            "Duplicate occurrence records share a judgment but are not independent validation items.",
            "No extrapolation to all corpus occurrences, unseen passages or Wikidata facts.",
            "Candidate membership does not establish claim truth or historical applicability.",
        ],
    }
    return {
        "plan": plan,
        "items": [contexts[key]["model"] for key in order],
        "human_items": [contexts[key]["human"] for key in order],
    }
