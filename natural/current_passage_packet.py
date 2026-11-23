"""Connect archived current Wikidata identities to the approved passage protocol.

Sampling, candidate eligibility and corpus retrieval remain separate. This
adapter renders already chosen passages and never supplies evidence labels.
"""

from copy import deepcopy

from exposurelab.io import digest
from natural.claim_audit import CLAIMS
from natural.passage_audit import RELATIONS, packet_item
from natural.passage_review_ui import preview_items
from natural.wikidata_history import english_context_label
from natural.wikidata_query import DIRECT, ENTITY, normalize_entities


def current_card(item_id, record):
    """Use the archived revision as supplied; never fall back to older cards."""
    if record["item_id"] != item_id:
        raise ValueError("Current entity identity differs from the candidate.")
    normalized = normalize_entities({"entities": {item_id: record["entity"]}}, [item_id])[item_id]
    if {key: value for key, value in record.items() if key != "acquisition"} != normalized:
        raise ValueError("Current entity content or revision does not reproduce.")
    if record["status"] != "retrieved_current_wikidata_entity":
        raise ValueError("Current entity metadata is unavailable.")
    entity = record["entity"]
    label = english_context_label(entity)
    if label is None:
        raise ValueError("An English or multilingual-default entity label is required.")
    description = entity.get("descriptions", {}).get("en")
    if description is None:
        description = entity.get("descriptions", {}).get("mul")
    return {
        "iri": ENTITY + item_id,
        "name": {"surface": label["value"], "language": label["language"]},
        "descriptions": deepcopy(description),
        "wikidata_aliases": deepcopy(entity.get("aliases", {})),
        "revid": record["revision"], "timestamp": record["modified"],
    }


def review_item(candidate, entities, passage):
    """Prepare the same identity/passage material for a human and both judges."""
    prop, subject, obj = (candidate[key] for key in ("property_id", "subject_id", "object_id"))
    if (prop not in RELATIONS or candidate["relation"] != RELATIONS[prop][0]
            or candidate["candidate_id"] != f"{prop}:{subject}:{obj}"):
        raise ValueError("Candidate identity, predicate and relation differ.")
    text = passage.get("text")
    if (passage.get("availability") != "retrieved" or not isinstance(text, str)
            or not text.strip() or digest(text) != passage.get("text_sha256")):
        raise ValueError("Use an accessible passage with its verified original text.")
    cards = {role: current_card(item, entities[item])
             for role, item in (("subject", subject), ("object", obj))}
    labels = {role: card["name"]["surface"] for role, card in cards.items()}
    return {
        "audit_id": "A" + digest([candidate["candidate_id"], passage["text_sha256"]])[:24],
        "candidate_id": candidate["candidate_id"], "relation": candidate["relation"],
        "claim": CLAIMS[candidate["relation"]].format(**labels),
        "triple": {"subject": ENTITY + subject, "object": ENTITY + obj,
                   "predicates": [DIRECT + prop]},
        "entity_cards": cards,
        "sources": [{"source_id": "passage", "kind": "corpus_passage", "text": text}],
    }


def judge_item(candidate, entities, passage):
    return packet_item(preview_items([review_item(candidate, entities, passage)])[0])
