"""Build blinded development items from Wikidata and frozen corpus passages.

KG statements are candidate metadata, not citable corroboration of themselves.
This module prepares evidence; it does not accept facts or complete answer sets.
"""

import hashlib
from copy import deepcopy

from exposurelab.io import digest
from natural.claim_audit import CLAIMS, VERSION
from natural.corpus import INDEXES
from natural.wikidata_corpus import entity_surface


def with_entity_descriptions(item, descriptions, provenance):
    """Supplement a new packet without changing its passage or prior references."""
    result = deepcopy(item)
    for role in ("subject", "object"):
        iri = item["triple"][role]
        prefix = "http://www.wikidata.org/entity/"
        if not iri.startswith(prefix):
            raise ValueError("Entity descriptions require explicit Wikidata item identities.")
        item_id = iri[len(prefix):]
        record = descriptions.get(item_id)
        if record is None:
            result["context_limits"].append(
                f"No Wikidata5M description was supplied for the {role} entity.")
            continue
        if (record["item_id"] != item_id
                or record["status"] != "source_text_available_unvalidated"
                or digest(record["text"]) != record["text_sha256"]
                or record["historical_revision_verified"] is not False
                or record["snapshot_timestamp"] is not None):
            raise ValueError("Description content or provenance differs from its inventory.")
        source_id = "wikidata5m_description_" + item_id
        if any(source["source_id"] == source_id for source in result["sources"]):
            # Subject and object may coincide, but conflicting descriptions cannot.
            existing = next(s for s in result["sources"] if s["source_id"] == source_id)
            if existing["text"] != record["text"]:
                raise ValueError("Conflicting text for one entity description.")
            continue
        result["sources"].append({
            "source_id": source_id,
            "kind": "wikipedia_first_section_from_wikidata5m_shared_kg_provenance",
            "url": provenance["url"], "item_id": item_id, "text": record["text"],
            "text_sha256": record["text_sha256"],
            "archive_sha256": provenance["sha256"],
            "source_line": record["source_line"],
            "source_line_sha256": record["source_line_sha256"],
            "reported_dump_month": "2019-07",
            "individual_article_revision_verified": False,
        })
    result["context_limits"].append(
        "Wikidata5M descriptions are the first Wikipedia sections from publication-reported "
        "July 2019 dumps. Their individual revisions and entity links remain unverified. "
        "Use their text for identity or semantic evidence where justified, but it cannot create "
        "a mention or assertion absent from the corpus passage. A 2019 description alone does "
        "not establish a changeable claim at the study reference date; retain temporal_scope "
        "or unresolved where necessary. It shares Wikipedia provenance with the KG.")
    return result


def entity_card(item_id, record, reference_time):
    surface = entity_surface(item_id, record, reference_time, INDEXES[0])
    card = {"iri": "http://www.wikidata.org/entity/" + item_id,
            "reference_time": reference_time, "name": surface}
    if record and record["status"] == "retrieved_historical_item":
        entity = record["entity"]
        card.update(
            descriptions=entity.get("descriptions", {}).get("en"),
            english_aliases_unverified=entity.get("aliases", {}).get("en", []),
            type_statements=entity.get("claims", {}).get("P31", []),
            english_sitelink=entity.get("sitelinks", {}).get("enwiki"),
            revid=record["revid"], timestamp=record["timestamp"],
            source_url=record["content_url"],
        )
    return card


def article_source(context, candidate_id, reference_time, maximum_characters):
    if context.get("candidate_id") != candidate_id:
        raise ValueError("Article context belongs to a different candidate.")
    reference = context.get("reference", {})
    if reference.get("status") != "retrieved_historical_wikitext":
        return None
    content = reference["content"]
    if (reference["reference_time"] != reference_time
            or reference["timestamp"] > reference_time
            or hashlib.sha256(content.encode()).hexdigest() != reference["content_sha256"]
            or hashlib.sha1(content.encode()).hexdigest() != reference["revision_sha1"]):
        raise ValueError("Article content checksum or reference date differs.")
    return {
        "source_id": "wikipedia_revision_" + str(reference["revid"]),
        "kind": "historical_wikipedia_context_not_independent_of_kg",
        "url": "https://en.wikipedia.org/w/index.php?oldid=" + str(reference["revid"]),
        "timestamp": reference["timestamp"], "revid": reference["revid"],
        "reference_time": reference_time, "redirect": reference["redirect"],
        "source_content_sha256": reference["content_sha256"],
        "context_record_sha256": digest(context),
        "article_truncated": len(content) > maximum_characters,
        "text": content[:maximum_characters],
    }


def with_historical_context(item, contexts, *, maximum_article_characters=60000):
    """Supplement a new packet while preserving its claim, passage and old sources."""
    if type(maximum_article_characters) is not int or maximum_article_characters < 1:
        raise ValueError("A positive article limit is required.")
    result = deepcopy(item)
    sources = {source["source_id"]: source for source in result["sources"]}
    if len(sources) != len(result["sources"]):
        raise ValueError("Existing source IDs are not unique.")
    added = []
    for context in contexts:
        source = article_source(
            context, item["candidate_id"], item["reference_time"], maximum_article_characters)
        if source is None:
            continue
        previous = sources.get(source["source_id"])
        if previous is not None:
            if any(previous.get(key) != source[key] for key in (
                    "text", "timestamp", "reference_time", "source_content_sha256", "redirect")):
                raise ValueError("A historical source ID has conflicting content or provenance.")
            continue
        sources[source["source_id"]] = source
        result["sources"].append(source)
        added.append(source)
    if not added:
        return result
    if any(not source["redirect"] for source in added):
        missing = "No historical Wikipedia text is available; KG validity may remain unresolved."
        result["context_limits"] = [line for line in result["context_limits"] if line != missing]
    result["context_limits"].append(
        "This version adds dated historical Wikipedia context. It may share provenance "
        "with the KG and does not establish a mention or assertion absent from the corpus "
        "passage. Reference support, identity, temporal scope and alternative answers still "
        "require separate judgments; a title mapping or redirect is not entity equivalence.")
    if any(source["article_truncated"] for source in added):
        result["context_limits"].append(
            f"Additional article text is limited to its first {maximum_article_characters} "
            "characters; missing material may require a shared follow-up.")
    return result


def select_passages(observation, maximum, seed):
    """Select by a fixed hash of literal text; never by extractor or model label."""
    if type(maximum) is not int or maximum < 1:
        raise ValueError("A positive passage bound is required.")
    docs = observation["queries"].get("pair_passages", {}).get("documents", [])
    texts = {}
    for row in docs:
        if row["availability"] != "retrieved":
            continue
        text = row["text"]
        if not isinstance(text, str) or not text.strip() or digest(text) != row["text_sha256"]:
            raise ValueError("Retrieved passage content is empty or changed.")
        # A repeated string from the service is one development example.
        texts.setdefault(digest(text), text)
    return [texts[key] for key in sorted(
        texts, key=lambda key: (digest([seed, observation["candidate_id"], key]), key))[:maximum]]


def build_items(candidate, historical, entity_records, contexts, observation, *,
                reference_time, maximum_passages=2, maximum_article_characters=60000,
                seed="wikidata-claim-development-v1"):
    cid = candidate["candidate_id"]
    if (historical["candidate_id"] != cid or observation["candidate_id"] != cid
            or observation["relation"] != candidate["relation"]):
        raise ValueError("Candidate sources refer to different claims.")
    if type(maximum_article_characters) is not int or maximum_article_characters < 1:
        raise ValueError("A positive article limit is required.")
    cards = {role: entity_card(candidate[role + "_id"],
                               entity_records.get(candidate[role + "_id"]), reference_time)
             for role in ("subject", "object")}
    expected_iris = {role: cards[role]["iri"] for role in cards}
    if any(observation[role + "_iri"] != iri for role, iri in expected_iris.items()):
        raise ValueError("Corpus observation entity identity differs.")
    sources = {}
    for context in contexts:
        source = article_source(context, cid, reference_time, maximum_article_characters)
        if source:
            if source["source_id"] in sources:
                if source["text"] != sources[source["source_id"]]["text"]:
                    raise ValueError("Conflicting text for the same article revision.")
            else:
                sources[source["source_id"]] = source
    context_limits = [
        "These are development cases, not an independent accuracy audit.",
        "Entity cards and candidate KG statements are unvalidated metadata. They cannot "
        "corroborate the candidate merely by repeating it, and are not citable KG references.",
        "KG and Wikipedia may share provenance. A Wikipedia-supported claim is not independently "
        "corroborated in the world. Absence from a supplied article is not contradiction.",
        "Check reference date, rank, qualifiers, entity scope, and additional valid answers. "
        "This packet does not certify a complete answer set.",
        "Navigation/title mappings do not prove entity equivalence. Preserve section fragments "
        "and distinguish an article from its adaptations, namesakes, and disambiguation entries.",
    ]
    if not sources:
        context_limits.append("No historical Wikipedia text is available; KG validity may remain unresolved.")
    if any(source["article_truncated"] for source in sources.values()):
        context_limits.append(
            f"Article text is limited to its first {maximum_article_characters} characters; "
            "missing material may require a shared follow-up.")
    labels = {role: card["name"].get("original_label", candidate[role + "_id"])
              for role, card in cards.items()}
    items = []
    for text in select_passages(observation, maximum_passages, seed):
        items.append({
            "audit_id": "W" + digest([cid, text])[:20],
            "schema_version": VERSION, "development_case": True,
            "candidate_id": cid, "relation": candidate["relation"],
            "reference_time": reference_time,
            "claim": CLAIMS[candidate["relation"]].format(**labels),
            "triple": {**expected_iris,
                       "predicates": ["http://www.wikidata.org/prop/direct/" + candidate["property_id"]]},
            "entity_cards": cards,
            "candidate_statements_to_check_not_corroboration": historical.get("statements", []),
            "context_limits": context_limits,
            "sources": [{"source_id": "passage", "kind": "corpus_passage", "text": text},
                        *sources.values()],
        })
    return items
