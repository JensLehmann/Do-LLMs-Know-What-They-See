"""Group identical reference contexts without leaking passage multiplicities.

This opt-in preparation step does not change any annotation protocol or labels.
Inputs must already be curated claim-audit packets. Request identities still
need to include the protocol, model and generation settings.
"""

from copy import deepcopy

from exposurelab.io import digest


def build_reference_bundles(items):
    """Separate reference contexts from their passage-item membership map.

    Send only a context to a reference judge, never the membership map. The
    original candidate metadata, dates, limits and reference contents all enter
    its identity. A shared candidate ID cannot merge different evidence.
    """
    contexts, memberships, seen = {}, [], set()
    for item in items:
        audit_id = item.get("audit_id")
        if not isinstance(audit_id, str) or not audit_id or audit_id in seen:
            raise ValueError("Passage items require unique, nonempty audit IDs.")
        required = {"candidate_id", "claim", "triple", "entity_cards",
                    "reference_time", "context_limits", "relation", "schema_version"}
        if not required <= item.keys():
            raise ValueError("Incomplete candidate/reference context.")
        sources = item.get("sources")
        if not isinstance(sources, list) or any(
                not isinstance(source, dict) or not isinstance(source.get("source_id"), str)
                or not source["source_id"] or not isinstance(source.get("text"), str)
                for source in sources):
            raise ValueError("Sources require nonempty IDs and literal text.")
        source_ids = [source["source_id"] for source in sources]
        if len(set(source_ids)) != len(source_ids) or source_ids.count("passage") != 1:
            raise ValueError("Unique source IDs and exactly one passage are required.")
        context = deepcopy({key: value for key, value in item.items()
                            if key not in {"audit_id", "sources"}})
        context["sources"] = deepcopy([source for source in sources
                                       if source["source_id"] != "passage"])
        context_id = "reference:" + digest(context)
        if context_id in contexts and contexts[context_id] != context:
            raise ValueError("Reference-context digest collision.")
        contexts.setdefault(context_id, context)
        memberships.append({"audit_id": audit_id, "reference_context_id": context_id})
        seen.add(audit_id)
    return {"schema": 1, "contexts": contexts, "memberships": memberships}
