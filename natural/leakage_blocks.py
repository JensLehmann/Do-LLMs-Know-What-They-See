"""Conservative sampling blocks across candidate frames and ambiguous aliases.

Sharing a block never asserts that two identifiers denote the same entity.
Blocks only prevent shared or ambiguous source information crossing study splits.
"""

from collections import defaultdict
import unicodedata


def alias_key(text):
    if not isinstance(text, str):
        raise ValueError("Alias text must be a string.")
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def build_blocks(candidates, aliases, development_ids):
    ids = {row["candidate_id"] for row in candidates}
    if len(ids) != len(candidates) or not development_ids <= ids:
        raise ValueError("Candidate IDs must be unique and cover development.")
    parents = {}

    def root(item):
        parents.setdefault(item, item)
        top = item
        while parents[top] != top:
            top = parents[top]
        while parents[item] != item:
            parent = parents[item]
            parents[item] = top
            item = parent
        return top

    def join(left, right):
        a, b = root(left), root(right)
        if a != b:
            parents[max(a, b)] = min(a, b)

    for row in candidates:
        entities = row["entity_ids"]
        if (not isinstance(entities, list) or not entities
                or any(not isinstance(item, str) or not item for item in entities)):
            raise ValueError("Every candidate needs explicit entity identifiers.")
        for item in entities:
            join(entities[0], item)
    names = defaultdict(set)
    missing = set()
    for item in sorted(parents):
        values = aliases.get(item)
        if values is None or not isinstance(values, list):
            if values is not None:
                raise ValueError("Alias inventories must contain lists.")
            missing.add(item)
            continue
        normalized = {alias_key(value) for value in values} - {""}
        if not normalized:
            missing.add(item)
        for key in normalized:
            names[key].add(item)
    shared = {key: sorted(items) for key, items in names.items() if len(items) > 1}
    for items in shared.values():
        for item in items[1:]:
            join(items[0], item)
    mapping = {row["candidate_id"]: root(row["entity_ids"][0]) for row in candidates}
    development_blocks = {mapping[key] for key in development_ids}
    return {
        "candidate_blocks": mapping,
        "development_candidate_ids": sorted(development_ids),
        "excluded_connected_candidate_ids": sorted(
            key for key, block in mapping.items() if block in development_blocks),
        "missing_alias_entities": sorted(missing),
        "candidates_with_missing_alias_metadata": sorted(
            row["candidate_id"] for row in candidates if missing.intersection(row["entity_ids"])),
        "shared_alias_keys": shared,
        "interpretation": "Blocks use all supplied source answers and normalized name collisions. "
        "A block is a conservative sampling constraint, not an entity-equivalence or truth claim. "
        "Missing aliases prevent certifying disjointness. Unrecorded aliases, historical answer "
        "changes and unknown cross-source mappings remain outside this metadata check.",
    }
