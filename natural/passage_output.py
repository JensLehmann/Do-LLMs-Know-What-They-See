"""Production wire format: the request binds identity; the model supplies judgments.

This adapter does not revise v4's annotation rules or reinterpret old invalid
responses. Existing frozen pilot outputs retain their original validity status.
"""
from copy import deepcopy
import json
import random

from exposurelab.io import digest, stable_seed
from natural import passage_protocol_v4 as v4
from natural.passage_jury import ADJUDICATION

VERSION = "passage-v4-request-bound-output-v1"


def schema():
    result = v4.schema()
    del result["properties"]["audit_id"]
    result["required"].remove("audit_id")
    return result


def prompt(item):
    instructions, payload = v4.prompt(item).split("\nAnnotation packet:\n", 1)
    visible = json.loads(payload)
    del visible["audit_id"]
    return instructions + "\nAnnotation packet:\n" + json.dumps(
        visible, ensure_ascii=False, sort_keys=True)


def bind_output(output, item, *, expected_item_sha256):
    """Attach only the frozen request's identifier, then apply all semantic checks."""
    if digest(item) != expected_item_sha256:
        raise ValueError("The response must bind to the original frozen request item.")
    if not isinstance(output, dict) or set(output) != set(schema()["properties"]):
        raise ValueError("Unexpected production output fields.")
    canonical = deepcopy(output)
    duplicates = {}
    for name in ("subject_identity", "object_identity", "passage_evidence"):
        row = canonical[name]
        ids = row.get("evidence_ids") if isinstance(row, dict) else None
        if isinstance(ids, list) and all(isinstance(eid, str) for eid in ids):
            unique = list(dict.fromkeys(ids))
            if len(unique) != len(ids):
                duplicates[name] = len(ids) - len(unique)
                row["evidence_ids"] = unique
    # Evidence references are a set of source locations; multiplicity carries
    # no annotation meaning. Keep raw output/hash and record this normalization.
    judgment = {"audit_id": item["audit_id"], **canonical}
    validation = v4.validate(judgment, item)
    return {
        "wire_version": VERSION, "wire_output_sha256": digest(output),
        "item_sha256": expected_item_sha256, "judgment": judgment,
        "duplicate_evidence_references_removed": duplicates,
        "validation": validation,
    }


def adjudication_prompt(item, records, *, members, seed):
    """Preserve invalid-member status; never present a reduced panel as consensus."""
    if len(set(members)) != len(members) or not members:
        raise ValueError("Require distinct planned panel members.")
    order = list(members)
    random.Random(stable_seed(seed, item["audit_id"], "production_adjudication")).shuffle(order)
    peers = []
    for index, member in enumerate(order, 1):
        record = records.get(member)
        peer = {"reviewer": f"J{index}"}
        if record and record.get("status") == "valid_judgment":
            judgment = record["judgment"]
            v4.validate(judgment, item)
            peer.update(status="valid_assessment",
                        assessment={k: deepcopy(v) for k, v in judgment.items() if k != "audit_id"})
        else:
            peer.update(status="missing_or_invalid_assessment")
        peers.append(peer)
    return (prompt(item) + "\n\n" + ADJUDICATION
            + "A missing or invalid assessment supplies no category and is not a negative judgment.\n"
            + "\nPeer assessments:\n" + json.dumps(peers, ensure_ascii=False, sort_keys=True)), order
