"""Prepare only completed passage queries; unfinished queries are never zeros."""
from collections import defaultdict
from pathlib import Path

from exposurelab.io import digest, file_digest, read_json
from natural.current_passage_packet import judge_item
from natural.passage_output import bind_output
from natural.passage_protocol_v4 import prepare_item
from natural.passage_jury import panel_state


def snapshot_passages(plans_by_model, query_folders, candidates, entities):
    candidates = {r["candidate_id"]: r for r in candidates}
    items, memberships, queries, coverage = {}, defaultdict(list), {}, {}
    for model, plans in plans_by_model.items():
        completed, pending, inaccessible = 0, 0, 0
        for plan in plans:
            request = plan["requests"].get("pair_passages")
            if request is None:
                raise ValueError("Every fixed candidate needs its planned passage query.")
            request_id = digest(request)
            path = Path(query_folders[model]) / (request_id + ".json")
            if not path.exists():
                pending += 1
                continue
            data = read_json(path)
            if data["request"] != request or data["request_sha256"] != request_id:
                raise ValueError("Completed passage query identity differs.")
            cid = plan["candidate_id"]
            candidate = candidates[cid]
            if digest(candidate) != plan["candidate_sha256"]:
                raise ValueError("Query candidate differs from the frozen frame.")
            queries[model + "/" + request_id] = {
                "path": str(path), "sha256": file_digest(path), "candidate_id": cid,
                "index": request["index"], "documents": len(data["documents"]),
                "approx": data["approx"], "response_sha256": data["response_sha256"],
            }
            completed += 1
            for position, document in enumerate(data["documents"]):
                if document["availability"] != "retrieved":
                    inaccessible += 1
                    continue
                item = prepare_item(judge_item(candidate, entities, document))
                aid = item["audit_id"]
                if aid in items and items[aid] != item:
                    raise ValueError("Repeated passage identity has different annotation inputs.")
                items[aid] = item
                memberships[aid].append({
                    "model": model, "index": request["index"], "candidate_id": cid,
                    "relation": candidate["relation"], "document_position": position,
                    "document_record_sha256": digest(document),
                    "request_sha256": request_id, "query_file_sha256": file_digest(path),
                })
        coverage[model] = {
            "planned_passage_queries": len(plans), "completed_passage_queries": completed,
            "pending_passage_queries": pending, "inaccessible_document_records": inaccessible,
        }
    frame = [{
        "audit_id": aid, "relation": memberships[aid][0]["relation"],
        "context_sha256": digest(item), "occurrences": memberships[aid], "selected": True,
    } for aid, item in sorted(items.items())]
    return {
        "items": [items[aid] for aid in sorted(items)],
        "frame": frame, "queries": queries, "coverage": coverage,
        "interpretation": "All accessible texts from completed passage queries only. Count queries may still be pending; pending queries are not negative evidence.",
    }


def collect_batch(folder, items, policy_sha256):
    """Reproduce output validation and adjudication from immutable raw receipts."""
    folder = Path(folder)
    complete = read_json(folder / "complete.json")
    policy = read_json(folder / "execution-policy.json")
    if (complete["status"] != "annotation_requests_complete"
            or complete["policy_sha256"] != policy_sha256):
        raise ValueError("Annotation batch is not complete under the bound policy.")
    by_id = {i["audit_id"]: i for i in items}
    records, followups = defaultdict(dict), {}
    for receipt in complete["receipts"]:
        path = folder / receipt["path"]
        if file_digest(path) != receipt["sha256"]:
            raise ValueError("Raw annotation changed.")
        record = read_json(path)
        ident = record["identity"]
        aid = ident["audit_id"]
        if (ident != receipt["identity"] or digest(by_id[aid]) != ident["item_sha256"]
                or digest(record["request"]) != ident["request_sha256"]):
            raise ValueError("Raw annotation input binding differs.")
        model = (policy["models"][ident["member"]] if ident["phase"] == "first_pass"
                 else policy["adjudicator"])
        if ident["model"] != model:
            raise ValueError("Annotation model differs from the bound panel.")
        if record["status"] == "valid_judgment":
            bound = bind_output(record["raw_output"], by_id[aid],
                                expected_item_sha256=ident["item_sha256"])
            if bound != record["binding"] or bound["judgment"] != record["judgment"]:
                raise ValueError("Annotation validation does not reproduce.")
        if ident["phase"] == "first_pass":
            member = ident["member"]
            if member in records[aid]:
                raise ValueError("Repeated initial judgment.")
            records[aid][member] = record
        else:
            key = aid, ident["phase"]
            if key in followups:
                raise ValueError("Repeated follow-up judgment.")
            followups[key] = record
    result = {}
    for aid, item in by_id.items():
        initial = panel_state(item, records[aid], "AB")
        adjudication = followups.get((aid, "adjudication"))
        if initial["status"] == "unanimous":
            judgment, route = records[aid]["A"]["judgment"], "initial_unanimity"
        elif adjudication and adjudication["status"] == "valid_judgment":
            judgment = adjudication["judgment"]
            route = ("adjudicated_disagreement" if initial["status"] == "categorical_disagreement"
                     else "adjudicated_incomplete_panel")
        else:
            judgment, route = None, "unresolved_missing_valid_adjudication"
        result[aid] = {
            "audit_id": aid, "item_sha256": digest(item), "initial_panel": initial,
            "initial_judgments": {m: {"status": r["status"], "judgment": r.get("judgment")}
                                  for m, r in records[aid].items()},
            "judgment": judgment, "decision_route": route,
            "source_complete": str(folder / "complete.json"),
            "source_complete_sha256": file_digest(folder / "complete.json"),
        }
    return result
