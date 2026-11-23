"""Dated-support sensitivity relative to a pinned artifact's availability."""
from natural.historical_answers import historical_timing, utc_reference


def support_classification(records, artifact_time):
    assessments = [{
        "statement_id": r["statement_id"], "item_id": r["item_id"],
        "assessment": historical_timing(r.get("qualifiers", {}), artifact_time),
    } for r in records if r["accepted_for_wikidata_reference"]]
    statuses = {r["assessment"]["status"] for r in assessments}
    if not statuses:
        category = "no_accepted_reference"
    elif "by_reference_date" in statuses:
        category = "some_dated_support_by_artifact"
    elif "undated_reference_value" in statuses:
        category = "undated_support_present"
    elif statuses == {"dated_support_after_reference"}:
        category = "only_later_dated_support"
    else:
        category = "temporal_scope_uncertain"
    return {
        "category": category, "statements": assessments,
        "contains_later_dated_support": "dated_support_after_reference" in statuses,
        "contains_undated_support": "undated_reference_value" in statuses,
    }


def temporal_flags(unit, inventory, model):
    when = model["commit_time"]
    if (model["status"] != "exact_revision_commit_time_verified"
            or utc_reference(when) > utc_reference(unit["reference_time"])
            or inventory["candidate_id"] != unit["candidate_id"]):
        raise ValueError("Require a verified artifact date and the matching historical reference.")
    records = inventory["statement_records"]
    target = [r for r in records if r["item_id"] == unit["target_id"]]
    return {
        "unit_id": unit["unit_id"], "candidate_id": unit["candidate_id"],
        "stage": model["stage"], "revision": model["revision"],
        "artifact_available_by": when,
        "question_answers": support_classification(records, when),
        "assertion_target": support_classification(target, when),
        "interpretation": "Dates classify recorded Wikidata support relative to a conservative artifact bound. Later-only support does not prove that the relation never held earlier; undated support does not prove pretraining availability.",
    }
