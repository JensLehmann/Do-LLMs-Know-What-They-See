"""Historical Wikidata reference answers, without external fact certification.

This deliberately small rule handles Gregorian year/month/day qualifiers.
Unsupported dates and genuine boundary ambiguity remain explicit. Absence of
qualifiers is an undated reference value, not proof of present validity.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import calendar
import re


VERSION = "wikidata-historical-reference-v1"
TEMPORAL_PROPERTIES = {"P580", "P582", "P585"}
ACCEPTED_TIMING = {"by_reference_date", "undated_reference_value"}


def utc_reference(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("Use an explicit UTC reference date.")
    return value


def date_bounds(snak):
    """Return the full stated precision interval; never invent a precise day."""
    if snak.get("snaktype") != "value":
        return None
    value = snak.get("datavalue", {}).get("value")
    if not isinstance(value, dict):
        return None
    if (value.get("calendarmodel", "").rsplit("/", 1)[-1] != "Q1985727"
            or value.get("timezone", 0) != 0
            or value.get("before", 0) != 0 or value.get("after", 0) != 0):
        return None
    match = re.fullmatch(r"\+(\d+)-(\d{2})-(\d{2})T00:00:00Z", value.get("time", ""))
    precision = value.get("precision")
    if not match or precision not in {9, 10, 11}:
        return None
    year, month, day = map(int, match.groups())
    try:
        if precision == 9:
            low = datetime(year, 1, 1, tzinfo=timezone.utc)
            high = datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
        elif precision == 10:
            low = datetime(year, month, 1, tzinfo=timezone.utc)
            high = datetime(year, month, calendar.monthrange(year, month)[1],
                            23, 59, 59, 999999, tzinfo=timezone.utc)
        else:
            low = datetime(year, month, day, tzinfo=timezone.utc)
            high = low + timedelta(days=1) - timedelta(microseconds=1)
    except (ValueError, OverflowError):
        return None
    return low, high


def historical_timing(qualifiers, reference_time):
    """Classify this statement's dated support for any occurrence by the date.

    An end date before the reference is positive historical evidence, not a
    reason to reject the value. A later end alone does not establish its start.
    """
    reference = utc_reference(reference_time)
    temporal = {p: qualifiers[p] for p in TEMPORAL_PROPERTIES if p in qualifiers}
    if not temporal:
        return {"status": "undated_reference_value", "reason": "No temporal qualifier supplied."}
    bounds = {}
    for prop, snaks in temporal.items():
        if not isinstance(snaks, list) or not snaks:
            return {"status": "temporal_uncertain", "reason": "Empty or malformed temporal qualifier."}
        values = [date_bounds(snak) for snak in snaks]
        if any(value is None for value in values):
            return {"status": "temporal_uncertain", "reason": "Unknown or unsupported date/precision/calendar."}
        bounds[prop] = values
    starts, ends = bounds.get("P580", []), bounds.get("P582", [])
    if any(start[0] > end[1] for start in starts for end in ends):
        return {"status": "temporal_uncertain", "reason": "Recorded start and end intervals conflict."}
    witnesses = [b for values in bounds.values() for b in values]
    earlier = any(high <= reference for low, high in witnesses)
    later_start = any(low > reference for low, high in starts)
    if earlier and later_start:
        return {"status": "temporal_uncertain", "reason": "Conflicting before-date support and later start."}
    if earlier:
        return {"status": "by_reference_date", "reason": "A recorded occurrence/start/end is before the date."}
    # An after-date point is dated support after the boundary, not proof that
    # the entity pair never stood in this relation on an earlier occasion.
    positive_dates = [*starts, *bounds.get("P585", [])]
    if positive_dates and all(low > reference for low, high in positive_dates):
        return {"status": "dated_support_after_reference",
                "reason": "Only start/occurrence support after the reference date is available."}
    return {"status": "temporal_uncertain",
            "reason": "Date precision crosses the boundary or only a later end is known."}


def normalize_answer(text):
    """The qualified free-response normalization; no fuzzy name equivalence."""
    text = " ".join(text.split()).casefold()
    if text.endswith("."):
        text = text[:-1].rstrip()
    if len(text) > 1 and (text[0], text[-1]) in {('"', '"'), ("'", "'"), ("“", "”")}:
        text = text[1:-1].strip()
    return text


def reference_inventory(question, *, training_reference_time=None):
    """Retain every statement; collect both normal and preferred answer values.

    Undated nondeprecated values are usable as Wikidata reference answers and
    remain flagged for dated-only sensitivity. No external-source gate applies.
    """
    if question["temporal_scope"] != "event_by_reference_time":
        raise ValueError("This inventory is only for historical-occurrence questions.")
    when = question["reference_time"]
    utc_reference(when)
    if training_reference_time is not None:
        if utc_reference(training_reference_time) > utc_reference(when):
            raise ValueError("The training reference cannot follow the question date.")
    records, accepted, unresolved = [], defaultdict(list), defaultdict(list)
    statement_ids = set()
    for row in question["answer_candidates_for_review"]:
        sid = row["statement_id"]
        if sid in statement_ids:
            raise ValueError("Repeated statement identity.")
        statement_ids.add(sid)
        item = row["item_id"]
        if not re.fullmatch(r"Q[1-9][0-9]*", item):
            raise ValueError("Expected a Wikidata answer entity.")
        if row["rank"] not in {"normal", "preferred", "deprecated"}:
            raise ValueError("Unknown statement rank.")
        timing = historical_timing(row.get("qualifiers", {}), when)
        status = ("deprecated_reference_value" if row["rank"] == "deprecated"
                  else timing["status"])
        names = sorted({name for name in row["names_for_review"]
                        if isinstance(name, str) and normalize_answer(name)})
        if not names and status in ACCEPTED_TIMING:
            status = "answer_name_unavailable"
        record = {**row, "temporal_assessment": timing, "reference_status": status,
                  "accepted_for_wikidata_reference": status in ACCEPTED_TIMING}
        if training_reference_time is not None:
            record["training_date_assessment"] = historical_timing(
                row.get("qualifiers", {}), training_reference_time)
        records.append(record)
        for name in names:
            if status in ACCEPTED_TIMING:
                accepted[normalize_answer(name)].append(item)
            elif status != "deprecated_reference_value":
                unresolved[normalize_answer(name)].append(item)
    return {
        "version": VERSION, "candidate_id": question["candidate_id"],
        "reference_time": when, "temporal_scope": question["temporal_scope"],
        "reference": "frozen_wikidata_statements", "external_source_support_required": False,
        "statement_records": records,
        "accepted_entity_ids": sorted({r["item_id"] for r in records
                                      if r["accepted_for_wikidata_reference"]}),
        "accepted_names": {n: sorted(set(ids)) for n, ids in sorted(accepted.items())},
        "unresolved_names": {n: sorted(set(ids)) for n, ids in sorted(unresolved.items())},
        "non_item_statements": question.get("non_item_statements_for_review", []),
        "training_reference_time": training_reference_time,
        "limitations": [
            "A reference match is agreement with Wikidata, not independently established world truth.",
            "Undated values do not establish current validity or pretraining availability.",
            "Unmatched generated names may be valid answers missing from the reference.",
            "Deprecated statements remain in provenance but do not supply accepted answers.",
        ],
    }


def reference_match(answer, inventory):
    """Separate benchmark name matching from a factual-wrongness judgment."""
    name = normalize_answer(answer)
    accepted = set(inventory["accepted_names"].get(name, []))
    unresolved = set(inventory["unresolved_names"].get(name, [])) - accepted
    if accepted and not unresolved:
        status, score = "matched_reference", 1
    elif accepted or unresolved:
        status, score = "temporally_or_entity_ambiguous", None
    elif not inventory["accepted_entity_ids"]:
        status, score = "no_resolved_reference_answer", None
    else:
        status, score = "unmatched_reference", 0
    return {
        "status": status, "reference_match_score": score,
        "matched_entity_ids": sorted(accepted),
        "factual_correctness": None,
        "interpretation": "Reference matching alone does not establish that an unmatched answer is false.",
    }
