"""Select flagged cases and a probability sample of agreeing passage judgments."""

from collections import defaultdict

from exposurelab.io import digest
from natural.passage_audit import PROTOCOL, schema, validate

FIELDS = ("subject_identity", "object_identity", "passage_evidence")
REVIEW_LABELS = {"uncertain", "other", "conflicting"}


def review_plan(items, records_by_model, *, per_agreement_stratum, seed):
    """Keep selection reasons separate from the blinded human-review inputs.

    All flagged cases have probability one. Remaining cases are sampled without
    replacement within the agreed passage-evidence label, including no_assertion.
    The probabilities describe this second-phase review frame, not the corpus.
    """
    if (len(records_by_model) != 2 or not items
            or len({item["audit_id"] for item in items}) != len(items)
            or type(per_agreement_stratum) is not int or per_agreement_stratum < 1
            or type(seed) is not int):
        raise ValueError("Require two judges, unique items, a positive sample size and an integer seed.")
    models = sorted(records_by_model)
    frame_ids = {item["audit_id"] for item in items}
    if any(set(records_by_model[model]) - frame_ids for model in models):
        raise ValueError("Judgments include items outside the review frame.")
    rows, strata = {}, defaultdict(list)
    for item in items:
        audit_id = item["audit_id"]
        reasons, judgments, source_hashes = set(), [], {}
        for model in models:
            record = records_by_model[model].get(audit_id)
            if record is None:
                reasons.add("missing_judgment")
                continue
            identity = record["identity"]
            if (identity["context_sha256"] != digest(item) or identity["model"] != model
                    or identity["audit_id"] != audit_id
                    or identity["protocol_sha256"] != digest(PROTOCOL)
                    or identity["schema_sha256"] != digest(schema())):
                raise ValueError("A judgment does not belong to the exact item, model or protocol.")
            source_hashes[model] = digest(record)
            if record["status"] != "valid_judgment":
                reasons.add("invalid_or_incomplete_judgment")
                continue
            judgment = record["judgment"]
            validate(judgment, item)
            judgments.append(judgment)
            if judgment["candidate_problem"].strip():
                reasons.add("candidate_problem")
            for field in FIELDS:
                if judgment[field]["label"] in REVIEW_LABELS:
                    reasons.add(judgment[field]["label"])
        if len(judgments) == 2 and any(
                judgments[0][field]["label"] != judgments[1][field]["label"] for field in FIELDS):
            reasons.add("judge_disagreement")
        row = {"audit_id": audit_id, "reasons": sorted(reasons),
               "judgment_records_sha256": source_hashes, "selected": bool(reasons)}
        if reasons:
            row.update(stratum="flagged", inclusion_probability=1.0)
        else:
            stratum = "agreement:" + judgments[0]["passage_evidence"]["label"]
            row["stratum"] = stratum
            strata[stratum].append(audit_id)
        rows[audit_id] = row
    for stratum, ids in strata.items():
        count = min(per_agreement_stratum, len(ids))
        selected = set(sorted(ids, key=lambda key: digest([seed, stratum, key]))[:count])
        for audit_id in ids:
            rows[audit_id].update(
                selected=audit_id in selected, inclusion_probability=count / len(ids),
                stratum_size=len(ids), stratum_sample_size=count)
    return {
        "version": "passage-human-review-selection-v1", "seed": seed,
        "per_agreement_stratum": per_agreement_stratum, "models": models,
        "frame_sha256": digest(items),
        "rows": [rows[key] for key in sorted(rows)],
        "selected_ids": sorted((key for key, row in rows.items() if row["selected"]),
                               key=lambda key: digest([seed, "display_order", key])),
        "meaning": "Second-phase human review; agreement is not a correctness label.",
    }
