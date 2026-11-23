"""Alternative evaluation labels for already fitted natural-study readouts."""
from collections import defaultdict


def _assertion(judgment):
    if judgment is None:
        return None
    label = judgment["passage_evidence"]["label"]
    if label == "asserted":
        if any(judgment[r + "_identity"]["label"] != "mentioned" for r in ("subject", "object")):
            raise ValueError("An assertion has unresolved entity grounding.")
        return True
    if label in {"uncertain", "not_assessable", "conflicting"}:
        return None
    return False


def _candidate_label(values):
    if any(v is True for v in values):
        return 1
    return None if any(v is None for v in values) else 0


def evaluation_targets(units, annotations):
    by_candidate, seen = defaultdict(list), set()
    for row in annotations:
        if row["audit_id"] in seen:
            raise ValueError("Repeated source annotation.")
        seen.add(row["audit_id"])
        by_candidate[row["candidate_id"]].append(row)
    targets = []
    for unit in units:
        rows = by_candidate[unit["candidate_id"]]
        final = [_assertion(r["judgment"]) for r in rows]
        original = int(any(x is True for x in final))
        if original != unit["detected_affirmative_evidence"]:
            raise ValueError("Final annotation does not reproduce the primary target.")
        result = {
            "unit_id": unit["unit_id"], "central": original,
            "resolved_final": _candidate_label(final),
            "uncertain_contexts_as_assertions": int(any(x is not False for x in final)),
            "contexts": len(rows),
        }
        for member in ("A", "B"):
            values = []
            for row in rows:
                entry = row["initial_judgments"].get(member)
                values.append(_assertion(entry["judgment"])
                              if entry and entry["status"] == "valid_judgment" else None)
            result["judge_" + member] = _candidate_label(values)
        targets.append(result)
    return targets


def fixed_score_sensitivity(units, targets, scores):
    import numpy as np
    from analysis.natural_models import safe_auc
    if [u["unit_id"] for u in units] != [r["unit_id"] for r in targets]:
        raise ValueError("Evaluation labels and scored units are not aligned.")
    test = np.asarray([u["split"] == "test" for u in units])
    common = test & np.asarray([
        all(r[k] is not None for k in ("resolved_final", "judge_A", "judge_B")) for r in targets])
    scenarios = {
        "central_full_frame": ("central", test),
        "central_common_resolved": ("central", common),
        "judge_A_common_resolved": ("judge_A", common),
        "judge_B_common_resolved": ("judge_B", common),
        "uncertain_as_assertions_full_frame": ("uncertain_contexts_as_assertions", test),
    }
    result = {}
    for name, (key, mask) in scenarios.items():
        # Missing labels stay outside the evaluation mask; -1 is never a class.
        labels = np.asarray([-1 if r[key] is None else r[key] for r in targets], dtype=int)
        if not np.isin(labels[mask], [0, 1]).all():
            raise ValueError("An unresolved label entered an evaluation scenario.")
        result[name] = {
            "test_units": int(mask.sum()), "positive_labels": int(labels[mask].sum()),
            "auc": {
                method: {wording: safe_auc(labels, np.asarray(pred), np.ones(len(units)), mask)
                         for wording, pred in views.items()} for method, views in scores.items()},
        }
    return {
        "scenarios": result,
        "interpretation": "Descriptive reassessment of fixed, originally fitted predictions under alternative evaluation labels. Judge comparisons use the same commonly resolved test cases. The uncertain-as-assertions scenario is not an AUC bound. No retuning or refitting against alternative labels, and no claim of independently established annotation accuracy.",
    }
