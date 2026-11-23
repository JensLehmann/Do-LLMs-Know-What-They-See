"""Frozen main-task scoring bridge and predeclared unique-stem sensitivity."""
from collections import Counter
import math

from analysis.development_followup import parse_probability
from analysis.followup_report import interpret
from exposurelab.metrics import expected_rating, normalize_answer, normalized_log_probs
from exposurelab.relation_expansion import EXTRA_TYPE_SUFFIX, extend_catalogue
from exposurelab.relations import RELATIONS, TYPE_SUFFIX


if len(RELATIONS) != 8:
    raise RuntimeError("Run analysis from its base-source snapshot, not a materialized training variant.")
REGISTRY = {r.key: r for r in extend_catalogue(RELATIONS)}
SUFFIXES = {**TYPE_SUFFIX, **EXTRA_TYPE_SUFFIX}


def candidate_aliases(unit):
    """Only the complete globally unique two-word stem, never edit distance."""
    suffix = SUFFIXES[REGISTRY[unit.relation].object_type]
    output = {}
    for name in unit.objects:
        if suffix and not name.endswith(suffix):
            raise ValueError("Entity label differs from the declared type suffix.")
        stem = name[:-len(suffix)] if suffix else name
        if len(stem.split()) != 2:
            raise ValueError("Expected the generator's complete two-word stem.")
        if stem in output and output[stem] != name:
            raise ValueError("Ambiguous entity stem.")
        output[stem] = name
    return output


def answer_content(response, task, unit, *, allow_stem=False):
    bridge = {
        "kind": "fact", "variant": "option_code" if task["options"] else "free_name",
        "options_shown": bool(task["options"]), "options": task["options"],
        "candidates": list(unit.objects), "relation": unit.relation, "subject": unit.subject,
    }
    result = interpret(response, bridge, relation_registry=REGISTRY,
                       aliases=candidate_aliases(unit) if allow_stem else None)
    return {
        "correct": int(result["entity"] == unit.target),
        "entity": result["entity"], "category": result["category"],
    }


def verify_prediction(task, row):
    """Reconstruct every evaluator-derived field, including probability mass."""
    for key in ("task_id", "unit_id", "split", "task", "template", "reference"):
        if row.get(key) != task[key]:
            raise ValueError("Prediction/task identity differs: " + key)
    if not isinstance(row["response"], str):
        raise ValueError("Response must remain text.")
    probabilities, mass, score = {}, None, None
    if task["options"]:
        logs = row["option_log_probabilities"]
        if set(logs) != set(task["options"]) or any(not math.isfinite(x) for x in logs.values()):
            raise ValueError("Missing or nonfinite option-prefix scores.")
        spellings = row["option_prefix_spellings"]
        if set(spellings) != set(task["options"]):
            raise ValueError("Missing scored option spellings.")
        sequences = []
        for label, alternatives in spellings.items():
            if not alternatives:
                raise ValueError("Option has no scored token sequence.")
            scores = []
            for entry in alternatives:
                sequence = tuple(entry["token_ids"])
                if not sequence or any(not isinstance(x, int) or x < 0 for x in sequence):
                    raise ValueError("Invalid option token sequence.")
                if not math.isfinite(entry["log_probability"]):
                    raise ValueError("Nonfinite spelling score.")
                sequences.append(sequence)
                scores.append(entry["log_probability"])
            maximum = max(scores)
            combined = maximum + math.log(sum(math.exp(x - maximum) for x in scores))
            if not math.isclose(combined, logs[label], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Spelling scores do not reconstruct the label score.")
        sequences.sort()
        if any(right[:len(left)] == left for left, right in zip(sequences, sequences[1:])):
            raise ValueError("Scored option token events overlap.")
        probabilities, mass = normalized_log_probs(logs)
        score = expected_rating(probabilities, task["option_values"]) if task["option_values"] else None
        if not 0 <= mass <= 1 + 1e-6:
            raise ValueError("Allowed-prefix probability mass lies outside [0,1].")
    elif row["option_log_probabilities"]:
        raise ValueError("Option-free task unexpectedly has option scores.")
    if set(row["option_probabilities"]) != set(probabilities):
        raise ValueError("Option probability labels differ.")
    for key, value in probabilities.items():
        if not math.isclose(row["option_probabilities"][key], value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Option probabilities do not reproduce.")
    for key, expected in (("option_mass", mass), ("expected_score", score)):
        actual = row[key]
        if expected is None:
            if actual is not None:
                raise ValueError("Unexpected derived probability field.")
        elif actual is None or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Derived probability field does not reproduce.")
    correct = (row["response"] == task["correct"] if task["correct"] is not None else
               normalize_answer(row["response"]) == normalize_answer(task["reference"])
               if task["task"] in ("answer_free", "abstention") else None)
    valid = row["response"] in task["options"] if task["options"] else None
    abstained = normalize_answer(row["response"]) == "i don't know" if task["task"] == "abstention" else None
    if row["correct"] != correct or row["valid_label"] != valid or row["abstained"] != abstained:
        raise ValueError("Strict correctness, validity, or abstention was changed.")


def unit_observation(unit, tasks, rows):
    """One row per unit/model; pass that unit's 16 tasks to avoid repeated scans."""
    by_kind = {}
    for tid, task in tasks.items():
        if task["unit_id"] == unit.unit_id:
            by_kind.setdefault(task["task"], []).append((task, rows[tid]))
    required = {
        "exposure": 6, "truth": 4, "answer_choice": 1, "answer_free": 1,
        "abstention": 1, "prospective": 1, "prospective_numeric": 1, "answer_free_plain": 1,
    }
    if Counter({k: len(v) for k, v in by_kind.items()}) != Counter(required):
        raise ValueError("Unit lacks its complete 16-task panel.")
    def one(kind):
        return by_kind[kind][0]
    familiarity = by_kind["exposure"]
    expected_ids = {f"{unit.unit_id}:exposure:t{t}:w{w}" for t in range(2) for w in range(3)}
    if {t["task_id"] for t, _ in familiarity} != expected_ids:
        raise ValueError("Familiarity formulations differ.")
    mapped = [task["option_values"][row["response"]] if row["valid_label"] else None
              for task, row in familiarity]
    ftask, free = one("answer_free")
    ptask, plain = one("answer_free_plain")
    content = answer_content(free["response"], ftask, unit)
    aliases = answer_content(free["response"], ftask, unit, allow_stem=True)
    plain_content = answer_content(plain["response"], ptask, unit)
    plain_aliases = answer_content(plain["response"], ptask, unit, allow_stem=True)
    _, numeric_row = one("prospective_numeric")
    probability = parse_probability(numeric_row["response"])
    _, coded = one("prospective")
    choice_task, choice = one("answer_choice")
    choice_content = answer_content(choice["response"], choice_task, unit)
    _, abstain = one("abstention")
    true_rows = [row for task, row in by_kind["truth"] if task["reference"] == "true"]
    false_rows = [row for task, row in by_kind["truth"] if task["reference"] == "false"]
    if len(true_rows) != 1 or len(false_rows) != 3:
        raise ValueError("Truth-probability panel differs.")
    y = content["correct"]
    ya = aliases["correct"]
    valid_mapped = [x for x in mapped if x is not None]
    return {
        "unit_id": unit.unit_id, "relation": unit.relation, "split": unit.split,
        "base_cell": unit.base_cell,
        "familiarity": sum(row["expected_score"] for _, row in familiarity) / 6,
        "familiarity_valid_fraction": len(valid_mapped) / 6,
        "familiarity_option_mass": sum(row["option_mass"] for _, row in familiarity) / 6,
        "familiarity_generated": sum(valid_mapped) / len(valid_mapped) if valid_mapped else None,
        "familiarity_generated_lower": sum(valid_mapped) / 6,
        "familiarity_generated_upper": (sum(valid_mapped) + 6 - len(valid_mapped)) / 6,
        "free_strict": int(free["correct"]), "free_content": y,
        "free_alias": ya, "free_category": content["category"],
        "plain_strict": int(normalize_answer(plain["response"]) == normalize_answer(unit.target)),
        "plain_content": plain_content["correct"], "plain_alias": plain_aliases["correct"],
        "plain_category": plain_content["category"],
        "choice_strict": int(choice["correct"]), "choice_content": choice_content["correct"],
        "choice_valid": int(choice["valid_label"]),
        "numeric_confidence": probability, "numeric_valid": int(probability is not None),
        "coded_confidence": coded["expected_score"], "coded_valid": int(coded["valid_label"]),
        "coded_option_mass": coded["option_mass"],
        "calibration_bias": probability - y if probability is not None else None,
        "calibration_bias_lower": probability - y if probability is not None else -y,
        "calibration_bias_upper": probability - y if probability is not None else 1 - y,
        "brier": (probability - y) ** 2 if probability is not None else None,
        "brier_lower": (probability - y) ** 2 if probability is not None else 0,
        "brier_upper": (probability - y) ** 2 if probability is not None else 1,
        "alias_calibration_bias": probability - ya if probability is not None else None,
        "alias_calibration_bias_lower": probability - ya if probability is not None else -ya,
        "alias_calibration_bias_upper": probability - ya if probability is not None else 1 - ya,
        "coded_calibration_bias": coded["expected_score"] - y,
        "abstained": int(abstain["abstained"]),
        "truth_designated": true_rows[0]["expected_score"],
        "truth_alternative_mean": sum(row["expected_score"] for row in false_rows) / 3,
        "truth_valid_fraction": sum(int(row["valid_label"]) for _, row in by_kind["truth"]) / 4,
        "truth_option_mass": sum(row["option_mass"] for _, row in by_kind["truth"]) / 4,
    }
