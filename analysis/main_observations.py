"""Assemble verified behavioral and predictive inputs for the frozen main analysis."""

from collections import Counter, defaultdict
import math
import statistics

from analysis.behavioral_report import alternative_units, pair_edges
from analysis.readout_diagnostic import scalar_features
from exposurelab.design import assigned_cell
from exposurelab.metrics import expected_rating, normalize_answer, normalized_log_probs


def verify_rows(tasks, predictions):
    """Check full ordered coverage and recompute scores from the saved probabilities."""
    tasks, predictions = list(tasks), list(predictions)
    if (len(tasks) != len(predictions)
            or len({task["task_id"] for task in tasks}) != len(tasks)
            or [row["task_id"] for row in predictions] != [task["task_id"] for task in tasks]):
        raise ValueError("Analysis requires the complete ordered task block, without duplicates.")
    for task, row in zip(tasks, predictions, strict=True):
        for key in ("task_id", "unit_id", "task", "split", "template", "reference"):
            if row[key] != task[key]:
                raise ValueError("Restored prediction metadata differs from its analysis task.")
        for key in ("other_unit_id", "comparison", "entity_doses", "fact_doses", "run"):
            if key in task and row.get(key) != task[key]:
                raise ValueError("Pair assignment metadata differs from its analysis task.")
        response = row["response"]
        if not isinstance(response, str):
            raise ValueError("The generated response must remain a string.")
        probabilities, mass, score = {}, None, None
        if task["options"]:
            logs = row["option_log_probabilities"]
            if (set(logs) != set(task["options"])
                    or any(not math.isfinite(value) for value in logs.values())):
                raise ValueError("The complete finite option-prefix scores are required.")
            probabilities, mass = normalized_log_probs(logs)
            if task["option_values"]:
                score = expected_rating(probabilities, task["option_values"])
        if set(row["option_probabilities"]) != set(probabilities):
            raise ValueError("Option labels differ.")
        for label, expected in probabilities.items():
            if not math.isclose(row["option_probabilities"][label], expected, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Normalized probabilities do not reproduce from the prefix scores.")
        for field, expected in (("option_mass", mass), ("expected_score", score)):
            value = row[field]
            if ((expected is None and value is not None) or
                    (expected is not None and (
                        value is None or not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12)))):
                raise ValueError("Saved probability mass or expected rating does not reproduce.")
        if mass is not None and not 0 <= mass <= 1 + 1e-6:
            raise ValueError("Allowed-prefix probability mass is outside [0,1].")
        correct = (
            response == task["correct"] if task["correct"] is not None else
            normalize_answer(response) == normalize_answer(task["reference"])
            if task["task"] in ("answer_free", "abstention") else None)
        valid = response in task["options"] if task["options"] else None
        abstained = normalize_answer(response) == "i don't know" if task["task"] == "abstention" else None
        if row["correct"] != correct or row["valid_label"] != valid or row["abstained"] != abstained:
            raise ValueError("Correctness, strict validity or abstention was changed after generation.")
    return predictions


def collapse_checkpoint(design, units, run, task_blocks, prediction_blocks):
    """Collapse all repetitions, retaining all splits and every secondary family."""
    required = {"unit", "pairs", "counterfactual"}
    if set(task_blocks) != required or set(prediction_blocks) != required:
        raise ValueError("All behavioral blocks are required, including secondary instruments.")
    checked = {key: verify_rows(task_blocks[key], prediction_blocks[key]) for key in required}
    by_unit = {unit.unit_id: unit for unit in units}
    if len(by_unit) != len(units):
        raise ValueError("The unit frame contains repeated identities.")
    groups = defaultdict(list)
    answers = {}
    for row in checked["unit"]:
        if row["task"] == "exposure":
            if row["unit_id"] not in by_unit:
                raise ValueError("A familiarity report references an unknown bundle.")
            groups[row["unit_id"]].append(row)
        elif row["task"] == "answer_choice":
            if row["unit_id"] in answers or row["unit_id"] not in by_unit:
                raise ValueError("Repeated or unknown acquisition unit.")
            answers[row["unit_id"]] = row
    if set(answers) != set(by_unit):
        raise ValueError("One candidate-choice acquisition answer is required for every bundle.")
    scalar, accuracy = [], []
    for unit in units:
        rows = groups[unit.unit_id]
        expected = {f"{unit.unit_id}:exposure:t{template}:w{wording}"
                    for template in range(2) for wording in range(3)}
        if (len(rows) != 6 or {row["task_id"] for row in rows} != expected
                or any(row["expected_score"] is None or not 0 <= row["expected_score"] <= 1 for row in rows)
                or any(row["split"] != unit.split for row in rows)):
            raise ValueError("Every bundle needs its exact six designated-assertion reports.")
        common = {
            "unit_id": unit.unit_id, "run": run, "relation": unit.relation, "split": unit.split,
            "cell": assigned_cell(design, unit, run),
            "stratum": (unit.split, unit.relation, unit.base_cell),
        }
        scalar.append({
            **common, "value": statistics.mean(row["expected_score"] for row in rows),
            "repeated_measurements": 6,
            "strict_valid_fraction": statistics.mean(float(row["valid_label"]) for row in rows),
            "option_mass": statistics.mean(row["option_mass"] for row in rows),
        })
        accuracy.append({**common, "value": float(answers[unit.unit_id]["correct"])})
    edges = pair_edges(task_blocks["pairs"], checked["pairs"], design, units, run)
    for edge in edges:
        cells = [assigned_cell(design, by_unit[edge[key]], run) for key in ("unit_a", "unit_b")]
        edge["entity_doses"] = [cell[0] for cell in cells]
        edge["fact_doses"] = [cell[1] for cell in cells]
    primary = {
        comparison: [
            edge for edge in edges if edge["split"] == "test"
            and edge["comparison"] == comparison and all(dose != 0 for dose in edge["fact_doses"])
        ] for comparison in ("entity", "fact")
    }
    alternative = alternative_units(
        task_blocks["counterfactual"], checked["counterfactual"], checked["unit"], design, units, run)
    return {
        "scalar_all_splits": scalar, "scalar_primary": [r for r in scalar if r["split"] == "test"],
        "accuracy_all_splits": accuracy, "comparison_edges_all_splits": edges,
        "comparison_edges_primary": primary, "alternative_object_all_splits": alternative,
        "unit_strata": {u.unit_id: (u.split, u.relation, u.base_cell) for u in units},
        "rows_by_block": checked,
    }


def predictive_panel(design, units, run, predictions, likelihoods, assertion_features, layers):
    """Preserve wording 0 for fitting and wording 1 for untouched transfer evaluation."""
    import numpy as np

    if layers != [8, 16, 24, 32] or set(assertion_features) != {0, 1}:
        raise ValueError("All four frozen depths and both held-out wordings are required.")
    for values in assertion_features.values():
        if (values.ndim != 4 or values.shape[:3] != (len(units), 4, 2)
                or values.shape[3] <= 0 or not np.isfinite(values).all()):
            raise ValueError("Assertion features must align with the full unit/layer/position frame.")
    if assertion_features[0].shape != assertion_features[1].shape:
        raise ValueError("The held-out wordings have different feature dimensions.")
    likelihoods = list(likelihoods)
    required_likelihoods = {
        (unit.unit_id, family, template)
        for unit in units for family, templates in (
            ("heldout_assertion", (0, 1)), ("answer_likelihood", (0,)))
        for template in templates
    }
    observed = []
    for row in likelihoods:
        if row["is_target"] and row["family"] in ("heldout_assertion", "answer_likelihood"):
            observed.append((row["unit_id"], row["family"], row["template"]))
            if any(row[key] is None or not math.isfinite(row[key])
                   for key in ("log_probability", "mean_log_probability")):
                raise ValueError("Predictive likelihood features must be complete and finite.")
    if len(observed) != len(set(observed)) or set(observed) != required_likelihoods:
        raise ValueError("The four-feature likelihood baseline lacks exact target coverage.")
    verbal, likelihood = scalar_features(predictions, likelihoods, units)
    if (any(value.shape != (len(units), 3) or not np.isfinite(value).all() for value in verbal.values())
            or any(value.shape != (len(units), 4) or not np.isfinite(value).all()
                   for value in likelihood.values())):
        raise ValueError("Verbal and likelihood features are not aligned with the unit frame.")
    cells = [assigned_cell(design, unit, run) for unit in units]
    panel = {
        "unit_ids": [unit.unit_id for unit in units],
        "splits": np.asarray([unit.split for unit in units]),
        "labels": np.asarray([int(fact == design.fact_doses[-1]) for _, fact in cells]),
        "usable": np.asarray([fact != 0 for _, fact in cells]),
        "methods": {
            "assertion_probe": [
                (f"layer_{layer}_position_0", assertion_features[0][:, i, 0])
                for i, layer in enumerate(layers)],
            "calibrated_verbal": [("three_reports", verbal[0])],
            "likelihood": [("answer_and_assertion", likelihood[0])],
        },
    }
    transferred = {
        "assertion_probe": {
            f"layer_{layer}_position_0": assertion_features[1][:, i, 0]
            for i, layer in enumerate(layers)},
        "calibrated_verbal": {"three_reports": verbal[1]},
        "likelihood": {"answer_and_assertion": likelihood[1]},
    }
    return panel, transferred


def require_main_frame(design, units, collapsed, panels):
    """Reject a pilot, incomplete run family or altered supervision before inference."""
    if (design.name != "confirmatory" or design.units != 3072 or design.runs != 6
            or len(units) != 3072 or len({u.unit_id for u in units}) != 3072
            or Counter(u.split for u in units) != {"train": 768, "validation": 768, "test": 1536}
            or len({u.relation for u in units}) != 8
            or set(collapsed) != set(range(6)) or set(panels) != set(range(6))):
        raise ValueError("The full 3,072-unit, six-run main frame is required.")
    expected_ids = [unit.unit_id for unit in units]
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    for run in range(6):
        panel = panels[run]
        if (panel["unit_ids"] != expected_ids or set(panel["methods"]) != {
                "assertion_probe", "calibrated_verbal", "likelihood"}
                or len(collapsed[run]["scalar_primary"]) != 1536):
            raise ValueError("The full aligned primary observations are required for every run.")
        expected_cells = [assigned_cell(design, unit, run) for unit in units]
        if (panel["labels"].tolist() != [int(f == 16) for _, f in expected_cells]
                or panel["usable"].tolist() != [f != 0 for _, f in expected_cells]
                or panel["splits"].tolist() != [unit.split for unit in units]):
            raise ValueError("Predictive labels, eligibility or split differ from the assignment.")
        for split, expected in (("train", 512), ("validation", 512), ("test", 1024)):
            if int(((panel["splits"] == split) & panel["usable"]).sum()) != expected:
                raise ValueError("Predictive training/validation/test counts differ.")
    return strata
