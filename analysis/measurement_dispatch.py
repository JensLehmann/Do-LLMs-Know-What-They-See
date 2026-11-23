"""Restore analysis records after sharing identical within-checkpoint calls."""

from exposurelab.metrics import normalize_answer


def call_spec(task):
    """Only inputs that affect generation or option scoring define call reuse."""
    return {
        "prompt": task["prompt"], "options": list(task["options"].items()),
        "option_values": list(task["option_values"].items()) if task["option_values"] else None,
        "max_new_tokens": 8 if task["options"] else 48,
        "prompt_mode": "chat", "option_surface_policy": "bare_or_space",
    }


def restore_prediction(task, canonical_task, prediction):
    """Share model outputs, never another task's condition or correctness label."""
    if call_spec(task) != call_spec(canonical_task):
        raise ValueError("These analysis tasks do not represent the same model call.")
    if prediction["task_id"] != canonical_task["task_id"]:
        raise ValueError("Prediction does not identify the canonical model call.")
    if set(prediction["option_log_probabilities"]) != set(task["options"]):
        raise ValueError("Prediction option labels differ from the original task.")
    response = prediction["response"]
    if not isinstance(response, str):
        raise ValueError("Prediction must retain the generated response string.")
    row = dict(prediction)
    row.update({key: task[key] for key in ("task_id", "unit_id", "split", "task", "template")})
    row.update(
        canonical_task_id=canonical_task["task_id"],
        reference=task["reference"],
        valid_label=response in task["options"] if task["options"] else None,
        correct=(response == task["correct"] if task["correct"] is not None else
                 normalize_answer(response) == normalize_answer(task["reference"])
                 if task["task"] in ("answer_free", "abstention") else None),
        abstained=normalize_answer(response) == "i don't know"
                  if task["task"] == "abstention" else None,
    )
    for key in ("other_unit_id", "comparison", "entity_doses", "fact_doses", "run"):
        row.pop(key, None)
        if key in task:
            row[key] = task[key]
    return row
