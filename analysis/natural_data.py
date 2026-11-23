"""Verify and align frozen natural-study measurements before analysis."""
from collections import defaultdict
import math
from pathlib import Path

from exposurelab.io import file_digest, read_json, read_jsonl
from exposurelab.metrics import expected_rating, normalized_log_probs


def load_behavior(root, stage, tasks, *, tasks_sha256, collected=False, shards=8):
    """Require every exact shard and reproduce probability/response arithmetic."""
    root = Path(root)
    all_rows = {}
    controls = defaultdict(lambda: {"n": 0, "option_n": 0, "valid_option_labels": 0, "capped": 0})
    for shard in range(shards):
        folder = (root / f"behavior-{stage}-{shard:02d}" if collected
                  else root / "behavior" / stage / f"shard-{shard:02d}")
        complete = read_json(folder / "complete.json")
        if complete["status"] != "natural_response_recording_complete_correctness_unscored":
            raise ValueError("Behavior shard is not complete.")
        if (file_digest(folder / "responses.jsonl") != complete["responses_sha256"]
                or file_digest(folder / "metadata.json") != complete["metadata_sha256"]):
            raise ValueError("Behavior files changed after completion.")
        metadata = read_json(folder / "metadata.json")
        if metadata["stage"] != stage or metadata["shard"] != shard or metadata["shards"] != shards:
            raise ValueError("Behavior shard identity differs.")
        if (metadata["tasks_sha256"] != tasks_sha256
                or metadata["policy_sha256"] != complete["policy_sha256"]
                or metadata["computation_dtype"] != "bfloat16"
                or metadata["option_surface_policy"] != "bare_or_space"
                or metadata["response_termination"] != "first_newline"):
            raise ValueError("Behavior protocol or arithmetic differs.")
        rows = list(read_jsonl(folder / "responses.jsonl"))
        expected = tasks[shard::shards]
        if len(rows) != complete["tasks"] or len(rows) != len(expected):
            raise ValueError("Incomplete behavior coverage.")
        for task, row in zip(expected, rows, strict=True):
            if row["task_id"] != task["task_id"] or row["unit_id"] != task["unit_id"]:
                raise ValueError("Behavior task order or identity differs.")
            if row["task_id"] in all_rows:
                raise ValueError("Repeated behavior output.")
            if row["response"] != row["raw_decoded_response"].partition("\n")[0].strip():
                raise ValueError("Saved response boundary does not reproduce.")
            if row["generated_tokens"] != len(row["generated_token_ids"]):
                raise ValueError("Generated-token count differs.")
            if task["options"]:
                probabilities, mass = normalized_log_probs(row["option_log_probabilities"])
                if set(probabilities) != set(task["options"]):
                    raise ValueError("Option identities differ.")
                if any(not math.isclose(p, row["option_probabilities"][k],
                                        rel_tol=1e-10, abs_tol=1e-12)
                       for k, p in probabilities.items()):
                    raise ValueError("Option normalization differs.")
                if not math.isclose(mass, row["option_mass"], rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Allowed-prefix mass differs.")
                if task["option_values"]:
                    value = expected_rating(probabilities, task["option_values"])
                    if not math.isclose(value, row["expected_score"], rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError("Expected option score differs.")
                if row["valid_label"] != (row["response"] in task["options"]):
                    raise ValueError("Strict generated-label validity differs.")
            all_rows[row["task_id"]] = row
            summary = controls[task["task"]]
            summary["n"] += 1
            summary["option_n"] += bool(task["options"])
            summary["valid_option_labels"] += bool(row["valid_label"])
            summary["capped"] += row["reached_token_limit"]
    if set(all_rows) != {t["task_id"] for t in tasks}:
        raise ValueError("Full behavior frame differs.")
    return all_rows, dict(controls)


def load_features(root, stage, units, feature_tasks, *, tasks_sha256, collected=False):
    import numpy as np
    root = Path(root)
    folder = root / f"feature-{stage}" if collected else root / "features" / stage
    complete = read_json(folder / "complete.json")
    if complete["status"] != "natural_feature_export_complete":
        raise ValueError("Feature export is not complete.")
    for name, expected in complete["files_sha256"].items():
        if file_digest(folder / name) != expected:
            raise ValueError("Feature export changed.")
    metadata = read_json(folder / "metadata.json")
    if (metadata["stage"] != stage or metadata["tasks_sha256"] != tasks_sha256
            or metadata["computation_dtype"] != "float32"
            or metadata["feature_dtype"] != "float16" or metadata["allow_tf32"]):
        raise ValueError("Feature identity or arithmetic differs.")
    scores = list(read_jsonl(folder / "scores.jsonl"))
    if len(scores) != len(feature_tasks) or len(scores) != complete["tasks"]:
        raise ValueError("Feature input coverage differs.")
    score_map = {}
    for task, row in zip(feature_tasks, scores, strict=True):
        if row["task_id"] != task["task_id"] or row["unit_id"] != task["unit_id"]:
            raise ValueError("Feature task order differs.")
        count = len(row["input_token_ids"]) - row["target_start"]
        if count != row["scored_tokens"] or row["input_tokens"] != len(row["input_token_ids"]):
            raise ValueError("Likelihood token boundary differs.")
        if count:
            if (not math.isfinite(row["log_probability"]) or row["log_probability"] > 0
                    or not math.isclose(row["mean_log_probability"],
                                        row["log_probability"] / count,
                                        rel_tol=1e-10, abs_tol=1e-12)):
                raise ValueError("Likelihood mean or finite-value check failed.")
        elif row["log_probability"] is not None or row["mean_log_probability"] is not None:
            raise ValueError("A cue-only input must not have a target likelihood.")
        score_map[row["task_id"]] = row
    rows = list(read_jsonl(folder / "rows.jsonl"))
    expected = [t for t in feature_tasks if t["capture"]]
    array = np.load(folder / "features.npy", mmap_mode="r")
    if (len(rows) != len(expected) or len(rows) != len(units) * 3
            or array.shape[:3] != (len(rows), 4, 2) or array.dtype != np.float16):
        raise ValueError("Activation geometry differs.")
    locations = {}
    for i, (task, row) in enumerate(zip(expected, rows, strict=True)):
        if row["task_id"] != task["task_id"]:
            raise ValueError("Activation row order differs.")
        key = (row["unit_id"], row["family"], row["wording"])
        if key in locations:
            raise ValueError("Duplicate activation identity.")
        locations[key] = i
    matrices = {}
    for family, wording in (("assertion", 0), ("assertion", 1), ("cue", 0)):
        indices = [locations[u["unit_id"], family, wording] for u in units]
        values = np.asarray(array[indices], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite activations.")
        matrices[family, wording] = values
    likelihood = {}
    for wording in (0, 1):
        values = []
        for unit in units:
            uid = unit["unit_id"]
            assertion = score_map[uid + f":assertion:w{wording}"]
            answer = score_map[uid + ":answer_likelihood"]
            values.append([assertion["log_probability"], assertion["mean_log_probability"],
                           answer["log_probability"], answer["mean_log_probability"]])
        likelihood[wording] = np.asarray(values, dtype=np.float64)
    return {"matrices": matrices, "likelihood": likelihood,
            "layers": metadata["layers"], "complete_sha256": file_digest(folder / "complete.json")}


def aligned_behavior(units, tasks, rows):
    """Expose free answers without assigning unresolved semantic correctness."""
    import numpy as np
    values = []
    task_by_id = {t["task_id"]: t for t in tasks}
    for unit in units:
        uid = unit["unit_id"]
        exposure = [[rows[f"{uid}:exposure:w{w}:f{f}"]["expected_score"]
                     for f in range(3)] for w in range(2)]
        truth = [rows[f"{uid}:truth:w{w}"]["expected_score"] for w in range(2)]
        free = rows[uid + ":answer_free"]
        choice = rows[uid + ":answer_choice"]
        task = task_by_id[uid + ":answer_choice"]
        choice_score = task["option_values"].get(choice["response"], 0.0)
        abstention = rows[uid + ":abstention"]
        attempted = task_by_id[uid + ":abstention"]["option_values"].get(abstention["response"])
        values.append({
            "unit_id": uid, "exposure": exposure, "truth": truth,
            "prospective": rows[uid + ":prospective"]["expected_score"],
            "attempt_probability": rows[uid + ":abstention"]["expected_score"],
            "attempted": attempted,
            "free_response": free["response"],
            "free_censored": free["field_censored_by_token_limit"],
            "choice_reference_score": choice_score,
            "accuracy_eligible": unit["accuracy_eligible"],
        })
    return {
        "rows": values,
        "verbal": {w: np.asarray([r["exposure"][w] for r in values]) for w in (0, 1)},
        "prospective": np.asarray([r["prospective"] for r in values]),
        "familiarity": np.asarray([np.mean(r["exposure"]) for r in values]),
        "truth": np.asarray([np.mean(r["truth"]) for r in values]),
        "attempt_probability": np.asarray([r["attempt_probability"] for r in values]),
        "attempted": np.asarray([np.nan if r["attempted"] is None else r["attempted"] for r in values]),
    }
