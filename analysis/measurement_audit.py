"""Independent token, array, coverage and restoration checks for saved measurements."""

from pathlib import Path
import math

from analysis.checkpoint_diagnostics import encode_task
from analysis.main_observations import verify_rows
from analysis.measurement_dispatch import restore_prediction
from exposurelab.design import assigned_cell
from exposurelab.io import digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.runtime import prompt_tokens


def permitted_option_sequences(tokenizer, options):
    """Reconstruct the two disjoint spellings without importing an evaluator."""
    sequences, owners = {}, {}
    for label in options:
        if not isinstance(label, str) or not label or label != label.strip():
            raise ValueError("Invalid canonical option label.")
        sequences[label] = []
        for text in (label, " " + label):
            tokens = tuple(tokenizer.encode(text, add_special_tokens=False))
            if not tokens or (tokens in owners and owners[tokens] != label):
                raise ValueError("Empty or shared option-token sequence.")
            if tokens not in sequences[label]:
                sequences[label].append(tokens)
                owners[tokens] = label
    ordered = sorted(owners)
    if any(right[:len(left)] == left for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Allowed spellings overlap as prefix events.")
    return sequences


def audit_behavior_rows(tasks, rows, tokenizer):
    """Check recorded option-token spellings and aggregation without new inference."""
    tasks = list(tasks)
    rows = verify_rows(tasks, rows)
    for task, row in zip(tasks, rows, strict=True):
        expected = permitted_option_sequences(tokenizer, task["options"])
        spellings = row["option_prefix_spellings"]
        if set(spellings) != set(expected):
            raise ValueError("Recorded option-token spellings do not cover the permitted labels.")
        for label, sequences in expected.items():
            observed = spellings[label]
            if [tuple(record["token_ids"]) for record in observed] != sequences:
                raise ValueError("Recorded option-token sequences differ from the pinned tokenizer.")
            logs = [record["log_probability"] for record in observed]
            if not logs or any(not math.isfinite(value) or value > 1e-6 for value in logs):
                raise ValueError("Invalid option-spelling log probabilities.")
            maximum = max(logs)
            total = maximum + math.log(sum(math.exp(value - maximum) for value in logs))
            if not math.isclose(total, row["option_log_probabilities"][label], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Option-prefix aggregation does not reproduce.")
    return {
        "tasks": len(rows), "option_tasks": sum(bool(task["options"]) for task in tasks),
        "scope": "Recorded option tokens and score arithmetic verified. Behavioral generation token "
                 "IDs were not recorded by the frozen evaluator; prompt identity relies on its "
                 "verified task/source bindings. No model arithmetic was independently rerun.",
    }


def audit_retention_rows(examples, rows, tokenizer, *, max_new_tokens=2048):
    examples, rows = list(examples), list(rows)
    if (not examples or len(rows) != len(examples)
            or len({row["key"] for row in examples}) != len(examples)
            or [(row["key"], row["prompt"]) for row in rows] !=
            [(example["key"], example["prompt"]) for example in examples]):
        raise ValueError("The full ordered retention input frame is required.")
    counts = {"eos": 0, "token_limit": 0}
    for example, row in zip(examples, rows, strict=True):
        if row["input_token_ids"] != prompt_tokens(tokenizer, example["prompt"], "chat"):
            raise ValueError("Retention prompt tokens differ from the pinned tokenizer.")
        tokens = row["generated_token_ids"]
        if not 0 < len(tokens) <= max_new_tokens or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("Invalid generated token sequence.")
        stop = row["stop_reason"]
        if stop == "eos":
            if tokens[-1] != tokenizer.eos_token_id or tokenizer.eos_token_id in tokens[:-1]:
                raise ValueError("EOS output was not trimmed at its first EOS token.")
        elif stop == "token_limit":
            if len(tokens) != max_new_tokens or tokenizer.eos_token_id in tokens:
                raise ValueError("A capped output must retain exactly the full token budget.")
        else:
            raise ValueError("Unknown generation stop reason.")
        if row["response"] != tokenizer.decode(tokens, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False):
            raise ValueError("Retention response text does not reproduce from saved tokens.")
        counts[stop] += 1
    return {"prompts": len(rows), "stop_reasons": counts}


def audit_feature_export(folder, design, units, tasks, manifest, binding, identity, run,
                         tokenizer, protocol_sha256, *, hidden_width=4096):
    """Rebuild every score's token counts and every activation row from fixed inputs."""
    import numpy as np

    folder = Path(folder)
    complete, metadata = read_json(folder / "complete.json"), read_json(folder / "metadata.json")
    if (complete["status"] != "complete" or complete["tasks"] != len(tasks)
            or complete["metadata_sha256"] != digest(metadata)
            or complete["scores_sha256"] != file_digest(folder / "scores.jsonl")
            or metadata["model"] != identity or metadata["run"] != run
            or metadata["design"] != design.name or metadata["binding"] != binding
            or metadata["protocol_sha256"] != protocol_sha256
            or metadata["source_snapshot_sha256"] != binding["source_snapshot_sha256"]
            or metadata["tasks_sha256"] != binding["tasks_sha256"]
            or metadata["analysis_source_sha256"] != binding["analysis_sources_sha256"]["measurement_export.py"]
            or metadata["layers"] != [8, 16, 24, 32] or metadata["positions"] != [-1, -2]
            or metadata["batch_size"] != 8 or metadata["definitions"] != manifest["definitions"]):
        raise ValueError("Feature export identity, arithmetic binding, layout or completion differs.")
    scores = list(read_jsonl(folder / "scores.jsonl"))
    if len(scores) != len(tasks):
        raise ValueError("Feature likelihood coverage is incomplete.")
    expected_rows = {"assertions": [], "cue-only": []}
    by_id = {unit.unit_id: unit for unit in units}
    for task, score in zip(tasks, scores, strict=True):
        if any(score[key] != value for key, value in task.items() if key not in ("text", "continuation")):
            raise ValueError("Likelihood row metadata differs from the exact input task.")
        token_ids, start = encode_task(task, tokenizer)
        count = len(token_ids) - start
        if (score["text_sha256"] != digest([task["text"], task["continuation"]])
                or score["input_tokens"] != len(token_ids)
                or score["target_start"] != start or score["scored_tokens"] != count):
            raise ValueError("Likelihood tokenization, text or target interval differs.")
        total, mean = score["log_probability"], score["mean_log_probability"]
        if count:
            if (not math.isfinite(total) or not math.isfinite(mean) or total > 0
                    or not math.isclose(mean, total / count, rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("Likelihood totals and token means are inconsistent.")
        elif total is not None or mean is not None:
            raise ValueError("An empty target interval must not have a likelihood score.")
        if task["is_target"] and task["family"] in ("heldout_assertion", "entity_cue"):
            key = "cue-only" if task["family"] == "entity_cue" else "assertions"
            unit = by_id[task["unit_id"]]
            entity, fact = assigned_cell(design, unit, run)
            expected_rows[key].append({
                "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                "entity_dose": entity, "fact_dose": fact, "template": task["template"],
                "last_token_ids": token_ids[-2:][::-1], "text_sha256": digest(task["text"]),
            })
    if set(complete["activation_exports_sha256"]) != set(expected_rows):
        raise ValueError("Both assertion and entity-cue exports are required.")
    exports = {}
    for kind, count in (("assertions", len(units) * 2), ("cue-only", len(units))):
        child = folder / kind
        record = read_json(child / "metadata.json")
        if (file_digest(child / "metadata.json") != complete["activation_exports_sha256"][kind]
                or record != {**metadata, "cue_only": kind == "cue-only",
                              "features_sha256": file_digest(child / "features.npz"),
                              "rows_sha256": file_digest(child / "rows.jsonl")}
                or list(read_jsonl(child / "rows.jsonl")) != expected_rows[kind]
                or len(expected_rows[kind]) != count):
            raise ValueError("Activation row identities, assignment labels or hashes differ.")
        with np.load(child / "features.npz", allow_pickle=False) as archive:
            if archive.files != ["features"]:
                raise ValueError("Unexpected activation array contents.")
            values = archive["features"]
            if (values.shape != (count, 4, 2, hidden_width) or values.dtype != np.float16
                    or not np.isfinite(values).all()):
                raise ValueError("Activation shape, dtype or finiteness differs.")
            exports[kind] = {
                "shape": list(values.shape), "features_sha256": record["features_sha256"],
                "rows_sha256": record["rows_sha256"],
            }
    return {
        "status": "feature_provenance_coverage_tokens_and_arrays_verified",
        "model": identity, "run": run, "scores": len(scores), "exports": exports,
        "complete_sha256": file_digest(folder / "complete.json"),
        "scores_sha256": complete["scores_sha256"],
        "scope": "Integrity and complete coverage; no independent model-arithmetic rerun.",
    }


def restore_blocks(dispatch, mapping_rows, canonical_tasks, predictions, task_paths, blocks, output):
    """Restore every analysis record from a complete canonical checkpoint selection."""
    output = Path(output)
    if output.exists():
        raise ValueError("Preserve an existing restored analysis dataset.")
    if len(predictions) != len({row["task_id"] for row in predictions}):
        raise ValueError("Canonical predictions contain duplicate call identities.")
    by_prediction = {row["task_id"]: row for row in predictions}
    canonical_tasks = list(canonical_tasks)
    canonical = {row["task_id"]: row for row in canonical_tasks}
    if len(canonical) != len(canonical_tasks) or len(blocks) != len(set(blocks)):
        raise ValueError("Canonical task identities and selected blocks must be unique.")
    if not set(by_prediction) <= set(canonical):
        raise ValueError("Prediction references an unknown canonical call.")
    mapping = {block: {} for block in blocks}
    for row in mapping_rows:
        if row["block"] not in mapping:
            continue
        selected = mapping[row["block"]]
        if row["task_id"] in selected:
            raise ValueError("An analysis task has more than one canonical mapping.")
        selected[row["task_id"]] = row["canonical_task_id"]
    result = {}
    for block in blocks:
        path = Path(task_paths[block])
        specification = dispatch["inputs"][block]
        if file_digest(path) != specification["tasks_sha256"]:
            raise ValueError("A frozen analysis task block changed.")
        tasks = list(read_jsonl(path))
        if (len(tasks) != specification["tasks"]
                or set(mapping[block]) != {row["task_id"] for row in tasks}):
            raise ValueError("The complete analysis-task mapping is required.")
        restored = []
        for task in tasks:
            cid = mapping[block][task["task_id"]]
            if cid not in by_prediction:
                raise ValueError("A required canonical call is missing; no partial block is admitted.")
            restored.append({
                **restore_prediction(task, canonical[cid], by_prediction[cid]), "source_block": block})
        verify_rows(tasks, restored)
        target = output / block / "predictions.jsonl"
        write_jsonl(target, restored)
        result[block] = {
            "tasks": len(restored), "predictions_sha256": file_digest(target),
            "tasks_sha256": specification["tasks_sha256"], "path": str(target),
        }
    return result
