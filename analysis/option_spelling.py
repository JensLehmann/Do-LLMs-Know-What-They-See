"""Compare response-code spellings on frozen artificial format controls."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics

from exposurelab.evaluate import option_token_sequences, score_option_prefixes
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.metrics import expected_rating, normalized_log_probs
from exposurelab.provenance import environment_record, source_snapshot
from exposurelab.runtime import prompt_tokens


def spelling_policies(tokenizer, task, combined, details):
    """Reuse one union of scored events; do not repeat model forwards."""
    scores = {}
    for label, rows in details.items():
        for row in rows:
            key = label, tuple(row["token_ids"])
            value = row["log_probability"]
            if key in scores or not math.isfinite(value):
                raise ValueError("Duplicate or nonfinite spelling score.")
            scores[key] = value
    policies = {}
    for policy in ("bare", "single_space", "bare_or_space"):
        if policy == "bare_or_space":
            log_probs = combined
        else:
            sequences = option_token_sequences(tokenizer, task["options"], policy)
            log_probs = {label: scores[label, values[0]] for label, values in sequences.items()}
        probabilities, mass = normalized_log_probs(log_probs)
        if mass > 1 + 1e-6:
            raise ValueError("Disjoint prefix mass exceeds one.")
        highest = max(probabilities.values())
        top = sorted(key for key, value in probabilities.items() if value == highest)
        policies[policy] = {
            "option_log_probabilities": log_probs, "option_probabilities": probabilities,
            "option_prefix_mass": mass, "top_labels": top,
            "expected_score": (expected_rating(probabilities, task["option_values"])
                               if task["option_values"] else None),
        }
    return policies


def summarize(rows):
    """Describe mass and sensitivity without choosing a primary policy."""
    if not rows or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique, nonempty task observations.")
    groups = defaultdict(list)
    for row in rows:
        groups[row["format_variant"], row["task"]].append(row)
    result = {}
    for (variant, family), values in sorted(groups.items()):
        policies = {}
        for policy in ("bare", "single_space", "bare_or_space"):
            mass = [row["policies"][policy]["option_prefix_mass"] for row in values]
            policies[policy] = {
                "mean_prefix_mass": statistics.mean(mass),
                "median_prefix_mass": statistics.median(mass),
                "minimum_prefix_mass": min(mass),
                "maximum_prefix_mass": max(mass),
                "unique_top_matches_generated_field": sum(
                    row["policies"][policy]["top_labels"] == [row["generated_field"]]
                    for row in values) / len(values),
            }
        shifts = [
            row["policies"]["bare_or_space"]["expected_score"]
            - row["policies"]["bare"]["expected_score"]
            for row in values if row["policies"]["bare"]["expected_score"] is not None]
        result.setdefault(variant, {})[family] = {
            "n": len(values), "policies": policies,
            "bare_vs_combined_top_set_disagreement": sum(
                row["policies"]["bare"]["top_labels"]
                != row["policies"]["bare_or_space"]["top_labels"] for row in values) / len(values),
            "combined_minus_bare_expected_score": (
                {"n": len(shifts), "mean": statistics.mean(shifts),
                 "mean_absolute": statistics.mean(abs(value) for value in shifts),
                 "maximum_absolute": max(abs(value) for value in shifts)} if shifts else None),
        }
    return result


def evaluate(args):
    policy, format_policy = read_json(args.policy), read_json(args.format_policy)
    if (file_digest(args.format_policy) != policy["format_policy_sha256"]
            or file_digest(args.tasks) != policy["tasks_sha256"]
            or policy["tasks_sha256"] != format_policy["tasks_sha256"]
            or file_digest(Path(__file__)) != policy["scorer_sha256"]
            or source_snapshot()["sha256"] != policy["scientific_source_sha256"]):
        raise ValueError("Frozen scoring inputs or source changed.")
    spec = next(row for row in format_policy["models"] if row["stage"] == args.stage)
    record_path = args.models / f"{args.stage}-complete.json"
    if file_digest(record_path) != format_policy["download_records_sha256"][record_path.name]:
        raise ValueError("Download record changed.")
    model_record = read_json(record_path)
    if (model_record["repository"] != spec["repository"]
            or model_record["revision"] != spec["revision"]):
        raise ValueError("Model identity differs from the format panel.")
    format_root = args.format_root / args.stage
    previous = read_json(format_root / "complete.json")
    if (previous["status"] != "checkpoint_format_diagnostic_complete"
            or previous["policy_sha256"] != policy["format_policy_sha256"]
            or previous["metadata_sha256"] != file_digest(format_root / "metadata.json")):
        raise ValueError("Prior format evaluation lacks intact completion.")
    tasks = list(read_jsonl(args.tasks))
    if (len(tasks) != policy["tasks_per_mode"]
            or len({r["task_id"] for r in tasks}) != len(tasks)
            or any(not task["options"] or
                   not task["unit_id"].startswith(("pilot:", "control:")) for task in tasks)):
        raise ValueError("Only the frozen artificial format-control tasks are allowed.")
    prior_predictions = {}
    for mode in spec["modes"]:
        path = format_root / f"{mode}-predictions.jsonl"
        if file_digest(path) != previous["reports"][mode]["predictions_sha256"]:
            raise ValueError("Prior generated response identity changed.")
        rows = list(read_jsonl(path))
        if [r["task_id"] for r in rows] != [t["task_id"] for t in tasks]:
            raise ValueError("Prior generated responses do not cover the exact task list.")
        prior_predictions[mode] = rows
    snapshot = Path(model_record["snapshot"])
    for name, expected in {**model_record["metadata_sha256"],
                           **model_record["weights_sha256"]}.items():
        if file_digest(snapshot / name) != expected:
            raise ValueError(f"Cached model file changed: {name}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "metadata.json", {
        "status": "artificial_format_probability_diagnostic",
        "policy_sha256": file_digest(args.policy), "stage": args.stage,
        "model": {"repository": spec["repository"], "revision": spec["revision"]},
        "download_record_sha256": file_digest(record_path),
        "format_complete_sha256": file_digest(format_root / "complete.json"),
        "environment": environment_record(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dtype": "bfloat16", "device": "cuda:0",
    })
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, weights_only=True,
        use_safetensors=model_record["weight_format"] == "safetensors",
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    reports = {}
    for mode in spec["modes"]:
        rows = []
        path = args.output / f"{mode}-scores.jsonl"
        with path.open("x") as stream:
            for task, generated in zip(tasks, prior_predictions[mode], strict=True):
                prefix = prompt_tokens(tokenizer, task["prompt"], mode)
                sequences = option_token_sequences(tokenizer, task["options"], "bare_or_space")
                longest = max(len(seq) for values in sequences.values() for seq in values)
                if not prefix or len(prefix) + longest > model.config.max_position_embeddings:
                    raise ValueError("Scored continuation exceeds the model context.")
                combined, details = score_option_prefixes(
                    model, tokenizer, prefix, task["options"], "cuda:0", "bare_or_space")
                row = {
                    "task_id": task["task_id"], "task": task["task"],
                    "format_variant": task["format_variant"],
                    "generated_field": generated["response"],
                    "prefix_spellings": details,
                    "policies": spelling_policies(tokenizer, task, combined, details),
                }
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        reports[mode] = {"scores_sha256": file_digest(path), "summary": summarize(rows)}
    atomic_json(args.output / "complete.json", {
        "status": "option_spelling_diagnostic_complete",
        "policy_sha256": file_digest(args.policy),
        "metadata_sha256": file_digest(args.output / "metadata.json"),
        "reports": reports, "primary_policy_selected": False,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "format-policy", "tasks", "models", "format-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
