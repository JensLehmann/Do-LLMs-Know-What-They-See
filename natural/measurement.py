"""Record pinned natural-study responses without inventing correctness labels.

Option scores retain the frozen bare-or-one-space prefix convention. Generated
answer fields use the previously qualified first-newline boundary. Correctness
for free answers is deliberately deferred to a bound, reviewed answer inventory;
an unmatched name is not automatically an incorrect answer.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal

from exposurelab.evaluate import score_option_prefixes
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.metrics import expected_rating, normalized_log_probs
from exposurelab.provenance import environment_record
from exposurelab.runtime import prompt_tokens
from natural.format_pilot import response_field

SCHEMA = "natural-response-record-v1"
REQUIRED_SOURCES = {
    "natural/__init__.py", "exposurelab/__init__.py",
    "natural/measurement.py", "natural/format_pilot.py",
    "exposurelab/evaluate.py", "exposurelab/runtime.py", "exposurelab/metrics.py",
    "exposurelab/io.py", "exposurelab/provenance.py", "exposurelab/checkpoints.py",
}


def checked_json(binding):
    path = Path(binding["path"])
    if file_digest(path) != binding["sha256"]:
        raise ValueError(f"Bound JSON bytes changed: {path}")
    return read_json(path)


def validate_tasks(tasks, scope):
    """Validate the recording contract, not semantic eligibility or truth."""
    if scope not in {"development", "natural"} or not tasks:
        raise ValueError("A known scope and nonempty task list are required.")
    identities = set()
    for task in tasks:
        required = {"task_id", "unit_id", "task", "prompt", "options", "option_values"}
        if not required <= set(task):
            raise ValueError("A task lacks required recording fields.")
        for key in ("task_id", "unit_id", "task", "prompt"):
            if not isinstance(task[key], str) or not task[key].strip():
                raise ValueError("Task identifiers, family and prompt must be strings.")
        if task["task_id"] in identities:
            raise ValueError("Duplicate task identity.")
        identities.add(task["task_id"])
        if scope == "development" and not task["unit_id"].startswith(("pilot:", "control:")):
            raise ValueError("Development recording cannot contain natural study units.")
        if scope == "natural" and not task["unit_id"].startswith(("natural:", "control:")):
            raise ValueError("Natural recording requires explicit natural/control unit identities.")
        options, values = task["options"], task["option_values"]
        if not isinstance(options, dict) or not isinstance(values, dict):
            raise ValueError("Options and values must be mappings.")
        if any(not isinstance(key, str) or not re.fullmatch("[A-Z]", key)
               or not isinstance(text, str) or not text.strip()
               for key, text in options.items()):
            raise ValueError("Options require single uppercase codes and nonempty text.")
        if values and set(values) != set(options):
            raise ValueError("Scored options need a value for every code.")
        if any(isinstance(value, bool) or not isinstance(value, (float, int))
               or not math.isfinite(value) or not 0 <= value <= 1
               for value in values.values()):
            raise ValueError("Expected finite option values in [0, 1].")
        if not options and values:
            raise ValueError("Free responses cannot have option values.")
    return identities


def parse_generation(tokenizer, token_ids, options, token_limit, eos_token_ids):
    """Keep raw tokens/text and expose censoring separately from field validity."""
    if (not isinstance(token_ids, list) or not token_ids
            or any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in token_ids)
            or len(token_ids) > token_limit):
        raise ValueError("Generated tokens violate the declared token cap.")
    raw = tokenizer.decode(token_ids, skip_special_tokens=True)
    field = response_field(raw, "first_newline")
    eos = set(eos_token_ids)
    if "\n" in raw:
        reason = "first_newline"
    elif token_ids[-1] in eos:
        reason = "eos"
    elif len(token_ids) == token_limit:
        reason = "token_limit"
    else:
        raise ValueError("Generation stopped without a declared boundary.")
    return {
        "response": field, "raw_decoded_response": raw,
        "generated_token_ids": token_ids, "generated_tokens": len(token_ids),
        "response_termination": "first_newline", "stop_reason": reason,
        "reached_token_limit": len(token_ids) == token_limit,
        "field_censored_by_token_limit": reason == "token_limit",
        "valid_label": field in options if options else None,
        "correct": None, "correctness_status": "not_scored_by_response_recorder",
    }


def validate_policy(policy, source_root):
    """Fail before loading a model if sources, scope or input bindings differ."""
    scope = policy["scope"]
    expected_status = {"development": "frozen_development_measurement",
                       "natural": "frozen_natural_measurement"}
    if scope not in expected_status or policy["status"] != expected_status[scope]:
        raise ValueError("Measurement scope has not been frozen.")
    variant = policy.get("measurement_variant", "primary_common_completion")
    if variant not in {"primary_common_completion", "native_chat_robustness"}:
        raise ValueError("Unknown measurement variant.")
    fixed = {
        "prompt_mode": "chat" if variant == "native_chat_robustness" else "completion",
        "response_termination": "first_newline",
        "option_surface_policy": "bare_or_space", "option_token_limit": 8,
        "free_token_limit": 48, "weight_loading_dtype": "bfloat16",
        "computation_dtype": "bfloat16", "allow_tf32": False,
    }
    if any(policy.get(key) != value for key, value in fixed.items()):
        raise ValueError("This recorder implements only its declared fixed numerical/format contract.")
    files = policy["source_files_sha256"]
    if not REQUIRED_SOURCES <= set(files):
        raise ValueError("Required recording sources are not bound.")
    for relative, expected in files.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Source manifest path leaves its root.")
        if file_digest(source_root / path) != expected:
            raise ValueError(f"Recording source changed: {relative}")
    task_binding = policy["tasks"]
    task_path = Path(task_binding["path"])
    if file_digest(task_path) != task_binding["sha256"]:
        raise ValueError("Task bytes changed.")
    tasks = list(read_jsonl(task_path))
    if len(tasks) != task_binding["count"]:
        raise ValueError("Task count differs from the frozen binding.")
    validate_tasks(tasks, scope)
    if scope == "natural":
        protocol = checked_json(policy["protocol"])
        cohort = checked_json(policy["cohort"])
        if (protocol["status"] != "frozen_natural_measurement_protocol"
                or cohort["status"] != "frozen_natural_cohort"
                or protocol["cohort_sha256"] != policy["cohort"]["sha256"]
                or protocol["tasks_sha256"] != task_binding["sha256"]):
            raise ValueError("Natural tasks need matching frozen protocol and cohort bindings.")
        units = cohort["unit_ids"]
        observed = {task["unit_id"] for task in tasks if task["unit_id"].startswith("natural:")}
        if not units or len(set(units)) != len(units) or observed != set(units):
            raise ValueError("Natural tasks do not cover exactly the frozen cohort.")
    return tasks


def model_record(policy, stage):
    """Verify the download-record binding without loading or hashing weights."""
    specs = [row for row in policy["models"] if row["stage"] == stage]
    if len(specs) != 1:
        raise ValueError("Expected one explicit stage binding.")
    spec = specs[0]
    record = checked_json(spec["download_record"])
    if (record["status"] != "downloaded_and_hash_verified_no_inference"
            or record["stage"] != stage
            or record["repository"] != spec["repository"] or record["revision"] != spec["revision"]
            or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"])
            or record["panel_sha256"] != spec["panel_sha256"]
            or record["weight_format"] not in {"safetensors", "pytorch_weights_only_required"}
            or not record["weights_sha256"] or not record["metadata_sha256"]):
        raise ValueError("Pinned cached-model identity or file inventory differs.")
    if set(record["metadata_sha256"]) & set(record["weights_sha256"]):
        raise ValueError("Metadata and weight file inventories must be disjoint.")
    loader_files = spec["loader_files_sha256"]
    if (not set(record["metadata_sha256"]) <= set(loader_files)
            or any(loader_files[name] != expected
                   for name, expected in record["metadata_sha256"].items())):
        raise ValueError("Loader metadata must extend the original pinned metadata.")
    return spec, record


def cached_model(policy, stage):
    """Verify pinned metadata and all weight bytes before local-only loading."""
    spec, record = model_record(policy, stage)
    snapshot = Path(record["snapshot"])
    # Download manifests may also bind README/vocabulary files. Verify those
    # bytes below without mistaking them for missing loader JSON files.
    expected_json = {name for name in spec["loader_files_sha256"] if name.endswith(".json")}
    if {path.name for path in snapshot.glob("*.json")} != expected_json:
        raise ValueError("Model-loader JSON inventory changed.")
    for name, expected in {**spec["loader_files_sha256"], **record["weights_sha256"]}.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid cached-model file name.")
        if file_digest(snapshot / relative) != expected:
            raise ValueError(f"Cached model bytes changed: {name}")
    return spec, record


def evaluate(args):
    if file_digest(args.policy) != args.policy_sha256:
        raise ValueError("Execution policy hash differs.")
    policy = read_json(args.policy)
    source_root = Path(__file__).resolve().parents[1]
    tasks = validate_policy(policy, source_root)
    model_record(policy, args.stage)
    if (args.shards < 1 or not 0 <= args.shard < args.shards
            or args.shards != policy["shards"]):
        raise ValueError("Shard selection differs from the frozen execution plan.")
    tasks = tasks[args.shard::args.shards]
    if not tasks:
        raise ValueError("Do not launch an empty shard.")
    if args.validate_only:
        print({"status": "recording_inputs_and_model_record_verified_no_weights_loaded",
               "tasks": len(tasks), "weight_bytes_rehashed": False})
        return
    if policy.get("execution_authorized") is not True:
        raise ValueError("This policy permits input preflight only.")
    start_time = datetime.now(timezone.utc)
    not_before = datetime.fromisoformat(policy["not_before_utc"])
    deadline = datetime.fromisoformat(policy["deadline_utc"])
    if (not_before.tzinfo is None or deadline.tzinfo is None
            or not not_before <= start_time < deadline
            or (deadline - start_time).total_seconds() < policy["minimum_seconds_to_start"]):
        raise ValueError("Outside the authorized recording window.")
    for key in ("minimum_seconds_to_start", "maximum_wall_seconds", "cpu_threads", "shards"):
        if type(policy[key]) is not int or policy[key] < 1:
            raise ValueError("Resource bounds must be positive integers.")
    if args.output.exists():
        raise ValueError("Preserve prior output; incomplete shards require explicit inspection.")

    def expired(signum, frame):
        raise TimeoutError("Natural response recorder reached its recorded deadline.")

    signal.signal(signal.SIGALRM, expired)
    seconds = min(policy["maximum_wall_seconds"], int((deadline - start_time).total_seconds()))
    if seconds <= 0:
        raise ValueError("No recording time remains.")
    signal.alarm(seconds)
    args.output.mkdir(parents=True)
    state_path = args.output / "state.json"
    state = {"status": "verifying_pinned_model", "pid": os.getpid(),
             "policy_sha256": args.policy_sha256, "stage": args.stage,
             "shard": args.shard, "completed_tasks": 0,
             "started_at": start_time.isoformat()}

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(state_path, state)

    save()
    try:
        spec, record = cached_model(policy, args.stage)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(policy["cpu_threads"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tokenizer = AutoTokenizer.from_pretrained(
            record["snapshot"], local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            record["snapshot"], local_files_only=True, trust_remote_code=False,
            weights_only=True, use_safetensors=record["weight_format"] == "safetensors",
            torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(args.device).eval()
        if next(model.parameters()).dtype != torch.bfloat16:
            raise ValueError("Loaded model dtype differs from the frozen arithmetic.")
        eos = model.generation_config.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        if not eos_ids:
            raise ValueError("The pinned model has no explicit EOS token.")
        metadata = {
            "schema": SCHEMA, "stage": args.stage, "repository": spec["repository"],
            "revision": spec["revision"], "policy_sha256": args.policy_sha256,
            "download_record_sha256": spec["download_record"]["sha256"],
            "tasks_sha256": policy["tasks"]["sha256"], "scope": policy["scope"],
            "measurement_variant": policy.get("measurement_variant", "primary_common_completion"),
            "source_files_sha256": policy["source_files_sha256"],
            "loader_files_sha256": spec["loader_files_sha256"],
            "environment": environment_record(), "weight_loading_dtype": "bfloat16",
            "computation_dtype": "bfloat16",
            "allow_tf32": False, "prompt_mode": policy["prompt_mode"],
            "response_termination": policy["response_termination"],
            "option_surface_policy": policy["option_surface_policy"],
            "shard": args.shard, "shards": args.shards,
            "eos_token_ids": eos_ids, "trust_remote_code": False, "weights_only": True,
            "generation": {"do_sample": False, "num_beams": 1,
                           "option_token_limit": policy["option_token_limit"],
                           "free_token_limit": policy["free_token_limit"]},
            "model_generation_config": model.generation_config.to_dict(),
        }
        atomic_json(args.output / "metadata.json", metadata)
        state["status"] = "recording"
        save()
        output = args.output / "responses.jsonl"
        with output.open("x") as stream:
            for task in tasks:
                if datetime.now(timezone.utc) >= deadline:
                    raise TimeoutError("Recorded deadline reached.")
                prefix = prompt_tokens(tokenizer, task["prompt"], policy["prompt_mode"])
                cap = policy["option_token_limit"] if task["options"] else policy["free_token_limit"]
                if len(prefix) + cap > model.config.max_position_embeddings:
                    raise ValueError("Task exceeds model context; truncation is not permitted.")
                logs, spellings, probabilities, mass, score = {}, {}, {}, None, None
                if task["options"]:
                    logs, spellings = score_option_prefixes(
                        model, tokenizer, prefix, task["options"], args.device,
                        policy["option_surface_policy"])
                    probabilities, mass = normalized_log_probs(logs)
                    if task["option_values"]:
                        score = expected_rating(probabilities, task["option_values"])
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=torch.tensor([prefix], device=args.device),
                        attention_mask=torch.ones((1, len(prefix)), dtype=torch.long,
                                                  device=args.device),
                        do_sample=False, num_beams=1, max_new_tokens=cap,
                        pad_token_id=tokenizer.eos_token_id,
                        stop_strings=["\n"], tokenizer=tokenizer)
                token_ids = generated[0, len(prefix):].tolist()
                row = {
                    "schema": SCHEMA, "task_id": task["task_id"], "unit_id": task["unit_id"],
                    "task": task["task"], "input_token_ids": prefix,
                    "option_log_probabilities": logs, "option_probabilities": probabilities,
                    "option_prefix_spellings": spellings, "option_mass": mass,
                    "expected_score": score, "max_new_tokens": cap,
                    **parse_generation(tokenizer, token_ids, task["options"], cap, eos_ids),
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                state["completed_tasks"] += 1
                save()
        atomic_json(args.output / "complete.json", {
            "status": "natural_response_recording_complete_correctness_unscored",
            "tasks": len(tasks), "policy_sha256": args.policy_sha256,
            "metadata_sha256": file_digest(args.output / "metadata.json"),
            "responses_sha256": file_digest(output),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        state["status"] = "complete_correctness_unscored"
    except BaseException as error:
        state.update(status="incomplete_preserve_for_inspection", error=repr(error))
        raise
    finally:
        save()
        signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
