"""Pinned natural likelihood/activation export with explicit numerical scope."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal

from analysis.checkpoint_diagnostics import score_batch
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.provenance import environment_record
from exposurelab.runtime import prompt_tokens
from natural.measurement import cached_model, model_record, checked_json


def encode_feature_task(task, tokenizer):
    mode = task["mode"]
    if mode == "completion_continuation":
        prefix = prompt_tokens(tokenizer, task["text"], "completion")
        target = tokenizer.encode(task["continuation"], add_special_tokens=False)
        if not prefix or not target:
            raise ValueError("Empty likelihood prefix or target.")
        return prefix + target, len(prefix)
    if mode not in {"bare", "cue"} or task["continuation"] is not None:
        raise ValueError("Unknown feature mode or unexpected continuation.")
    ids = tokenizer.encode(task["text"], add_special_tokens=False)
    if len(ids) < 2:
        raise ValueError("At least two tokens are required for the fixed positions.")
    return ids, len(ids) if mode == "cue" else 1


def validate_feature_inputs(policy, source):
    required = {
        "status": "frozen_natural_feature_execution",
        "weight_loading_dtype": "bfloat16", "computation_dtype": "float32",
        "feature_dtype": "float16", "allow_tf32": False,
        "layer_fractions": [.25, .5, .75, 1.0], "positions": [-1, -2],
    }
    if any(policy.get(k) != v for k, v in required.items()):
        raise ValueError("Feature numerical specification differs.")
    for name, expected in policy["source_files_sha256"].items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or file_digest(source / p) != expected:
            raise ValueError("Feature source binding changed.")
    for name in ("natural/feature_export.py", "natural/measurement.py",
                 "analysis/checkpoint_diagnostics.py", "exposurelab/runtime.py"):
        if name not in policy["source_files_sha256"]:
            raise ValueError("Missing required source binding.")
    path = Path(policy["tasks"]["path"])
    if file_digest(path) != policy["tasks"]["sha256"]:
        raise ValueError("Feature task binding differs.")
    tasks = list(read_jsonl(path))
    if len(tasks) != policy["tasks"]["count"] or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Feature task coverage differs.")
    scope = policy["scope"]
    prefix = {"natural": "natural:", "development": "control:"}.get(scope)
    if prefix is None or any(not t["unit_id"].startswith(prefix) for t in tasks):
        raise ValueError("Feature study scope differs.")
    if scope == "natural":
        cohort, protocol = checked_json(policy["cohort"]), checked_json(policy["protocol"])
        if (cohort["status"] != "frozen_natural_cohort"
                or protocol["feature_tasks_sha256"] != policy["tasks"]["sha256"]
                or protocol["cohort_sha256"] != policy["cohort"]["sha256"]
                or {t["unit_id"] for t in tasks} != set(cohort["unit_ids"])):
            raise ValueError("Feature cohort/protocol differs.")
    coverage = defaultdict(list)
    for task in tasks:
        if task["family"] not in {"assertion", "answer", "cue"}:
            raise ValueError("Unknown feature family.")
        if task["capture"] != (task["family"] in {"assertion", "cue"}):
            raise ValueError("Unexpected feature capture request.")
        expected_mode = {"assertion": "bare", "answer": "completion_continuation", "cue": "cue"}[task["family"]]
        if task["mode"] != expected_mode or not isinstance(task["text"], str) or not task["text"].strip():
            raise ValueError("Task encoding contract differs.")
        coverage[task["unit_id"]].append((task["family"], task["wording"]))
    expected = [("answer", 0), ("assertion", 0), ("assertion", 1), ("cue", 0)]
    if any(sorted(rows) != expected for rows in coverage.values()):
        raise ValueError("Each unit needs both assertion wordings, its answer and cue.")
    if type(policy["batch_size"]) is not int or policy["batch_size"] < 1:
        raise ValueError("Positive batch size required.")
    return tasks


def export(model, tokenizer, tasks, output, metadata, *, device, layers, batch_size, deadline):
    import numpy as np
    captured = sum(t["capture"] for t in tasks)
    if not captured:
        raise ValueError("No activation records requested.")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("A padding or EOS token is required.")
    output.mkdir(exist_ok=False, parents=True)
    atomic_json(output / "metadata.json", metadata)
    state = {"status": "exporting", "pid": os.getpid(), "completed_tasks": 0,
             "total_tasks": len(tasks), "started_at": datetime.now(timezone.utc).isoformat()}
    rows, buffer = [], None
    try:
        with (output / "scores.jsonl").open("x") as stream:
            for start in range(0, len(tasks), batch_size):
                if datetime.now(timezone.utc) >= deadline:
                    raise TimeoutError("Feature execution deadline reached.")
                batch = tasks[start:start + batch_size]
                encoded = [encode_feature_task(t, tokenizer) for t in batch]
                if any(len(ids) > model.config.max_position_embeddings for ids, _ in encoded):
                    raise ValueError("Feature input exceeds context; no truncation permitted.")
                scores, vectors = score_batch(model, encoded, device, pad, layers)
                for i, (task, score) in enumerate(zip(batch, scores, strict=True)):
                    if any(score[k] is not None and not math.isfinite(score[k])
                           for k in ("log_probability", "mean_log_probability")):
                        raise ValueError("Nonfinite likelihood.")
                    stream.write(json.dumps({
                        **{k: v for k, v in task.items() if k not in ("text", "continuation")},
                        **score, "input_token_ids": encoded[i][0],
                    }, allow_nan=False) + "\n")
                    if task["capture"]:
                        vector = vectors[i].astype(np.float16)
                        if vector.shape[:2] != (len(layers), 2) or not np.isfinite(vector).all():
                            raise ValueError("Invalid activation values or shape.")
                        if buffer is None:
                            buffer = np.lib.format.open_memmap(
                                output / "features.npy", mode="w+", dtype=np.float16,
                                shape=(captured, *vector.shape))
                        buffer[len(rows)] = vector
                        rows.append({k: task[k] for k in
                                     ("task_id", "unit_id", "family", "wording", "split", "relation")})
                stream.flush()
                os.fsync(stream.fileno())
                state["completed_tasks"] += len(batch)
                state["updated_at"] = datetime.now(timezone.utc).isoformat()
                atomic_json(output / "state.json", state)
        if len(rows) != captured:
            raise ValueError("Incomplete activation coverage.")
        buffer.flush()
        write_jsonl(output / "rows.jsonl", rows)
        atomic_json(output / "complete.json", {
            "status": "natural_feature_export_complete", "tasks": len(tasks),
            "activation_records": captured, "shape": list(buffer.shape),
            "files_sha256": {name: file_digest(output / name) for name in
                             ("scores.jsonl", "rows.jsonl", "features.npy", "metadata.json")},
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="incomplete_preserve_for_inspection", error=repr(error))
        raise
    finally:
        if buffer is not None:
            buffer.flush()
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "state.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if file_digest(args.policy) != args.policy_sha256:
        raise ValueError("Feature execution policy changed.")
    policy = read_json(args.policy)
    tasks = validate_feature_inputs(policy, Path(__file__).resolve().parents[1])
    model_record(policy, args.stage)
    if args.validate_only:
        print(json.dumps({"status": "feature_inputs_verified_no_model_loaded", "tasks": len(tasks)}))
        return
    now = datetime.now(timezone.utc)
    deadline = datetime.fromisoformat(policy["deadline_utc"])
    if (not policy["execution_authorized"]
            or not datetime.fromisoformat(policy["not_before_utc"]) <= now < deadline
            or (deadline - now).total_seconds() < policy["minimum_seconds_to_start"]):
        raise ValueError("Outside authorized feature execution window.")
    if args.output.exists():
        raise ValueError("Preserve prior feature output.")
    def expired(signum, frame):
        raise TimeoutError("Feature execution time limit reached.")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(min(policy["maximum_wall_seconds"], int((deadline - now).total_seconds())))
    spec, record = cached_model(policy, args.stage)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(policy["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(record["snapshot"], local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        record["snapshot"], local_files_only=True, trust_remote_code=False, weights_only=True,
        use_safetensors=record["weight_format"] == "safetensors", torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").float().to(args.device).eval()
    layers = sorted({max(1, round(model.config.num_hidden_layers * x))
                     for x in policy["layer_fractions"]})
    metadata = {
        "stage": args.stage, "model_repository": spec["repository"], "revision": spec["revision"],
        "policy_sha256": args.policy_sha256, "tasks_sha256": policy["tasks"]["sha256"],
        "environment": environment_record(), "weight_loading_dtype": "bfloat16",
        "computation_dtype": "float32", "feature_dtype": "float16", "allow_tf32": False,
        "layers": layers, "positions": policy["positions"], "batch_size": policy["batch_size"],
    }
    export(model, tokenizer, tasks, args.output, metadata, device=args.device, layers=layers,
           batch_size=policy["batch_size"], deadline=deadline)
    signal.alarm(0)


if __name__ == "__main__":
    main()
