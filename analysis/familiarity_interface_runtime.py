"""Run the frozen familiarity diagnostic through the unchanged original loader."""
from __future__ import annotations

import argparse
from importlib import metadata as package_metadata
import json
import os
from pathlib import Path
import time

from analysis.familiarity_interface import (
    MAX_NEW_TOKENS, score_response, source_hashes, stable_identity, verify_packet,
)
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl
from exposurelab.prompts import RATINGS


def tokenizer_audit(tokenizer):
    """Token budget includes room for EOS; audit the actual loaded tokenizer."""
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("Require the original native chat template and EOS token.")
    lengths = {}
    for category in RATINGS:
        lengths[category] = {}
        for prefix in ("", " "):
            tokens = tokenizer.encode(prefix + category, add_special_tokens=False)
            if not tokens or len(tokens) + 1 > MAX_NEW_TOKENS:
                raise ValueError("A full category plus EOS exceeds the original generation cap.")
            lengths[category]["bare" if prefix == "" else "leading_space"] = {
                "token_ids": tokens, "tokens_including_eos": len(tokens) + 1,
            }
    return {
        "status": "all_categories_fit_original_cap",
        "max_new_tokens": MAX_NEW_TOKENS, "category_tokenizations": lengths,
        "eos_token_id": tokenizer.eos_token_id,
        "chat_template_sha256": digest(tokenizer.chat_template),
        "backend_tokenizer_sha256": digest(json.loads(tokenizer.backend_tokenizer.to_str())),
    }


def validate_prediction(task, row):
    if row.get("task_id") != task["task_id"] or row.get("panel") != task["panel"]:
        raise ValueError("Prediction identity or panel differs.")
    if row.get("scoring") != score_response(task, row["response"]):
        raise ValueError("Saved category scoring does not reproduce.")
    tokens = row["generated_token_ids"]
    if (not isinstance(tokens, list) or len(tokens) > MAX_NEW_TOKENS
            or any(type(token) is not int or token < 0 for token in tokens)
            or row["generated_tokens"] != len(tokens)):
        raise ValueError("Generated token record is malformed or exceeds the cap.")
    if row.get("prompt_sha256") != digest(task["prompt"]):
        raise ValueError("Generated prompt differs.")


def evaluate(args):
    protocol, manifest = verify_packet(args.inputs)
    if args.model_name not in protocol["models"]:
        raise ValueError("Only the seven fixed model identities are permitted.")
    if args.shards <= 0 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard selection.")
    versions = {name: package_metadata.version(name) for name in ("torch", "transformers")}
    if versions != protocol["required_runtime"]:
        raise ValueError("Inference must use the pinned original torch/transformers runtime.")
    filename = "smoke-tasks.jsonl" if args.panel == "smoke" else "tasks.jsonl"
    tasks = list(read_jsonl(args.inputs / filename))[args.shard::args.shards]
    if not tasks or any(t["panel"] != args.panel for t in tasks):
        raise ValueError("Smoke and measured tasks cannot be mixed.")
    # These helpers are byte-identical to the original frozen evaluator.
    from exposurelab.runtime import load_model, prompt_tokens
    import torch
    model, tokenizer, identity = load_model(args.model, args.revision, args.device)
    identity = stable_identity(identity)
    if identity != protocol["models"][args.model_name]:
        raise ValueError("Loaded checkpoint differs from the frozen model identity.")
    audit = tokenizer_audit(tokenizer)
    meta = {
        "schema": 1, "model_name": args.model_name, "model": identity, "panel": args.panel,
        "tasks_sha256": manifest["files"][filename],
        "protocol_sha256": manifest["files"]["protocol.json"],
        "manifest_sha256": file_digest(args.inputs / "manifest.json"),
        "source_files_sha256": source_hashes(), "runtime_packages": versions,
        "prompt_mode": "chat", "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
        "shard": args.shard, "shards": args.shards, "tokenizer_audit": audit,
        "generation_config_sha256": digest(model.generation_config.to_dict()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "metadata.json"
    path = args.output / "predictions.jsonl"
    if metadata_path.exists():
        if read_json(metadata_path) != meta:
            raise ValueError("Resume metadata differ.")
    elif path.exists():
        raise ValueError("Predictions exist without provenance metadata.")
    else:
        atomic_json(metadata_path, meta)
    done = list(read_jsonl(path)) if path.exists() else []
    if [r["task_id"] for r in done] != [t["task_id"] for t in tasks[:len(done)]]:
        raise ValueError("Resume must contain an exact, unique ordered prefix.")
    for task, row in zip(tasks, done):
        validate_prediction(task, row)
    start = time.monotonic()
    with path.open("a") as target:
        for task in tasks[len(done):]:
            prefix = prompt_tokens(tokenizer, task["prompt"], "chat")
            task_start = time.monotonic()
            try:
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=torch.tensor([prefix], device=args.device),
                        attention_mask=torch.ones((1, len(prefix)), dtype=torch.long, device=args.device),
                        do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                token_ids = generated[0, len(prefix):].tolist()
                response = tokenizer.decode(token_ids, skip_special_tokens=True)
            except Exception as error:
                # Preserve the failed task identity and stop; do not turn a runtime
                # failure into a favorable response or silently exclude its task.
                failure = {
                    "task_id": task["task_id"], "panel": args.panel,
                    "exception_type": type(error).__name__, "completed_prefix": len(done),
                    "policy": "Stopped without excluding a task; exact-prefix resume required.",
                }
                with (args.output / "failed-attempts.jsonl").open("a") as failures:
                    failures.write(json.dumps(failure) + "\n")
                    failures.flush()
                    os.fsync(failures.fileno())
                raise
            row = {
                "task_id": task["task_id"], "panel": args.panel,
                "prompt_sha256": digest(task["prompt"]), "response": response,
                "generated_token_ids": token_ids, "generated_tokens": len(token_ids),
                "hit_token_cap": len(token_ids) == MAX_NEW_TOKENS,
                "ended_with_eos": bool(token_ids and token_ids[-1] == tokenizer.eos_token_id),
                "scoring": score_response(task, response),
                "seconds": time.monotonic() - task_start,
            }
            validate_prediction(task, row)
            target.write(json.dumps(row, allow_nan=False) + "\n")
            target.flush()
            os.fsync(target.fileno())
            done.append(row)
            atomic_json(args.output / "progress.json", {
                "completed": len(done), "total": len(tasks), "panel": args.panel,
                "last_task_id": task["task_id"], "seconds_this_session": time.monotonic() - start,
            })
    atomic_json(args.output / "complete.json", {
        "status": "complete", "panel": args.panel, "tasks": len(tasks),
        "predictions_sha256": file_digest(path), "metadata_sha256": file_digest(metadata_path),
        "total_generation_seconds": sum(row["seconds"] for row in done),
        "total_generated_tokens": sum(row["generated_tokens"] for row in done),
    })
    print(f"Completed {len(tasks)} {args.panel} tasks for {args.model_name}, shard {args.shard}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--panel", choices=("smoke", "measured"), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
