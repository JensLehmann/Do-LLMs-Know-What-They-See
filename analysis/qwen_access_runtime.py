"""Single-example Qwen access inference with explicit final-answer accounting.

Resource provisioning is external. This runner accepts local checkpoints and
requires a hash-bound technical qualification before measured inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import time

from analysis.qwen_access_extension import (
    FALLBACK_LABELS, LABELS, MODEL, REVISION, digest,
    final_answer, load_legacy, sha,
)

SOURCES = ("analysis/qwen_access_extension.py", "analysis/qwen_access_runtime.py",
           "exposurelab/qwen_packing.py")


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sources():
    root = Path(__file__).resolve().parents[1]
    return {name: sha(root / name) for name in SOURCES}


def select_tasks(rows, arm, scope, shard, shards):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard.")
    chosen = [r for r in rows if r["arm"] == arm and (scope == "full" or r["core"])]
    # Every fact and its dependent second turn stay on one worker.
    units = sorted({r["unit_id"] for r in chosen})
    positions = {u: i for i, u in enumerate(units)}
    return [r for r in chosen if positions[r["unit_id"]] % shards == shard]


def extract_and_score(task, tokens, tokenizer, eos_ids, close_id, legacy):
    result = final_answer(
        tokens, thinking=task["thinking"], max_new_tokens=task["max_new_tokens"],
        eos_ids=eos_ids, close_think_id=close_id,
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
    )
    if result["status"] != "completed":
        result.update(valid_format=None, category_score=None)
        if result["status"] not in {"truncated", "execution_incomplete"}:
            result.update(correct=False, valid_format=False)
        return result
    text = result["final_text"]
    if task["score_mode"] == "familiarity":
        valid = text in task["options"]
        result.update(valid_format=valid, correct=None,
                      category=task["options"].get(text),
                      category_score=task["option_values"].get(text) if valid else None)
    elif task["score_mode"] == "exact_control":
        result.update(valid_format=None, correct=text == task["reference"], category_score=None)
    else:
        case = {"target": task["target"], "cohort": task["cohort"],
                "aliases": task["aliases"]}
        result.update(legacy.score(text, task, case))
        result["category_score"] = None
    return result


def resolve_messages(task, done, legacy):
    if not task["dynamic"]:
        return task, task["messages"], None
    parent = done.get(task["depends_on"])
    if parent is None:
        raise ValueError("Second turn preceded its required plain answer.")
    historical = task.get("arm") == "legacy"
    if historical:
        # The exact OLMo flow retained the produced reply even at its short cap.
        # Keep this separate from the final-only, completion-aware reasoning flow.
        final = parent["legacy_response"]
    elif parent["scoring"]["status"] != "completed" or not parent["scoring"]["final_text"]:
        return task, None, {
            "status": "dependency_unavailable", "correct": None,
            "final_text": None, "valid_format": None, "category_score": None,
            "source_status": parent["scoring"]["status"],
        }
    else:
        final = parent["scoring"]["final_text"]
    case = {"target": task["target"], "cohort": task["cohort"],
            "aliases": task["aliases"]}
    prior = legacy.name_score(final, case, task["options"])
    dynamic = dict(task, previous_recognized_candidate=prior["selected_entity"],
                   previous_answer_correct=prior["correct"])
    return dynamic, [
        {"role": "user", "content": parent["messages"][0]["content"]},
        {"role": "assistant", "content": final},
        {"role": "user", "content": task["followup_user_message"]},
    ], None


def outcome_accounting(records):
    """Retain downstream censoring separately from model-generated truncations."""
    counts = Counter(r["status"] for r in records)
    if counts["execution_incomplete"]:
        raise ValueError("Unresolved execution failure.")
    censored = counts["truncated"] + counts["dependency_unavailable"]
    total = len(records)
    correct = sum(r.get("correct") is True for r in records)
    return {
        "scheduled": total, "statuses": dict(counts), "censored": censored,
        "completed_accuracy": correct / (total - censored) if total > censored else None,
        "confirmed_correct_fraction": correct / total if total else None,
        "censoring_bounds": [correct / total, (correct + censored) / total] if total else None,
    }


def rendering(tokenizer, messages, thinking):
    kwargs = dict(enable_thinking=thinking, preserve_thinking=True,
                  add_generation_prompt=True)
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    ids = tokenizer.encode(text, add_special_tokens=False)
    direct = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    if ids != direct:
        raise ValueError("Native string/token rendering differs.")
    ending = "<|im_start|>assistant\n<think>\n" if thinking else (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if not text.endswith(ending):
        raise ValueError("Wrong native thinking boundary.")
    return text, ids


def load_binding(path, packet, model, label, arm, scope, source_hashes):
    binding = json.loads(Path(path).read_text())
    required = {
        "checkpoint_inventory_verified", "native_rendering_verified",
        "final_parser_verified",
        "fixed_kernel_policy_verified", "original_nonthinking_overlap_verified",
    }
    if arm != "legacy":
        required.add("long_output_cache_verified")
    if not required <= set(binding.get("checks", {})) or not all(
            binding["checks"][k] is True for k in required):
        raise ValueError("Technical qualification is incomplete.")
    if binding.get("source_files") != source_hashes:
        raise ValueError("Runtime sources changed after qualification.")
    if binding.get("packet_manifest_sha256") != sha(packet / "manifest.json"):
        raise ValueError("Wrong qualified packet.")
    if binding.get("model") != MODEL or binding.get("revision") != REVISION:
        raise ValueError("Wrong source model.")
    policy = binding.get("workload")
    if policy not in ("access_only", "full", "reduced") or (arm == "legacy" and scope != "full"):
        raise ValueError("Unknown workload or incomplete access replication.")
    if arm != "legacy":
        if policy == "access_only":
            raise ValueError("Long-budget workload has not been selected.")
        if policy == "full" and scope != "full":
            raise ValueError("Cannot silently reduce a frozen full workload.")
        if policy == "reduced" and (scope != "core" or label not in FALLBACK_LABELS):
            raise ValueError("Reduced panel differs from the declared fallback.")
    identity = binding["checkpoints"][label]
    if Path(identity["path"]).resolve() != Path(model).resolve():
        raise ValueError("Checkpoint path differs from the verified inventory.")
    for name, descriptor in identity["files"].items():
        path = Path(model) / name
        stat = path.stat()
        if not path.is_file() or stat.st_size != descriptor["bytes"]:
            raise ValueError("Checkpoint inventory changed.")
        if name.endswith(".safetensors"):
            # The controller hashes each large weight file once; workers bind
            # its immutable staged file identity instead of rehashing it eight times.
            if stat.st_mtime_ns != descriptor["mtime_ns"] or stat.st_ino != descriptor["inode"]:
                raise ValueError("Verified staged weight identity changed.")
        elif sha(path) != descriptor["sha256"]:
            raise ValueError("Checkpoint metadata bytes changed.")
    return binding, identity


def run(args):
    packet = json.loads((args.inputs / "manifest.json").read_text())
    for name, expected in packet["files"].items():
        if sha(args.inputs / name) != expected:
            raise ValueError("Semantic packet changed.")
    legacy = load_legacy(args.legacy_source)
    source_hashes = sources()
    binding, identity = load_binding(args.binding, args.inputs, args.model, args.label,
                                     args.arm, args.scope, source_hashes)
    all_rows = [json.loads(l) for l in (args.inputs / "tasks.jsonl").read_text().splitlines()]
    tasks = select_tasks(all_rows, args.arm, args.scope, args.shard, args.shards)
    if not tasks:
        raise ValueError("Empty inference shard.")
    import torch
    from transformers import AutoTokenizer
    from exposurelab.qwen_packing import load_text_model
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    helper_info = binding["kernel_helper"]
    policy_info = binding["kernel_policy"]
    if sha(helper_info["path"]) != helper_info["sha256"] or sha(policy_info["path"]) != policy_info["sha256"]:
        raise ValueError("Fixed numerical policy changed.")
    helper_spec = importlib.util.spec_from_file_location("_qualified_native_policy", helper_info["path"])
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    close = tokenizer.encode("</think>", add_special_tokens=False)
    if len(close) != 1:
        raise ValueError("Reasoning boundary must be one native special token.")
    model = load_text_model(str(args.model), dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    if not eos_ids or None in eos_ids:
        raise ValueError("Missing normal termination tokens.")
    metadata = {
        "model": MODEL, "revision": REVISION, "label": args.label,
        "arm": args.arm, "scope": args.scope, "shard": args.shard, "shards": args.shards,
        "binding_sha256": sha(args.binding), "source_files": source_hashes,
        "packet_sha256": sha(args.inputs / "manifest.json"),
        "checkpoint_identity": identity, "task_ids_sha256": digest([t["task_id"] for t in tasks]),
        "generation_config": model.generation_config.to_dict(),
        "runtime": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "tokenizers")},
        "device_name": torch.cuda.get_device_name(args.device), "thinking": args.arm == "thinking",
        "final_scoring_only": True, "prefix_probabilities_collected": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path, result_path = args.output / "metadata.json", args.output / "responses.jsonl"
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != metadata:
            raise ValueError("Resume identity differs.")
    elif result_path.exists():
        raise ValueError("Responses lack their metadata.")
    else:
        write_json(meta_path, metadata)
    records = [json.loads(l) for l in result_path.read_text().splitlines()] if result_path.exists() else []
    if [r["task_id"] for r in records] != [t["task_id"] for t in tasks[:len(records)]]:
        raise ValueError("Saved responses are not the exact assigned prefix.")
    done = {}
    for task, record in zip(tasks, records):
        dynamic, messages, missing = resolve_messages(task, done, legacy)
        if record["task_sha256"] != digest(task) or record["messages"] != messages:
            raise ValueError("Saved task or dependent prompt differs.")
        if not missing:
            rendered, ids = rendering(tokenizer, messages, task["thinking"])
            if (record["rendered_prompt"] != rendered or record["input_token_ids"] != ids
                    or record["raw_response"] != tokenizer.decode(
                        record["generated_token_ids"], skip_special_tokens=False)):
                raise ValueError("Saved token/text identity differs.")
        expected = missing or extract_and_score(
            dynamic, record["generated_token_ids"], tokenizer, eos_ids, close[0], legacy)
        if record["scoring"] != expected:
            raise ValueError("Saved final-response scoring differs.")
        if args.arm == "legacy":
            response = tokenizer.decode(record["generated_token_ids"], skip_special_tokens=True)
            case = {"target": task["target"], "cohort": task["cohort"], "aliases": task["aliases"]}
            if record["legacy_response"] != response or record["legacy_score"] != legacy.score(response, dynamic, case):
                raise ValueError("Historical scoring differs.")
        done[task["task_id"]] = record
    started = time.monotonic()
    with helper.installed_policy(policy_info["path"], policy_info["sha256"]) as guard:
        with result_path.open("a") as stream:
            for i, task in enumerate(tasks[len(records):], start=len(records)):
                task_start = time.monotonic()
                dynamic, messages, missing = resolve_messages(task, done, legacy)
                if missing:
                    rendered, ids, tokens, result = None, [], [], missing
                else:
                    rendered, ids = rendering(tokenizer, messages, task["thinking"])
                    write_json(args.output / "active-task.json", {
                        "task_id": task["task_id"], "task_sha256": digest(task),
                        "completed_before": i, "status": "generation_started",
                    })
                    try:
                        with torch.inference_mode():
                            inputs = torch.tensor([ids], device=args.device)
                            generated = model.generate(
                                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                do_sample=False, use_cache=True,
                                max_new_tokens=task["max_new_tokens"],
                                pad_token_id=tokenizer.eos_token_id,
                            )
                    except Exception as error:
                        with (args.output / "failed-attempts.jsonl").open("a") as failed:
                            failed.write(json.dumps({
                                "task_id": task["task_id"], "exception": type(error).__name__,
                                "message": str(error), "seconds": time.monotonic() - task_start,
                            }) + "\n")
                            failed.flush()
                            os.fsync(failed.fileno())
                        raise
                    tokens = generated[0, len(ids):].tolist()
                    result = extract_and_score(dynamic, tokens, tokenizer, eos_ids, close[0], legacy)
                    if result["status"] == "execution_incomplete":
                        raise RuntimeError("Generation ended without EOS or exhausting its cap.")
                record = {
                    "task_id": task["task_id"], "task_sha256": digest(task),
                    "unit_id": task["unit_id"], "variant": task["variant"],
                    "label": args.label, "arm": args.arm, "messages": messages,
                    "rendered_prompt": rendered, "input_token_ids": ids,
                    "generated_token_ids": tokens,
                    "raw_response": tokenizer.decode(tokens, skip_special_tokens=False),
                    "scoring": result, "seconds": time.monotonic() - task_start,
                }
                if args.arm == "legacy":
                    response = tokenizer.decode(tokens, skip_special_tokens=True)
                    case = {"target": task["target"], "cohort": task["cohort"], "aliases": task["aliases"]}
                    record.update(legacy_response=response, legacy_score=legacy.score(response, dynamic, case))
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                done[task["task_id"]] = record
                write_json(args.output / "progress.json", {
                    "completed": i + 1, "total": len(tasks),
                    "elapsed_seconds": time.monotonic() - started,
                    "statuses": dict(Counter(r["scoring"]["status"] for r in done.values())),
                })
        receipt = guard.receipt()
    write_json(args.output / "complete.json", {
        "status": "complete", "tasks": len(tasks),
        "metadata_sha256": sha(meta_path), "responses_sha256": sha(result_path),
        "kernel_guard_receipt": receipt,
        "statuses": dict(Counter(r["scoring"]["status"] for r in done.values())),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--label", choices=LABELS, required=True)
    parser.add_argument("--arm", choices=("legacy", "nonthinking_long", "thinking"), required=True)
    parser.add_argument("--scope", choices=("full", "core"), default="full")
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
