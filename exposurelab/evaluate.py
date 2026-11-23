"""Evaluate independent tasks with raw option mass and unconstrained responses."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from .io import atomic_json, digest, file_digest, read_json, read_jsonl
from .metrics import expected_rating, normalize_answer, normalized_log_probs
from .runtime import check_confirmation_gate, load_model, prompt_tokens
from .provenance import environment_record, source_snapshot


SURFACE_POLICIES = {
    "bare": ("",),
    "single_space": (" ",),
    "bare_or_space": ("", " "),
}


def option_token_sequences(tokenizer, options, surface_policy="bare"):
    """Distinct, prefix-free code spellings for an explicit prefix-score policy."""
    if surface_policy not in SURFACE_POLICIES or not options:
        raise ValueError("A supported surface policy and nonempty options are required.")
    sequences, owners = {}, {}
    for label in options:
        if not isinstance(label, str) or not label or label != label.strip():
            raise ValueError("Option labels must be nonempty canonical strings without outer whitespace.")
        sequences[label] = []
        for before in SURFACE_POLICIES[surface_policy]:
            sequence = tuple(tokenizer.encode(before + label, add_special_tokens=False))
            if not sequence:
                raise ValueError("Option label tokenizes to an empty sequence.")
            if sequence in owners and owners[sequence] != label:
                raise ValueError("Different response labels have identical tokenizations.")
            if sequence not in sequences[label]:
                sequences[label].append(sequence)
                owners[sequence] = label
    all_sequences = sorted(owners)
    for left, right in zip(all_sequences, all_sequences[1:]):
        if right[:len(left)] == left:
            raise ValueError("Overlapping token prefixes cannot be summed as disjoint option events.")
    return sequences


def score_option_prefixes(model, tokenizer, prefix, options, device, surface_policy="bare"):
    """Sum disjoint code-prefix probabilities, retaining every scored spelling.

    This measures response prefixes, not the probability of a complete valid
    answer field. Generated-field validity is evaluated separately.
    """
    import torch
    sequences = option_token_sequences(tokenizer, options, surface_policy)
    token_scores = {}
    unique = [sequence for values in sequences.values() for sequence in values]
    with torch.inference_mode():
        if all(len(value) == 1 for value in unique):
            output = model(input_ids=torch.tensor([prefix], device=device), use_cache=False)
            logits = output.logits[0, -1].float().log_softmax(-1)
            token_scores = {tokens: logits[tokens[0]].item() for tokens in unique}
        else:
            for tokens in unique:
                joined = torch.tensor([prefix + list(tokens)], device=device)
                output = model(input_ids=joined, use_cache=False)
                positions = output.logits[0, len(prefix) - 1:len(prefix) + len(tokens) - 1]
                log_probs = positions.float().log_softmax(-1)
                targets = torch.tensor(tokens, device=device)[:, None]
                token_scores[tokens] = log_probs.gather(1, targets).sum().item()
    result, details = {}, {}
    for label, values in sequences.items():
        scores = [token_scores[tokens] for tokens in values]
        if any(not math.isfinite(value) for value in scores):
            raise ValueError("Nonfinite option-prefix log probability.")
        maximum = max(scores)
        result[label] = (scores[0] if len(scores) == 1 else
                         maximum + math.log(sum(math.exp(value - maximum) for value in scores)))
        details[label] = [
            {"token_ids": list(tokens), "log_probability": token_scores[tokens]} for tokens in values]
    return result, details


def option_log_probabilities(model, tokenizer, prefix: list[int], options: dict, device: str,
                             surface_policy="bare") -> dict:
    return score_option_prefixes(model, tokenizer, prefix, options, device, surface_policy)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-mode", choices=("chat", "completion"), default="chat")
    parser.add_argument("--option-surface-policy", choices=tuple(SURFACE_POLICIES), default="bare",
                        help="Code-prefix spellings to score; bare preserves the historical policy.")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    if args.shards <= 0 or not 0 <= args.shard < args.shards:
        raise SystemExit("Invalid shard selection.")
    tasks = list(read_jsonl(args.tasks))
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise SystemExit("Duplicate task IDs.")
    check_confirmation_gate(tasks, args.protocol)
    tasks = tasks[args.shard::args.shards]
    model, tokenizer, identity = load_model(args.model, args.revision, args.device)
    import torch
    provenance = {
        "schema": 1, "model": identity, "tasks_sha256": file_digest(args.tasks),
        "source_snapshot_sha256": source_snapshot()["sha256"], "environment": environment_record(),
        "prompt_mode": args.prompt_mode, "shards": args.shards, "shard": args.shard,
        "option_surface_policy": args.option_surface_policy,
        "torch": torch.__version__, "protocol_sha256": file_digest(args.protocol) if args.protocol else None,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metadata.json").exists():
        if read_json(args.output / "metadata.json") != provenance:
            raise SystemExit("Existing predictions have different provenance.")
    else:
        if (args.output / "predictions.jsonl").exists():
            raise SystemExit("Predictions exist without metadata; refusing to append.")
        atomic_json(args.output / "metadata.json", provenance)
    path = args.output / "predictions.jsonl"
    completed = list(read_jsonl(path)) if path.exists() else []
    if [row["task_id"] for row in completed] != [row["task_id"] for row in tasks[:len(completed)]]:
        raise SystemExit("Existing predictions do not form the expected task prefix.")
    with path.open("a") as target:
        for task in tasks[len(completed):]:
            prefix = prompt_tokens(tokenizer, task["prompt"], args.prompt_mode)
            log_probs, probabilities, mass, score = {}, {}, None, None
            spellings = {}
            if task["options"]:
                log_probs, spellings = score_option_prefixes(
                    model, tokenizer, prefix, task["options"], args.device, args.option_surface_policy)
                probabilities, mass = normalized_log_probs(log_probs)
                if task["option_values"]:
                    score = expected_rating(probabilities, task["option_values"])
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=torch.tensor([prefix], device=args.device),
                    attention_mask=torch.ones((1, len(prefix)), dtype=torch.long, device=args.device),
                    do_sample=False, max_new_tokens=8 if task["options"] else 48,
                    pad_token_id=tokenizer.eos_token_id,
                )
            response = tokenizer.decode(generated[0, len(prefix):], skip_special_tokens=True).strip()
            row = {
                "task_id": task["task_id"], "unit_id": task["unit_id"], "split": task["split"],
                "task": task["task"], "template": task["template"], "response": response,
                "option_log_probabilities": log_probs, "option_probabilities": probabilities,
                "option_prefix_spellings": spellings,
                "option_mass": mass, "expected_score": score,
                "valid_label": response in task["options"] if task["options"] else None,
                "reference": task["reference"],
                "correct": (response == task["correct"] if task["correct"] is not None else
                            normalize_answer(response) == normalize_answer(task["reference"])
                            if task["task"] in ("answer_free", "abstention") else None),
                "abstained": normalize_answer(response) == "i don't know"
                             if task["task"] == "abstention" else None,
            }
            for key in ("other_unit_id", "comparison", "entity_doses", "fact_doses", "run"):
                if key in task:
                    row[key] = task[key]
            target.write(json.dumps(row, allow_nan=False) + "\n")
            target.flush()
            os.fsync(target.fileno())
    atomic_json(args.output / "complete.json", {
        "status": "complete", "tasks": len(tasks), "predictions_sha256": file_digest(path),
        "metadata_sha256": digest(provenance),
    })
    print(f"Completed {len(tasks)} tasks on shard {args.shard}.")


if __name__ == "__main__":
    main()
