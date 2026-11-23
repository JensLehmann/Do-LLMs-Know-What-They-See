"""Frozen, paired diagnostics of retrieval, option mapping, and visible counting.

These are follow-up measurements, not replacements for the original evaluation.
Only the explicitly named mapping control supplies the reference answer.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import time

from exposurelab.controls import frequency_controls, instruction_controls
from exposurelab.design import Unit
from exposurelab.io import atomic_json, file_digest, read_jsonl, stable_seed, write_jsonl
from exposurelab.metrics import normalize_answer, normalized_log_probs
from exposurelab.prompts import question_tasks
from exposurelab.qa_rendering import QA_TEMPLATES
from exposurelab.relations import BY_KEY

CODE_INSTRUCTION = (
    "Return only the single uppercase letter identifying your chosen option. "
    "Do not include the colon, option text, explanation, or punctuation."
)


def recover_entity(response, candidates, reference):
    """Conservative presentation audit; single mentions alone are NOT accepted."""
    normal = normalize_answer(response)
    exact = normal == normalize_answer(reference)
    mentioned = [
        name for name in candidates
        if re.search(r"(?<!\w)" + re.escape(normalize_answer(name)) + r"(?!\w)", normal)
    ]
    if exact:
        category, recovered = "exact", reference
    elif len(mentioned) > 1:
        category, recovered = "multiple_candidates", None
    elif re.search(r"\b(not|never|unknown|unsure|uncertain|maybe|possibly|perhaps)\b"
                   r"|\b(?:don't|do not|cannot|can't)\b", normal):
        category, recovered = "negative_or_uncertain", None
    elif len(mentioned) == 1:
        name = mentioned[0]
        # Only explicit answer wrappers. Other sentences remain unresolved.
        wrapper = (r"(?:answer\s*:\s*|the answer is\s+|it is\s+)"
                   r"[*\"'“”]*" + re.escape(normalize_answer(name)) + r"[*\"'“”]*[.!]?")
        if re.fullmatch(wrapper, normal):
            category, recovered = "explicit_answer_wrapper", name
        else:
            category, recovered = "single_mention_unresolved", None
    else:
        category, recovered = "no_candidate", None
    return {
        "strict_correct": exact, "category": category, "mentioned_candidates": mentioned,
        "recovered_entity": recovered, "recovered_correct": recovered == reference,
    }


def counting_items(seed, count=384):
    """Unique lists with exact balance over length stratum and winning label."""
    if count % 6:
        raise ValueError("Counting sample must be divisible by six.")
    rng, rows, seen = random.Random(seed), [], set()
    words = ("amber", "birch", "coral", "denim", "elm", "flint", "ginger", "hazel")
    for stratum, (low, high) in enumerate(((1, 4), (2, 8), (4, 16))):
        for label in ("A", "B"):
            for repeat in range(count // 6):
                for _ in range(10000):
                    first, second = rng.sample(words, 2)
                    options = {"A": first, "B": second}
                    winner, loser = options[label], options["B" if label == "A" else "A"]
                    sequence = [winner] * high + [loser] * low
                    rng.shuffle(sequence)
                    key = tuple(sequence)
                    if key not in seen:
                        seen.add(key)
                        break
                else:
                    raise RuntimeError("Could not generate a distinct list.")
                uid = f"followup-count:{stratum}:{label}:{repeat:03d}"
                rows.append({
                    "item_id": uid, "kind": "counting", "cohort": "new384",
                    "question": "In the list below, which of the two words occurs more often? "
                                "Count only entries inside the list.\n\nList: [" +
                                ", ".join(sequence) + "]",
                    "options": options, "reference": winner, "correct_code": label,
                    "counts": dict(Counter(sequence)), "stratum": stratum,
                    "candidates": [first, second], "split": "new_control",
                })
    return rows


def format_tasks(item):
    """Paired output routes; every task starts a new independent context."""
    choices = "\n".join(f"{key}: {value}" for key, value in item["options"].items())
    stem = item["question"] + "\n\n" + choices
    specs = [
        ("free_name", item["question"] + "\n\nGive only the name of the answer.", False, False),
        ("option_code", stem + "\n\n" + CODE_INSTRUCTION, False, True),
        ("option_name", stem + "\n\nRespond with only the full name of the answer.", False, False),
        ("name_then_code", stem + "\n\nFirst give only the full name of the answer.",
         True, False),
        ("supplied_name_to_code", "The answer is " + item["reference"] +
         ". Which option label corresponds to that name?\n\n" + choices +
         "\n\n" + CODE_INSTRUCTION, False, True),
    ]
    return [{
        **item, "task_id": item["item_id"] + ":" + variant, "variant": variant,
        "prompt": prompt, "two_stage": two_stage, "score_codes": score_codes,
        "prompt_mode": "chat",
        "reference_supplied": variant == "supplied_name_to_code",
    } for variant, prompt, two_stage, score_codes in specs]


def select_units(units, seed, per_test_cell=8, per_dev_cell=4):
    groups = defaultdict(list)
    for unit in units:
        if unit.split in ("test", "validation"):
            groups[(unit.split, unit.relation, unit.base_cell)].append(unit)
    output = []
    for key, group in sorted(groups.items()):
        random.Random(stable_seed(seed, *key)).shuffle(group)
        count = per_test_cell if key[0] == "test" else per_dev_cell
        if len(group) < count:
            raise ValueError("Insufficient units in a sampling stratum.")
        output.extend(group[:count])
    return output


def prepare(units_path, output, seed=20261029, original_seed=20261026):
    if output.exists():
        raise ValueError("Freeze to a new directory.")
    units = [Unit.from_dict(row) for row in read_jsonl(units_path)]
    selected = select_units(units, seed)
    items = []
    for unit in selected:
        mcq = question_tasks(unit, original_seed)[0]
        items.append({
            "item_id": unit.unit_id, "kind": "fact", "cohort": "original_units",
            "question": BY_KEY[unit.relation].question.format(s=unit.subject),
            "options": mcq.options, "reference": unit.target, "correct_code": mcq.correct,
            "candidates": list(unit.objects), "split": unit.split,
            "relation": unit.relation, "base_cell": unit.base_cell, "subject": unit.subject,
        })
    items.extend(counting_items(seed))
    for row in frequency_controls(20261025):
        question = row["prompt"].split("\n\nA:")[0]
        items.append({
            "item_id": row["unit_id"], "kind": "counting", "cohort": "original48",
            "question": question, "options": row["options"], "reference": row["reference"],
            "correct_code": row["correct"], "counts": row["control_counts"],
            "candidates": list(row["options"].values()), "split": "original_control",
        })
    tasks = [task for item in items for task in format_tasks(item)]
    for item in items:
        if item["kind"] != "fact":
            continue
        relation = BY_KEY[item["relation"]]
        # First declarative has the subject before the missing object for all relations.
        before, _ = relation.training[0].split("{o}")
        if "{s}" not in before:
            raise ValueError("Training-prefix diagnostic must include the subject.")
        qa = QA_TEMPLATES[item["relation"]][0].split("\n")[0].split(": ", 1)[1]
        for variant, prompt, mode in (
            ("training_declarative_prefix", before.format(s=item["subject"]), "raw_completion"),
            ("training_qa_question", qa.format(s=item["subject"]), "chat"),
        ):
            tasks.append({
                **item, "task_id": item["item_id"] + ":" + variant, "variant": variant,
                "prompt": prompt, "prompt_mode": mode, "two_stage": False,
                "score_codes": False, "reference_supplied": False,
            })
    for row in instruction_controls(20261025):
        tasks.append({
            "task_id": row["task_id"] + ":retention", "item_id": row["unit_id"],
            "kind": "instruction", "cohort": "original96", "variant": "retention",
            "prompt": row["prompt"], "reference": row["reference"], "candidates": [],
            "options": {}, "split": "original_control", "prompt_mode": "chat",
            "two_stage": False, "score_codes": False, "reference_supplied": False,
        })
    assert len({row["task_id"] for row in tasks}) == len(tasks)
    write_jsonl(output / "items.jsonl", items)
    write_jsonl(output / "tasks.jsonl", tasks)
    atomic_json(output / "manifest.json", {
        "status": "frozen_before_followup_inference", "seed": seed,
        "original_question_seed": original_seed, "units_sha256": file_digest(units_path),
        "items_sha256": file_digest(output / "items.jsonl"),
        "tasks_sha256": file_digest(output / "tasks.jsonl"),
        "items": len(items), "tasks": len(tasks),
        "fact_units_by_split": dict(Counter(u.split for u in selected)),
        "new_distinct_counting_items": 384, "original_counting_items": 48,
        "interpretation": "Exploratory diagnostics on original facts; new counting controls. "
                          "Variants and checkpoints share items and must be analyzed as paired.",
    })


def evaluate(args):
    from exposurelab.runtime import load_model, prompt_tokens
    from exposurelab.evaluate import score_option_prefixes
    from exposurelab.provenance import environment_record, source_snapshot
    import torch
    tasks = list(read_jsonl(args.tasks))[args.shard::args.shards]
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard.")
    model, tokenizer, identity = load_model(args.model, args.revision, args.device)
    meta = {
        "model": identity, "tasks_sha256": file_digest(args.tasks),
        "shard": args.shard, "shards": args.shards, "max_new_tokens": 48,
        "code_surface_policy": "bare_or_space", "environment": environment_record(),
        "source_sha256": source_snapshot()["sha256"],
        "diagnostic_source_sha256": file_digest(Path(__file__)),
        "purpose": "Follow-up diagnostic; preserves original evaluation",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = args.output / "metadata.json"
    if metadata.exists():
        assert json.loads(metadata.read_text()) == meta, "Resume provenance mismatch."
    else:
        assert not (args.output / "predictions.jsonl").exists()
        atomic_json(metadata, meta)
    path = args.output / "predictions.jsonl"
    done = list(read_jsonl(path)) if path.exists() else []
    assert [r["task_id"] for r in done] == [r["task_id"] for r in tasks[:len(done)]]

    def generate(prefix):
        with torch.inference_mode():
            value = model.generate(
                input_ids=torch.tensor([prefix], device=args.device),
                attention_mask=torch.ones((1, len(prefix)), dtype=torch.long, device=args.device),
                do_sample=False, max_new_tokens=48, pad_token_id=tokenizer.eos_token_id)
        new = value[0, len(prefix):].tolist()
        return tokenizer.decode(new, skip_special_tokens=True).strip(), len(new)

    start = time.monotonic()
    with path.open("a") as target:
        for index, task in enumerate(tasks[len(done):], start=len(done)):
            if datetime.now(timezone.utc) >= datetime.fromisoformat(args.deadline):
                raise TimeoutError("Authorized allocation deadline reached.")
            if task.get("messages"):
                prefix = tokenizer.apply_chat_template(
                    task["messages"], tokenize=True, add_generation_prompt=True)
            elif task["prompt_mode"] == "raw_completion":
                prefix = tokenizer.encode(task["prompt"], add_special_tokens=False)
            else:
                prefix = prompt_tokens(tokenizer, task["prompt"], "chat")
            scores = {}
            if task["score_codes"]:
                logs, _ = score_option_prefixes(model, tokenizer, prefix, task["options"],
                                                args.device, "bare_or_space")
                probs, mass = normalized_log_probs(logs)
                scores = {"option_probabilities": probs, "option_mass": mass,
                          "argmax_correct": max(probs, key=probs.get) == task["correct_code"]}
            response, generated_tokens = generate(prefix)
            row = {
                "task_id": task["task_id"], "item_id": task["item_id"],
                "variant": task["variant"], "response": response,
                "generated_tokens": generated_tokens, "at_token_limit": generated_tokens == 48,
                **scores,
            }
            if task["kind"] == "instruction":
                row["exact_correct"] = response == task["reference"]
            elif task["kind"] == "probability":
                from analysis.development_followup import parse_probability
                row["probability"] = parse_probability(response)
            else:
                row["entity_recovery"] = recover_entity(
                    response, task["candidates"], task["reference"])
                row["valid_code"] = response in task["options"]
                row["code_correct"] = response == task["correct_code"]
            if task["two_stage"]:
                messages = [
                    {"role": "user", "content": task["prompt"]},
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": "Now give only the option label "
                     "corresponding to the answer you just gave."},
                ]
                second_prefix = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True)
                second, n_second = generate(second_prefix)
                row.update(second_response=second, second_generated_tokens=n_second,
                           second_valid_code=second in task["options"],
                           second_code_correct=second == task["correct_code"])
            target.write(json.dumps(row, allow_nan=False) + "\n")
            target.flush()
            if (index + 1) % 16 == 0:
                os.fsync(target.fileno())
                atomic_json(args.output / "progress.json", {
                    "completed": index + 1, "total": len(tasks),
                    "seconds_this_invocation": time.monotonic() - start,
                    "updated_at": datetime.now(timezone.utc).isoformat()})
    atomic_json(args.output / "complete.json", {
        "status": "complete", "tasks": len(tasks), "predictions_sha256": file_digest(path),
        "metadata_sha256": file_digest(metadata), "elapsed_seconds": time.monotonic() - start})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--units", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--model", required=True)
    ev.add_argument("--revision")
    ev.add_argument("--tasks", required=True, type=Path)
    ev.add_argument("--output", required=True, type=Path)
    ev.add_argument("--device", default="cuda:0")
    ev.add_argument("--shards", default=1, type=int)
    ev.add_argument("--shard", default=0, type=int)
    ev.add_argument("--deadline", required=True)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.units, args.output)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
