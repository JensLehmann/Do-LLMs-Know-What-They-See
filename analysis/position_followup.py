"""Freeze the planned pilot position/mapping diagnostics from verified responses."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from analysis.acquisition_followup import CODE_INSTRUCTION
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, stable_seed, write_jsonl


VARIANTS = (
    "instruction_first_free", "options_first_code",
    "supplied_fact_name_to_code", "own_plain_before_options",
)
NAME_INSTRUCTION = "Give only the name of the answer."


def stable_model_identity(identity):
    if identity.get("experiment_provenance_sha256"):
        return {"experiment_provenance_sha256": identity["experiment_provenance_sha256"]}
    if identity.get("model") and identity.get("revision"):
        return {"model": identity["model"], "revision": identity["revision"]}
    raise ValueError("Model identity is incomplete.")


def variants(free, plain, choice, previous_response):
    """Change only the specified order or explicitly supplied answer."""
    uid, question = free["item_id"], free["question"]
    options = "\n".join(f"{key}: {value}" for key, value in choice["options"].items())
    if (free["prompt"] != question + "\n\n" + NAME_INSTRUCTION
            or plain["prompt"] != question
            or choice["prompt"] != question + "\n\n" + options + "\n\n" + CODE_INSTRUCTION
            or choice["options"][choice["correct_code"]] != free["reference"]
            or set(choice["options"].values()) != set(free["candidates"])):
        raise ValueError("Source prompts/options differ from the frozen pilot definitions.")
    specs = (
        ("instruction_first_free", NAME_INSTRUCTION + "\n\n" + question, False, False),
        ("options_first_code", options + "\n\n" + CODE_INSTRUCTION + "\n\n" + question, True, False),
        ("supplied_fact_name_to_code", "The answer is " + free["reference"] +
         ". Which option label corresponds to that name?\n\n" + options +
         "\n\n" + CODE_INSTRUCTION, True, True),
        ("own_plain_before_options", "Which option corresponds to your previous answer?\n\n" +
         options + "\n\n" + CODE_INSTRUCTION, True, False),
    )
    output = []
    for variant, prompt, codes, supplied in specs:
        row = {
            **free, "task_id": uid + ":" + variant, "variant": variant,
            "prompt": prompt, "prompt_mode": "chat", "two_stage": False,
            "score_codes": codes, "options_shown": codes, "reference_supplied": supplied,
        }
        if variant == "own_plain_before_options":
            row.update(
                messages=[
                    {"role": "user", "content": plain["prompt"]},
                    {"role": "assistant", "content": previous_response},
                    {"role": "user", "content": prompt},
                ],
                source_plain_task_id=plain["task_id"],
                source_plain_response=previous_response,
                source_plain_response_sha256=digest(previous_response),
            )
        output.append(row)
    return output


def balanced_order(rows, seed=20261030):
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    if set(groups) != set(VARIANTS):
        raise ValueError("Missing planned diagnostic variant.")
    shards = [[] for _ in range(4)]
    for variant, group in sorted(groups.items()):
        group.sort(key=lambda x: x["task_id"])
        random.Random(stable_seed(seed, "position-diagnostic-order", variant)).shuffle(group)
        if len(group) % 4:
            raise ValueError("Diagnostic cohort must balance across four shards.")
        for index, row in enumerate(group):
            shards[index % 4].append(row)
    return [row for group in zip(*shards, strict=True) for row in group]


def build(tasks_path, model_root, output):
    if output.exists():
        raise FileExistsError("Freeze diagnostics in a fresh directory.")
    source = list(read_jsonl(tasks_path))
    tasks = {r["task_id"]: r for r in source}
    if len(tasks) != len(source) or len(source) != 3168:
        raise ValueError("Expected the complete qualified pilot panel.")
    predictions, identities, bindings, shards = {}, [], [], set()
    for folder in sorted(model_root.glob("shard-*")):
        metadata = read_json(folder / "metadata.json")
        complete = read_json(folder / "complete.json")
        if (complete["status"] != "complete"
                or metadata["tasks_sha256"] != file_digest(tasks_path)
                or complete["metadata_sha256"] != file_digest(folder / "metadata.json")
                or complete["predictions_sha256"] != file_digest(folder / "predictions.jsonl")
                or metadata["shards"] != 4 or metadata["shard"] not in range(4)
                or metadata["shard"] in shards):
            raise ValueError("Pilot input/output provenance differs.")
        shards.add(metadata["shard"])
        rows = list(read_jsonl(folder / "predictions.jsonl"))
        if ([r["task_id"] for r in rows] != list(tasks)[metadata["shard"]::4]
                or complete["tasks"] != len(rows)):
            raise ValueError("Pilot shard lacks exact ordered coverage.")
        for row in rows:
            if row["task_id"] in predictions:
                raise ValueError("Duplicate pilot prediction.")
            predictions[row["task_id"]] = row
        identities.append(stable_model_identity(metadata["model"]))
        bindings.append({
            "path": str(folder), "metadata_sha256": complete["metadata_sha256"],
            "predictions_sha256": complete["predictions_sha256"],
        })
    if shards != set(range(4)) or set(predictions) != set(tasks) or len({digest(x) for x in identities}) != 1:
        raise ValueError("Incomplete pilot model or mixed identities.")
    free = {r["item_id"]: r for r in source if r["kind"] == "fact" and r["variant"] == "free_name"}
    if len(free) != 384:
        raise ValueError("Expected all 384 development facts; no response-based selection.")
    output_rows = []
    for uid, row in sorted(free.items()):
        plain, choice = tasks[uid + ":heldout_qa_plain"], tasks[uid + ":option_code"]
        output_rows.extend(variants(row, plain, choice, predictions[plain["task_id"]]["response"]))
    output_rows = balanced_order(output_rows)
    if len(output_rows) != 1536 or len({r["task_id"] for r in output_rows}) != 1536:
        raise ValueError("Diagnostic coverage differs.")
    write_jsonl(output / "tasks.jsonl", output_rows)
    atomic_json(output / "manifest.json", {
        "status": "frozen_before_diagnostic_inference",
        "source_tasks_sha256": file_digest(tasks_path), "first_stage_model": identities[0],
        "first_stage_bindings": bindings, "tasks_sha256": file_digest(output / "tasks.jsonl"),
        "tasks": len(output_rows), "units": len(free),
        "variant_counts": dict(Counter(r["variant"] for r in output_rows)),
        "four_shard_counts": [dict(Counter(r["variant"] for r in output_rows[s::4])) for s in range(4)],
        "generator_sha256": file_digest(Path(__file__)),
        "selection": "Complete development cohort; no selection by correctness or exposure effect.",
        "scope": "Exploratory position/mapping diagnostics; no change to the main training or analysis.",
        "gold_answer_supplied_only_in": "supplied_fact_name_to_code",
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.tasks, a.model_root, a.output)


if __name__ == "__main__":
    main()
