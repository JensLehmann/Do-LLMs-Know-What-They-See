"""Factor question wording and name-only instructions; delay options until after recall."""
import argparse
from pathlib import Path

from analysis.acquisition_followup import CODE_INSTRUCTION
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl


def build(tasks_path, predictions, output):
    if output.exists():
        raise ValueError("Use a fresh task file directory.")
    original = {r["task_id"]: r for r in read_jsonl(tasks_path)}
    free = {r["item_id"]: r for r in original.values()
            if r["kind"] == "fact" and r["variant"] == "free_name"}
    qa = {r["item_id"]: r for r in original.values()
          if r["kind"] == "fact" and r["variant"] == "training_qa_question"}
    responses, hashes, identities = {}, {}, []
    for path in predictions:
        h = file_digest(path)
        if read_json(path.parent / "complete.json")["predictions_sha256"] != h:
            raise ValueError("First-stage predictions do not match their completion record.")
        metadata = read_json(path.parent / "metadata.json")
        if metadata["tasks_sha256"] != file_digest(tasks_path):
            raise ValueError("First-stage task definition differs.")
        identities.append(metadata["model"])
        hashes[str(path)] = h
        for row in read_jsonl(path):
            t = original[row["task_id"]]
            if t["kind"] == "fact" and t["variant"] == "free_name":
                if t["item_id"] in responses:
                    raise ValueError("Duplicate first-stage response.")
                responses[t["item_id"]] = row["response"]
    if set(responses) != set(free) or len({digest(x) for x in identities}) != 1:
        raise ValueError("First-stage coverage or model identity differs.")
    rows = []
    for uid, item in sorted(free.items()):
        for variant, prompt in (
            ("training_qa_plus_name", qa[uid]["prompt"] + "\n\nGive only the name of the answer."),
            ("heldout_qa_plain", item["question"]),
        ):
            rows.append({**item, "task_id": uid + ":" + variant, "variant": variant,
                         "prompt": prompt, "options_shown": False, "score_codes": False,
                         "two_stage": False})
        options = "\n".join(f"{key}: {value}" for key, value in item["options"].items())
        final = "Which option corresponds to your previous answer?\n\n" + options + \
                "\n\n" + CODE_INSTRUCTION
        rows.append({
            **item, "task_id": uid + ":free_before_options", "variant": "free_before_options",
            "prompt": final, "messages": [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": responses[uid]},
                {"role": "user", "content": final},
            ], "options_shown": True, "score_codes": True, "two_stage": False,
            "reference_supplied": False, "source_free_response": responses[uid],
            "source_free_response_sha256": digest(responses[uid]),
        })
    write_jsonl(output / "tasks.jsonl", rows)
    atomic_json(output / "manifest.json", {
        "status": "frozen_from_verified_model_responses",
        "first_stage_model": identities[0], "first_stage_prediction_hashes": hashes,
        "tasks_sha256": file_digest(output / "tasks.jsonl"), "tasks": len(rows),
        "scope": "Exploratory wording/instruction factorial and free-recall-before-options test.",
        "no_gold_answer_injected": True,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.tasks, a.predictions, a.output)


if __name__ == "__main__":
    main()
