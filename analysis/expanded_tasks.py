"""Freeze the expanded follow-up's behavioral tasks without running inference."""
import argparse
from collections import Counter
import inspect
from pathlib import Path

from analysis.acquisition_followup import counting_items, format_tasks
from analysis.development_followup import probability_prompt
from analysis.revised_instrument import revised_tasks
from exposurelab.__main__ import load_design
from exposurelab.controls import frequency_controls, instruction_controls
from exposurelab.io import atomic_json, file_digest, read_jsonl, write_jsonl
from exposurelab.prompts import Task, unit_tasks
from exposurelab.relations import BY_KEY


def prepare(design_path, original_tasks, output):
    if output.exists():
        raise FileExistsError("Freeze tasks to a new directory.")
    design, units = load_design(design_path)
    if design.units != 3456 or len(BY_KEY) != 16:
        raise ValueError("Use the audited sixteen-relation follow-up source.")
    rows = []
    for unit in units:
        if unit.split != "test":
            continue
        # All fourteen original unit-level tasks, with their original IDs and
        # wordings on the retained anchors, plus two declared follow-up tasks.
        rows.extend(unit_tasks(unit, design.seed))
        question = BY_KEY[unit.relation].question.format(s=unit.subject)
        rows.append(Task(
            unit.unit_id + ":prospective-numeric", unit.unit_id, unit.split,
            "prospective_numeric", probability_prompt(question), {}, {}, None, None, 0).to_dict())
        rows.append(Task(
            unit.unit_id + ":answer-free-plain", unit.unit_id, unit.split,
            "answer_free_plain", question, {}, {}, None, unit.target, 0).to_dict())
    rows.extend(frequency_controls(20261025))
    rows.extend(instruction_controls(20261025))
    rows = revised_tasks(rows, "letter_only")
    if file_digest(original_tasks) != "a45b15b4924308b181d7143b5adc57121484b821b52e81c4a839c1b65f600504":
        raise ValueError("Original unit-level task bytes differ from their frozen manifest.")
    original = {r["task_id"]: r for r in read_jsonl(original_tasks)}
    preserved = 0
    for row in rows:
        if row["task_id"] in original:
            if row != original[row["task_id"]]:
                raise ValueError("An original anchor/control task was changed.")
            preserved += 1
    if preserved != 864 * 14 + 144:
        raise ValueError("Original anchor tasks and controls lack exact coverage.")
    for item in counting_items(20261029):
        for row in format_tasks(item):
            if row["variant"] not in ("option_code", "supplied_name_to_code"):
                continue
            task = Task(
                row["task_id"], row["item_id"], "control", "new_" + row["variant"],
                row["prompt"], row["options"],
                {key: float(key == row["correct_code"]) for key in row["options"]},
                row["correct_code"], row["reference"], 0).to_dict()
            task.update(control_counts=item["counts"], reference_supplied=row["reference_supplied"])
            rows.append(task)
    if len(rows) != 28560 or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected expanded task count or duplicate ID.")
    prompt_source = Path(inspect.getsourcefile(probability_prompt))
    prompt_source_hash = file_digest(prompt_source)
    write_jsonl(output / "tasks.jsonl", rows)
    atomic_json(output / "manifest.json", {
        "status": "frozen_tasks_no_inference",
        "design_manifest_sha256": file_digest(design_path / "manifest.json"),
        "tasks_sha256": file_digest(output / "tasks.jsonl"),
        "generator_sha256": file_digest(Path(__file__)),
        "original_tasks_sha256": file_digest(original_tasks),
        "original_tasks_preserved_verbatim": preserved,
        "selected_format": "letter_only",
        "units": 1728, "tasks": len(rows),
        "task_counts": dict(Counter(r["task"] for r in rows)),
        "numeric_prompt_function_source_sha256": prompt_source_hash,
        "scope": "Expanded follow-up unit-level behavior and independent controls. "
                 "Original 7B pairwise/readout/benchmark results retain their separate protocol.",
        "release_gate": "Inference requires the final protocol with completed pilot evidence.",
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--original-tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.design, a.original_tasks, a.output)


if __name__ == "__main__":
    main()
