"""Freeze separate development tasks, without eliciting familiarity judgments."""

import argparse
from collections import Counter
from pathlib import Path
import re

from analysis.acquisition_followup import counting_items, format_tasks
from exposurelab.__main__ import load_design
from exposurelab.controls import instruction_controls
from exposurelab.io import atomic_json, file_digest, write_jsonl
from exposurelab.prompts import question_tasks
from exposurelab.qa_rendering import QA_TEMPLATES
from exposurelab.relations import BY_KEY


def probability_prompt(question):
    return (
        "Without answering it, estimate the probability that you would give a correct "
        "free-response answer to this question:\n\n" + question +
        "\n\nThe answer would be requested as the name only. "
        "Return only a number from 0 to 100, where 0 means no chance of a correct "
        "answer and 100 means certain to answer correctly."
    )


def parse_probability(response):
    """Closed numeric grammar; no clipping, extraction from prose, or imputation."""
    match = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*", response)
    if not match or not 0 <= float(match[1]) <= 100:
        return None
    return float(match[1]) / 100


def prepare(design_path, output):
    if output.exists():
        raise FileExistsError("Development tasks must be frozen to a new directory.")
    design, units = load_design(design_path)
    if design.name != "followup32-development" or len(units) != 384:
        raise ValueError("This pilot must use the separate 384 development facts.")
    tasks = []
    for unit in units:
        mcq = question_tasks(unit, design.seed)[0]
        item = {
            "item_id": unit.unit_id, "kind": "fact", "cohort": "separate_development",
            "question": BY_KEY[unit.relation].question.format(s=unit.subject),
            "options": mcq.options, "reference": unit.target, "correct_code": mcq.correct,
            "candidates": list(unit.objects), "split": unit.split,
            "relation": unit.relation, "base_cell": unit.base_cell, "subject": unit.subject,
        }
        standard = {t["variant"]: t for t in format_tasks(item)}
        tasks.extend(standard[v] for v in ("free_name", "option_code"))
        base = standard["free_name"]
        training_question = QA_TEMPLATES[unit.relation][0].split("\n")[0].split(": ", 1)[1]
        for variant, prompt in (
            ("heldout_qa_plain", item["question"]),
            ("training_qa_question", training_question.format(s=unit.subject)),
            ("training_qa_plus_name", training_question.format(s=unit.subject) +
             "\n\nGive only the name of the answer."),
        ):
            tasks.append({**base, "task_id": item["item_id"] + ":" + variant,
                          "variant": variant, "prompt": prompt, "options_shown": False})
        tasks.append({
            **base, "task_id": item["item_id"] + ":prospective_numeric",
            "variant": "prospective_numeric", "kind": "probability",
            "prompt": probability_prompt(item["question"]),
            "reference": None, "options_shown": False,
        })
    for item in counting_items(20261029):
        tasks.extend(t for t in format_tasks(item)
                     if t["variant"] in ("option_code", "supplied_name_to_code"))
    for row in instruction_controls(20261025):
        tasks.append({
            "task_id": row["task_id"] + ":retention", "item_id": row["unit_id"],
            "kind": "instruction", "cohort": "original96", "variant": "retention",
            "prompt": row["prompt"], "reference": row["reference"], "candidates": [],
            "options": {}, "split": "original_control", "prompt_mode": "chat",
            "two_stage": False, "score_codes": False, "reference_supplied": False,
        })
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate development task.")
    write_jsonl(output / "tasks.jsonl", tasks)
    atomic_json(output / "manifest.json", {
        "status": "frozen_before_development_evaluation",
        "tasks": len(tasks), "tasks_sha256": file_digest(output / "tasks.jsonl"),
        "design_manifest_sha256": file_digest(design_path / "manifest.json"),
        "variants": dict(Counter(t["variant"] for t in tasks)),
        "selection": {
            "familiarity_evaluated": False,
            "retention": "At least 90% strict counting and supplied-name mapping on each 384-item set.",
            "numeric_interface": "At least 98% syntactically valid numeric probabilities.",
            "acquisition": "Positive F16-minus-F0 heldout free-answer content contrast, "
                           "with uncertainty reported; no significance requirement.",
            "purpose": "Development qualification, not a guarantee of full-length retention.",
        },
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.design, a.output)


if __name__ == "__main__":
    main()
