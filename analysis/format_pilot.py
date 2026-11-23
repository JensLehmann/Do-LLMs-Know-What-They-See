"""Freeze a small response-format pilot without changing exposure questions.

Selection must use valid-label rates and the counting control, never H1/H2
effects. Original responses remain unchanged and keep their strict scores.
"""

import argparse
from pathlib import Path

from exposurelab.__main__ import load_design
from exposurelab.io import atomic_json, file_digest, read_jsonl, write_jsonl
from exposurelab.prompts import unit_tasks


ENDING = "Respond with exactly one option label."
INSTRUCTIONS = {
    "letter_only": (
        "Return only the single uppercase letter identifying your chosen option. "
        "Do not include the colon, option text, explanation, or punctuation."
    ),
    "one_character": (
        "Choose an option and output its letter only. "
        "Your entire response must contain exactly one uppercase character."
    ),
    "parenthesized_options": (
        "Respond with only the uppercase letter of your chosen option. "
        "Do not include parentheses, the option text, or an explanation."
    ),
}


def reformat(task, variant):
    if not task["options"] or not task["prompt"].endswith(ENDING):
        raise ValueError("Expected an original option-label task.")
    prompt = task["prompt"][:-len(ENDING)] + INSTRUCTIONS[variant]
    if variant == "parenthesized_options":
        for label, value in task["options"].items():
            old = f"\n{label}: {value}"
            if prompt.count(old) != 1:
                raise ValueError("Option rendering is ambiguous.")
            prompt = prompt.replace(old, f"\n({label}) {value}")
    return {
        **task, "task_id": task["task_id"] + ":format:" + variant,
        "prompt": prompt, "format_variant": variant,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh destination; format trials are frozen before evaluation.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("Only the separate pilot may be used for prompt repair.")
    # One fixed validation unit per relation; no response-based item selection.
    chosen = {}
    for unit in sorted(units, key=lambda u: u.unit_id):
        if unit.split == "validation":
            chosen.setdefault(unit.relation, unit)
    original = [r for r in read_jsonl(args.controls) if r["task"] == "frequency_control"]
    original += [task for unit in chosen.values() for task in unit_tasks(unit, design.seed)
                 if task["options"]]
    rows = [reformat(task, variant) for variant in INSTRUCTIONS for task in original]
    write_jsonl(args.output / "tasks.jsonl", rows)
    atomic_json(args.output / "manifest.json", {
        "status": "frozen_before_format_evaluation",
        "analysis_source_sha256": file_digest(Path(__file__)),
        "design_sha256": file_digest(args.design / "manifest.json"),
        "controls_sha256": file_digest(args.controls),
        "tasks_sha256": file_digest(args.output / "tasks.jsonl"),
        "tasks_per_variant": len(original), "variants": INSTRUCTIONS,
        "selected_unit_ids": [u.unit_id for u in chosen.values()],
        "selection_basis": "Strict label validity and counting-control correctness only.",
        "inference_limit": "Pilot-selected format requires validation on all pilot units/models.",
    })
    print(f"Froze {len(rows)} tasks across {len(INSTRUCTIONS)} response-format variants.")


if __name__ == "__main__":
    main()
