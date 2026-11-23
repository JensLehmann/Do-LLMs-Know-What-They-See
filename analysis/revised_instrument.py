"""Freeze a full-pilot instrument after the response-format diagnostic.

Choose the first prespecified format that passes formatting and counting checks,
without using answer acquisition, familiarity effects, or probe performance.
"""

import argparse
from pathlib import Path

from analysis.format_pilot import INSTRUCTIONS, reformat
from exposurelab.__main__ import load_design
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.prompts import unit_tasks


def choose_format(report):
    required = ("answer_choice", "exposure", "frequency_control", "prospective", "truth")
    for variant in INSTRUCTIONS:
        summary = report["variants"][variant]
        if any(key not in summary or summary[key].get("n", 0) <= 0 for key in required):
            raise ValueError("Incomplete response-format trial.")
        if (all(summary[key]["valid_label_mean"] >= .95 for key in required)
                and summary["frequency_control"]["correct_mean"] >= .90):
            return variant
    raise ValueError("No candidate passes the prespecified format/counting checks.")


def revised_tasks(tasks, variant):
    revised = []
    for task in tasks:
        if task["options"]:
            changed = reformat(task, variant)
            # Version identity lives in the task-file hash and instrument manifest.
            # Stable task IDs preserve matching to the same units/templates.
            changed["task_id"] = task["task_id"]
            revised.append(changed)
        else:
            revised.append(dict(task))
    return revised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--format-trial", type=Path, required=True)
    parser.add_argument("--format-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a new instrument directory; frozen prompts are not overwritten.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This instrument revision is restricted to the pilot.")
    trial = read_json(args.format_trial / "manifest.json")
    report = read_json(args.format_report)
    task_hash = file_digest(args.format_trial / "tasks.jsonl")
    if task_hash != trial["tasks_sha256"] or task_hash != report["task_sha256"]:
        raise SystemExit("Format trial and diagnostic report do not match.")
    if (trial["design_sha256"] != file_digest(args.design / "manifest.json") or
            trial["controls_sha256"] != file_digest(args.controls)):
        raise SystemExit("Format pilot used different units or controls.")
    variant = choose_format(report)
    original = [task for unit in units for task in unit_tasks(unit, design.seed)]
    original += list(read_jsonl(args.controls))
    tasks = revised_tasks(original, variant)
    write_jsonl(args.output / "tasks.jsonl", tasks)
    atomic_json(args.output / "manifest.json", {
        "status": "frozen_for_full_pilot_validation",
        "selected_format": variant, "tasks": len(tasks),
        "selection_rule": "First format in the frozen trial order passing all strict label rates "
                          ">=0.95 and counting accuracy >=0.90; no outcome-based maximization.",
        "format_trial_sha256": file_digest(args.format_trial / "manifest.json"),
        "format_report_sha256": file_digest(args.format_report),
        "design_sha256": file_digest(args.design / "manifest.json"),
        "controls_sha256": file_digest(args.controls),
        "tasks_sha256": file_digest(args.output / "tasks.jsonl"),
        "generator_sha256": file_digest(Path(__file__)),
        "format_generator_sha256": file_digest(Path(__file__).with_name("format_pilot.py")),
        "unchanged": ["unit IDs, task IDs, substantive questions, option meanings/order",
                      "instruction/free-answer/abstention controls", "strict response scoring"],
        "required_next": "Evaluate the original and every pilot checkpoint before finalizing prompts.",
    })
    print(f"Froze {len(tasks)} full-pilot tasks using {variant}.")


if __name__ == "__main__":
    main()
