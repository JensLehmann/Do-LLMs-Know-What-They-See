"""Freeze pilot pair comparisons and exposure reports for alternative objects."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from analysis.revised_instrument import revised_tasks
from exposurelab.__main__ import load_design
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.pairs import comparison_tasks
from exposurelab.prompts import exposure_task
from exposurelab.provenance import source_snapshot


def alternatives(units, seed):
    for unit in units:
        for candidate in range(len(unit.objects)):
            if candidate == unit.answer:
                continue
            alternative = replace(unit, answer=candidate)
            for template in range(2):
                for wording in range(3):
                    row = exposure_task(alternative, template, wording, seed).to_dict()
                    row.update(
                        task_id=f"{unit.unit_id}:alternative:c{candidate}:t{template}:w{wording}",
                        task="counterfactual_exposure", candidate=candidate,
                        designated_candidate=unit.answer, wording=wording,
                    )
                    yield row


def panel(design, units, run, variant, frequency_controls):
    pairs = [row for split in ("train", "validation", "test")
             for row in comparison_tasks(design, units, run, split, degree=2)]
    rows = revised_tasks(pairs + list(alternatives(units, design.seed)), variant)
    # These are already in the revised format. They check this execution's
    # response competence and do not increase the number of independent controls.
    rows += [dict(row) for row in frequency_controls]
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate behavioral task identifiers.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--instrument", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh directory for frozen behavioral tasks.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("Behavioral instrument development is restricted to the pilot.")
    instrument = read_json(args.instrument / "manifest.json")
    if (instrument["design_sha256"] != file_digest(args.design / "manifest.json")
            or instrument["tasks_sha256"] != file_digest(args.instrument / "tasks.jsonl")):
        raise ValueError("Instrument does not match the intact pilot design.")
    controls = [row for row in read_jsonl(args.instrument / "tasks.jsonl")
                if row["task"] == "frequency_control"]
    if len(controls) != 48:
        raise ValueError("Expected the frozen 48 counting controls.")
    files = {}
    for run in range(design.runs):
        rows = panel(design, units, run, instrument["selected_format"], controls)
        path = args.output / f"run-{run:02d}.jsonl"
        write_jsonl(path, rows)
        files[path.name] = {
            "sha256": file_digest(path), "tasks": len(rows),
            "task_counts": dict(Counter(row["task"] for row in rows)),
            "comparison_counts": dict(Counter(
                row["comparison"] for row in rows if row["task"] == "pairwise")),
        }
    atomic_json(args.output / "manifest.json", {
        "status": "frozen_before_behavioral_evaluation",
        "design_sha256": file_digest(args.design / "manifest.json"),
        "instrument_sha256": file_digest(args.instrument / "manifest.json"),
        "scientific_source_sha256": source_snapshot()["sha256"],
        "generator_sha256": file_digest(Path(__file__)),
        "reformat_source_sha256": file_digest(Path(__file__).with_name("revised_instrument.py")),
        "format_source_sha256": file_digest(Path(__file__).with_name("format_pilot.py")),
        "selected_format": instrument["selected_format"], "files": files,
        "analysis_rules": [
            "Average reversed order and wording within an unordered comparison edge.",
            "Account for shared endpoint units and training runs in pair uncertainty.",
            "Equal-fact-dose entity preference is a cue preference, not an accuracy error.",
            "Retain explicit tie probability; do not silently score ties as invalid.",
            "Average alternative objects and prompts within unit before population inference.",
            "Join designated-object exposure reports from the same model's revised instrument.",
            "Keep zero-dose checks separate from the primary nonzero-dose contrast.",
            "These checks do not select the learning rate using H1 or H2 outcomes.",
        ],
    })
    print(f"Froze six run-specific behavioral panels in {args.output}.")


if __name__ == "__main__":
    main()
