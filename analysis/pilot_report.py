"""Verify completed pilot artifacts and report instrument/acquisition diagnostics.

This is a pilot diagnostic, not a confirmatory analysis or a go decision.
It preserves exact-response scoring. Leading-label and likelihood choices are
separate diagnostics and never convert an invalid response into a valid one.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import statistics

from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl
from exposurelab.ledger import ExposureLedger


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def verify_predictions(folder, tasks, expected_identity):
    complete_path = folder / "complete.json"
    if not complete_path.exists():
        return None
    complete = read_json(complete_path)
    task_hash = file_digest(tasks)
    if complete["status"] != "complete" or complete["tasks_sha256"] != task_hash:
        raise ValueError("Evaluation task provenance differs.")
    expected = list(read_jsonl(tasks))
    rows = []
    shard_hashes = complete["shard_predictions_sha256"]
    if sorted(map(int, shard_hashes)) != list(range(len(shard_hashes))):
        raise ValueError("Noncontiguous evaluation shards.")
    for index, expected_hash in sorted(shard_hashes.items()):
        shard = folder / f"shard-{int(index):02d}"
        metadata = read_json(shard / "metadata.json")
        finished = read_json(shard / "complete.json")
        observed_hash = file_digest(shard / "predictions.jsonl")
        if observed_hash != expected_hash or observed_hash != finished["predictions_sha256"]:
            raise ValueError("Evaluation predictions changed after completion.")
        if finished["status"] != "complete" or finished["metadata_sha256"] != digest(metadata):
            raise ValueError("Evaluation metadata changed after completion.")
        if (metadata["model"] != expected_identity or metadata["tasks_sha256"] != task_hash
                or metadata["shard"] != int(index) or metadata["shards"] != len(shard_hashes)):
            raise ValueError("Evaluation checkpoint, tasks, or shard differs.")
        observations = list(read_jsonl(shard / "predictions.jsonl"))
        intended = expected[int(index)::len(shard_hashes)]
        if [r["task_id"] for r in observations] != [r["task_id"] for r in intended]:
            raise ValueError("Evaluation did not cover the expected task shard.")
        for row, task in zip(observations, intended, strict=True):
            for key in ("unit_id", "task", "split", "template", "reference"):
                if row[key] != task[key]:
                    raise ValueError(f"Evaluation row metadata mismatch: {key}")
        rows.extend(observations)
    if len(rows) != complete["tasks"] or len({r["task_id"] for r in rows}) != len(expected):
        raise ValueError("Evaluation has duplicate or missing tasks.")
    return rows


def task_summary(rows, tasks_by_id):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    summaries = {}
    for name, values in sorted(groups.items()):
        summary = {"n": len(values)}
        for field in ("correct", "valid_label", "abstained", "option_mass", "expected_score"):
            available = [r[field] for r in values if r[field] is not None]
            if available:
                summary[field + "_mean"] = mean(available)
        scored, labels, likelihood_correct = [], [], []
        for row in values:
            task = tasks_by_id[row["task_id"]]
            if not task["options"]:
                continue
            match = re.fullmatch(r"([A-Z])(?::[ \t]+.*)?", row["response"], flags=re.DOTALL)
            label = match[1] if match and match[1] in task["options"] else None
            labels.append(label is not None)
            if task["correct"] is not None:
                scored.append(label == task["correct"])
                probabilities = row["option_probabilities"]
                if set(probabilities) != set(task["options"]):
                    raise ValueError("Missing label probabilities.")
                best = max(probabilities.values())
                tied = [key for key, p in probabilities.items() if p == best]
                likelihood_correct.append(
                    1 / len(tied) if task["correct"] in tied else 0
                )
        if labels:
            summary["diagnostic_leading_label_parseable"] = mean(labels)
        if scored:
            summary["diagnostic_leading_label_accuracy"] = mean(scored)
            summary["diagnostic_label_likelihood_accuracy_ties_fractional"] = mean(likelihood_correct)
        summaries[name] = summary
    return summaries


def acquisition_cells(rows, design, units, run):
    """One answer per unit; never treat six familiarity prompts as six units."""
    by_id = {u.unit_id: u for u in units}
    answers = [r for r in rows if r["task"] == "answer_choice"]
    if len(answers) != len(units) or {r["unit_id"] for r in answers} != set(by_id):
        raise ValueError("Need exactly one four-way answer per pilot unit.")
    cells = defaultdict(list)
    for row in answers:
        cells[assigned_cell(design, by_id[row["unit_id"]], run)].append(bool(row["correct"]))
    if set(cells) != set(design.cells):
        raise ValueError("Missing exposure cell.")
    accuracies = {cell: mean(values) for cell, values in cells.items()}
    high_minus_zero = mean(accuracies[m, design.fact_doses[-1]] -
                           accuracies[m, 0] for m in design.entity_doses)
    return {
        "cells": {f"M{m}_F{f}": {"n": len(cells[m, f]), "accuracy": accuracies[m, f]}
                  for m, f in design.cells},
        "high_minus_zero_accuracy": high_minus_zero,
        "point_estimate_reaches_0.15": high_minus_zero >= .15,
        "uncertainty_status": "pending clustered run/unit analysis",
    }


def verify_exposure(root, name):
    training = root / "training" / name
    final = read_json(training / "final-model/experiment-provenance.json")
    if final["status"] != "complete":
        raise ValueError("Incomplete trained model.")
    config = final["training_config"]
    run = 0 if name == "background" else int(name[-2:])
    prepared = read_json(root / "aligned" / f"run-{run:02d}" / "manifest.json")
    if digest(prepared) != config["prepared_manifest_sha256"]:
        raise ValueError("Training used a different prepared manifest.")
    latest = read_json(training / "latest.json")
    checkpoint = Path(latest["checkpoint"])
    state = read_json(checkpoint / "ledger.json")
    checkpoint_metadata = read_json(checkpoint / "metadata.json")
    if (latest["status"] != "complete" or checkpoint_metadata["status"] != "complete"
            or checkpoint_metadata["training_config"] != config
            or digest(state) != final["ledger_sha256"]):
        raise ValueError("Final model and completed checkpoint do not share one exposure ledger.")
    ledger = ExposureLedger.from_state(state, prepared["packs_sha256"])
    expected = ({"entities": {}, "pairs": {}, "facts": {}, "passages": 0}
                if name == "background" else prepared["expected_counts"])
    ledger.assert_complete(expected)
    if (ledger.next_pack != config["total_packs"] or
            ledger.next_update * config["global_batch_packs"] != config["total_packs"]):
        raise ValueError("Incomplete optimizer/data cursor.")
    identity = {"path": str((training / "final-model").resolve()),
                "experiment_provenance_sha256": digest(final)}
    return identity, {"status": "passed", "committed_passages": len(ledger.passage_ids),
                      "updates": ledger.next_update, "learning_rate": config["learning_rate"]}


def build_report(root, design_path, tasks=None, evaluations=None):
    design, units = load_design(design_path)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise ValueError("This diagnostic is restricted to the separate pilot.")
    pilot = read_json(root / "pilot-run.json")
    if pilot["design_sha256"] != file_digest(design_path / "manifest.json"):
        raise ValueError("Pilot design provenance differs.")
    tasks = tasks or root / "pilot-tasks.jsonl"
    evaluations = evaluations or root / "evaluations"
    task_map = {r["task_id"]: r for r in read_jsonl(tasks)}
    pins = read_json(root / "sources/pins.json")["model"]
    models, pending = {}, []
    for name in ["original", *[f"run-{i:02d}" for i in range(6)], "background"]:
        folder = evaluations / name
        if not (folder / "complete.json").exists():
            pending.append(name)
            continue
        exposure = None
        if name == "original":
            identity = {"model": pins["repository"], "revision": pins["revision"]}
        else:
            identity, exposure = verify_exposure(root, name)
        rows = verify_predictions(folder, tasks, identity)
        result = {"identity": identity, "tasks": task_summary(rows, task_map)}
        if exposure is not None:
            result["exposure_integrity"] = exposure
        if name.startswith("run-"):
            result["acquisition"] = acquisition_cells(rows, design, units, int(name[-2:]))
        models[name] = result
    original = models.get("original")
    if original:
        initial = original["tasks"]["instruction_control"]["correct_mean"]
        for name, result in models.items():
            values = result["tasks"]
            drop = initial - values["instruction_control"]["correct_mean"]
            result["instrument_checks"] = {
                "exposure_strict_validity_at_least_0.95":
                    values["exposure"]["valid_label_mean"] >= .95,
                "frequency_strict_accuracy_at_least_0.90":
                    values["frequency_control"]["correct_mean"] >= .90,
                "instruction_accuracy_drop": drop,
                "instruction_drop_at_most_0.05": drop <= .05,
            }
    return {
        "status": "partial_pilot_diagnostics" if pending else "pilot_diagnostics",
        "confirmation_authorized": False,
        "analysis_source_sha256": file_digest(Path(__file__)),
        "design_sha256": pilot["design_sha256"], "tasks_sha256": file_digest(tasks),
        "models": models, "pending_evaluations": pending,
        "remaining": [
            "Repair a failed instrument using pilot data, preserving the original outputs.",
            "Clustered run/unit uncertainty, power/precision, and runtime projections.",
            "Pairwise reports, representation probes, and required comparison/negative controls.",
            "Inspect the novel-fact baseline and freeze the main protocol.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--evaluations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh report path to preserve earlier diagnostics.")
    report = build_report(args.pilot, args.design, args.tasks, args.evaluations)
    atomic_json(args.output, report)
    for name, model in report["models"].items():
        tasks = model["tasks"]
        print(f"{name}: exposure valid={tasks['exposure']['valid_label_mean']:.3f}; "
              f"frequency correct={tasks['frequency_control']['correct_mean']:.3f}; "
              f"instruction correct={tasks['instruction_control']['correct_mean']:.3f}")
    print("Pilot diagnostics only; confirmation has not been authorized by this report.")


if __name__ == "__main__":
    main()
