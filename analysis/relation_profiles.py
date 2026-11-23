"""Descriptive relation inventory and baseline summaries for the expanded study."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics

from analysis.expanded_inputs import load_frame
from analysis.expanded_scoring import REGISTRY, SUFFIXES
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.relation_expansion import EXTRA_RELATIONS, RELATION_FAMILIES
from exposurelab.runtime import prompt_tokens


def distribution(values):
    values = list(values)
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("A descriptor needs finite observations.")
    return {"n": len(values), "mean": statistics.mean(values),
            "minimum": min(values), "maximum": max(values)}


def inventory(study, output):
    if output.exists():
        raise FileExistsError("Relation inventories are immutable.")
    from transformers import AutoTokenizer
    _, _, units, _, grouped, policy, _, _ = load_frame(study)
    tokenizer_path = study / "streaming-aligned-v1/run-00/tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokenizer_files = {p.name: file_digest(p) for p in tokenizer_path.iterdir() if p.is_file()}
    for run in range(1, 6):
        other = study / "streaming-aligned-v1" / f"run-{run:02d}" / "tokenizer"
        if {p.name: file_digest(p) for p in other.iterdir() if p.is_file()} != tokenizer_files:
            raise ValueError("Prepared runs use different tokenizer files.")
    relations = defaultdict(list)
    for unit in units:
        relations[unit.relation].append(unit)
    added = {r.key for r in EXTRA_RELATIONS}
    rows = []
    for key, members in sorted(relations.items()):
        relation = REGISTRY[key]
        if len(members) != 108:
            raise ValueError("Every relation must contain its 108 test units.")
        lengths = defaultdict(list)
        for unit in members:
            for field, text in (("subject_name", unit.subject), ("answer_name", unit.target),
                                ("answer_name_leading_space", " " + unit.target)):
                lengths[field].append(len(tokenizer.encode(text, add_special_tokens=False)))
            by_kind = defaultdict(list)
            for task in grouped[unit.unit_id].values():
                by_kind[task["task"]].append(task)
            for kind in ("answer_free", "answer_free_plain", "answer_choice"):
                if len(by_kind[kind]) != 1:
                    raise ValueError("Missing or duplicate answer interface.")
                task = by_kind[kind][0]
                lengths[kind + "_chat_prompt"].append(len(prompt_tokens(tokenizer, task["prompt"], "chat")))
        rows.append({
            "relation": key, "family": RELATION_FAMILIES[key],
            "cohort": "added_eight" if key in added else "original_eight",
            "subject_type": relation.subject_type, "object_type": relation.object_type,
            "subject_suffix": SUFFIXES[relation.subject_type],
            "object_suffix": SUFFIXES[relation.object_type],
            "held_out_question_template": relation.question,
            "held_out_assertion_templates": list(relation.evaluation),
            "test_units": len(members), "unit_ids": sorted(u.unit_id for u in members),
            "token_lengths": {k: distribution(v) for k, v in lengths.items()},
        })
    atomic_json(output / "inventory.json", {
        "status": "complete_design_descriptors_no_model_outcomes",
        "model": policy["model"], "revision": policy["revision"],
        "tasks_sha256": file_digest(study / "evaluation-inputs-balanced-v1/tasks.jsonl"),
        "units_sha256": file_digest(study / "design/units.jsonl"),
        "tokenizer_files_sha256": tokenizer_files, "relations": rows,
        "generator_sha256": file_digest(Path(__file__)),
        "interpretation": "Fixed task descriptors, not measurements of pretraining relation frequency.",
    })
    lines = ["# Relation task descriptors", "",
             "All 16 relations have 108 distinct test facts. No model outcomes are used here.", "",
             "| Relation | Cohort | Subject → object type | Answer suffix | Mean answer tokens | Mean name-only prompt tokens |",
             "|---|---|---|---|---:|---:|"]
    for row in rows:
        lengths = row["token_lengths"]
        suffix = row["object_suffix"].strip() or "(none)"
        lines.append(f"| {row['relation']} | {row['cohort']} | "
                     f"{row['subject_type']} → {row['object_type']} | {suffix} | "
                     f"{lengths['answer_name']['mean']:.2f} | "
                     f"{lengths['answer_free_chat_prompt']['mean']:.2f} |")
    lines.extend(["", "Token counts use the exact prepared model tokenizer and native-chat prompt "
                  "serialization. Both bare and leading-space answer-name lengths are retained in "
                  "[inventory.json](inventory.json), together with ranges and held-out wording.",
                  "", "Relation identity varies together with entity types, suffixes and wording. "
                  "These descriptors support interpretation; they do not identify a causal effect "
                  "of relation popularity. Baseline performance is added only after the complete "
                  "verified main evaluation.", ""])
    (output / "README.md").write_text("\n".join(lines))


def baseline(inventory_path, report_directory, output):
    if output.exists():
        raise FileExistsError("Baseline relation summaries are immutable.")
    descriptors = read_json(inventory_path)
    report, complete = (read_json(report_directory / name) for name in ("report.json", "complete.json"))
    observations = report_directory / "unit-observations.jsonl"
    status = "complete_verified_expanded_behavioral_report"
    if (descriptors["status"] != "complete_design_descriptors_no_model_outcomes"
            or report["status"] != status or complete["status"] != status
            or report["tasks_sha256"] != descriptors["tasks_sha256"]
            or complete["report_sha256"] != file_digest(report_directory / "report.json")
            or complete["observations_sha256"] != file_digest(observations)):
        raise ValueError("Require matching descriptors and the unchanged completed main report.")
    groups, ids = defaultdict(list), set()
    for row in read_jsonl(observations):
        if row["model"] != "original32B":
            continue
        if row["unit_id"] in ids:
            raise ValueError("Duplicate baseline unit.")
        ids.add(row["unit_id"])
        groups[row["relation"]].append(row)
    expected = {x["relation"]: set(x["unit_ids"]) for x in descriptors["relations"]}
    if set(groups) != set(expected) or len(ids) != 1728:
        raise ValueError("Baseline relation coverage differs.")
    metrics = ("familiarity", "free_content", "plain_content", "choice_strict",
               "numeric_confidence", "numeric_valid", "calibration_bias", "free_alias")
    rows = []
    for relation, members in sorted(groups.items()):
        if {x["unit_id"] for x in members} != expected[relation]:
            raise ValueError("Baseline uses different facts from the relation inventory.")
        summary = {}
        for metric in metrics:
            values = [x[metric] for x in members if x[metric] is not None]
            summary[metric] = {
                "available": len(values), "total": len(members),
                "mean": statistics.mean(values) if values else None,
            }
        rows.append({"relation": relation, "metrics": summary})
    atomic_json(output / "report.json", {
        "status": "complete_descriptive_baseline_relation_summary",
        "inventory_sha256": file_digest(inventory_path),
        "main_report_sha256": file_digest(report_directory / "report.json"),
        "generator_sha256": file_digest(Path(__file__)), "relations": rows,
        "limits": "One original checkpoint; descriptive fixed-relation means, not causal frequency effects.",
    })
    lines = ["# Baseline performance by relation", "",
             "One original 32B checkpoint, before experimental continuation; 108 test facts per relation.", "",
             "| Relation | Familiarity | Name-only accuracy | Plain-question accuracy | Code accuracy | Numeric confidence | Valid confidence |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        def value(metric, scale=100):
            mean = row["metrics"][metric]["mean"]
            return "unavailable" if mean is None else f"{scale*mean:.2f}"
        lines.append(f"| {row['relation']} | {value('familiarity', 1)} | {value('free_content')} | "
                     f"{value('plain_content')} | {value('choice_strict')} | "
                     f"{value('numeric_confidence')} | {value('numeric_valid')} |")
    lines.extend(["", "Accuracy, confidence and validity are percentages; familiarity is a separate "
                  "0–1 score. Missing numeric confidence is excluded from its descriptive mean, "
                  "with availability recorded in [report.json](report.json).",
                  "", "These are descriptive task differences from one checkpoint. They do not "
                  "measure how often a relation occurred in pretraining.", ""])
    (output / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    first = commands.add_parser("inventory")
    first.add_argument("--study", type=Path, required=True)
    first.add_argument("--output", type=Path, required=True)
    second = commands.add_parser("baseline")
    second.add_argument("--inventory", type=Path, required=True)
    second.add_argument("--report", type=Path, required=True)
    second.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "inventory":
        inventory(args.study, args.output)
    else:
        baseline(args.inventory, args.report, args.output)


if __name__ == "__main__":
    main()
