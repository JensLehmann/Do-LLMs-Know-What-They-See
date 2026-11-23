"""Post-main, outcome-independent matched visible-answer confidence controls."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics

from analysis.confidence_controls import COPY_PROMPTS, NUMBERS
from analysis.development_followup import parse_probability
from analysis.expanded_inputs import load_frame
from analysis.expanded_scoring import REGISTRY, answer_content
from analysis.position_report import load_complete
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, stable_seed, write_jsonl
from exposurelab.provenance import source_snapshot

SEED = 20261030
MODELS = tuple(f"run-{run:02d}" for run in range(6)) + ("original32B",)


def select_units(units):
    """Four test units per relation/base-cell, without accessing outcomes."""
    groups = defaultdict(list)
    for unit in units:
        if unit.split == "test":
            groups[(unit.relation, unit.base_cell)].append(unit)
    if len(groups) != 96:
        raise ValueError("Expected all sixteen relations and six assignment cells.")
    selected = []
    for key, group in sorted(groups.items()):
        if len(group) != 18:
            raise ValueError("Main-study test stratum differs.")
        selected.extend(sorted(group, key=lambda u: stable_seed(
            SEED, "main_visible_confidence_v1", u.unit_id))[:4])
    return sorted(selected, key=lambda u: u.unit_id)


def make_tasks(units, grouped):
    selected = select_units(units)
    tasks = []
    for unit in selected:
        original = {t["task"]: t for t in grouped[unit.unit_id].values()
                    if t["task"] in ("answer_free", "prospective_numeric")}
        if set(original) != {"answer_free", "prospective_numeric"}:
            raise ValueError("Missing original question or numerical-confidence prompt.")
        statement = REGISTRY[unit.relation].training[0].format(s=unit.subject, o=unit.target)
        prefix = "Use this statement as the information source:\n" + statement + "\n\n"
        for variant, kind, key in (
            ("visible_free", "fact", "answer_free"),
            ("visible_confidence", "probability", "prospective_numeric"),
        ):
            old = original[key]
            tasks.append({
                "task_id": unit.unit_id + ":main-control:" + variant,
                "item_id": unit.unit_id, "variant": variant, "kind": kind,
                "cohort": "main_matched_test_subset", "split": "diagnostic",
                "prompt": prefix + old["prompt"], "prompt_mode": "chat",
                "reference": unit.target if kind == "fact" else None,
                "candidates": list(unit.objects), "options": {}, "correct_code": None,
                "two_stage": False, "score_codes": False, "reference_supplied": True,
                "relation": unit.relation, "base_cell": unit.base_cell,
                "subject": unit.subject, "visible_statement": statement,
                "source_task_id": old["task_id"], "source_prompt_sha256": digest(old["prompt"]),
            })
    for number in NUMBERS:
        for index, template in enumerate(COPY_PROMPTS):
            uid = f"main-confidence-copy:{number}:{index}"
            tasks.append({
                "task_id": uid, "item_id": uid, "variant": "copy_number",
                "kind": "instruction", "cohort": "number_copy", "split": "diagnostic",
                "prompt": template.format(n=number), "prompt_mode": "chat",
                "reference": str(number), "candidates": [], "options": {},
                "two_stage": False, "score_codes": False, "reference_supplied": True,
            })
    tasks.sort(key=lambda t: (t["variant"], t["task_id"]))
    if len(tasks) != 800 or len({t["task_id"] for t in tasks}) != 800:
        raise ValueError("Control task coverage differs.")
    for shard in range(4):
        if Counter(t["variant"] for t in tasks[shard::4]) != {
                "copy_number": 8, "visible_confidence": 96, "visible_free": 96}:
            raise ValueError("Control variants are not balanced across four shards.")
    return selected, tasks


def prepare(study, main_report, output):
    if output.exists():
        raise FileExistsError("Prepare a fresh immutable control input set.")
    _, units, _, _, grouped, _, _, _ = load_frame(study)
    completion = read_json(main_report / "complete.json")
    if (completion["status"] != "complete_verified_expanded_behavioral_report"
            or completion["report_sha256"] != file_digest(main_report / "report.json")):
        raise ValueError("Require the completed main report before this exploratory diagnostic.")
    selected, tasks = make_tasks(units, grouped)
    write_jsonl(output / "tasks.jsonl", tasks)
    atomic_json(output / "manifest.json", {
        "status": "frozen_before_post_main_control_inference", "tasks": len(tasks),
        "tasks_sha256": file_digest(output / "tasks.jsonl"),
        "source_main_report_sha256": completion["report_sha256"],
        "source_design_sha256": file_digest(study / "design/manifest.json"),
        "source_main_tasks_sha256": file_digest(study / "evaluation-inputs-balanced-v1/tasks.jsonl"),
        "generator_sha256": file_digest(Path(__file__)), "seed": SEED,
        "selected_unit_ids": [u.unit_id for u in selected],
        "selection": "Four test units per relation/base-cell, ordered by seeded ID hash; no outcomes used.",
        "trigger": "Completed main results: near-zero memory confidence despite acquisition, with instruction-control regression.",
        "scope": "Exploratory matched control after main analysis; main endpoints, runs and results are unchanged.",
    })


def mean(values):
    return statistics.mean(values) if values else None


def summarize(correctness, probabilities):
    valid = [i for i, value in enumerate(probabilities) if value is not None]
    return {
        "n": len(correctness), "correct_answers": sum(correctness),
        "accuracy": mean(correctness), "valid_probabilities": len(valid),
        "mean_confidence": mean([probabilities[i] for i in valid]),
        "paired_accuracy": mean([correctness[i] for i in valid]),
        "mean_bias": mean([probabilities[i] - correctness[i] for i in valid]),
        "zero_confidence_count": probabilities.count(0.0),
    }


def analyze(study, main_report, diagnostic, output):
    if output.exists():
        raise FileExistsError("Diagnostic reports are immutable.")
    policy = read_json(diagnostic / "policy.json")
    for slot in ("c", "d"):
        state = read_json(diagnostic / "workers" / (slot + ".json"))
        if state["status"] != "complete" or state["policy_sha256"] != file_digest(diagnostic / "policy.json"):
            raise ValueError("Wait for both frozen diagnostic workers to complete.")
    _, units, _, _, grouped, main_policy, _, _ = load_frame(study)
    selected, expected_tasks = make_tasks(units, grouped)
    inputs = diagnostic / "inputs"
    manifest = read_json(inputs / "manifest.json")
    if (list(read_jsonl(inputs / "tasks.jsonl")) != expected_tasks
            or file_digest(inputs / "tasks.jsonl") != manifest["tasks_sha256"]
            or manifest["tasks_sha256"] != policy["tasks_sha256"]
            or manifest["selected_unit_ids"] != [u.unit_id for u in selected]):
        raise ValueError("Selection, prompts or supplied answers changed.")
    completion = read_json(main_report / "complete.json")
    if (file_digest(main_report / "report.json") != manifest["source_main_report_sha256"]
            or file_digest(main_report / "report.json") != completion["report_sha256"]
            or file_digest(main_report / "unit-observations.jsonl") != completion["observations_sha256"]):
        raise ValueError("The verified main results changed.")
    main = read_json(main_report / "report.json")
    observations = {}
    for row in read_jsonl(main_report / "unit-observations.jsonl"):
        key = (row["model"], row["unit_id"])
        if key in observations:
            raise ValueError("Duplicate source observation.")
        observations[key] = row
    source = source_snapshot()["sha256"]
    evaluator_sha = file_digest(Path(__file__).with_name("acquisition_followup.py"))
    summaries = []
    for name in MODELS:
        identity = ({"model": main_policy["model"], "revision": main_policy["revision"]}
                    if name == "original32B" else
                    {"experiment_provenance_sha256": main["checkpoint_proofs"][name]["model_provenance_sha256"]})
        if policy["models"][name] != identity:
            raise ValueError("Control model differs from the completed main model.")
        folder = diagnostic / name / "results"
        tasks, rows, observed_identity = load_complete(folder, inputs / "tasks.jsonl", identity)
        for metadata_path in folder.glob("shard-*/metadata.json"):
            metadata = read_json(metadata_path)
            if (metadata["source_sha256"] != source
                    or metadata["diagnostic_source_sha256"] != evaluator_sha
                    or metadata["max_new_tokens"] != 48):
                raise ValueError("Control evaluator source or decoding changed.")
        old_correct, old_probabilities, new_correct, new_probabilities = [], [], [], []
        raw = Counter()
        for unit in selected:
            old = observations[(name, unit.unit_id)]
            old_correct.append(old["free_content"])
            old_probabilities.append(old["numeric_confidence"])
            free = next(t for t in grouped[unit.unit_id].values() if t["task"] == "answer_free")
            answer = rows[unit.unit_id + ":main-control:visible_free"]
            new_correct.append(answer_content(answer["response"], free, unit)["correct"])
            response = rows[unit.unit_id + ":main-control:visible_confidence"]
            probability = parse_probability(response["response"])
            if probability != response["probability"]:
                raise ValueError("Saved probability does not reproduce.")
            new_probabilities.append(probability)
            raw[response["response"]] += 1
        copies = [t for t in tasks.values() if t["variant"] == "copy_number"]
        if len(copies) != 32:
            raise ValueError("Number-copy coverage differs.")
        for task in copies:
            row = rows[task["task_id"]]
            if row["exact_correct"] != (row["response"] == task["reference"]):
                raise ValueError("Number-copy scoring changed.")
        paired = [i for i in range(384) if old_probabilities[i] is not None
                  and new_probabilities[i] is not None]
        summaries.append({
            "model": name, "identity": observed_identity,
            "memory_only": summarize(old_correct, old_probabilities),
            "answer_visible": summarize(new_correct, new_probabilities),
            "paired_valid_n": len(paired),
            "paired_confidence_change": mean([new_probabilities[i]-old_probabilities[i] for i in paired]),
            "number_copy_correct": sum(rows[t["task_id"]]["exact_correct"] for t in copies),
            "number_copy_n": 32, "visible_raw_probabilities": dict(raw),
        })
    report = {
        "status": "complete_exploratory_main_confidence_controls", "units": 384,
        "relations": 16, "models": list(MODELS), "summaries": summaries,
        "tasks_sha256": manifest["tasks_sha256"], "main_report_sha256": completion["report_sha256"],
        "analysis_sha256": file_digest(Path(__file__)), "selection": manifest["selection"],
        "limits": [
            "Post-main exploratory diagnostic motivated by the completed main report.",
            "Balanced subset of384 test units selected without outcome information.",
            "Supplied answers remove retrieval difficulty; this does not identify internal beliefs.",
            "All seven fixed checkpoints are included; no primary result is changed or excluded.",
        ],
    }
    atomic_json(output / "report.json", report)
    lines = ["# Matched main-model confidence controls", "",
             "| Model | Memory correct /384 | Memory confidence | Visible correct /384 | Visible confidence | Number copy /32 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        a, b = row["memory_only"], row["answer_visible"]
        percentage = lambda value: "unavailable" if value is None else f"{100*value:.2f}%"
        lines.append(f"| {row['model']} | {a['correct_answers']:g} | {percentage(a['mean_confidence'])} | "
                     f"{b['correct_answers']:g} | {percentage(b['mean_confidence'])} | {row['number_copy_correct']} |")
    lines.extend(["", "Exploratory matched controls after the fixed main analysis. "
                  "All validity counts, paired changes and limitations are in report.json.", ""])
    (output / "README.md").write_text("\n".join(lines))
    atomic_json(output / "complete.json", {"status": report["status"], "report_sha256": file_digest(output / "report.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--main-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--diagnostic", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.study, args.main_report, args.output)
    else:
        analyze(args.study, args.main_report, args.diagnostic, args.output)


if __name__ == "__main__":
    main()
