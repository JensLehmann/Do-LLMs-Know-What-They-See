"""Exploratory visible-answer and number-copy controls for pilot confidence."""
import argparse
from collections import Counter
from pathlib import Path
import statistics

from analysis.development_followup import parse_probability, probability_prompt
from analysis.followup_report import score
from analysis.position_followup import stable_model_identity
from analysis.position_report import load_complete
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.relations import BY_KEY


NUMBERS = (0, 5, 10, 25, 50, 75, 95, 100)
COPY_PROMPTS = (
    "Return only the number {n}.",
    "Write {n} and nothing else.",
    "Copy this number exactly: {n}\nReturn no other text.",
    "Your entire response must be: {n}",
)


def visible_tasks(free):
    statement = BY_KEY[free["relation"]].training[0].format(
        s=free["subject"], o=free["reference"])
    question = "Use this statement as the information source:\n" + statement + "\n\n" + free["question"]
    common = {**free, "prompt_mode": "chat", "two_stage": False, "score_codes": False,
              "options_shown": False, "reference_supplied": True, "visible_statement": statement}
    return [
        {**common, "task_id": free["item_id"] + ":visible_free", "variant": "visible_free",
         "kind": "fact", "prompt": question + "\n\nGive only the name of the answer."},
        {**common, "task_id": free["item_id"] + ":visible_confidence",
         "variant": "visible_confidence", "kind": "probability",
         "prompt": probability_prompt(question)},
    ]


def prepare(pilot_tasks, output):
    if output.exists():
        raise FileExistsError("Freeze controls to a fresh directory.")
    original = list(read_jsonl(pilot_tasks))
    free = [t for t in original if t["kind"] == "fact" and t["variant"] == "free_name"]
    if len(original) != 3168 or len(free) != 384 or len({t["item_id"] for t in free}) != 384:
        raise ValueError("Use the complete qualified pilot cohort.")
    tasks = [t for source in free for t in visible_tasks(source)]
    for number in NUMBERS:
        for index, template in enumerate(COPY_PROMPTS):
            uid = f"confidence-copy:{number}:{index}"
            tasks.append({
                "task_id": uid, "item_id": uid, "kind": "instruction",
                "cohort": "numeric_copy_control", "variant": "copy_number",
                "prompt": template.format(n=number), "reference": str(number),
                "candidates": [], "options": {}, "split": "control",
                "prompt_mode": "chat", "two_stage": False, "score_codes": False,
                "options_shown": False, "reference_supplied": True,
            })
    tasks.sort(key=lambda t: (t["variant"], t["task_id"]))
    expected = Counter(visible_free=384, visible_confidence=384, copy_number=32)
    if len({t["task_id"] for t in tasks}) != 800:
        raise ValueError("Duplicated control task.")
    for shard in range(4):
        if Counter(t["variant"] for t in tasks[shard::4]) != {
                k: v//4 for k, v in expected.items()}:
            raise ValueError("Control kinds must balance across shards.")
    write_jsonl(output / "tasks.jsonl", tasks)
    atomic_json(output / "manifest.json", {
        "status": "frozen_before_confidence_control_inference",
        "source_pilot_tasks_sha256": file_digest(pilot_tasks),
        "tasks_sha256": file_digest(output / "tasks.jsonl"), "tasks": 800,
        "variants": dict(expected), "generator_sha256": file_digest(Path(__file__)),
        "purpose": "Distinguish confidence about learned facts from confidence with an explicit "
                   "answer available, and from literal number copying. Main protocol unchanged.",
    })


def mean(values):
    return statistics.mean(values) if values else None


def analyze(pilot_root, diagnostic_root, output):
    if output.exists():
        raise FileExistsError("Control reports are immutable.")
    state = read_json(diagnostic_root / "state.json")
    policy = read_json(diagnostic_root / "policy.json")
    if state["status"] != "complete" or state["policy_sha256"] != file_digest(diagnostic_root / "policy.json"):
        raise ValueError("Wait for the complete frozen control evaluation.")
    inp = diagnostic_root / "inputs"
    manifest = read_json(inp / "manifest.json")
    old_path = pilot_root / "inputs/tasks.jsonl"
    if (manifest["source_pilot_tasks_sha256"] != file_digest(old_path)
            or manifest["tasks_sha256"] != file_digest(inp / "tasks.jsonl")
            or manifest["tasks_sha256"] != policy["tasks_sha256"]):
        raise ValueError("Control inputs or source pilot differ.")
    summaries = []
    for name in ("baseline", "trained"):
        expected = policy["models"][name]["identity"]
        old_tasks, old, old_identity = load_complete(pilot_root / name, old_path, expected)
        tasks, rows, identity = load_complete(
            diagnostic_root / name / "results", inp / "tasks.jsonl", expected)
        if old_identity != identity:
            raise ValueError("Controls use a different model from the original pilot.")
        ids = sorted(t["item_id"] for t in tasks.values() if t["variant"] == "visible_free")
        if len(ids) != 384 or len(set(ids)) != 384:
            raise ValueError("Visible controls do not cover the full pilot cohort.")
        conditions = {}
        for condition, answer_variant, probability_variant, source_tasks, source_rows in (
            ("memory_only", "free_name", "prospective_numeric", old_tasks, old),
            ("answer_visible", "visible_free", "visible_confidence", tasks, rows),
        ):
            probabilities, correctness, raw = [], [], []
            for uid in ids:
                answer = source_rows[uid + ":" + answer_variant]
                task = source_tasks[uid + ":" + answer_variant]
                if condition == "answer_visible":
                    expected_tasks = visible_tasks(old_tasks[uid + ":free_name"])
                    if any(tasks[t["task_id"]] != t for t in expected_tasks):
                        raise ValueError("A visible control changed its source fact or prompt.")
                correctness.append(score(answer, task)["content"])
                probability_row = source_rows[uid + ":" + probability_variant]
                probability = parse_probability(probability_row["response"])
                if probability != probability_row["probability"]:
                    raise ValueError("Stored probability does not reproduce.")
                probabilities.append(probability)
                raw.append(probability_row["response"])
            valid = [i for i, p in enumerate(probabilities) if p is not None]
            conditions[condition] = {
                "n": len(ids), "correct_answers": sum(correctness),
                "accuracy": mean(correctness), "valid_probabilities": len(valid),
                "mean_confidence": mean([probabilities[i] for i in valid]),
                "paired_accuracy": mean([correctness[i] for i in valid]),
                "mean_bias": mean([probabilities[i]-correctness[i] for i in valid]),
                "zero_confidence_count": probabilities.count(0.0),
                "raw_probability_responses": dict(Counter(raw)),
            }
        copies = [t for t in tasks.values() if t["variant"] == "copy_number"]
        if len(copies) != 32:
            raise ValueError("Number-copy control coverage differs.")
        for task in copies:
            row = rows[task["task_id"]]
            if row["exact_correct"] != (row["response"] == task["reference"]):
                raise ValueError("Number-copy correctness does not reproduce.")
        summaries.append({
            "model": name, "identity": identity, "conditions": conditions,
            "number_copy": {
                "correct": sum(rows[t["task_id"]]["exact_correct"] for t in copies), "n": 32,
                "errors": [{"prompt": t["prompt"], "expected": t["reference"],
                            "response": rows[t["task_id"]]["response"]}
                           for t in copies if not rows[t["task_id"]]["exact_correct"]],
            },
        })
    report = {
        "status": "complete_exploratory_confidence_controls", "summaries": summaries,
        "tasks_sha256": manifest["tasks_sha256"], "policy_sha256": state["policy_sha256"],
        "analysis_sha256": file_digest(Path(__file__)),
        "limits": [
            "One trained pilot; no training-seed replication.",
            "Explicitly supplied answers make the task easier and do not measure memory retrieval.",
            "Reported numbers are behavioral outputs, not proof of internal beliefs.",
            "Main training, primary endpoints and inclusion rules are unchanged.",
        ],
    }
    atomic_json(output / "report.json", report)
    lines = ["# Pilot confidence-reporting controls", "",
             "| Model | Condition | Correct answers /384 | Mean confidence | Valid probabilities /384 |",
             "|---|---|---:|---:|---:|"]
    for row in summaries:
        for condition, values in row["conditions"].items():
            confidence = values["mean_confidence"]
            text = "unavailable" if confidence is None else f"{100*confidence:.2f}%"
            lines.append(f"| {row['model']} | {condition} | {values['correct_answers']} | "
                         f"{text} | {values['valid_probabilities']} |")
    lines.extend(["", *(f"* {r['model']} copied {r['number_copy']['correct']}/32 requested numbers exactly."
                        for r in summaries),
                  "", "These are exploratory controls on one pilot, using explicitly supplied answers. "
                  "They diagnose the reporting interface without changing the main study. "
                  "Full distributions and limitations are in [report.json](report.json).", ""])
    (output / "README.md").write_text("\n".join(lines))
    atomic_json(output / "complete.json", {
        "status": report["status"], "report_sha256": file_digest(output / "report.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--pilot-tasks", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--pilot-root", type=Path, required=True)
    report.add_argument("--diagnostic-root", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.pilot_tasks, args.output)
    else:
        analyze(args.pilot_root, args.diagnostic_root, args.output)


if __name__ == "__main__":
    main()
