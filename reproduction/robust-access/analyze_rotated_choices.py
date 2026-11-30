"""Offline comparison of direct choices and candidate rankings over four cyclic orders.

Run from the robust-access directory (or supply --main and --practice archive paths).
Only Python's standard library is required. Outputs descriptive, post hoc comparisons.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean
import tarfile

HERE = Path(__file__).resolve().parent
DOSES = (0, 4, 16, 0, 4, 16)
ROTATIONS = (1, 2, 5, 0, 4, 3)
LETTERS = "ABCD"


def summarize(rows):
    return {
        "n": len(rows),
        **{
            key: mean(row[key] for row in rows)
            for key in (
                "direct_accuracy",
                "rotation_accuracy",
                "gold_minus_other_mean_logprob",
                "top_tie_rate",
            )
        },
    }


def read_inputs(path, arm):
    if arm == "main":
        task_file, unit_file = "packet/tasks.jsonl", "packet/study-units.jsonl"
        recpath = r"results/(olmo|qwen)/(original|run-\d+)/records.jsonl"
        task_prefix = "L:"
    else:
        task_file, unit_file = "data/packet/tasks-all.jsonl", "data/study-units.jsonl"
        recpath = r"data/results/(olmo|qwen)/eval/(run-\d+)/shard-\d+/records.jsonl"
        task_prefix = "A:"
    units = {}
    tasks = {}
    records = defaultdict(dict)
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name == unit_file:
                units = {r["unit_id"]: r for r in map(json.loads, archive.extractfile(member))}
            elif member.name == task_file:
                for task in map(json.loads, archive.extractfile(member)):
                    if task["task_id"].startswith(task_prefix) and task["family"] in (
                        "mc",
                        "mc_rotation",
                    ):
                        tasks[task["task_id"]] = task
            elif match := re.fullmatch(recpath, member.name):
                sink = records[match.groups()]
                for record in map(json.loads, archive.extractfile(member)):
                    ident = record["task_id"]
                    if not ident.startswith(task_prefix) or not re.search(
                        r":(?:answer-choice|mc-rot[123])$", ident
                    ):
                        continue
                    value = (record["response"], record["code_first_logprobs"])
                    if ident in sink:
                        assert sink[ident] == value, ident
                    sink[ident] = value
    expected_units = 96 if arm == "main" else 1728
    assert len(tasks) == expected_units * 4 and all(
        set(rows) == set(tasks) for rows in records.values()
    )
    assert len(records) == (14 if arm == "main" else 4)
    return units, tasks, records


def score_arm(path, arm):
    units, tasks, records = read_inputs(path, arm)
    grouped = defaultdict(list)
    for task in tasks.values():
        uid = task["unit_id"]
        unit = units[uid]
        text = task["messages"][0]["content"]
        options = dict(re.findall(r"^([ABCD]): (.+)$", text, flags=re.MULTILINE))
        gold = unit["objects"][unit["answer"]]
        assert set(options) == set(LETTERS) and set(options.values()) == set(unit["objects"])
        assert options[task["correct_code"]] == gold and task["reference"] == gold
        grouped[uid].append((task["task_id"], options, task["correct_code"]))
    report = {}
    all_data = defaultdict(lambda: defaultdict(list))
    for (model, checkpoint), obs in sorted(records.items()):
        cells = defaultdict(list)
        for uid, prompts in grouped.items():
            unit = units[uid]
            candidates = unit["objects"]
            answer = unit["answer"]
            assert len(prompts) == 4 and all(
                {p[1][l] for p in prompts} == set(candidates) for l in LETTERS
            )
            scores = defaultdict(list)
            hits = []
            for taskid, options, gold in prompts:
                text, probs = obs[taskid]
                hits.append(text.strip() == gold)
                masses = {}
                for letter in LETTERS:
                    forms = {
                        v["ids"][0]: v["first_logprob"]
                        for v in probs[letter].values()
                        if len(v["ids"]) == 1
                    }
                    assert forms
                    masses[letter] = sum(math.exp(lp) for lp in forms.values())
                total = sum(masses.values())
                for letter, name in options.items():
                    scores[name].append(math.log(masses[letter] / total))
            avg = [mean(scores[c]) for c in candidates]
            high = max(avg)
            winners = [i for i, v in enumerate(avg) if abs(v - high) <= 1e-12]
            dose = (
                "original"
                if checkpoint == "original"
                else str(DOSES[(unit["base_cell"] + ROTATIONS[int(checkpoint[-2:])]) % 6])
            )
            row = {
                "direct_accuracy": mean(hits),
                "rotation_accuracy": (answer in winners) / len(winners),
                "gold_minus_other_mean_logprob": avg[answer]
                - mean(v for i, v in enumerate(avg) if i != answer),
                "top_tie_rate": len(winners) > 1,
            }
            cells[dose].append(row)
            all_data[model][dose].append(row)
        report.setdefault(model, {})[checkpoint] = {
            dose: summarize(rows) for dose, rows in cells.items()
        }
    for model, group in all_data.items():
        report[model]["pooled"] = {dose: summarize(rows) for dose, rows in group.items()}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, default=HERE.parent / "followup-panel/data.tar.gz")
    p.add_argument("--practice", type=Path, default=HERE / "data.tar.xz")
    args = p.parse_args()
    print(
        json.dumps(
            {
                "main": score_arm(args.main, "main"),
                "practice": score_arm(args.practice, "practice"),
            },
            indent=2,
            sort_keys=True,
        )
    )
