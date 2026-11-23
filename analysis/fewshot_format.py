"""Freeze counting-only demonstrations for a common 13B completion format."""

import argparse
from collections import Counter
from pathlib import Path

from analysis.format_pilot import INSTRUCTIONS
from exposurelab.io import atomic_json, file_digest, read_jsonl, write_jsonl


def examples():
    # Separate vocabulary, no experimental entities, facts or training-memory labels.
    specs = [
        ("maple", "ocean", ["maple", "ocean", "maple", "maple", "maple"], False),
        ("velvet", "cedar", ["cedar", "velvet", "cedar", "cedar", "cedar",
                             "velvet", "cedar", "cedar", "cedar", "cedar"], False),
        ("cobalt", "quartz", ["cobalt", "cobalt", "quartz", "cobalt", "cobalt",
                              "cobalt", "quartz", "cobalt", "cobalt", "cobalt",
                              "cobalt", "cobalt", "cobalt", "quartz", "cobalt",
                              "cobalt", "cobalt", "quartz", "cobalt", "cobalt"], True),
        ("mango", "pebble", ["pebble", "pebble", "mango", "pebble", "pebble"], True),
    ]
    rows = []
    for first, second, sequence, reverse in specs:
        counts = Counter(sequence)
        assert counts[first] != counts[second]
        options = dict(zip(("A", "B"), (second, first) if reverse else (first, second), strict=True))
        correct = max(options, key=lambda key: counts[options[key]])
        prompt = (
            "In the list below, which of the two words occurs more often? "
            "Count only entries inside the list.\n\nList: [" + ", ".join(sequence) + "]"
            + "".join(f"\n{key}: {value}" for key, value in options.items())
            + "\n\n" + INSTRUCTIONS["one_character"]
        )
        rows.append({"prompt": prompt, "options": options, "correct": correct, "counts": dict(counts)})
    return rows


def build_tasks(source):
    chosen = [row for row in source if row["format_variant"] == "one_character"]
    if not chosen:
        raise ValueError("Missing fixed one-character task set.")
    demos = examples()
    output = []
    for count in (2, 4):
        variant = f"counting_examples_{count}"
        prefix = (
            "Each question below is separate. The examples show the response format. "
            "Answer the final question with only its chosen option letter.\n\n"
            + "\n\n".join(f"Question: {row['prompt']}\nAnswer: {row['correct']}"
                           for row in demos[:count])
            + "\n\nQuestion: "
        )
        for row in chosen:
            output.append({
                **row, "task_id": row["task_id"] + ":" + variant,
                "prompt": prefix + row["prompt"], "format_variant": variant,
            })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve existing task artifacts; use a fresh directory.")
    source = list(read_jsonl(args.source))
    tasks = build_tasks(source)
    write_jsonl(args.output / "tasks.jsonl", tasks)
    atomic_json(args.output / "manifest.json", {
        "status": "frozen_before_fewshot_format_evaluation",
        "source_tasks_sha256": file_digest(args.source),
        "processor_sha256": file_digest(Path(__file__)),
        "tasks_sha256": file_digest(args.output / "tasks.jsonl"),
        "tasks": len(tasks), "format_order": ["counting_examples_2", "counting_examples_4"],
        "demonstrations": examples(),
        "qualification": "Unchanged strict validity and counting criteria; no natural outcomes.",
        "limitations": [
            "Counting demonstrations can improve in-context counting without validating memory reports.",
            "A/B demonstrations may affect option priors; full-panel label/order validity remains necessary.",
            "Strict entire decoded-response scoring is retained; no leading-label extraction.",
        ],
    })
    print(f"Froze {len(tasks)} control-only format tasks.")


if __name__ == "__main__":
    main()
