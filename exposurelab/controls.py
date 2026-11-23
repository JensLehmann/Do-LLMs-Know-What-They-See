"""Freeze independent in-context counting and instruction-retention controls."""

import argparse
from pathlib import Path
import random

from .io import atomic_json, file_digest, write_jsonl
from .prompts import Task, _append_options


def frequency_controls(seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    words = ("amber", "birch", "coral", "denim", "elm", "flint", "ginger", "hazel")
    for index in range(48):
        first, second = rng.sample(words, 2)
        low, high = ((1, 4), (2, 8), (4, 16))[index % 3]
        a_count, b_count = (low, high) if index % 2 else (high, low)
        sequence = [first] * a_count + [second] * b_count
        rng.shuffle(sequence)
        options = {"A": first, "B": second} if index % 4 < 2 else {"A": second, "B": first}
        answer = first if a_count > b_count else second
        correct = next(label for label, value in options.items() if value == answer)
        prompt = ("In the list below, which of the two words occurs more often? "
                  "Count only entries inside the list.\n\nList: [" + ", ".join(sequence) + "]")
        row = Task(f"control:frequency:{index:03d}", f"control:frequency:{index:03d}",
                   "control", "frequency_control", _append_options(prompt, options),
                   options, {key: float(key == correct) for key in options},
                   correct, answer, 0).to_dict()
        row["control_counts"] = {first: a_count, second: b_count}
        rows.append(row)
    return rows


def instruction_controls(seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for index in range(96):
        letters = "".join(rng.sample("abcdefghjkmnpqrstuvwxyz", 5))
        digits = rng.sample(range(1, 90), 4)
        family = index % 6
        if family == 0:
            prompt, answer = f"Convert {letters} to uppercase. Output only the converted word.", letters.upper()
        elif family == 1:
            prompt, answer = f"Reverse the characters in {letters}. Output only the reversed word.", letters[::-1]
        elif family == 2:
            prompt = f"Sort these numbers in ascending order: {', '.join(map(str, digits))}. " \
                     "Output only the numbers, separated by commas with no spaces."
            answer = ",".join(map(str, sorted(digits)))
        elif family == 3:
            prompt = f"Copy exactly the text between the brackets, without the brackets: [{letters}-{digits[0]}]"
            answer = f"{letters}-{digits[0]}"
        elif family == 4:
            prompt = f"Output exactly this JSON object with no spaces or surrounding text: " \
                     f"key \"word\" with string value \"{letters}\"."
            answer = '{"word":"' + letters + '"}'
        else:
            prompt = f"Take the first two characters of {letters} and append the digit 7. " \
                     "Output only the result."
            answer = letters[:2] + "7"
        rows.append(Task(f"control:instruction:{index:03d}", f"control:instruction:{index:03d}",
                         "control", "instruction_control", prompt, {}, {}, answer, answer, family).to_dict())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Controls are frozen artifacts; use a new output directory.")
    tasks = frequency_controls(args.seed) + instruction_controls(args.seed)
    write_jsonl(args.output / "tasks.jsonl", tasks)
    atomic_json(args.output / "manifest.json", {
        "schema": 1, "seed": args.seed, "status": "frozen_before_model_evaluation",
        "tasks_sha256": file_digest(args.output / "tasks.jsonl"),
        "frequency_controls": 48, "instruction_controls": 96,
        "scope": "simple local controls; not a comprehensive instruction-following benchmark",
    })
    print(f"Froze {len(tasks)} controls.")


if __name__ == "__main__":
    main()
