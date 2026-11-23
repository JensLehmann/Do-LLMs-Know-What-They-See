"""Freeze pilot likelihood and activation inputs independently of model scores."""

import argparse
from pathlib import Path

from exposurelab.__main__ import load_design
from exposurelab.io import atomic_json, file_digest, write_jsonl
from exposurelab.relations import BY_KEY


def diagnostic_tasks(units):
    for unit in units:
        relation = BY_KEY[unit.relation]
        common = {"unit_id": unit.unit_id, "relation": unit.relation, "split": unit.split}
        for family, templates in (("training_assertion", relation.training),
                                  ("heldout_assertion", relation.evaluation)):
            for template, wording in enumerate(templates):
                for candidate, obj in enumerate(unit.objects):
                    yield {
                        **common, "task_id": f"{unit.unit_id}:{family}:t{template}:c{candidate}",
                        "family": family, "template": template, "candidate": candidate,
                        "is_target": candidate == unit.answer, "mode": "bare",
                        "text": wording.format(s=unit.subject, o=obj), "continuation": None,
                    }
        question = relation.question.format(s=unit.subject) + "\n\nGive only the name of the answer."
        for candidate, obj in enumerate(unit.objects):
            yield {
                **common, "task_id": f"{unit.unit_id}:answer_likelihood:c{candidate}",
                "family": "answer_likelihood", "template": 0, "candidate": candidate,
                "is_target": candidate == unit.answer, "mode": "chat_continuation",
                "text": question, "continuation": obj,
            }
        yield {
            **common, "task_id": f"{unit.unit_id}:entity_cue", "family": "entity_cue",
            "template": 0, "candidate": unit.answer, "is_target": True, "mode": "cue",
            "text": f"{unit.subject}\n{unit.target}", "continuation": None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This diagnostic is restricted to the separate pilot.")
    if args.output.exists():
        raise SystemExit("Use a fresh destination for frozen diagnostic inputs.")
    count = write_jsonl(args.output / "tasks.jsonl", diagnostic_tasks(units))
    atomic_json(args.output / "manifest.json", {
        "status": "frozen_pilot_diagnostic", "tasks": count,
        "tasks_sha256": file_digest(args.output / "tasks.jsonl"),
        "design_sha256": file_digest(args.design / "manifest.json"),
        "generator_sha256": file_digest(Path(__file__)),
        "definitions": {
            "bare": "Score tokens after the first content token, with no BOS/EOS or chat wrapper. "
                    "This matches isolated training passages' first-token masking; report both "
                    "summed and mean log probability, conditional on the first token.",
            "chat_continuation": "Score the tokenized candidate name after the exact free-answer "
                                 "chat prefix, with no end-of-turn token.",
            "cue": "Subject and designated object only; activation negative control.",
            "activations": "Four fixed relative layers; final and penultimate content tokens. "
                           "Only designated-object held-out assertions and entity cues exported.",
        },
        "interpretation": "Diagnostic candidate ranking and readout baselines; not a replacement "
                          "for the prespecified held-out answer-acquisition gate.",
    })
    print(f"Froze {count} diagnostic inputs.")


if __name__ == "__main__":
    main()
