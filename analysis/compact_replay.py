"""Prospective pilot repair: compact neutral mentions and whole-document replay.

The existing assertion text, passage identities and count auditor are retained.
This module does not modify the scientific source pinned by previous runs.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from exposurelab.__main__ import load_design
from exposurelab.audit import audit_passages
from exposurelab.design import (
    Design, design_manifest, expected_counts, generate_units, passages,
)
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl

PAIR = (
    "Catalogue entries: {s}; {o}.",
    "Index names: {s}; {o}.",
    "Entry titles: {s}; {o}.",
    "Listed names: {s}; {o}.",
)
SINGLE = (
    "Catalogue entry: {e}.",
    "Index entry: {e}.",
    "Entry name: {e}.",
    "Listed title: {e}.",
    "Name: {e}.",
    "Entry title: {e}.",
    "Index name: {e}.",
    "Catalogue name: {e}.",
)


def repaired_design(base, units, multiplier):
    if (base != Design("pilot", 192, 20261025) or multiplier not in (4, 8)):
        raise ValueError("Repair is restricted to the specified pilot and doses.")
    design = Design.from_dict({
        **asdict(base), "entity_doses": [m * multiplier for m in base.entity_doses],
        "fact_doses": [f * multiplier for f in base.fact_doses],
        "pair_dose": base.pair_dose * multiplier,
    })
    if generate_units(design) != units:
        raise ValueError("Repair changed the pilot units, answers or split assignments.")
    return design


def compact_passages(design, units, run):
    lookup = {u.unit_id: u for u in units}
    for row in passages(design, units, run):
        family, index = row["template"].split(":")
        unit = lookup[row["unit_id"]]
        if family == "pair":
            candidate = int(row["pair"].rsplit(":p", 1)[1])
            text = PAIR[int(index)].format(s=unit.subject, o=unit.objects[candidate])
        elif family == "single":
            entity = int(row["mentions"][0].rsplit(":e", 1)[1])
            text = SINGLE[int(index)].format(e=unit.entities[entity])
        elif family == "fact":
            text = row["text"]
        else:
            raise ValueError("Unexpected experimental passage family.")
        yield {**row, "text": text}


def weighted_interleave(groups, weights):
    if set(groups) != set(weights) or any(w <= 0 for w in weights.values()):
        raise ValueError("Every replay group needs a positive token weight.")
    cursor = dict.fromkeys(groups, 0)
    served = dict.fromkeys(groups, 0)
    while any(cursor[k] < len(groups[k]) for k in groups):
        key = min((k for k in groups if cursor[k] < len(groups[k])),
                  key=lambda k: (served[k] / weights[k], k))
        row = groups[key][cursor[key]]
        if row["token_count"] <= 1:
            raise ValueError("Replay documents must contain supervised content.")
        yield row
        served[key] += row["token_count"]
        cursor[key] += 1


def select_replay(rows):
    """Keep all intact instructions and a deterministic approximately 1/3 prose budget."""
    groups = {"instruction": [], "prose": []}
    excluded = Counter()
    for row in rows:
        if row["kind"] not in groups:
            raise ValueError("Unexpected replay source kind.")
        if not 2 <= row["token_count"] <= 2048:
            excluded[row["kind"]] += 1
        else:
            groups[row["kind"]].append(row)
    instruction_tokens = sum(r["token_count"] for r in groups["instruction"])
    if not instruction_tokens:
        raise ValueError("No whole instruction examples.")
    prose, tokens = [], 0
    for row in groups["prose"]:
        prose.append(row)
        tokens += row["token_count"]
        if 3 * tokens >= instruction_tokens:
            break
    if 3 * tokens < instruction_tokens:
        raise ValueError("Insufficient whole prose documents for the recorded ratio.")
    groups["prose"] = prose
    mixed = list(weighted_interleave(groups, {"instruction": 3, "prose": 1}))
    return mixed, {
        "retained_documents": {k: len(v) for k, v in groups.items()},
        "retained_tokens": {k: sum(r["token_count"] for r in v) for k, v in groups.items()},
        "excluded_long_documents": dict(excluded),
        "target_instruction_share_of_replay_tokens": .75,
        "actual_instruction_share_of_pool_tokens": instruction_tokens / (instruction_tokens + tokens),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    render = sub.add_parser("render")
    render.add_argument("--initial-design", type=Path, required=True)
    render.add_argument("--multiplier", type=int, choices=(4, 8), required=True)
    render.add_argument("--run", type=int, choices=(0, 1, 2), required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--provenance", type=Path, required=True)
    replay.add_argument("--model", required=True)
    replay.add_argument("--revision", required=True)
    for command in (render, replay):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "render":
        base, units = load_design(args.initial_design)
        design = repaired_design(base, units, args.multiplier)
        manifest = design_manifest(design, units)
        if (args.output / "manifest.json").exists():
            existing, old_units = load_design(args.output)
            if existing != design or old_units != units:
                raise ValueError("Existing repair design differs.")
        else:
            write_jsonl(args.output / "units.jsonl", (asdict(u) for u in units))
            atomic_json(args.output / "manifest.json", manifest)
            atomic_json(args.output / "rendering.json", {
                "method": "compact_neutral_mentions_unchanged_assertions",
                "processor_sha256": file_digest(Path(__file__)),
                "pair_templates": PAIR, "single_templates": SINGLE,
                "initial_design_sha256": file_digest(args.initial_design / "manifest.json"),
                "multiplier": args.multiplier,
            })
        target = args.output / f"run-{args.run:02d}"
        if target.exists():
            raise ValueError("Rendered repair run already exists; do not overwrite.")
        write_jsonl(target / "passages.jsonl", compact_passages(design, units, args.run))
        atomic_json(target / "expected-counts.json", expected_counts(design, units, args.run))
        report = audit_passages(design, units, args.run, read_jsonl(target / "passages.jsonl"))
        report["passages_sha256"] = file_digest(target / "passages.jsonl")
        atomic_json(target / "text-audit.json", report)
        print(f"Audited {report['passages']} compact passages at {args.multiplier}x, run {args.run}.")
        return
    if args.output.exists():
        raise ValueError("Use a fresh replay output directory.")
    parent = read_json(args.provenance)
    if parent["sha256"] != file_digest(args.source):
        raise ValueError("Parent replay identity changed.")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False, local_files_only=True)
    rows = list(read_jsonl(args.source))
    for row in rows:
        if (digest(row["text"]) != row["text_sha256"]
                or len(tokenizer.encode(row["text"], add_special_tokens=False)) + 1 != row["token_count"]):
            raise ValueError("Replay content or token count differs from the pinned parent.")
    selected, statistics = select_replay(rows)
    path = args.output / "replay.jsonl"
    write_jsonl(path, selected)
    provenance = {
        "schema": 1, "source": "whole_document_instruction_weighted_subset_of_pinned_replay",
        "revision": digest({"parent": file_digest(args.provenance), "ratio": [3, 1], "max_tokens": 2048}),
        "sha256": file_digest(path), "parent_provenance_sha256": file_digest(args.provenance),
        "parent_replay_sha256": file_digest(args.source), "pins": parent["pins"],
        "processor_sha256": file_digest(Path(__file__)), "statistics": statistics,
        "selection": "Original within-source seeded order; all <=2048-token instructions; "
                     "first whole prose documents reaching one-third of instruction tokens.",
        "interleaving": "Choose the non-exhausted source with least served tokens / target weight.",
        "instruction_rendering": "Unchanged checkpoint-native chat text from the pinned parent.",
        "limitations": [
            "The short-document restriction changes the replay population.",
            "The repair jointly changes neutral rendering and replay mixture; it does not isolate their causes.",
            "Alignment may append a small recut replay tail; its size must be recorded.",
        ],
    }
    atomic_json(args.output / "replay-provenance.json", provenance)
    print(statistics)


if __name__ == "__main__":
    main()
