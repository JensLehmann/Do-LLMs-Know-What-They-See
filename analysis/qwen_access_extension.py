"""Prepare the Qwen access/reasoning extension without reading model outcomes.

The historical OLMo messages are reused byte-for-byte. Tokenization and native
chat rendering are model-specific and must be qualified before GPU inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PANEL_SHA = "f9892e3e772e764c649f6523f02d7be5d7259ecad16c394320331454a92b4aef"
SOURCE_SHA = "127951f3883282e48c577cfca6c2ccd185d186979f586a45952b4948d3993db3"
TASKS_SHA = "27f951efd347534741f89dc6d3f3e2362b51edfdd6557e65ff56d1d199b6813a"
ROTATIONS = (1, 2, 5, 0, 4, 3)
CELLS = ((64, 0), (64, 4), (64, 16), (256, 0), (256, 4), (256, 16))
LABELS = ["original"] + [f"run-{i:02d}" for i in range(6)]
FALLBACK_LABELS = ["original", "run-00", "run-02", "run-05"]
CORE_VARIANTS = {"baseline_plain", "labeled_after_letter", "supplied_name"}
CATEGORIES = ("not at all familiar", "slightly familiar", "moderately familiar",
              "very familiar", "extremely familiar")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()).hexdigest()


def load_legacy(path):
    if sha(path) != SOURCE_SHA:
        raise ValueError("Historical diagnostic source differs.")
    spec = importlib.util.spec_from_file_location("_frozen_olmo_access", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assignments(base):
    return {f"run-{i:02d}": dict(zip(("entity_dose", "fact_dose"),
                                   CELLS[(base + rotation) % 6]))
            for i, rotation in enumerate(ROTATIONS)}


def task_record(case, spec, arm):
    row = {k: copy.deepcopy(spec[k]) for k in (
        "variant", "messages", "score_mode", "max_new_tokens",
        "options", "candidate", "correct_code"
    )}
    row.update(
        task_id=f"{arm}:{case['unit_id']}:{spec['variant']}",
        unit_id=case["unit_id"], cohort=case["cohort"],
        relation=case["relation"], target=case["target"],
        aliases=case["aliases"], assignments=case["assignments"],
        arm=arm, thinking=arm == "thinking",
        original_message_sha256=digest(spec["messages"]),
        source_cap=spec["max_new_tokens"], dynamic=False,
    )
    if arm != "legacy":
        row["max_new_tokens"] = 4096
    row["core"] = (row["variant"] in CORE_VARIANTS
                   or row["variant"].startswith("verify_"))
    return row


def prepare(panel_path, source_path, main_tasks_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh output; never replace a frozen packet.")
    if sha(panel_path) != PANEL_SHA or sha(main_tasks_path) != TASKS_SHA:
        raise ValueError("Historical panel or Qwen main task identity differs.")
    legacy = load_legacy(source_path)
    panel = json.loads(Path(panel_path).read_text())
    cases = []
    historical = {}
    for old in panel["cases"]:
        case = {k: copy.deepcopy(old[k]) for k in (
            "unit_id", "cohort", "relation", "base_cell", "question", "target",
            "options", "aliases"
        )}
        if case["cohort"] == "general":
            for key in ("filler", "unrelated_names", "unrelated_source_units"):
                case[key] = copy.deepcopy(old[key])
            case["assignments"] = assignments(case["base_cell"])
            if case["assignments"] != old["assignments"]:
                raise ValueError("The saved Qwen rotation does not match this panel.")
        else:
            case["assignments"] = {}
        expected_specs = legacy.static_specs(case)
        for a, b in zip(expected_specs, old["static_specs"], strict=True):
            if any(a[k] != b[k] for k in a):
                raise ValueError("Historical prompt construction differs.")
        historical[case["unit_id"]] = expected_specs
        cases.append(case)
    general = [c for c in cases if c["cohort"] == "general"]
    known = [c for c in cases if c["cohort"] == "known"]
    if len(general) != 96 or len(known) != 32:
        raise ValueError("Wrong historical populations.")
    if set(Counter((c["relation"], c["base_cell"]) for c in general).values()) != {1}:
        raise ValueError("Must retain one case per relation/base cell.")
    for label in LABELS[1:]:
        if Counter(c["assignments"][label]["fact_dose"] for c in general) != {0: 32, 4: 32, 16: 32}:
            raise ValueError("Wrong exposure balance.")
    by_id = {c["unit_id"]: c for c in cases}
    main = [json.loads(line) for line in Path(main_tasks_path).read_text().splitlines() if line]
    exposure = [t for t in main if t["task"] == "exposure" and t["unit_id"] in by_id]
    controls = [t for t in main if t["task"] in ("frequency_control", "instruction_control")]
    if len(exposure) != 576 or len(controls) != 144:
        raise ValueError("Wrong familiarity or control coverage.")
    if set(Counter(t["unit_id"] for t in exposure).values()) != {6}:
        raise ValueError("Each fact needs all six familiarity questions.")
    rows = []
    for arm in ("legacy", "nonthinking_long", "thinking"):
        for case in cases:
            specs = copy.deepcopy(historical[case["unit_id"]])
            # Ordinary-fact verification is an explicit addition in both
            # long-budget arms; the historical legacy panel is unchanged.
            if arm != "legacy" and case["cohort"] == "known":
                for code, candidate in case["options"].items():
                    specs.append(legacy.spec(
                        case, "verify_" + code,
                        case["question"] + "\n\nProposed answer: " + candidate
                        + ".\nIs this answer correct? Return exactly Yes or No.",
                        mode="binary", candidate=candidate,
                    ))
            rows.extend(task_record(case, spec, arm) for spec in specs)
            if case["cohort"] == "general":
                own = legacy.own_spec(case, "")
                row = task_record(case, own, arm)
                row.update(dynamic=True,
                           depends_on=f"{arm}:{case['unit_id']}:baseline_plain",
                           previous_answer_policy=(
                               "historical_raw_response_no_repair" if arm == "legacy"
                               else "completed_final_answer_only_no_reasoning_trace"))
                # An empty placeholder is never a valid inference prompt.
                row["messages"] = None
                row["followup_user_message"] = own["messages"][-1]["content"]
                rows.append(row)
        if arm == "legacy":
            continue
        for task in exposure + controls:
            familiar = task["task"] == "exposure"
            case = by_id.get(task["unit_id"])
            row = {
                "task_id": f"{arm}:{task['task_id']}",
                "unit_id": task["unit_id"], "relation": case["relation"] if case else None,
                "cohort": "general" if familiar else "procedure_control",
                "assignments": case["assignments"] if case else {},
                "target": task.get("reference"), "aliases": {},
                "variant": f"familiarity:{task['task_id']}" if familiar else task["task"],
                "messages": [{"role": "user", "content": task["prompt"]}],
                "score_mode": "familiarity" if familiar else
                              ("code" if task["options"] else "exact_control"),
                "options": task["options"], "option_values": task.get("option_values", {}),
                "correct_code": task.get("correct"), "reference": task.get("reference"),
                "source_task": copy.deepcopy(task),
                "max_new_tokens": 4096, "source_cap": task["max_new_tokens"],
                "source_task_sha256": digest(task),
                "arm": arm, "thinking": arm == "thinking", "core": True, "dynamic": False,
            }
            rows.append(row)
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated task identity.")
    counts = dict(Counter(r["arm"] for r in rows))
    core = dict(Counter(r["arm"] for r in rows if r["core"] and r["arm"] != "legacy"))
    if counts != {"legacy": 2592, "nonthinking_long": 3440, "thinking": 3440}:
        raise ValueError(f"Task counts differ: {counts}")
    if core != {"nonthinking_long": 1616, "thinking": 1616}:
        raise ValueError(f"Core counts differ: {core}")
    # Paired long-budget arms differ only in arm/identity/thinking fields.
    for a, b in zip([r for r in rows if r["arm"] == "nonthinking_long"],
                    [r for r in rows if r["arm"] == "thinking"], strict=True):
        a, b = copy.deepcopy(a), copy.deepcopy(b)
        for row in (a, b):
            for key in ("arm", "thinking", "task_id", "depends_on"):
                row.pop(key, None)
        if a != b:
            raise ValueError("Thinking comparison changes an item or scoring rule.")
    output.mkdir(parents=True)
    (output / "tasks.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    (output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    manifest = {
        "status": "semantic_packet_prepared_no_inference",
        "model": MODEL, "revision": REVISION,
        "models": LABELS, "fallback_models": FALLBACK_LABELS,
        "source_panel_sha256": PANEL_SHA, "legacy_source_sha256": SOURCE_SHA,
        "main_tasks_sha256": TASKS_SHA, "preparation_source_sha256": sha(__file__),
        "cases": {"general": 96, "ordinary": 32}, "per_checkpoint": counts,
        "core_per_checkpoint": core,
        "full_generations": sum(counts.values()) * len(LABELS),
        "fallback_generations": counts["legacy"] * len(LABELS) + sum(core.values()) * len(FALLBACK_LABELS),
        "runtime_freeze_required": True,
        "files": {n: sha(output / n) for n in ("tasks.jsonl", "cases.json")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def final_answer(tokens, *, thinking, max_new_tokens, eos_ids, close_think_id, decode):
    """Keep censoring separate from completed malformed or wrong responses."""
    ended = bool(tokens and tokens[-1] in eos_ids)
    if not ended and len(tokens) >= max_new_tokens:
        return {"status": "truncated", "final_text": None, "correct": None}
    if not ended:
        return {"status": "execution_incomplete", "final_text": None, "correct": None}
    body = list(tokens[:-1])
    if thinking:
        ends = [i for i, t in enumerate(body) if t == close_think_id]
        if len(ends) != 1:
            return {"status": "missing_or_ambiguous_final_boundary", "final_text": None,
                    "correct": None}
        body = body[ends[0] + 1:]
    elif close_think_id in body:
        return {"status": "unexpected_thinking_boundary", "final_text": None, "correct": None}
    return {"status": "completed", "final_text": decode(body).strip()}


def accuracy_accounting(records):
    """Do not silently discard truncated results or equate them with wrong answers."""
    total = len(records)
    truncated = sum(r["status"] == "truncated" for r in records)
    if any(r["status"] == "execution_incomplete" for r in records):
        raise ValueError("Execution failures must be resolved before analysis.")
    completed = total - truncated
    correct = sum(r.get("correct") is True for r in records)
    return {
        "scheduled": total, "truncated": truncated, "completed": completed,
        "completed_accuracy": correct / completed if completed else None,
        "confirmed_correct_fraction": correct / total if total else None,
        "truncation_bounds": [correct / total, (correct + truncated) / total] if total else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--main-tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.panel, args.legacy_source, args.main_tasks, args.output), indent=2))


if __name__ == "__main__":
    main()
