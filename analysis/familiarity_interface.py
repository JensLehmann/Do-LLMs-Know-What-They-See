"""Freeze the bounded, generated-category familiarity interface diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.prompts import RATINGS

NAMESPACE = "familiarity-interface-20261031-v1"
MODELS = ("original32B",) + tuple(f"run-{run:02d}" for run in range(6))
MAX_NEW_TOKENS = 8
BOOTSTRAP_DRAWS = 5000
CODE_INSTRUCTION = (
    "Return only the single uppercase letter identifying your chosen option. "
    "Do not include the colon, option text, explanation, or punctuation."
)
CATEGORY_INSTRUCTION = (
    "Return only the exact category text identifying your chosen option. "
    "Do not include a letter code, explanation, or punctuation."
)
MAPPING_FORMS = {
    "category_to_letter": (
        'The intended familiarity category is "{category}". Which letter identifies '
        "that category in the list below?",
        'Use the category "{category}" as the supplied answer. Find its letter '
        "in the list below.",
    ),
    "letter_to_category": (
        'The intended option letter is "{letter}". Which familiarity category '
        "does that letter identify in the list below?",
        'Use the letter "{letter}" as the supplied answer. Find its category text '
        "in the list below.",
    ),
}
SOURCE_FILES = (
    "analysis/familiarity_interface.py",
    "analysis/familiarity_interface_runtime.py",
    "analysis/familiarity_interface_report.py",
    "exposurelab/runtime.py",
    "exposurelab/io.py",
    "exposurelab/checkpoints.py",
    "exposurelab/prompts.py",
)
ANALYSIS_SPECIFICATION = """Post hoc bounded interface diagnostic, frozen before new inference.
The population is the existing outcome-independent 384-fact matched-control subset:
four test units in every relation/base-assignment stratum. All seven fixed models,
three stems and two assertion wordings are retained. Each response has a fresh context.

The paired interface endpoint compares generated direct-category scores with saved
generated coded-category scores for the same model, unit, stem and assertion wording.
It never substitutes an expected-category score. Scores are category rank / 4.
The original coded parser is unchanged: the saved stripped response must equal an
uppercase option letter. Direct categories use casefold and whitespace collapse;
only one complete canonical category phrase is accepted. No punctuation, wrapper,
letter code, substring, or prose recovery is accepted. Failed/invalid responses stay
in the denominator and raw responses remain available.

Collapse the six prompts within each unit before inference on uncertainty. The paired
available-case score averages only prompts valid in both interfaces, separately for
each interface. A unit without such prompts is missing, not zero. Also report each
interface's marginal valid-response mean, complete-six-prompt sensitivity, paired
and marginal validity, and full-cohort bounds assigning each invalid score any value
in [0,1]. For direct-minus-coded bounds, use direct lower minus coded upper and vice
versa, including cases where exactly one interface is invalid.

Trained-model exposure contrasts are F4-F0, F16-F0, and F16-F4, averaging equally
over M64 and M256. The encounter contrasts and repetition contrast stay separate.
Report these for the paired scores in each interface and their difference of
contrasts, plus marginal scores and full-cohort bounds. Overall interface effects,
exposure cells, stem and wording summaries, category distributions, raw-response
counts, and control accuracy/validity are all reported. Do not select a better stem
or exclude a model. Original-model summaries use unit resampling only; its untrained
assignment cells are bookkeeping, not received exposure.

Use 5000 fixed-seed draws in namespace familiarity-interface-20261031-v1.
Sample units with replacement within relation/base-assignment stratum, sharing the
same unit weights across interfaces, stems, wordings and models. Independently
resample the six trained runs with replacement and equal weights. Relation/cell
means remain equally weighted. Report percentile 95% intervals and run estimates;
these are descriptive finite-run intervals, with no zero-null decision or selective
testing. A missing cell or nonfinite bootstrap draw leaves its interval undefined;
report the failure count and never silently discard a draw. Per-model and original
intervals hold the checkpoint fixed and use the same stratified unit weights.

Mapping controls balance five categories and five label positions, with two fixed
forms in each direction (100 per model). Each category/position combination is a
block of four responses. Use shared resampling of these 25 blocks across models and
resample six trained runs for aggregate control intervals. Invalid controls count
as incorrect and have separate validity counts. Controls show response mechanics
under an explicitly supplied answer, not ground truth about internal familiarity.

The smoke panel uses synthetic assertions and separate IDs. It cannot enter measured
analysis. No result alone identifies an internal belief state or changes the
unchanged main expected-category endpoint. Direction, invalids and failed controls
must be reported whether favorable, null or contrary.
"""


def stable_identity(identity):
    if identity.get("experiment_provenance_sha256"):
        return {"experiment_provenance_sha256": identity["experiment_provenance_sha256"]}
    if identity.get("model") and identity.get("revision"):
        return {"model": identity["model"], "revision": identity["revision"]}
    raise ValueError("Incomplete model identity.")


def parse_category(response):
    if not isinstance(response, str):
        raise ValueError("Keep raw responses as text.")
    normalized = " ".join(response.casefold().split())
    return normalized if normalized in RATINGS else None


def score_response(task, response):
    if task["response_format"] == "category":
        category = parse_category(response)
        valid = category is not None
        return {
            "valid": valid, "category": category,
            "score": RATINGS.index(category) / 4 if valid else None,
            "correct": category == task["reference"] if task["kind"] == "mapping" else None,
        }
    stripped = response.strip()
    valid = stripped in tuple("ABCDE")
    return {
        "valid": valid, "category": task["options"].get(stripped) if valid else None,
        "score": None, "correct": stripped == task["reference"],
    }


def direct_task(original, unit):
    if original["task"] != "exposure" or list(original["options"]) != list("ABCDE"):
        raise ValueError("Require an original five-category familiarity task.")
    if set(original["options"].values()) != set(RATINGS):
        raise ValueError("Familiarity categories differ.")
    choices = "\n".join(f"{k}: {v}" for k, v in original["options"].items())
    suffix = "\n\n" + choices + "\n\n" + CODE_INSTRUCTION
    if not original["prompt"].endswith(suffix):
        raise ValueError("Original prompt does not match the frozen coded format.")
    stem_assertion = original["prompt"][:-len(suffix)]
    match = re.fullmatch(re.escape(unit.unit_id) + r":exposure:t([01]):w([012])",
                         original["task_id"])
    if match is None:
        raise ValueError("Unexpected original familiarity task identifier.")
    assertion_wording, stem = map(int, match.groups())
    return {
        "task_id": original["task_id"] + ":direct-category-v1",
        "unit_id": unit.unit_id, "relation": unit.relation, "base_cell": unit.base_cell,
        "split": "diagnostic", "panel": "measured", "kind": "direct",
        "source_task_id": original["task_id"],
        "source_prompt_sha256": digest(original["prompt"]),
        "stem": stem, "assertion_wording": assertion_wording,
        "category_order": list(original["options"].values()),
        "source_options": original["options"], "response_format": "category",
        "prompt": stem_assertion + "\n\n" + "\n".join(original["options"].values())
                  + "\n\n" + CATEGORY_INSTRUCTION,
        "reference": None, "reference_supplied": False, "options": {},
        "prompt_mode": "chat", "max_new_tokens": MAX_NEW_TOKENS,
    }


def mapping_tasks():
    rows = []
    for category_index, category in enumerate(RATINGS):
        for position, letter in enumerate("ABCDE"):
            order = [RATINGS[(i - position + category_index) % 5] for i in range(5)]
            options = dict(zip("ABCDE", order, strict=True))
            choices = "\n".join(f"{key}: {value}" for key, value in options.items())
            for direction, forms in MAPPING_FORMS.items():
                for form, template in enumerate(forms):
                    text = direction == "letter_to_category"
                    rows.append({
                        "task_id": f"familiarity-map:c{category_index}:p{position}:{direction}:f{form}",
                        "unit_id": f"familiarity-map:c{category_index}:p{position}",
                        "split": "diagnostic", "panel": "measured", "kind": "mapping",
                        "direction": direction, "instruction_form": form,
                        "intended_category": category, "label_position": position,
                        "response_format": "category" if text else "letter",
                        "prompt": template.format(category=category, letter=letter)
                                  + "\n\n" + choices + "\n\n"
                                  + (CATEGORY_INSTRUCTION if text else CODE_INSTRUCTION),
                        "reference": category if text else letter, "reference_supplied": True,
                        "options": options, "prompt_mode": "chat",
                        "max_new_tokens": MAX_NEW_TOKENS,
                    })
    return rows


def smoke_tasks():
    from exposurelab.prompts import EXPOSURE_WORDING
    rows = []
    for wording, assertion in enumerate((
        "The capital of Exampleland is Sampletown.",
        "Sampletown is the capital city of Exampleland.",
    )):
        for stem, question in enumerate(EXPOSURE_WORDING):
            rows.append({
                "task_id": f"familiarity-smoke:assertion:t{wording}:w{stem}",
                "unit_id": "familiarity-smoke:assertion", "split": "smoke", "panel": "smoke",
                "kind": "direct", "response_format": "category", "reference": None,
                "reference_supplied": False, "options": {}, "prompt_mode": "chat",
                "max_new_tokens": MAX_NEW_TOKENS,
                "prompt": question + "\n\n" + assertion + "\n\n" + "\n".join(RATINGS)
                          + "\n\n" + CATEGORY_INSTRUCTION,
            })
    for task in mapping_tasks():
        if task["label_position"] == 2 and task["instruction_form"] == 0:
            rows.append({**task, "task_id": "smoke:" + task["task_id"],
                         "unit_id": "smoke:" + task["unit_id"], "panel": "smoke", "split": "smoke"})
    return rows


def source_hashes():
    root = Path(__file__).resolve().parent.parent
    return {name: file_digest(root / name) for name in SOURCE_FILES}


def verify_packet(inputs, *, verify_source=True):
    manifest = read_json(inputs / "manifest.json")
    for name, expected in manifest["files"].items():
        if file_digest(inputs / name) != expected:
            raise ValueError("Frozen input changed: " + name)
    protocol = read_json(inputs / "protocol.json")
    if protocol["status"] != "frozen_before_diagnostic_inference":
        raise ValueError("Diagnostic protocol must be frozen.")
    if verify_source and protocol["source_files_sha256"] != source_hashes():
        raise ValueError("Frozen diagnostic source changed.")
    return protocol, manifest


def saved_coded_comparator(study, original_tasks, tasks, main_report):
    from analysis.expanded_inputs import PROTOCOL_SHA, TASKS_SHA
    from analysis.expanded_scoring import verify_prediction
    report = read_json(main_report / "report.json")
    completion = read_json(main_report / "complete.json")
    if (completion["status"] != "complete_verified_expanded_behavioral_report"
            or file_digest(main_report / "report.json") != completion["report_sha256"]
            or file_digest(main_report / "unit-observations.jsonl") != completion["observations_sha256"]):
        raise ValueError("Main report is not the completed verified report.")
    selected = {t["source_task_id"]: t for t in tasks if t["kind"] == "direct"}
    result, models, bindings = [], {}, {}
    for model in MODELS:
        shards, seen, declared = set(), set(), set()
        folder = study / "evaluation-v4" / model
        expected_identity = (
            {"model": read_json(study / "training-policy-v4.json")["model"],
             "revision": read_json(study / "training-policy-v4.json")["revision"]}
            if model == "original32B" else
            {"experiment_provenance_sha256":
             report["checkpoint_proofs"][model]["model_provenance_sha256"]})
        bindings[model] = []
        for path in sorted(folder.glob("shard-*/predictions.jsonl")):
            metadata = read_json(path.parent / "metadata.json")
            complete = read_json(path.parent / "complete.json")
            shard, count = metadata["shard"], metadata["shards"]
            if (complete["status"] != "complete" or metadata["tasks_sha256"] != TASKS_SHA
                    or metadata["protocol_sha256"] != PROTOCOL_SHA
                    or complete["metadata_sha256"] != digest(metadata)
                    or complete["predictions_sha256"] != file_digest(path)
                    or stable_identity(metadata["model"]) != expected_identity
                    or metadata["prompt_mode"] != "chat" or shard in shards):
                raise ValueError("Saved coded response provenance differs.")
            rows = list(read_jsonl(path))
            if ([r["task_id"] for r in rows] != list(original_tasks)[shard::count]
                    or len(rows) != complete["tasks"]):
                raise ValueError("Saved coded response coverage differs.")
            shards.add(shard)
            declared.add(count)
            for row in rows:
                if row["task_id"] not in selected:
                    continue
                task = original_tasks[row["task_id"]]
                verify_prediction(task, row)
                if row["task_id"] in seen:
                    raise ValueError("Duplicate saved coded response.")
                seen.add(row["task_id"])
                category = task["options"].get(row["response"])
                result.append({
                    "model": model, "source_task_id": row["task_id"], "unit_id": task["unit_id"],
                    "response": row["response"], "valid": row["valid_label"], "category": category,
                    "score": task["option_values"].get(row["response"]),
                })
            bindings[model].append({
                "shard": shard, "shards": count,
                "predictions_sha256": complete["predictions_sha256"],
                "metadata_digest": complete["metadata_sha256"],
                "complete_sha256": file_digest(path.parent / "complete.json"),
            })
        if len(declared) != 1 or shards != set(range(next(iter(declared)))) or seen != set(selected):
            raise ValueError("All saved coded tasks and shards are required.")
        models[model] = expected_identity
    return sorted(result, key=lambda x: (x["model"], x["source_task_id"])), models, bindings, completion


def prepare(study, selection_manifest, main_report, output):
    from analysis.expanded_inputs import load_frame
    from analysis.main_confidence_controls import select_units
    from exposurelab.design import assigned_cell
    if output.exists():
        raise FileExistsError("Use a fresh immutable diagnostic input directory.")
    design, units, _, original, grouped, _, _, _ = load_frame(study)
    selected = select_units(units)
    saved_selection = read_json(selection_manifest)
    if saved_selection["selected_unit_ids"] != [u.unit_id for u in selected] or len(selected) != 384:
        raise ValueError("The existing outcome-independent matched selection changed.")
    if set(Counter((u.relation, u.base_cell) for u in selected).values()) != {4}:
        raise ValueError("Require four units in every relation/base-cell stratum.")
    tasks = [direct_task(task, unit) for unit in selected
             for task in sorted(grouped[unit.unit_id].values(), key=lambda t: t["task_id"])
             if task["task"] == "exposure"]
    if len(tasks) != 2304:
        raise ValueError("Require all six original familiarity tasks per selected unit.")
    tasks += mapping_tasks()
    if len({t["task_id"] for t in tasks}) != 2404:
        raise ValueError("Diagnostic task coverage differs.")
    comparator, models, bindings, completion = saved_coded_comparator(
        study, original, tasks, main_report)
    # Shared runtime is the exact frozen loader/chat implementation, without edits.
    for name in SOURCE_FILES:
        if name.startswith("exposurelab/") and (
                file_digest(study / "runtime-source-v4" / name) != source_hashes()[name]):
            raise ValueError("Shared runtime differs from the original frozen evaluator.")
    protocol = {
        "schema": 1, "protocol_id": NAMESPACE, "status": "frozen_before_diagnostic_inference",
        "models": models, "model_order": list(MODELS), "units": 384,
        "direct_tasks_per_model": 2304, "mapping_tasks_per_model": 100,
        "total_measured_responses": 16828, "smoke_tasks_per_model": 16,
        "max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "prompt_mode": "chat",
        "generation": "Original native chat template and greedy model.generate defaults; "
                      "explicit eight-new-token cap and EOS padding. No forced category decoding.",
        "categories": list(RATINGS), "category_instruction": CATEGORY_INSTRUCTION,
        "mapping_forms": MAPPING_FORMS, "category_parser": "casefold_whitespace_collapse_exact_phrase",
        "letter_parser": "outer_whitespace_strip_exact_uppercase_A_to_E",
        "required_runtime": {"torch": "2.13.0+cu130", "transformers": "4.57.1"},
        "tokenizer_gate": "All five bare and leading-space category phrases, plus one EOS token, "
                          "must fit eight tokens using the actual model tokenizer; "
                          "native chat template must be present. Audit every checkpoint.",
        "source_files_sha256": source_hashes(),
        "source_selection_manifest_sha256": file_digest(selection_manifest),
        "source_main_report_sha256": completion["report_sha256"],
        "source_main_tasks_sha256": file_digest(study / "evaluation-inputs-balanced-v1/tasks.jsonl"),
        "source_design_sha256": file_digest(study / "design/manifest.json"),
        "saved_coded_bindings": bindings,
        "selection": saved_selection["selection"],
        "analysis_specification": ANALYSIS_SPECIFICATION,
        "analysis_specification_sha256": digest(ANALYSIS_SPECIFICATION),
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed_namespace": NAMESPACE,
        "design": asdict(design),
    }
    unit_rows = [{**asdict(unit), "assigned_cells": {
        f"run-{run:02d}": list(assigned_cell(design, unit, run)) for run in range(6)}}
        for unit in selected]
    write_jsonl(output / "tasks.jsonl", tasks)
    write_jsonl(output / "smoke-tasks.jsonl", smoke_tasks())
    write_jsonl(output / "units.jsonl", unit_rows)
    write_jsonl(output / "coded-comparator.jsonl", comparator)
    atomic_json(output / "protocol.json", protocol)
    (output / "ANALYSIS.md").write_text(ANALYSIS_SPECIFICATION)
    atomic_json(output / "manifest.json", {
        "status": "frozen_before_diagnostic_inference", "protocol_id": NAMESPACE,
        "files": {name: file_digest(output / name) for name in (
            "tasks.jsonl", "smoke-tasks.jsonl", "units.jsonl", "coded-comparator.jsonl",
            "protocol.json", "ANALYSIS.md")},
        "selected_unit_ids": [u.unit_id for u in selected], "measured_tasks_per_model": 2404,
        "total_measured_responses": 16828, "no_new_model_outputs_used_to_prepare": True,
    })
    print(f"Frozen {len(tasks)} measured tasks per model and {len(comparator)} saved coded responses.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--main-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.study, args.selection_manifest, args.main_report, args.output)


if __name__ == "__main__":
    main()
