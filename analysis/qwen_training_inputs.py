"""Prepare a new non-thinking Qwen source/data variant without modifying OLMo artifacts.

All stages are CPU-only. Run the render/prepare pipeline on the remote compute
host: full main-design preparation is deliberately not a laptop-sized workload.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import random
import shutil

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, stable_seed, write_jsonl
from exposurelab.qwen_chat import (
    MODEL_ID, MODEL_REVISION, NONTHINKING_KWARGS, render_nonthinking, rendering_receipt,
)


PILOT_NAME = "qwenpilot16"
PILOT_SEED = 2026110301
MAIN_UNITS_SHA = "3b38a80b99aa6e442bc8323709708933b8e9bb33d4919488eef0870f71586ad2"
MAIN_ROTATIONS = [1, 2, 5, 0, 4, 3]
MAIN_TASKS_SHA = "11bee2cd8b7161939fffe53d33646b3848237d163f5412c8d66127a93b36bfd2"
CONTROL_COUNTS = {
    "frequency_control": 48, "instruction_control": 96,
    "new_option_code": 384, "new_supplied_name_to_code": 384,
}


def load_tokenizer(source, revision=MODEL_REVISION):
    from transformers import AutoTokenizer
    kwargs = {"trust_remote_code": False, "local_files_only": True}
    if not Path(source).is_dir():
        kwargs["revision"] = revision
    return AutoTokenizer.from_pretrained(source, **kwargs)


def verified_variant():
    root = Path(__file__).resolve().parents[1]
    path = root / "source-variant.json"
    if not path.is_file():
        raise ValueError("Run this stage from the newly materialized Qwen source tree")
    record = read_json(path)
    if (record.get("kind") != "balanced_chat" or record.get("catalogue") != "expanded16"
            or record["templates"]["model"] != MODEL_ID
            or record["templates"]["revision"] != MODEL_REVISION
            or record["templates"].get("chat_template_kwargs") != NONTHINKING_KWARGS):
        raise ValueError("Source variant is not the pinned non-thinking Qwen design")
    for name, expected in record["files"].items():
        if file_digest(root / name) != expected:
            raise ValueError("Materialized source changed: " + name)
    return root, record


def bootstrap(tokenizer_source, output):
    """Materialize package sources only; leave all existing source trees intact."""
    from exposurelab.qa_rendering import (
        QA_TEMPLATES, serialize_qa_templates, serialize_pair_qa_templates,
    )
    from exposurelab.relation_expansion import EXTRA_QA_TEMPLATES
    from exposurelab.source_variant import materialize
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a fresh Qwen input root")
    tokenizer = load_tokenizer(tokenizer_source)
    receipt = rendering_receipt(tokenizer)
    formatter = lambda messages: render_nonthinking(tokenizer, messages)
    templates = {
        "schema": 1, "model": MODEL_ID, "revision": MODEL_REVISION,
        "chat_template_sha256": receipt["chat_template_sha256"],
        "chat_template_kwargs": dict(NONTHINKING_KWARGS),
        "qa_templates": serialize_qa_templates(
            formatter, {**QA_TEMPLATES, **EXTRA_QA_TEMPLATES}),
        "pair_templates": serialize_pair_qa_templates(formatter),
        "rendering_receipt": receipt,
    }
    output.mkdir(parents=True)
    atomic_json(output / "templates.json", templates)
    result = materialize(output / "runtime-source", "balanced_chat", templates, "expanded16")
    atomic_json(output / "source-ready.json", {
        "status": "materialized_not_trained",
        "source_variant_files_sha256": result["files_sha256"],
        "templates_sha256": file_digest(output / "templates.json"),
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "next": "Run designs, replay, then pipeline from runtime-source.",
    })
    return result


def build_designs(main_design, main_tasks, output):
    from exposurelab.__main__ import load_design
    from exposurelab.design import Design, _new_name, design_manifest, generate_units
    from exposurelab.relations import BY_KEY, RELATIONS
    _, variant = verified_variant()
    main_design, main_tasks, output = Path(main_design), Path(main_tasks), Path(output)
    if output.exists():
        raise FileExistsError("Preserve existing design preparation")
    design, units = load_design(main_design)
    parent_manifest = read_json(main_design / "manifest.json")
    if (design.name != "expanded16" or design.units != 3456 or design.seed != 20261026
            or parent_manifest["units_sha256"] != MAIN_UNITS_SHA
            or parent_manifest["rotation_schedule"] != MAIN_ROTATIONS
            or len(RELATIONS) != 16 or file_digest(main_tasks) != MAIN_TASKS_SHA):
        raise ValueError("The archived main design or task frame differs")
    output.mkdir(parents=True)
    main_out = output / "main-design"
    main_out.mkdir()
    for filename in ("manifest.json", "units.jsonl"):
        shutil.copyfile(main_design / filename, main_out / filename)
    stems = {" ".join(name.split()[:2]) for unit in units for name in unit.entities}
    pilot_design = Design(PILOT_NAME, 384, PILOT_SEED)
    pilot_units = generate_units(pilot_design)
    used = set(stems)
    rng = random.Random(stable_seed(PILOT_SEED, PILOT_NAME, "disjoint-main-names"))
    renamed = []
    for unit in pilot_units:
        relation = BY_KEY[unit.relation]
        renamed.append(replace(
            unit,
            subject=_new_name(rng, relation.subject_type, used),
            objects=tuple(_new_name(rng, relation.object_type, used) for _ in range(4)),
        ))
    pilot_stems = {" ".join(name.split()[:2]) for unit in renamed for name in unit.entities}
    if stems & pilot_stems or len(pilot_stems) != 384 * 5:
        raise ValueError("Pilot/main entity stems overlap or repeat")
    pilot_out = output / "pilot-design"
    write_jsonl(pilot_out / "units.jsonl", (asdict(unit) for unit in renamed))
    atomic_json(pilot_out / "manifest.json", design_manifest(pilot_design, renamed))
    for destination, role, d in ((main_out, "main", design), (pilot_out, "pilot", pilot_design)):
        atomic_json(destination / "qwen-input-design.json", {
            "status": "new_qwen_input_design_not_trained", "role": role,
            "source_variant_files_sha256": variant["files_sha256"],
            "parent_main_manifest_sha256": file_digest(main_design / "manifest.json"),
            "parent_main_units_sha256": file_digest(main_design / "units.jsonl"),
            "design": asdict(d),
            "main_stem_exclusion": role == "pilot",
            "excluded_main_stem_count": len(stems) if role == "pilot" else None,
        })
    main_tasks_out = output / "main-tasks"
    main_tasks_out.mkdir()
    shutil.copyfile(main_tasks, main_tasks_out / "tasks.jsonl")
    atomic_json(main_tasks_out / "manifest.json", {
        "status": "copied_frozen_main_tasks", "tasks_sha256": MAIN_TASKS_SHA,
        "source": "archived_main_task_bytes", "units": 1728, "tasks": 28560,
    })
    pilot_tasks = build_pilot_tasks(pilot_out, main_tasks, output / "pilot-tasks")
    summary = {
        "status": "designs_and_tasks_frozen_before_training",
        "main_units": 3456, "pilot_units": 384, "pilot_test_units": 192,
        "pilot_tasks": pilot_tasks["tasks"],
        "main_design_preserved_byte_for_byte": True,
        "main_name_stems_excluded_from_pilot": len(stems),
        "pilot_manifest_sha256": file_digest(pilot_out / "manifest.json"),
        "pilot_units_file_sha256": file_digest(pilot_out / "units.jsonl"),
        "source_variant_files_sha256": variant["files_sha256"],
    }
    atomic_json(output / "designs-ready.json", summary)
    return summary


def build_pilot_tasks(pilot_design, main_tasks, output):
    from analysis.development_followup import probability_prompt
    from analysis.revised_instrument import revised_tasks
    from exposurelab.__main__ import load_design
    from exposurelab.prompts import Task, unit_tasks
    from exposurelab.relations import BY_KEY
    design, units = load_design(pilot_design)
    rows = []
    for unit in units:
        if unit.split != "test":
            continue
        rows.extend(unit_tasks(unit, design.seed))
        question = BY_KEY[unit.relation].question.format(s=unit.subject)
        rows.append(Task(
            unit.unit_id + ":prospective-numeric", unit.unit_id, unit.split,
            "prospective_numeric", probability_prompt(question),
            {}, {}, None, None, 0).to_dict())
        rows.append(Task(
            unit.unit_id + ":answer-free-plain", unit.unit_id, unit.split,
            "answer_free_plain", question, {}, {}, None, unit.target, 0).to_dict())
    rows = revised_tasks(rows, "letter_only")
    controls = [row for row in read_jsonl(main_tasks) if row["task"] in CONTROL_COUNTS]
    if Counter(row["task"] for row in controls) != CONTROL_COUNTS:
        raise ValueError("Original controls differ from the 912-task inventory")
    rows.extend(controls)
    if len(rows) != 3984 or len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected pilot task coverage")
    write_jsonl(Path(output) / "tasks.jsonl", rows)
    record = {
        "status": "frozen_pilot_tasks_no_inference", "units": 192, "tasks": len(rows),
        "design_manifest_sha256": file_digest(Path(pilot_design) / "manifest.json"),
        "tasks_sha256": file_digest(Path(output) / "tasks.jsonl"),
        "task_counts": dict(Counter(row["task"] for row in rows)),
        "control_tasks_copied_exactly": 912, "parent_main_tasks_sha256": file_digest(main_tasks),
        "selected_format": "letter_only", "short_mc_added_by": "qwen_behavior prepare-pilot",
        "generator_sha256": file_digest(Path(__file__)),
    }
    atomic_json(Path(output) / "manifest.json", record)
    return record


def rerender_replay(replay, provenance, source_tokenizer, qwen_tokenizer, designs, output,
                    block_size=2048):
    """Use verified structured messages, never marker-string splitting."""
    from exposurelab.__main__ import load_design
    from exposurelab.audit import TextAuditor
    _, variant = verified_variant()
    replay, provenance, output = Path(replay), Path(provenance), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh replay destination")
    parent = read_json(provenance)
    if file_digest(replay) != parent["sha256"]:
        raise ValueError("Pinned replay checksum differs")
    rows = list(read_jsonl(replay))
    parent_model = parent.get("model") or parent.get("pins", {}).get("model")
    if not parent_model or not parent_model.get("revision"):
        raise ValueError("Replay provenance must identify the tokenizer used for its current text")
    old = load_tokenizer(source_tokenizer, revision=parent_model["revision"])
    new = load_tokenizer(qwen_tokenizer)
    receipt = rendering_receipt(new)
    if receipt["chat_template_sha256"] != variant["templates"]["chat_template_sha256"]:
        raise ValueError("Replay tokenizer differs from the source-variant tokenizer")
    all_units = [unit for design in designs for unit in load_design(Path(design))[1]]
    auditor = TextAuditor(all_units)
    result, excluded = [], []
    tokens, documents = Counter(), Counter()
    reconstructed = 0
    for row in rows:
        if digest(row["text"]) != row["text_sha256"]:
            raise ValueError("Parent replay row text hash differs")
        if row["kind"] == "instruction":
            messages = row.get("messages")
            if (not messages or any(message.get("role") not in ("system", "user", "assistant")
                                    or not isinstance(message.get("content"), str)
                                    for message in messages)):
                raise ValueError("Replay lacks recovered structured messages; do not split serialized strings")
            rendered_old = old.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False)
            if rendered_old != row["text"]:
                raise ValueError("Structured messages do not reconstruct the pinned parent text")
            reconstructed += 1
            text = render_nonthinking(new, messages)
        elif row["kind"] == "prose":
            text = row["text"]
        else:
            raise ValueError("Unexpected replay document kind")
        if auditor.inspect(text)[0]:
            raise ValueError("Main or pilot entity appears in replay")
        count = len(new.encode(text, add_special_tokens=False)) + 1
        if not 2 <= count <= block_size:
            excluded.append({"source_id": row["source_id"], "kind": row["kind"],
                             "token_count": count, "reason": "whole_document_length"})
            continue
        result.append({
            **row, "parent_text_sha256": row["text_sha256"], "text": text,
            "text_sha256": digest(text), "token_count": count,
        })
        tokens[row["kind"]] += count
        documents[row["kind"]] += 1
    if reconstructed < 2500 or documents["instruction"] < 2500 or not documents["prose"]:
        raise ValueError("Unexpected replay population change")
    write_jsonl(output / "replay.jsonl", result)
    record = {
        "schema": 1, "source": "qwen_nonthinking_rerender_of_structured_pinned_replay",
        "revision": digest({"parent": file_digest(provenance), "model": MODEL_ID,
                            "revision": MODEL_REVISION, "kwargs": NONTHINKING_KWARGS}),
        "sha256": file_digest(output / "replay.jsonl"),
        "parent_replay_sha256": parent["sha256"],
        "parent_provenance_sha256": file_digest(provenance),
        "parent_model": parent.get("model"), "parent_pins": parent.get("parent_pins", parent.get("pins")),
        "model": {"repository": MODEL_ID, "revision": MODEL_REVISION},
        "chat_template_kwargs": dict(NONTHINKING_KWARGS),
        "chat_template_sha256": receipt["chat_template_sha256"],
        "structured_conversations_reconstructed_exactly": reconstructed,
        "documents": dict(documents), "tokens": dict(tokens),
        "excluded": excluded, "block_size_including_eos": block_size,
        "instruction_fraction": tokens["instruction"] / sum(tokens.values()),
        "prose_text_preserved": True,
        "order": "Original selected order, excluding whole overlength documents",
        "main_and_pilot_name_collision_check": "passed",
    }
    atomic_json(output / "replay-provenance.json", record)
    return record


def prepare_one(spec):
    from exposurelab.__main__ import load_design
    from exposurelab.audit import TextAuditor, audit_passages
    from exposurelab.design import expected_counts, passages
    from exposurelab.packing import pack_documents
    from exposurelab.prepare import interleave_replay
    _, variant = verified_variant()
    design_path, output = Path(spec["design"]), Path(spec["output"])
    marker = read_json(design_path / "qwen-input-design.json")
    if marker["source_variant_files_sha256"] != variant["files_sha256"]:
        raise ValueError("Design belongs to another Qwen source variant")
    if output.exists():
        raise FileExistsError("Prepared output already exists")
    design, units = load_design(design_path)
    run = spec["run"]
    rendered = design_path / f"run-{run:02d}"
    if rendered.exists():
        raise FileExistsError("Rendered run already exists; preserve it")
    write_jsonl(rendered / "passages.jsonl", passages(design, units, run))
    expected = expected_counts(design, units, run)
    atomic_json(rendered / "expected-counts.json", expected)
    audit = audit_passages(design, units, run, read_jsonl(rendered / "passages.jsonl"))
    audit["passages_sha256"] = file_digest(rendered / "passages.jsonl")
    atomic_json(rendered / "text-audit.json", audit)
    tokenizer = load_tokenizer(spec["tokenizer"])
    receipt = rendering_receipt(tokenizer)
    if receipt["chat_template_sha256"] != variant["templates"]["chat_template_sha256"]:
        raise ValueError("Tokenizer differs from frozen templates")
    replay, replay_provenance = Path(spec["replay"]), Path(spec["replay_provenance"])
    provenance = read_json(replay_provenance)
    if (file_digest(replay) != provenance["sha256"]
            or provenance.get("chat_template_kwargs") != NONTHINKING_KWARGS):
        raise ValueError("Replay identity or non-thinking policy differs")
    block_size = spec["block_size"]
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Tokenizer requires EOS")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    auditor = TextAuditor(units)
    background = []
    for row in read_jsonl(replay):
        if auditor.inspect(row["text"])[0]:
            raise ValueError("Experimental entity in replay")
        ids = tokenizer.encode(row["text"], add_special_tokens=False) + [eos]
        if not 2 <= len(ids) <= block_size:
            raise ValueError("Replay is not whole-document eligible; no chunking is permitted")
        background.append(ids)
    if not background:
        raise ValueError("Empty replay")
    counts = {"experimental_tokens": 0, "replay_tokens": 0, "experimental_passages": 0,
              "replay_presentations": 0, "replay_pool_chunks": len(background)}
    stream = interleave_replay(
        read_jsonl(rendered / "passages.jsonl"), background,
        lambda text: tokenizer.encode(text, add_special_tokens=False),
        eos, block_size, spec["replay_ratio"], counts,
    )
    count = write_jsonl(output / "packs.jsonl", pack_documents(stream, block_size, pad))
    write_jsonl(output / "background-packs.jsonl",
                pack_documents(({"token_ids": ids, "record": None} for ids in background),
                               block_size, pad))
    record = {
        "schema": 1, "design": design.name, "run": run,
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "block_size": block_size, "packs": count, "pad_id": pad, "eos_id": eos,
        "counts": counts, "replay_provenance": provenance,
        "replay_tokens_per_experimental_token": spec["replay_ratio"],
        "source_passages_sha256": audit["passages_sha256"],
        "packs_sha256": file_digest(output / "packs.jsonl"),
        "background_packs_sha256": file_digest(output / "background-packs.jsonl"),
        "expected_counts": expected, "requires_cross_run_token_budget_alignment": True,
        "qwen_input_policy": {"kwargs": dict(NONTHINKING_KWARGS),
                              "source_variant_files_sha256": variant["files_sha256"],
                              "whole_replay_documents": True},
    }
    tokenizer.save_pretrained(output / "tokenizer")
    atomic_json(output / "manifest.json", record)
    return {"run": run, "packs": count, "counts": counts}


def mask_one(spec):
    from analysis.reference_masks import prepare
    return prepare(Path(spec["prepared"]), Path(spec["passages"]), Path(spec["output"]),
                   maximum_packs=spec["maximum_packs"])


def pipeline(design, tokenizer, replay, replay_provenance, output, runs, workers,
             block_size, replay_ratio, batch, maximum_packs):
    from analysis.streaming_alignment import align
    verified_variant()
    output = Path(output)
    if output.exists() or not runs or len(set(runs)) != len(runs):
        raise ValueError("Use a fresh output root and unique runs")
    if any(run not in range(6) for run in runs) or workers < 1 or replay_ratio < 4:
        raise ValueError("Invalid runs/workers or insufficient replay ratio")
    output.mkdir(parents=True)
    specs = [
        {"design": str(Path(design).resolve()), "run": run,
         "tokenizer": tokenizer, "replay": str(Path(replay).resolve()),
         "replay_provenance": str(Path(replay_provenance).resolve()),
         "output": str((output / "prepared" / f"run-{run:02d}").resolve()),
         "block_size": block_size, "replay_ratio": replay_ratio}
        for run in sorted(runs)
    ]
    atomic_json(output / "state.json", {"status": "rendering_auditing_and_tokenizing", "runs": runs})
    with ProcessPoolExecutor(max_workers=min(workers, len(specs))) as pool:
        prepared = list(pool.map(prepare_one, specs))
    atomic_json(output / "state.json", {"status": "aligning_token_loss_update_budgets",
                                       "prepared": prepared})
    align([Path(spec["output"]) for spec in specs], output / "aligned",
          batch=batch, workers=min(workers, len(specs)))
    atomic_json(output / "state.json", {"status": "constructing_reference_masks", "runs": runs})
    masks = [
        {"prepared": str((output / "aligned" / f"run-{run:02d}").resolve()),
         "passages": str((Path(design) / f"run-{run:02d}" / "passages.jsonl").resolve()),
         "output": str((output / "reference-masks" / f"run-{run:02d}").resolve()),
         "maximum_packs": maximum_packs}
        for run in sorted(runs)
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(masks))) as pool:
        results = list(pool.map(mask_one, masks))
    record = {
        "status": "prepared_aligned_masked_not_trained",
        "runs": sorted(runs), "global_batch_packs": batch,
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "design_manifest_sha256": file_digest(Path(design) / "manifest.json"),
        "aligned_manifests": {
            str(run): file_digest(output / "aligned" / f"run-{run:02d}" / "manifest.json")
            for run in runs},
        "reference_mask_manifests": {
            str(run): file_digest(output / "reference-masks" / f"run-{run:02d}" / "manifest.json")
            for run in runs},
        "reference_mask_counts": [item["totals"] for item in results],
    }
    atomic_json(output / "state.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("bootstrap")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = subs.add_parser("designs")
    p.add_argument("--main-design", type=Path, required=True)
    p.add_argument("--main-tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = subs.add_parser("replay")
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--source-tokenizer", required=True)
    p.add_argument("--qwen-tokenizer", required=True)
    p.add_argument("--designs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--block-size", type=int, default=2048)
    p = subs.add_parser("pipeline")
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--replay-provenance", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=int, nargs="+", default=list(range(6)))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--block-size", type=int, default=2048)
    p.add_argument("--replay-ratio", type=int, default=4)
    p.add_argument("--global-batch-packs", type=int, default=32)
    p.add_argument("--maximum-packs", type=int, default=1000000)
    args = parser.parse_args()
    if args.command == "bootstrap":
        result = bootstrap(args.tokenizer, args.output)
        print(result["files_sha256"])
    elif args.command == "designs":
        print(build_designs(args.main_design, args.main_tasks, args.output))
    elif args.command == "replay":
        print(rerender_replay(args.replay, args.provenance, args.source_tokenizer,
                             args.qwen_tokenizer, args.designs, args.output, args.block_size))
    else:
        print(pipeline(args.design, args.tokenizer, args.replay, args.replay_provenance,
                       args.output, args.runs, args.workers, args.block_size, args.replay_ratio,
                       args.global_batch_packs, args.maximum_packs))


if __name__ == "__main__":
    main()
