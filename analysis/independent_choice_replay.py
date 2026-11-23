"""Independent, fixed-panel replay of OLMo's answer-format discrepancy.

No exposurelab evaluator, renderer, or scorer is imported. The preparation phase
reads the frozen design/tasks; the execution phase uses Transformers directly.
This is a descriptive diagnostic, not a new confirmatory analysis.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time


LONG_INSTRUCTION = (
    "Return only the single uppercase letter identifying your chosen option. "
    "Do not include the colon, option text, explanation, or punctuation."
)
SHORT_INSTRUCTION = "Return exactly one letter (A, B, C or D)."
TEXT_INSTRUCTION = "Return only the exact text of the correct option, without its letter."
SENTINELS = ("confirmatory:author:0001", "confirmatory:author:0014")
TASK_KINDS = ("answer_free", "answer_free_plain", "answer_choice")
BASELINE_VARIANTS = ("free_original", "choice_original", "choice_short", "supplied_name")
SOURCE_EXPECTED = {
    "model": "allenai/Olmo-3.1-32B-Instruct",
    "revision": "ac0587e4a7744a551c059d8cd17ba220bc940dae",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def normalize_name(text):
    """Independent transcription of the frozen, narrowly defined name rule."""
    stripped = text.strip().strip("\"'“”").rstrip(".")
    return " ".join(stripped.split()).casefold()


def select_units(units, seed=20261103, per_stratum=1):
    """Selection reads design fields only, never responses or correctness."""
    if per_stratum <= 0:
        raise ValueError("At least one unit per stratum is required")
    groups = defaultdict(list)
    for unit in units:
        if unit["split"] == "test":
            groups[(unit["relation"], unit["base_cell"])].append(unit["unit_id"])
    selected = []
    for stratum, ids in sorted(groups.items()):
        if len(ids) < per_stratum:
            raise ValueError(f"Insufficient units in stratum {stratum}")
        selected.extend(sorted(ids, key=lambda uid: digest(
            ["independent-choice-replay-v1", seed, uid]))[:per_stratum])
    return sorted(selected)


def make_case(unit, task_by_kind, *, general, sentinel, rotations, cells):
    free, plain, choice = (task_by_kind[k] for k in TASK_KINDS)
    target = unit["objects"][unit["answer"]]
    options = choice["options"]
    if list(options) != list("ABCD") or len(set(options.values())) != 4:
        raise ValueError("Expected four unique options in A/B/C/D order")
    if set(options.values()) != set(unit["objects"]):
        raise ValueError("Options do not equal the unit's candidates")
    if choice["reference"] != target or options[choice["correct"]] != target:
        raise ValueError("Incorrect answer-key mapping")
    question = plain["prompt"]
    option_text = "\n".join(f"{letter}: {name}" for letter, name in options.items())
    expected_choice = question + "\n\n" + option_text + "\n\n" + LONG_INSTRUCTION
    if choice["prompt"] != expected_choice:
        raise ValueError("Source choice prompt differs from the frozen main format")
    if free["prompt"] != question + "\n\nGive only the name of the answer.":
        raise ValueError("Source free prompt differs from the frozen main format")
    if target in free["prompt"] or target in plain["prompt"]:
        raise ValueError("Target name appears in a free-answer prompt")
    if any(task["reference"] != target for task in (free, plain, choice)):
        raise ValueError("Reference differs across paired tasks")
    return {
        "unit_id": unit["unit_id"],
        "relation": unit["relation"],
        "base_cell": unit["base_cell"],
        "cohorts": (["general"] if general else []) + (["sentinel"] if sentinel else []),
        "target": target,
        "question": question,
        "free_prompt": free["prompt"],
        "plain_prompt": plain["prompt"],
        "choice_prompt": choice["prompt"],
        "options": options,
        "correct_code": choice["correct"],
        "source_task_ids": {key: task_by_kind[key]["task_id"] for key in TASK_KINDS},
        "source_task_sha256": {key: digest(task_by_kind[key]) for key in TASK_KINDS},
        "assignments": {
            f"run-{run:02d}": {
                "entity_dose": cells[(unit["base_cell"] + rotation) % 6][0],
                "fact_dose": cells[(unit["base_cell"] + rotation) % 6][1],
            }
            for run, rotation in enumerate(rotations)
        },
    }


def _spec(name, prompt, case, *, mode="code", limit=8, options=None, archive_kind=None):
    options = dict(case["options"] if options is None else options)
    correct = next(key for key, value in options.items() if value == case["target"])
    return {
        "variant": name,
        "messages": [{"role": "user", "content": prompt}],
        "score_mode": mode,
        "max_new_tokens": limit,
        "options": options,
        "correct_code": correct,
        "archive_kind": archive_kind,
    }


def prompt_specs(case):
    """Only the supplied-name variant introduces the target as an answer."""
    options_text = "\n".join(f"{k}: {v}" for k, v in case["options"].items())
    prefix = case["question"] + "\n\n" + options_text + "\n\n"
    specs = [
        _spec("free_original", case["free_prompt"], case, mode="name", limit=48,
              archive_kind="answer_free"),
        _spec("plain_original", case["plain_prompt"], case, mode="name", limit=48,
              archive_kind="answer_free_plain"),
        _spec("choice_original", case["choice_prompt"], case, archive_kind="answer_choice"),
        _spec("choice_short", prefix + SHORT_INSTRUCTION, case),
        _spec("choice_long_cap48", case["choice_prompt"], case, limit=48),
        _spec("choice_option_text", prefix + TEXT_INSTRUCTION, case, mode="name", limit=48),
    ]
    values = list(case["options"].values())
    for shift in (1, 2, 3):
        reordered = values[shift:] + values[:shift]
        options = dict(zip("ABCD", reordered))
        text = "\n".join(f"{k}: {v}" for k, v in options.items())
        specs.append(_spec(
            f"choice_rotate_{shift}",
            case["question"] + "\n\n" + text + "\n\n" + LONG_INSTRUCTION,
            case, options=options,
        ))
    specs.append(_spec(
        "supplied_name",
        "The answer is " + case["target"] +
        ". Which option label corresponds to that name?\n\n" + options_text +
        "\n\n" + LONG_INSTRUCTION,
        case,
    ))
    return specs


def own_answer_spec(case, own_plain_response):
    options_text = "\n".join(f"{k}: {v}" for k, v in case["options"].items())
    spec = _spec(
        "own_plain_then_choice",
        "Which option corresponds to your previous answer?\n\n" +
        options_text + "\n\n" + LONG_INSTRUCTION,
        case,
    )
    spec["messages"] = [
        {"role": "user", "content": case["plain_prompt"]},
        {"role": "assistant", "content": own_plain_response},
        spec["messages"][0],
    ]
    spec["source_plain_response_sha256"] = digest(own_plain_response)
    return spec


def score_response(response, spec, case):
    if spec["score_mode"] == "code":
        code = response.strip()
        valid = code in spec["options"]
        selected = spec["options"].get(code)
        return {"valid_format": valid, "correct": valid and code == spec["correct_code"],
                "selected_entity": selected, "selected_code": code if valid else None}
    normalized = normalize_name(response)
    candidates = {normalize_name(value): value for value in spec["options"].values()}
    selected = candidates.get(normalized)
    return {"valid_format": selected is not None,
            "correct": normalized == normalize_name(case["target"]),
            "selected_entity": selected, "selected_code": None}


def prepare(study, output, models, per_stratum=1, seed=20261103):
    study, output = Path(study), Path(output)
    if output.exists():
        raise FileExistsError("Prepare a new panel path; frozen panels are not overwritten")
    design_path = study / "design/manifest.json"
    unit_path = study / "design/units.jsonl"
    task_path = study / "evaluation-inputs-balanced-v1/tasks.jsonl"
    manifest = json.loads(design_path.read_text())
    design = manifest["design"]
    if (design["fact_doses"] != [0, 4, 16] or design["entity_doses"] != [64, 256]
            or design["candidates"] != 4 or design["runs"] != 6):
        raise ValueError("Unexpected main-study design")
    units = list(read_jsonl(unit_path))
    selected = set(select_units(units, seed, per_stratum))
    # The set above is fixed before any model response is read.
    sentinel_ids = set(SENTINELS)
    unit_map = {u["unit_id"]: u for u in units}
    if not sentinel_ids <= unit_map.keys():
        raise ValueError("A predeclared sentinel is absent")
    grouped = defaultdict(dict)
    for task in read_jsonl(task_path):
        if task["task"] in TASK_KINDS:
            grouped[task["unit_id"]][task["task"]] = task
    cells = [(m, f) for m in design["entity_doses"] for f in design["fact_doses"]]
    cases = [
        make_case(unit_map[uid], grouped[uid], general=uid in selected,
                  sentinel=uid in sentinel_ids, rotations=manifest["rotation_schedule"],
                  cells=cells)
        for uid in sorted(selected | sentinel_ids)
    ]
    # Tiny optional original-checkpoint panel: one general unit per relation.
    original_ids = []
    for relation in sorted({u["relation"] for u in units}):
        eligible = [uid for uid in selected if unit_map[uid]["relation"] == relation]
        original_ids.append(min(eligible, key=lambda uid: digest([seed, "original-mini", uid])))
    bindings = {}
    wanted_tasks = {task_id for case in cases for task_id in case["source_task_ids"].values()}
    for model in models:
        folder = study / "evaluation-v4" / model
        rows, shard_hashes, identities = {}, {}, []
        for path in sorted(folder.glob("shard-*/predictions.jsonl")):
            metadata = json.loads((path.parent / "metadata.json").read_text())
            identities.append(metadata["model"])
            if metadata["tasks_sha256"] != file_sha(task_path):
                raise ValueError("Archived model evaluated a different task file")
            sha = file_sha(path)
            complete_path = path.parent / "complete.json"
            if complete_path.exists():
                complete = json.loads(complete_path.read_text())
                if complete.get("predictions_sha256") != sha:
                    raise ValueError("Archived response file hash differs")
            shard_hashes[path.parent.name] = sha
            for row in read_jsonl(path):
                if row["task_id"] in wanted_tasks:
                    if row["task_id"] in rows:
                        raise ValueError("Duplicate archived response")
                    rows[row["task_id"]] = {
                        key: row.get(key) for key in
                        ("task_id", "response", "correct", "valid_label",
                         "option_log_probabilities", "option_probabilities")
                    }
        if set(rows) != wanted_tasks or not identities:
            raise ValueError(f"Incomplete archived response coverage for {model}")
        if model == "original32B":
            if any(identity != SOURCE_EXPECTED for identity in identities):
                raise ValueError("Original checkpoint identity differs")
            binding = {"kind": "released", **SOURCE_EXPECTED,
                       "case_ids": sorted(original_ids), "variants": list(BASELINE_VARIANTS)}
        else:
            prov = json.loads((study / "training" / model /
                               "final-model/experiment-provenance.json").read_text())
            if prov["status"] != "complete":
                raise ValueError("Main checkpoint is not complete")
            prov_sha = digest(prov)
            if any(i.get("experiment_provenance_sha256") != prov_sha for i in identities):
                raise ValueError("Archived checkpoint provenance differs")
            binding = {"kind": "continued", "provenance_sha256": prov_sha,
                       "model_files_sha256": prov["model_files_sha256"],
                       "case_ids": [c["unit_id"] for c in cases]}
        binding["archive_shard_sha256"] = shard_hashes
        bindings[model] = binding
        for case in cases:
            case.setdefault("archived", {})[model] = {
                kind: rows[tid] for kind, tid in case["source_task_ids"].items()
            }
    panel = {
        "schema": 1,
        "status": "frozen_before_independent_replay",
        "prepared_at_utc": now(),
        "selection": {"seed": seed, "per_relation_base_stratum": per_stratum,
                      "general_units": len(selected),
                      "rule": "Smallest SHA256(namespace, seed, unit_id) within each test relation/base stratum; no response input.",
                      "sentinels": list(SENTINELS),
                      "sentinel_rule": "Previously displayed failures; debugging only, never pooled into general estimates."},
        "source": {"design_manifest_sha256": file_sha(design_path),
                   "units_sha256": file_sha(unit_path), "tasks_sha256": file_sha(task_path)},
        "script_sha256": file_sha(Path(__file__)),
        "models": bindings,
        "cases": cases,
        "long_instruction": LONG_INSTRUCTION,
        "short_instruction": SHORT_INSTRUCTION,
        "scope": "Descriptive paired diagnostic; no model fitting or training-seed population claim.",
    }
    write_json(output, panel)
    return panel


def runtime_identity(model_path, revision, binding, verify_weights):
    path = Path(model_path)
    if binding["kind"] == "continued":
        if not path.is_dir():
            raise ValueError("Continued model must be an existing local directory")
        prov_path = path / "experiment-provenance.json"
        prov = json.loads(prov_path.read_text())
        if prov.get("status") != "complete" or digest(prov) != binding["provenance_sha256"]:
            raise ValueError("Checkpoint differs from the selected main-run provenance")
        checked = {}
        for name, sha in binding["model_files_sha256"].items():
            target = path / name
            if not target.is_file():
                raise ValueError(f"Missing checkpoint file {name}")
            if verify_weights or not name.endswith(".safetensors"):
                actual = file_sha(target)
                if actual != sha:
                    raise ValueError(f"Checkpoint file differs: {name}")
                checked[name] = actual
        return {"kind": "continued", "provenance_sha256": binding["provenance_sha256"],
                "model_path": str(path.resolve()), "verified_files": checked,
                "full_weight_hashes_verified": verify_weights}
    if revision != binding["revision"]:
        raise ValueError("The original release requires its pinned revision")
    if path.is_dir() and path.resolve().name != revision:
        raise ValueError("Use the pinned original HF snapshot directory, named by its revision")
    return {"kind": "released", "model": binding["model"], "revision": revision,
            "model_path": str(path.resolve()) if path.is_dir() else model_path}


def generate_record(model, tokenizer, spec, case, device, torch):
    rendered = tokenizer.apply_chat_template(
        spec["messages"], tokenize=False, add_generation_prompt=True
    )
    token_ids = tokenizer.apply_chat_template(
        spec["messages"], tokenize=True, add_generation_prompt=True
    )
    if tokenizer.encode(rendered, add_special_tokens=False) != token_ids:
        raise ValueError("Rendered-text tokenization differs from native chat tokenization")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    start = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=False, num_beams=1,
            max_new_tokens=spec["max_new_tokens"],
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    output_ids = generated.sequences[0, len(token_ids):].tolist()
    response = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    chosen_logprobs = []
    for step, scores in enumerate(generated.scores):
        chosen_logprobs.append(float(torch.log_softmax(scores[0].float(), dim=-1)[output_ids[step]]))
    code_scores = {}
    if generated.scores:
        first = torch.log_softmax(generated.scores[0][0].float(), dim=-1)
        for code in "ABCD":
            variants = []
            for spelling in (code, " " + code):
                ids = tokenizer.encode(spelling, add_special_tokens=False)
                variants.append({"spelling": spelling, "token_ids": ids,
                                 "first_token_log_probability": float(first[ids[0]])
                                 if len(ids) == 1 else None})
            code_scores[code] = variants
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    record = {
        "variant": spec["variant"], "messages": spec["messages"],
        "rendered_prompt": rendered, "rendered_prompt_sha256": digest(rendered),
        "prompt_token_ids": token_ids, "prompt_token_ids_sha256": digest(token_ids),
        "max_new_tokens": spec["max_new_tokens"], "generated_token_ids": output_ids,
        "decoded_with_special_tokens": tokenizer.decode(output_ids, skip_special_tokens=False),
        "response": response, "generated_token_log_probabilities": chosen_logprobs,
        "first_step_code_token_log_probabilities": code_scores,
        "eos_terminated": bool(output_ids and output_ids[-1] in eos_ids),
        "hit_token_cap": len(output_ids) >= spec["max_new_tokens"],
        "options": spec["options"], "correct_code": spec["correct_code"],
        "score_mode": spec["score_mode"], "score": score_response(response, spec, case),
        "elapsed_seconds": time.monotonic() - start,
    }
    if "source_plain_response_sha256" in spec:
        record["source_plain_response_sha256"] = spec["source_plain_response_sha256"]
    return record


def run(panel_path, model_label, model_path, output, *, revision=None, device="cuda:0",
        shards=1, shard=0, attn="sdpa", verify_weights=False):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard selection")
    panel_path, output = Path(panel_path), Path(output)
    panel = json.loads(panel_path.read_text())
    if panel["status"] != "frozen_before_independent_replay":
        raise ValueError("Panel is not frozen")
    if panel["script_sha256"] != file_sha(Path(__file__)):
        raise ValueError("Replay source differs from the frozen panel")
    binding = panel["models"][model_label]
    identity = runtime_identity(model_path, revision, binding, verify_weights)
    cases = [c for c in panel["cases"] if c["unit_id"] in binding["case_ids"]][shard::shards]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kwargs = {"trust_remote_code": False, "local_files_only": True}
    if not Path(model_path).is_dir():
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_path, **kwargs)
    if not tokenizer.chat_template:
        raise ValueError("A native chat template is required")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, attn_implementation=attn, **kwargs
    ).to(device).eval()
    metadata = {
        "schema": 1, "model_label": model_label, "identity": identity,
        "panel_sha256": file_sha(panel_path), "script_sha256": file_sha(Path(__file__)),
        "shards": shards, "shard": shard, "case_ids": [c["unit_id"] for c in cases],
        "dtype": str(dtype), "attention_implementation": attn,
        "chat_template_sha256": digest(tokenizer.chat_template),
        "generation_config": model.generation_config.to_dict(),
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "transformers": importlib.metadata.version("transformers"),
                    "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None},
        "inference": {"do_sample": False, "num_beams": 1,
                      "single_example": True, "local_files_only": True},
    }
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError("Existing shard metadata differs")
    write_json(meta_path, metadata)
    result_path = output / "cases.jsonl"
    completed = list(read_jsonl(result_path)) if result_path.exists() else []
    if [r["unit_id"] for r in completed] != metadata["case_ids"][:len(completed)]:
        raise ValueError("Saved cases are not the expected ordered prefix")
    started = time.monotonic()
    with result_path.open("a") as target:
        for case in cases[len(completed):]:
            records = {}
            specs = prompt_specs(case)
            if binding.get("variants"):
                specs = [s for s in specs if s["variant"] in binding["variants"]]
            for spec in specs:
                result = generate_record(model, tokenizer, spec, case, device, torch)
                archive_kind = spec["archive_kind"]
                if archive_kind:
                    archive = case["archived"][model_label][archive_kind]
                    result["archived_response"] = archive["response"]
                    result["exact_archived_response_match"] = result["response"] == archive["response"]
                    result["normalized_archived_response_match"] = (
                        normalize_name(result["response"]) == normalize_name(archive["response"]))
                records[spec["variant"]] = result
            if "plain_original" in records:
                spec = own_answer_spec(case, records["plain_original"]["response"])
                records[spec["variant"]] = generate_record(
                    model, tokenizer, spec, case, device, torch
                )
            row = {
                "unit_id": case["unit_id"], "relation": case["relation"],
                "base_cell": case["base_cell"], "cohorts": case["cohorts"],
                "target": case["target"], "model_label": model_label,
                "assignment": case["assignments"].get(model_label),
                "records": records,
            }
            target.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            target.flush()
            completed.append(row)
            write_json(output / "progress.json", {
                "completed_cases": len(completed), "total_cases": len(cases),
                "updated_at_utc": now(), "elapsed_seconds": time.monotonic() - started,
            })
    write_json(output / "complete.json", {
        "status": "complete", "cases": len(cases),
        "generations": sum(len(r["records"]) for r in completed),
        "cases_sha256": file_sha(result_path), "metadata_sha256": file_sha(meta_path),
        "finished_at_utc": now(),
    })


def summarize(panel_path, roots, output):
    panel_path, output = Path(panel_path), Path(output)
    panel = json.loads(panel_path.read_text())
    pooled = defaultdict(list)
    for root in map(Path, roots):
        for folder in sorted(root.glob("shard-*")):
            meta_path, rows_path = folder / "metadata.json", folder / "cases.jsonl"
            metadata = json.loads(meta_path.read_text())
            done = json.loads((folder / "complete.json").read_text())
            if (done["status"] != "complete" or done["cases_sha256"] != file_sha(rows_path)
                    or done["metadata_sha256"] != file_sha(meta_path)
                    or metadata["panel_sha256"] != file_sha(panel_path)):
                raise ValueError("Incomplete or altered replay shard")
            rows = list(read_jsonl(rows_path))
            if [r["unit_id"] for r in rows] != metadata["case_ids"]:
                raise ValueError("Shard case coverage differs")
            pooled[metadata["model_label"]].extend(rows)
    result = {"status": "complete_descriptive_replay", "panel_sha256": file_sha(panel_path),
              "models": {}, "scope": "General panel and known-failure sentinels remain separate."}
    for model, rows in pooled.items():
        ids = [r["unit_id"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(panel["models"][model]["case_ids"]):
            raise ValueError("Model replay is missing or duplicates cases")
        summary = {}
        for cohort in ("general", "sentinel"):
            selected = [r for r in rows if cohort in r["cohorts"]]
            if not selected:
                continue
            by_variant = defaultdict(list)
            for row in selected:
                for variant, record in row["records"].items():
                    by_variant[variant].append(record)
            summary[cohort] = {
                name: {"n": len(records), "correct": sum(r["score"]["correct"] for r in records),
                       "accuracy": sum(r["score"]["correct"] for r in records)/len(records),
                       "valid": sum(r["score"]["valid_format"] for r in records),
                       "token_cap_hits": sum(r["hit_token_cap"] for r in records),
                       "response_codes": dict(Counter(r["response"] for r in records
                                                      if r["score_mode"] == "code")),
                       "exact_archive_matches": sum(r.get("exact_archived_response_match", False)
                                                    for r in records)
                       if any("exact_archived_response_match" in r for r in records) else None}
                for name, records in by_variant.items()
            }
            paired = Counter()
            permutation = Counter()
            for row in selected:
                records = row["records"]
                a, b = records["choice_original"]["score"]["correct"], records["choice_short"]["score"]["correct"]
                paired["n"] += 1
                paired["short_gained"] += not a and b
                paired["short_lost"] += a and not b
                if "choice_rotate_1" in records:
                    rr = [records["choice_original"]] + [records[f"choice_rotate_{i}"] for i in (1, 2, 3)]
                    permutation["n"] += 1
                    all_valid = all(r["score"]["valid_format"] for r in rr)
                    permutation["all_four_valid"] += all_valid
                    permutation["all_four_correct"] += all(r["score"]["correct"] for r in rr)
                    permutation["same_code_all_four"] += (
                        all_valid and len({r["score"]["selected_code"] for r in rr}) == 1)
                    permutation["same_entity_all_four"] += (
                        all_valid and len({r["score"]["selected_entity"] for r in rr}) == 1)
            summary[cohort]["paired_short_vs_original"] = dict(paired)
            if permutation:
                summary[cohort]["permutation_consistency"] = dict(permutation)
        if panel["models"][model]["kind"] == "continued":
            by_dose = {}
            for dose in (0, 4, 16):
                selected = [r for r in rows if "general" in r["cohorts"]
                            and r["assignment"]["fact_dose"] == dose]
                by_variant = defaultdict(list)
                for row in selected:
                    for variant, record in row["records"].items():
                        by_variant[variant].append(record)
                by_dose[str(dose)] = {
                    name: {"n": len(records),
                           "correct": sum(r["score"]["correct"] for r in records),
                           "accuracy": sum(r["score"]["correct"] for r in records)/len(records)}
                    for name, records in by_variant.items()
                }
            summary["general_by_fact_dose"] = by_dose
        result["models"][model] = summary
    if not pooled:
        raise ValueError("No completed model replay supplied")
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["run-00", "run-03", "original32B"])
    p.add_argument("--per-stratum", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261103)
    p = commands.add_parser("run")
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--model-label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--attn", choices=("sdpa", "eager"), default="sdpa")
    p.add_argument("--verify-weights", action="store_true")
    p = commands.add_parser("summarize")
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--roots", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        panel = prepare(args.study, args.output, args.models, args.per_stratum, args.seed)
        print(json.dumps({"cases": len(panel["cases"]), "selection": panel["selection"],
                          "panel_sha256": file_sha(args.output)}))
    elif args.command == "run":
        run(args.panel, args.model_label, args.model, args.output, revision=args.revision,
            device=args.device, shards=args.shards, shard=args.shard, attn=args.attn,
            verify_weights=args.verify_weights)
    else:
        result = summarize(args.panel, args.roots, args.output)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
