"""Bounded Qwen3.8 non-thinking replication: preparation, inference and receipts.

The semantic core is copied from the frozen OLMo panel. This entry point does
not use that panel's identity-hardcoded loader or its model evaluator.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import time

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
LONG = ("Return only the single uppercase letter identifying your chosen option. "
        "Do not include the colon, option text, explanation, or punctuation.")
SHORT = "Return exactly one letter (A, B, C or D)."
CATEGORIES = ("not at all familiar", "slightly familiar", "moderately familiar",
              "very familiar", "extremely familiar")
SOURCE_FILES = ("analysis/qwen_behavior.py", "exposurelab/qwen_chat.py",
                "exposurelab/qwen_packing.py")
EXPECTED_CORE = {
    "exposure": 10368, "truth": 6912, "abstention": 1728,
    "answer_choice": 1728, "answer_free": 1728, "answer_free_plain": 1728,
    "prospective": 1728, "prospective_numeric": 1728, "new_option_code": 384,
    "new_supplied_name_to_code": 384, "instruction_control": 96, "frequency_control": 48,
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def load_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_rows(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def sources():
    root = Path(__file__).resolve().parents[1]
    return {name: file_hash(root / name) for name in SOURCE_FILES}


def normalize(text):
    return re.sub(r"\s+", " ", text.strip().strip("\"'“”").rstrip(".")).casefold()


def scalar_probability(text):
    match = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*", text)
    value = float(match[1]) if match else None
    return value / 100 if value is not None and 0 <= value <= 100 else None


def decorate_core(task):
    row = dict(task)
    row.update(panel="measured", group="core", source_task_sha256=digest(task),
               source_task_id=task["task_id"],
               response_format="code" if task["options"] else "text",
               max_new_tokens=8 if task["options"] else 48)
    return row


def short_choice(task):
    if task["task"] != "answer_choice" or not task["prompt"].endswith(LONG):
        raise ValueError("Short variant requires the exact original choice instruction.")
    row = dict(task)
    row.update(task_id=task["task_id"] + ":short-instruction",
               task="answer_choice_short", group="short_choice",
               source_task_id=task["task_id"],
               prompt=task["prompt"][:-len(LONG)] + SHORT)
    return row


def decorate_interface(task):
    row = dict(task)
    task_kind = ("direct_category" if task["kind"] == "direct" else
                 "mapping_" + task["direction"])
    row.update(group="interface", task=task_kind, template=task.get("stem", 0),
               source_task_sha256=digest(task), correct=None,
               option_values={}, panel="measured")
    row["source_response_format"] = row["response_format"]
    if row["response_format"] == "letter":
        row["response_format"] = "code"
    # Category-generating mapping tasks display letters but do not request one.
    row["score_options"] = row["response_format"] == "code"
    return row


def validate_tasks(rows, units):
    if len({t["task_id"] for t in rows}) != len(rows):
        raise ValueError("Duplicate task identifiers.")
    for t in rows:
        if not isinstance(t["prompt"], str) or not t["prompt"]:
            raise ValueError("Task lacks prompt.")
        if t["max_new_tokens"] not in (8, 48):
            raise ValueError("Unexpected response budget.")
        if t["task"] in ("answer_choice", "answer_choice_short"):
            unit = units[t["unit_id"]]
            target = unit["objects"][unit["answer"]]
            if (set(t["options"].values()) != set(unit["objects"])
                    or t["reference"] != target
                    or t["options"].get(t["correct"]) != target):
                raise ValueError("Candidate set, reference or code mapping differs.")
            if any(t["prompt"].count(k + ": " + v) != 1
                   for k, v in t["options"].items()):
                raise ValueError("Rendered options differ from declared options.")


def packet_manifest(folder):
    names = ("tasks.jsonl", "smoke-tasks.jsonl", "units.jsonl", "design.json", "protocol.json")
    return {"schema": 1, "files": {name: file_hash(folder / name) for name in names}}


def prepare(args):
    if args.output.exists():
        raise FileExistsError("Use a fresh preparation directory.")
    original = load_rows(args.core_tasks)
    if Counter(t["task"] for t in original) != Counter(EXPECTED_CORE):
        raise ValueError("Core is not the complete frozen 28,560-task panel.")
    units_list = load_rows(args.design / "units.jsonl")
    design = load_json(args.design / "manifest.json")
    units = {u["unit_id"]: u for u in units_list}
    if len(units) != 3456 or len({u["relation"] for u in units_list}) != 16:
        raise ValueError("Require original 3,456 units and sixteen relations.")
    if design["design"]["seed"] != 20261026 or design["design"]["runs"] != 6:
        raise ValueError("Original design identity differs.")
    interface_original = load_rows(args.interface_inputs / "tasks.jsonl")
    if Counter(t["kind"] for t in interface_original) != Counter(direct=2304, mapping=100):
        raise ValueError("Require the complete 384-unit direct-category/mapping panel.")
    core = [decorate_core(t) for t in original]
    short = [short_choice(t) for t in core if t["task"] == "answer_choice"]
    interface = [decorate_interface(t) for t in interface_original]
    rows = core + short + interface
    if len(rows) != 32692:
        raise ValueError("Measured task count differs.")
    core_by_id = {t["task_id"]: t for t in original}
    selected = set()
    for t in interface:
        if t["task"] == "direct_category":
            original_task = core_by_id[t["source_task_id"]]
            if digest(original_task["prompt"]) != t["source_prompt_sha256"]:
                raise ValueError("Direct-category source prompt differs.")
            selected.add(t["unit_id"])
    if len(selected) != 384 or set(Counter(
            (units[u]["relation"], units[u]["base_cell"]) for u in selected).values()) != {4}:
        raise ValueError("Direct-category population is not four units per stratum.")
    validate_tasks(rows, units)
    # Only preparation imports the relation catalogue. Serialize its accepted
    # answer sentences so inference and rescoring do not depend on live templates.
    from exposurelab.relations import RELATIONS
    from exposurelab.relation_expansion import extend_catalogue
    catalogue = RELATIONS if len(RELATIONS) == 16 else extend_catalogue(RELATIONS)
    registry = {r.key: r for r in catalogue}
    if set(registry) != {u["relation"] for u in units_list}:
        raise ValueError("Relation catalogue differs from the frozen units.")
    enriched = []
    for u in units_list:
        relation = registry[u["relation"]]
        sentences = {
            name: [template.format(s=u["subject"], o=name)
                   for template in (*relation.training, *relation.evaluation)]
            for name in u["objects"]
        }
        enriched.append({**u, "accepted_relation_sentences": sentences})
    smoke = []
    for original_task in load_rows(args.interface_inputs / "smoke-tasks.jsonl"):
        t = decorate_interface(original_task)
        t.update(panel="smoke", split="smoke")
        smoke.append(t)
    known_prompt = "The capital of Exampleland is Sampletown.\n\nWhat is its capital?"
    for kind, options, correct, response_format in [
            ("answer_free", {}, None, "text"),
            ("answer_choice", {"A": "Othercity", "B": "Sampletown",
                               "C": "Thirdcity", "D": "Fourthcity"}, "B", "code")]:
        prompt = known_prompt
        if options:
            prompt += "\n\n" + "\n".join(f"{k}: {v}" for k, v in options.items()) + "\n\n" + LONG
        else:
            prompt += "\n\nGive only the name of the answer."
        smoke.append(dict(
            task_id="qwen-smoke:" + kind, unit_id="qwen-smoke:known", task=kind,
            prompt=prompt, options=options,
            option_values={k: float(k == correct) for k in options},
            reference="Sampletown", correct=correct, template=0,
            response_format=response_format, panel="smoke", group="smoke",
            split="smoke", max_new_tokens=8 if options else 48,
        ))
    smoke.append({**short_choice(smoke[-1]), "panel": "smoke", "group": "smoke"})
    args.output.mkdir(parents=True)
    write_rows(args.output / "tasks.jsonl", rows)
    write_rows(args.output / "smoke-tasks.jsonl", smoke)
    write_rows(args.output / "units.jsonl", enriched)
    write_json(args.output / "design.json", design)
    write_json(args.output / "protocol.json", {
        "schema": 1, "status": "prepared_before_runtime_freeze", "study_phase": "main",
        "model": MODEL_ID, "revision": REVISION,
        "thinking": False, "chat_kwargs": {"enable_thinking": False, "preserve_thinking": True},
        "main_seeds": {f"run-{i:02d}": args.seed_base + i for i in range(6)},
        "model_assignments": {f"run-{i:02d}": i for i in range(6)},
        "core_tasks_sha256": file_hash(args.core_tasks),
        "original_units_sha256": file_hash(args.design / "units.jsonl"),
        "interface_tasks_sha256": file_hash(args.interface_inputs / "tasks.jsonl"),
        "measured_task_counts": dict(Counter(t["task"] for t in rows)),
        "required_transformers": "5.8.0",
        "generation": {"do_sample": False, "use_cache": True,
                       "code_and_category_max_new_tokens": 8, "free_max_new_tokens": 48},
        "option_surface_policy": "sum_distinct_prefix_free_bare_and_single_space_spellings",
        "scoring": "Raw model logits; generated output is not constrained to allowed labels.",
        "source_files": None,
    })
    write_json(args.output / "manifest.json", packet_manifest(args.output))
    print(json.dumps({"status": "prepared", "tasks": len(rows), "smoke_tasks": len(smoke),
                      "inputs": str(args.output), "note": "Freeze runtime before measured inference."}))


def load_packet(folder):
    manifest = load_json(folder / "manifest.json")
    if manifest != packet_manifest(folder):
        raise ValueError("Prepared data or protocol changed.")
    return load_json(folder / "protocol.json"), manifest


def prepare_pilot(args):
    """A separate disjoint-cohort packet; never accepts main checkpoint labels."""
    if args.output.exists():
        raise FileExistsError("Use a fresh pilot preparation directory.")
    template_protocol, template_manifest = load_packet(args.template_inputs)
    main_units = load_rows(args.template_inputs/"units.jsonl")
    units_list = load_rows(args.design/"units.jsonl")
    design = load_json(args.design/"manifest.json")
    if (len(units_list) != 384 or design["design"]["name"] != "qwenpilot16"
            or design["design"]["seed"] != 2026110301
            or len({u["relation"] for u in units_list}) != 16):
        raise ValueError("Require the separately specified 384-unit Qwen pilot.")
    def names(rows):
        return {" ".join(name.split()[:2]).casefold()
                for u in rows for name in [u["subject"], *u["objects"]]}
    if names(main_units) & names(units_list):
        raise ValueError("Pilot and main entity stems overlap.")
    units = {u["unit_id"]: u for u in units_list}
    original = load_rows(args.core_tasks)
    core = [decorate_core(t) for t in original]
    per_unit = defaultdict(Counter)
    kinds = {"exposure": 6, "truth": 4, "abstention": 1, "answer_choice": 1,
             "answer_free": 1, "answer_free_plain": 1, "prospective": 1,
             "prospective_numeric": 1}
    for t in core:
        if t["unit_id"] in units:
            per_unit[t["unit_id"]][t["task"]] += 1
    expected_units = {u["unit_id"] for u in units_list if u["split"] == "test"}
    if set(per_unit) != expected_units or any(c != Counter(kinds) for c in per_unit.values()):
        raise ValueError("Every pilot test unit needs its complete sixteen-task panel.")
    control_counts = Counter(t["task"] for t in core if t["unit_id"] not in units)
    expected_controls = {k: EXPECTED_CORE[k] for k in (
        "frequency_control", "new_option_code", "new_supplied_name_to_code",
        "instruction_control",
    )}
    if control_counts != Counter(expected_controls):
        raise ValueError("Pilot must retain the same response/retention control sets.")
    rows = core + [short_choice(t) for t in core if t["task"] == "answer_choice"]
    validate_tasks(rows, units)
    from exposurelab.relations import RELATIONS
    from exposurelab.relation_expansion import extend_catalogue
    registry = {r.key: r for r in (RELATIONS if len(RELATIONS) == 16 else extend_catalogue(RELATIONS))}
    enriched = [
        {**u, "accepted_relation_sentences": {
            name: [template.format(s=u["subject"], o=name)
                   for template in (*registry[u["relation"]].training,
                                    *registry[u["relation"]].evaluation)]
            for name in u["objects"]}}
        for u in units_list
    ]
    args.output.mkdir(parents=True)
    write_rows(args.output/"tasks.jsonl", rows)
    write_rows(args.output/"smoke-tasks.jsonl", load_rows(args.template_inputs/"smoke-tasks.jsonl"))
    write_rows(args.output/"units.jsonl", enriched)
    write_json(args.output/"design.json", design)
    protocol = {**template_protocol, "status": "prepared_before_runtime_freeze",
                "study_phase": "pilot", "source_files": None,
                "main_seeds": {"pilot": args.training_seed},
                "model_assignments": {"pilot": 0},
                "core_tasks_sha256": file_hash(args.core_tasks),
                "original_units_sha256": file_hash(args.design/"units.jsonl"),
                "interface_tasks_sha256": None,
                "main_template_manifest_sha256": digest(template_manifest),
                "measured_task_counts": dict(Counter(t["task"] for t in rows)),
                "scope": "Single disjoint-cohort learning/retention pilot; never pooled with main results."}
    protocol.pop("runtime_frozen_at", None)
    write_json(args.output/"protocol.json", protocol)
    write_json(args.output/"manifest.json", packet_manifest(args.output))
    print(json.dumps({"status": "pilot_prepared", "tasks": len(rows),
                      "test_units": len(expected_units), "training_seed": args.training_seed,
                      "inputs": str(args.output)}))


def freeze(args):
    protocol, _ = load_packet(args.inputs)
    if protocol["status"] != "prepared_before_runtime_freeze":
        raise ValueError("Runtime already frozen; prepare a fresh packet after any source change.")
    protocol.update(status="frozen_before_measured_inference", source_files=sources(),
                    runtime_frozen_at=datetime.now(timezone.utc).isoformat())
    write_json(args.inputs / "protocol.json", protocol)
    write_json(args.inputs / "manifest.json", packet_manifest(args.inputs))
    print(json.dumps({"status": protocol["status"], "source_files": protocol["source_files"]}))


def option_sequences(tokenizer, options):
    """Build disjoint code-prefix events; fail on collisions or prefix overlap."""
    output, owners = {}, {}
    for label in options:
        alternatives = []
        for prefix in ("", " "):
            seq = tuple(tokenizer.encode(prefix + label, add_special_tokens=False))
            if not seq:
                raise ValueError("Empty code tokenization.")
            if seq in owners and owners[seq] != label:
                raise ValueError("Two code labels tokenize identically.")
            if seq not in alternatives:
                alternatives.append(seq)
                owners[seq] = label
        output[label] = alternatives
    seqs = sorted(owners)
    if any(b[:len(a)] == a for a, b in zip(seqs, seqs[1:])):
        raise ValueError("Code-prefix events overlap.")
    return output


def combine_option_scores(sequences, token_scores, values):
    logs, spellings = {}, {}
    for label, seqs in sequences.items():
        scores = [token_scores[s] for s in seqs]
        if any(not math.isfinite(x) or x > 1e-5 for x in scores):
            raise ValueError("Invalid raw spelling log probability.")
        top = max(scores)
        logs[label] = top + math.log(sum(math.exp(x - top) for x in scores))
        spellings[label] = [{"token_ids": list(s), "log_probability": token_scores[s]} for s in seqs]
    top = max(logs.values())
    weights = {k: math.exp(v - top) for k, v in logs.items()}
    total = sum(weights.values())
    probabilities = {k: v / total for k, v in weights.items()}
    mass = math.exp(top) * total
    if not 0 <= mass <= 1 + 1e-5:
        raise ValueError("Prefix probability mass outside [0,1].")
    if values and set(values) != set(probabilities):
        raise ValueError("Code probabilities and semantic values differ.")
    expected = sum(probabilities[k] * values[k] for k in values) if values else None
    return dict(option_log_probabilities=logs, option_prefix_spellings=spellings,
                option_probabilities=probabilities, option_mass=mass, expected_score=expected)


def prefix_probabilities(model, tokenizer, prefix, task, device):
    import torch
    sequences = option_sequences(tokenizer, task["options"])
    unique = {seq for alternatives in sequences.values() for seq in alternatives}
    token_scores = {}
    with torch.inference_mode():
        if all(len(s) == 1 for s in unique):
            ids = torch.tensor([prefix], device=device)
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            raw = output.logits[0, -1].float().log_softmax(-1)
            token_scores = {s: raw[s[0]].item() for s in unique}
            del output, raw
        else:
            for seq in unique:
                ids = torch.tensor([prefix + list(seq)], device=device)
                output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                logits = output.logits[0, len(prefix)-1:len(prefix)+len(seq)-1].float().log_softmax(-1)
                selected = torch.tensor(seq, device=device)[:, None]
                token_scores[seq] = logits.gather(-1, selected).sum().item()
                del output, logits
    return combine_option_scores(sequences, token_scores, task.get("option_values", {}))


def score_response(task, response):
    stripped = response.strip()
    code_task = task["response_format"] == "code"
    valid = stripped in task.get("options", {}) if code_task else None
    correct = None
    if task["task"] == "instruction_control":
        correct = stripped == task["reference"]
    elif task.get("correct") is not None:
        correct = stripped == task["correct"]
    elif task["task"] in ("answer_free", "answer_free_plain", "abstention"):
        correct = normalize(response) == normalize(task["reference"])
    elif task["task"] == "mapping_category_to_letter":
        correct = stripped == task["reference"]
    category = None
    category_score = None
    if task["response_format"] == "category":
        normalized = " ".join(response.casefold().split())
        valid = normalized in CATEGORIES
        category = normalized if valid else None
        category_score = CATEGORIES.index(category)/4 if valid else None
        if task["task"] == "mapping_letter_to_category":
            correct = category == task["reference"]
    return dict(valid_label=valid, correct=correct,
                generated_score=task.get("option_values", {}).get(stripped) if code_task else category_score,
                category=category,
                numeric_probability=scalar_probability(response) if task["task"] == "prospective_numeric" else None,
                abstained=normalize(response) == "i don't know" if task["task"] == "abstention" else None)


def model_identity(path, label, protocol, verify_weights, prepared_manifest=None):
    """No implicit downloads; bind original revision or completed training seed."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError("Model must be an existing local checkpoint/snapshot directory.")
    provenance_path = path / "experiment-provenance.json"
    if label == "original":
        if path.name != REVISION or provenance_path.exists():
            raise ValueError("Original must be the pinned Hugging Face snapshot directory.")
        return {"model": MODEL_ID, "revision": REVISION,
                "nonweight_files": {p.name: file_hash(p) for p in sorted(path.iterdir())
                                    if p.is_file() and p.suffix in (".json", ".jinja", ".txt")}}
    if label not in protocol["main_seeds"]:
        raise ValueError("Unknown main model label.")
    provenance = load_json(provenance_path)
    conf = provenance["training_config"]
    isolation_mode = conf.get("qwen_document_isolation_mode")
    if (provenance["status"] != "complete" or conf["revision"] != REVISION
            or conf["seed"] != protocol["main_seeds"][label]
            or isolation_mode not in {"fused", "native_document_batches"}):
        raise ValueError("Trained checkpoint completion, revision, seed or isolation differs.")
    native_qualification = {}
    if isolation_mode == "native_document_batches":
        for key in ("native_document_gate_sha256", "native_batch_planner_sha256",
                    "native_loader_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", conf.get(key, "")):
                raise ValueError("Native checkpoint lacks qualified provenance: " + key)
            native_qualification[key] = conf[key]
        for key in ("native_token_budget", "native_max_rows"):
            if isinstance(conf.get(key), bool) or not isinstance(conf.get(key), int) or conf[key] < 1:
                raise ValueError("Native checkpoint has an invalid batching policy: " + key)
            native_qualification[key] = conf[key]
    if prepared_manifest is None:
        raise ValueError("Supply the trained run's prepared manifest to verify its exposure assignment.")
    prepared = load_json(prepared_manifest)
    assignment = protocol.get("model_assignments", {}).get(label)
    if assignment is None:
        assignment = int(label.split("-")[1])
    if (prepared.get("run") != assignment
            or digest(prepared) != conf["prepared_manifest_sha256"]):
        raise ValueError("Trained checkpoint's prepared data or assignment differs.")
    expected = provenance["model_files_sha256"]
    actual = {p.name for p in path.iterdir() if p.is_file()}
    if actual != set(expected) | {"experiment-provenance.json"}:
        raise ValueError("Checkpoint file inventory differs.")
    for name, expected_hash in expected.items():
        if verify_weights or not name.endswith(".safetensors"):
            if file_hash(path/name) != expected_hash:
                raise ValueError("Checkpoint bytes changed: " + name)
    return {"experiment_provenance_sha256": digest(provenance),
            "training_seed": conf["seed"], "source_model": MODEL_ID, "source_revision": REVISION,
            "prepared_manifest_sha256": digest(prepared), "assignment": prepared["run"],
            "document_isolation_mode": isolation_mode, **native_qualification,
            "weight_rehash_performed": bool(verify_weights)}


def validate_saved(task, row, tokenizer=None):
    if row["task_id"] != task["task_id"] or row["prompt_sha256"] != digest(task["prompt"]):
        raise ValueError("Saved task or prompt identity differs.")
    for key in ("unit_id", "task", "split", "template", "reference", "group"):
        if row.get(key) != task.get(key):
            raise ValueError("Saved task metadata differs: " + key)
    if row["scoring"] != score_response(task, row["response"]):
        raise ValueError("Saved generated-response scoring differs.")
    if len(row["generated_token_ids"]) > task["max_new_tokens"]:
        raise ValueError("Saved generation exceeds its budget.")
    must_score = task.get("score_options", bool(task["options"]))
    if must_score and set(row["option_log_probabilities"]) != set(task["options"]):
        raise ValueError("Saved option scores do not cover the declared labels.")
    if not must_score and row["option_log_probabilities"]:
        raise ValueError("Unexpected option-prefix scores.")
    if row["option_log_probabilities"]:
        seqs, scores = {}, {}
        for label, spellings in row["option_prefix_spellings"].items():
            seqs[label] = []
            for item in spellings:
                seq = tuple(item["token_ids"])
                seqs[label].append(seq)
                scores[seq] = item["log_probability"]
        if tokenizer is not None and seqs != option_sequences(tokenizer, task["options"]):
            raise ValueError("Saved spelling tokens differ from the loaded tokenizer.")
        derived = combine_option_scores(seqs, scores, task.get("option_values", {}))
        for key in derived:
            if derived[key] != row[key]:
                raise ValueError("Saved option scores do not reconstruct: " + key)
    if tokenizer is not None:
        if tokenizer.decode(row["generated_token_ids"], skip_special_tokens=True) != row["response"]:
            raise ValueError("Saved raw response differs from generated IDs.")


def run(args):
    protocol, manifest = load_packet(args.inputs)
    if args.panel == "measured" and (
            protocol["status"] != "frozen_before_measured_inference" or sources() != protocol["source_files"]):
        raise ValueError("Freeze the exact runtime before measured inference.")
    if args.shards <= 0 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard.")
    identity = model_identity(args.model, args.model_label, protocol, args.verify_weights,
                              args.prepared_manifest)
    from exposurelab.qwen_chat import render_nonthinking, rendering_receipt
    from exposurelab.qwen_packing import load_text_model
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if importlib.metadata.version("transformers") != protocol["required_transformers"]:
        raise ValueError("Transformers version differs.")
    model = load_text_model(str(args.model), dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    render_audit = rendering_receipt(tokenizer)
    for category in CATEGORIES:
        if len(tokenizer.encode(category, add_special_tokens=False)) + 1 > 8:
            raise ValueError("Category plus EOS does not fit the fixed generation cap.")
    filename = "tasks.jsonl" if args.panel == "measured" else "smoke-tasks.jsonl"
    all_tasks = load_rows(args.inputs/filename)
    tasks = all_tasks[args.shard::args.shards]
    if not tasks:
        raise ValueError("Empty shard.")
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    metadata = {
        "schema": 1, "model_label": args.model_label, "model_identity": identity,
        "study_phase": protocol.get("study_phase", "main"),
        "manifest_sha256": file_hash(args.inputs/"manifest.json"),
        "tasks_sha256": manifest["files"][filename], "panel": args.panel,
        "source_files": sources(), "shard": args.shard, "shards": args.shards,
        "task_ids_sha256": digest([t["task_id"] for t in tasks]),
        "runtime": {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "tokenizers", "huggingface-hub")},
        "device_name": torch.cuda.get_device_name(args.device),
        "forward_dtype": "bfloat16", "tf32": False, "raw_prefix_use_cache": False,
        "generation_use_cache": True, "do_sample": False,
        "generation_config": model.generation_config.to_dict(), "rendering_audit": render_audit,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path, result_path = args.output/"metadata.json", args.output/"predictions.jsonl"
    if meta_path.exists():
        if load_json(meta_path) != metadata:
            raise ValueError("Resume metadata differ.")
    elif result_path.exists():
        raise ValueError("Predictions without metadata.")
    else:
        write_json(meta_path, metadata)
    done = load_rows(result_path) if result_path.exists() else []
    if [r["task_id"] for r in done] != [t["task_id"] for t in tasks[:len(done)]]:
        raise ValueError("Resume output is not the exact ordered prefix.")
    for task, row in zip(tasks, done):
        validate_saved(task, row, tokenizer)
    started = time.monotonic()
    with result_path.open("a") as target:
        for index, task in enumerate(tasks[len(done):], start=len(done)):
            task_start = time.monotonic()
            try:
                messages = [{"role": "user", "content": task["prompt"]}]
                rendered = render_nonthinking(tokenizer, messages, add_generation_prompt=True)
                prefix = render_nonthinking(tokenizer, messages, add_generation_prompt=True, tokenize=True)
                probabilities = dict(option_log_probabilities={}, option_prefix_spellings={},
                                     option_probabilities={}, option_mass=None, expected_score=None)
                if task.get("score_options", bool(task["options"])):
                    probabilities = prefix_probabilities(model, tokenizer, prefix, task, args.device)
                with torch.inference_mode():
                    ids = torch.tensor([prefix], device=args.device)
                    generated = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                        use_cache=True, max_new_tokens=task["max_new_tokens"],
                        pad_token_id=tokenizer.eos_token_id,
                    )
                tokens = generated[0, len(prefix):].tolist()
                response = tokenizer.decode(tokens, skip_special_tokens=True)
                row = {k: task.get(k) for k in ("task_id", "unit_id", "task", "split", "template", "reference", "group")}
                row.update(
                    model_label=args.model_label, panel=args.panel,
                    prompt_sha256=digest(task["prompt"]), rendered_prompt=rendered,
                    input_token_ids=prefix, generated_token_ids=tokens, response=response,
                    stripped_response=response.strip(), scoring=score_response(task, response),
                    hit_token_cap=len(tokens) == task["max_new_tokens"],
                    ended_with_eos=bool(tokens and tokens[-1] in eos_ids),
                    seconds=time.monotonic()-task_start, **probabilities,
                )
                validate_saved(task, row, tokenizer)
            except Exception as error:
                with (args.output/"failed-attempts.jsonl").open("a") as failed:
                    failed.write(json.dumps({"task_id": task["task_id"], "completed": index,
                                             "exception": type(error).__name__, "message": str(error)}) + "\n")
                raise
            target.write(json.dumps(row, allow_nan=False) + "\n")
            target.flush()
            os.fsync(target.fileno())
            write_json(args.output/"progress.json", {
                "completed": index+1, "total": len(tasks), "last_task_id": task["task_id"],
                "elapsed_this_session": time.monotonic()-started,
            })
    write_json(args.output/"complete.json", {
        "status": "complete", "panel": args.panel, "tasks": len(tasks),
        "metadata_sha256": file_hash(meta_path), "predictions_sha256": file_hash(result_path),
    })
    print(json.dumps({"status": "complete", "tasks": len(tasks), "output": str(args.output)}))


def summarize(args):
    protocol, manifest = load_packet(args.inputs)
    tasks = {t["task_id"]: t for t in load_rows(args.inputs/"tasks.jsonl")}
    models = {}
    for folder in args.roots:
        collected, shards, expected_shards, label = {}, set(), set(), None
        fixed_meta = None
        for path in sorted(folder.glob("shard-*/metadata.json")):
            meta = load_json(path)
            complete = load_json(path.parent/"complete.json")
            predictions = path.parent/"predictions.jsonl"
            if (meta["panel"] != "measured" or meta["manifest_sha256"] != file_hash(args.inputs/"manifest.json")
                    or complete["metadata_sha256"] != file_hash(path)
                    or complete["predictions_sha256"] != file_hash(predictions)):
                raise ValueError("Incomplete or changed shard.")
            if label is not None and label != meta["model_label"]:
                raise ValueError("Mixed model labels in a result directory.")
            label = meta["model_label"]
            invariant = {k: meta[k] for k in (
                "model_identity", "manifest_sha256", "source_files", "runtime", "study_phase",
                "forward_dtype", "tf32", "generation_use_cache", "generation_config",
                "rendering_audit",
            )}
            if fixed_meta is not None and fixed_meta != invariant:
                raise ValueError("Model/runtime/measurement identity differs across shards.")
            fixed_meta = invariant
            if meta["source_files"] != protocol["source_files"]:
                raise ValueError("Shard does not use the frozen runtime.")
            if meta["shard"] in shards:
                raise ValueError("Duplicate shard.")
            shards.add(meta["shard"]); expected_shards.add(meta["shards"])
            shard_rows = load_rows(predictions)
            expected_ids = list(tasks)[meta["shard"]::meta["shards"]]
            if ([r["task_id"] for r in shard_rows] != expected_ids
                    or complete["tasks"] != len(expected_ids)
                    or meta["task_ids_sha256"] != digest(expected_ids)):
                raise ValueError("Shard does not contain its exact expected ordered tasks.")
            for row in shard_rows:
                if row["task_id"] in collected:
                    raise ValueError("Duplicate result.")
                if row["model_label"] != label or row["panel"] != "measured":
                    raise ValueError("Result model/panel differs from shard metadata.")
                validate_saved(tasks[row["task_id"]], row)
                collected[row["task_id"]] = row
        if (len(expected_shards) != 1 or shards != set(range(next(iter(expected_shards))))
                or set(collected) != set(tasks)):
            raise ValueError("Require every measured task and every declared shard.")
        if label in models:
            raise ValueError("Repeated model.")
        groups = defaultdict(list)
        for tid, row in collected.items():
            groups[tasks[tid]["task"]].append(row)
        summary = {}
        for kind, values in groups.items():
            valid = [r["scoring"]["valid_label"] for r in values if r["scoring"]["valid_label"] is not None]
            correct = [r["scoring"]["correct"] for r in values if r["scoring"]["correct"] is not None]
            expected = [r["expected_score"] for r in values if r["expected_score"] is not None]
            summary[kind] = {
                "n": len(values), "valid": sum(valid), "valid_denominator": len(valid),
                "correct": sum(correct), "correct_denominator": len(correct),
                "mean_expected_score": sum(expected)/len(expected) if expected else None,
                "responses": dict(Counter(r["response"] for r in values)),
            }
        models[label] = {"descriptive_task_summaries": summary,
                         "interpretation": "Complete pooled task counts; not unit/run uncertainty estimates."}
    write_json(args.output, {
        "status": "complete_for_requested_models", "models": models,
        "study_phase": protocol.get("study_phase", "main"),
        "manifest_sha256": file_hash(args.inputs/"manifest.json"),
        "scope": "Descriptive coverage/scoring report; primary crossed-run analysis is separate.",
    })
    print(json.dumps({"status": "complete_for_requested_models", "models": list(models)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--core-tasks", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--interface-inputs", type=Path, required=True)
    p.add_argument("--seed-base", type=int, default=2026110300)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("prepare-pilot")
    p.add_argument("--core-tasks", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--template-inputs", type=Path, required=True)
    p.add_argument("--training-seed", type=int, default=2026110390)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("freeze-runtime")
    p.add_argument("--inputs", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--model-label", choices=["original", "pilot"]+[f"run-{i:02d}" for i in range(6)], required=True)
    p.add_argument("--panel", choices=["smoke", "measured"], default="measured")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--verify-weights", action="store_true")
    p.add_argument("--prepared-manifest", type=Path,
                   help="Required for a trained run; binds its counterbalanced assignment.")
    p = sub.add_parser("summarize")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--roots", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "prepare-pilot": prepare_pilot, "freeze-runtime": freeze,
     "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
