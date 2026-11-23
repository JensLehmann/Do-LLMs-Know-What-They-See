"""Checkpoint-format competence using frozen pilot prompts and counting controls."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.provenance import environment_record, source_snapshot
from exposurelab.runtime import prompt_tokens

FAMILIES = ("answer_choice", "exposure", "frequency_control", "prospective", "truth")


def response_field(raw, termination):
    """Decode the entire response field under an explicitly versioned delimiter."""
    if termination == "eos_or_token_limit":
        return raw.strip()
    if termination == "first_newline":
        return raw.partition("\n")[0].strip()
    raise ValueError("Unknown response termination rule.")


def qualifying_formats(stages, policy):
    groups = policy.get("comparison_groups", [
        {"name": "all_stages_common_completion", "mode": "completion",
         "stages": ["base", "sft", "dpo", "rlvr"]},
        {"name": "posttrained_common_completion", "mode": "completion",
         "stages": ["sft", "dpo", "rlvr"]},
        {"name": "posttrained_native_chat", "mode": "chat",
         "stages": ["sft", "dpo", "rlvr"]},
    ])
    common = {}
    for group in groups:
        name, mode, included = group["name"], group["mode"], group["stages"]
        if (not included or name in common
                or any(stage not in stages or mode not in stages[stage] for stage in included)):
            raise ValueError("Comparison group is empty, duplicated, or unsupported by the panel.")
        common[name] = next((variant for variant in policy["format_order"]
                             if all(stages[stage][mode][variant]["passes"] for stage in included)), None)
    return common


def summarize(tasks, predictions, variants, valid_minimum=.95, counting_minimum=.90):
    if [r["task_id"] for r in tasks] != [r["task_id"] for r in predictions]:
        raise ValueError("Predictions must cover the exact ordered task list.")
    if len({r["task_id"] for r in tasks}) != len(tasks):
        raise ValueError("Duplicate task identity.")
    grouped = defaultdict(list)
    for task, prediction in zip(tasks, predictions, strict=True):
        if task["format_variant"] not in variants or task["task"] not in FAMILIES:
            raise ValueError("Unexpected format or task family.")
        response = prediction["response"]
        if not isinstance(response, str):
            raise ValueError("Expected the recorded decoded response string.")
        grouped[task["format_variant"], task["task"]].append({
            "valid": response in task["options"],
            "count_correct": (response == task["correct"]
                              if task["task"] == "frequency_control" else None),
        })
    output = {}
    for variant in variants:
        families = {}
        for family in FAMILIES:
            rows = grouped[variant, family]
            if not rows:
                raise ValueError("Every format needs every prespecified task family.")
            families[family] = {
                "n": len(rows), "valid_label_rate": sum(r["valid"] for r in rows) / len(rows),
            }
            if family == "frequency_control":
                families[family]["correct_rate"] = sum(r["count_correct"] for r in rows) / len(rows)
        output[variant] = {
            "families": families,
            "passes": (all(r["valid_label_rate"] >= valid_minimum for r in families.values())
                       and families["frequency_control"]["correct_rate"] >= counting_minimum),
        }
    return output


def evaluate(args):
    policy = read_json(args.policy)
    if (file_digest(args.tasks) != policy["tasks_sha256"]
            or source_snapshot()["sha256"] != policy["scientific_source_sha256"]
            or file_digest(Path(__file__)) != policy["evaluator_sha256"]):
        raise ValueError("Frozen format protocol inputs or source changed.")
    spec = next(row for row in policy["models"] if row["stage"] == args.stage)
    record_path = args.models / f"{args.stage}-complete.json"
    if file_digest(record_path) != policy["download_records_sha256"][record_path.name]:
        raise ValueError("Pinned download record changed.")
    completed = read_json(record_path)
    if (completed["repository"] != spec["repository"] or completed["revision"] != spec["revision"]
            or completed["panel_sha256"] != spec.get("model_panel_sha256",
                                                     policy.get("model_panel_sha256"))):
        raise ValueError("Checkpoint identity differs from the frozen panel.")
    if args.output.exists():
        raise ValueError("Use a fresh evaluation directory; do not silently resume.")
    snapshot = Path(completed["snapshot"])
    for filename, expected in {**completed["metadata_sha256"],
                               **completed["weights_sha256"]}.items():
        if file_digest(snapshot / filename) != expected:
            raise ValueError(f"Cached model file changed: {filename}")
    tasks = list(read_jsonl(args.tasks))
    if len(tasks) != policy["tasks_per_mode"] or any(not row["options"] for row in tasks):
        raise ValueError("Unexpected format task list.")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    termination = policy.get("response_termination", "eos_or_token_limit")
    response_field("", termination)  # Reject an unrecognized policy before loading weights.
    args.output.mkdir(parents=True)
    metadata = {
        "status": "format_diagnostic_not_natural_fact_evaluation",
        "stage": args.stage, "repository": spec["repository"], "revision": spec["revision"],
        "policy_sha256": file_digest(args.policy), "tasks_sha256": file_digest(args.tasks),
        "download_record_sha256": file_digest(record_path),
        "evaluator_sha256": file_digest(Path(__file__)), "environment": environment_record(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dtype": "bfloat16", "trust_remote_code": False, "weights_only": True,
        "decoding": {"do_sample": False, "max_new_tokens": policy["max_new_tokens"]},
        "response_termination": termination,
        "modes": spec["modes"],
    }
    atomic_json(args.output / "metadata.json", metadata)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, weights_only=True,
        use_safetensors=completed["weight_format"] == "safetensors",
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    reports = {}
    for mode in spec["modes"]:
        rows = []
        path = args.output / f"{mode}-predictions.jsonl"
        with path.open("x") as output:
            for task in tasks:
                prefix = prompt_tokens(tokenizer, task["prompt"], mode)
                if len(prefix) + policy["max_new_tokens"] > model.config.max_position_embeddings:
                    raise ValueError("Format prompt exceeds this model's context limit.")
                stopping = ({"stop_strings": ["\n"], "tokenizer": tokenizer}
                            if termination == "first_newline" else {})
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=torch.tensor([prefix], device="cuda:0"),
                        attention_mask=torch.ones((1, len(prefix)), dtype=torch.long, device="cuda:0"),
                        do_sample=False, max_new_tokens=policy["max_new_tokens"],
                        pad_token_id=tokenizer.eos_token_id,
                        **stopping,
                    )
                generated_ids = generated[0, len(prefix):].tolist()
                raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
                row = {
                    "task_id": task["task_id"],
                    "response": response_field(raw, termination),
                    "raw_decoded_response": raw,
                    "response_termination": termination,
                    "generated_token_ids": generated_ids,
                    "task": task["task"], "format_variant": task["format_variant"],
                }
                rows.append(row)
                output.write(json.dumps(row, allow_nan=False) + "\n")
                output.flush()
                os.fsync(output.fileno())
        reports[mode] = {
            "predictions_sha256": file_digest(path),
            "variants": summarize(tasks, rows, policy["format_order"],
                                  policy["valid_label_minimum"], policy["counting_minimum"]),
        }
        print(f"Completed {args.stage}/{mode}: {len(rows)} format tasks.", flush=True)
    atomic_json(args.output / "complete.json", {
        "status": "checkpoint_format_diagnostic_complete",
        "metadata_sha256": file_digest(args.output / "metadata.json"),
        "policy_sha256": file_digest(args.policy), "reports": reports,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })


def panel_report(root, policy_path, tasks_path):
    policy = read_json(policy_path)
    if file_digest(tasks_path) != policy["tasks_sha256"]:
        raise ValueError("Task identity changed.")
    tasks, stages = list(read_jsonl(tasks_path)), {}
    for spec in policy["models"]:
        stage = spec["stage"]
        complete = read_json(root / stage / "complete.json")
        if (complete["status"] != "checkpoint_format_diagnostic_complete"
                or complete["policy_sha256"] != file_digest(policy_path)
                or complete["metadata_sha256"] != file_digest(root / stage / "metadata.json")):
            raise ValueError("Incomplete or inconsistent checkpoint evaluation.")
        stages[stage] = {}
        for mode in spec["modes"]:
            file = root / stage / f"{mode}-predictions.jsonl"
            if file_digest(file) != complete["reports"][mode]["predictions_sha256"]:
                raise ValueError("Prediction identity changed.")
            stages[stage][mode] = summarize(
                tasks, list(read_jsonl(file)), policy["format_order"],
                policy["valid_label_minimum"], policy["counting_minimum"])
    common = qualifying_formats(stages, policy)
    return {
        "status": "format_competence_report_not_H3_result",
        "policy_sha256": file_digest(policy_path), "stages": stages,
        "response_termination": policy.get("response_termination", "eos_or_token_limit"),
        "first_qualifying_formats": common,
        "interpretation": [
            "Passing is necessary response competence, not validated training-memory self-report.",
            "A missing common format is not evidence of worse metacognition at any stage.",
            "Only strict label validity and counting accuracy determine qualification.",
            "Final natural-fact tasks still require their own response-validity checks.",
            "No option likelihoods, natural-fact judgments or readout outcomes are used here.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--models", type=Path, required=True)
    run.add_argument("--stage", required=True, help="Model key from the pinned policy.")
    report = sub.add_parser("report")
    report.add_argument("--root", type=Path, required=True)
    for command in (run, report):
        command.add_argument("--tasks", type=Path, required=True)
        command.add_argument("--policy", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args)
    else:
        if args.output.exists():
            raise ValueError("Refuse to overwrite a completed format report.")
        atomic_json(args.output, panel_report(args.root, args.policy, args.tasks))


if __name__ == "__main__":
    main()
