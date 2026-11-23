"""Read complete official scores and bind them to audited generation artifacts."""
from collections import defaultdict
from pathlib import Path

from analysis.main_inputs import checkpoint_proof
from analysis.retention_intervals import MODELS
from analysis.retention_results import COUNTS, verify_saved_scores
from exposurelab.io import file_digest, read_json, read_jsonl

SCORER_FIELDS = (
    "scorer_adapter_sha256", "scorer_parent_policy_sha256", "scorer_files_sha256",
    "scorer_requirements_sha256", "scoring",
)


def load_retention_checkpoint_scores(benchmark, input_path, input_sha256, name, specification, *,
                                     protocol_sha256, original_model, scorer_adapter_sha256):
    """Verify one checkpoint's saved outcomes; this function performs no inference."""
    if benchmark not in COUNTS or name not in MODELS:
        raise ValueError("Unknown benchmark or checkpoint.")
    input_path = Path(input_path)
    if file_digest(input_path) != input_sha256:
        raise ValueError("The official benchmark input changed.")
    examples = list(read_jsonl(input_path))
    prompts, instructions = COUNTS[benchmark]
    if (len(examples) != prompts or len({row["key"] for row in examples}) != prompts
            or len({row["prompt"] for row in examples}) != prompts
            or sum(len(row["instruction_id_list"]) for row in examples) != instructions):
        raise ValueError("The complete ordered official prompt/instruction frame is required.")
    generation, scores = Path(specification["generation"]), Path(specification["scores"])
    report_path = scores / "report.json"
    if (file_digest(report_path) != specification["report_sha256"]
            or file_digest(generation / "complete.json") != specification["generation_complete_sha256"]):
        raise ValueError("A registered score report or generation completion changed.")
    report = read_json(report_path)
    metadata, completion = read_json(generation / "metadata.json"), read_json(generation / "complete.json")
    responses_path = generation / "responses.jsonl"
    if (completion["status"] != "generation_complete_unscored"
            or completion["examples"] != prompts or metadata["examples"] != prompts
            or completion["metadata_sha256"] != file_digest(generation / "metadata.json")
            or completion["responses_sha256"] != file_digest(responses_path)
            or metadata["input_sha256"] != input_sha256
            or metadata["batch_size"] != 8 or metadata["allow_tf32"] is not False
            or metadata["computation_dtype"] != "float32" or metadata["weight_loading_dtype"] != "bfloat16"
            or metadata["prompt_mode"] != "native_user_chat_no_system"
            or metadata["generation"]["max_new_tokens"] != 2048
            or metadata["generation"]["do_sample"] is not False or metadata["generation"]["num_beams"] != 1):
        raise ValueError("Benchmark generation provenance or fixed settings differ.")
    if name == "original":
        if (report["status"] != "complete_original_official_scores_reproduced"
                or metadata["model"] != original_model):
            raise ValueError("The original checkpoint or reproduced scorer report differs.")
    else:
        audit = checkpoint_proof(
            specification["audit"], specification["audit_sha256"], name, protocol_sha256)
        if (metadata["model"] != audit["model"]
                or audit["generation_checks"][name + "-" + benchmark]["complete_sha256"]
                != file_digest(generation / "complete.json")):
            raise ValueError("Scored responses differ from their independent full measurement audit.")
        verify_saved_scores(
            benchmark, input_path, responses_path, scores, checkpoint=name,
            audit_sha256=specification["audit_sha256"], scorer_adapter_sha256=scorer_adapter_sha256)
    scorer = {key: report[key] for key in SCORER_FIELDS}
    if scorer["scorer_adapter_sha256"] != scorer_adapter_sha256:
        raise ValueError("The official scorer adapter differs.")
    if (report["benchmark"] != benchmark or report["input_sha256"] != input_sha256
            or report["responses_sha256"] != file_digest(responses_path)):
        raise ValueError("The official score report is bound to different prompts or responses.")
    responses = list(read_jsonl(responses_path))
    if (len(responses) != prompts
            or [(row["key"], row["prompt"]) for row in responses] !=
            [(row["key"], row["prompt"]) for row in examples]
            or any(row["stop_reason"] not in {"eos", "token_limit"} for row in responses)):
        raise ValueError("Scored benchmark response coverage differs.")
    capped = [int(row["stop_reason"] == "token_limit") for row in responses]
    if sum(capped) != report["token_limit_count"]:
        raise ValueError("Capped responses were omitted or altered.")
    panel = {"capped": capped}
    for mode in ("strict", "loose"):
        score_path = scores / (mode + "-scores.jsonl")
        if file_digest(score_path) != report["score_files_sha256"][mode]:
            raise ValueError("The saved official score bytes changed.")
        rows = list(read_jsonl(score_path))
        if len(rows) != prompts:
            raise ValueError("A prompt was omitted from official scoring.")
        categories = defaultdict(lambda: {"correct": 0, "total": 0})
        prompt_scores, instruction_scores = [], []
        for example, response, row in zip(examples, responses, rows, strict=True):
            values = row["follow_instruction_list"]
            if (row["prompt"] != example["prompt"] or row["response"] != response["response"]
                    or row["instruction_id_list"] != example["instruction_id_list"]
                    or len(values) != len(example["instruction_id_list"])
                    or any(type(value) is not bool for value in values)
                    or type(row["follow_all_instructions"]) is not bool
                    or row["follow_all_instructions"] != all(values)):
                raise ValueError("Prompt identity or instruction aggregation differs.")
            prompt_scores.append(int(row["follow_all_instructions"]))
            instruction_scores.append(sum(values))
            for category, value in zip(example["instruction_id_list"], values, strict=True):
                categories[category]["total"] += 1
                categories[category]["correct"] += int(value)
        expected = {
            "prompt_correct": sum(prompt_scores), "prompts": prompts,
            "prompt_accuracy": sum(prompt_scores) / prompts,
            "instruction_correct": sum(instruction_scores), "instructions": instructions,
            "instruction_accuracy": sum(instruction_scores) / instructions,
            "by_instruction_category": dict(categories),
        }
        if expected != report["metrics"][mode]:
            raise ValueError("Official score aggregates do not reproduce.")
        panel[mode + "_prompt"], panel[mode + "_instruction"] = prompt_scores, instruction_scores
    return {
        "unit_ids": [row["key"] for row in examples],
        "instruction_counts": [len(row["instruction_id_list"]) for row in examples],
        "panel": panel, "official_scorer": scorer,
        "generation_contract": {key: metadata[key] for key in ("generation", "chat_template", "prompt_mode")},
        "binding": {
            "model": metadata["model"], "score_report_sha256": file_digest(report_path),
            "responses_sha256": completion["responses_sha256"],
            "generation_completion_sha256": file_digest(generation / "complete.json"),
            "score_files_sha256": report["score_files_sha256"],
            "audit_sha256": specification.get("audit_sha256"),
        },
    }


def load_retention_scores(benchmark, input_path, input_sha256, specifications, *,
                          protocol_sha256, original_model, scorer_adapter_sha256):
    if set(specifications) != set(MODELS):
        raise ValueError("The full eight-model benchmark panel is required.")
    loaded = {
        name: load_retention_checkpoint_scores(
            benchmark, input_path, input_sha256, name, specification,
            protocol_sha256=protocol_sha256, original_model=original_model,
            scorer_adapter_sha256=scorer_adapter_sha256)
        for name, specification in specifications.items()
    }
    original = loaded["original"]
    for item in loaded.values():
        if any(item[key] != original[key] for key in (
                "unit_ids", "instruction_counts", "official_scorer", "generation_contract")):
            raise ValueError("Benchmark frame, official scorer or generation contract differs across models.")
    trained_ids = [loaded[name]["binding"]["model"]["experiment_provenance_sha256"]
                   for name in MODELS if name != "original"]
    if len(set(trained_ids)) != 7:
        raise ValueError("The retention panel must contain seven distinct trained checkpoints.")
    return {
        "unit_ids": original["unit_ids"], "instruction_counts": original["instruction_counts"],
        "panels": {name: item["panel"] for name, item in loaded.items()},
        "binding": {"benchmark": benchmark, "input_sha256": input_sha256,
                    "models": {name: item["binding"] for name, item in loaded.items()},
                    "official_scorer": original["official_scorer"], "protocol_sha256": protocol_sha256},
    }
