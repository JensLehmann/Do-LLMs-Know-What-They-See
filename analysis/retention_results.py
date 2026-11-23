"""Check saved official benchmark scores without changing scoring semantics."""
from collections import defaultdict
from pathlib import Path

from exposurelab.io import file_digest, read_json, read_jsonl

COUNTS = {"ifeval": (541, 834), "ifbench": (300, 344)}


def verify_saved_scores(kind, input_path, responses_path, scores, *, checkpoint,
                        audit_sha256, scorer_adapter_sha256):
    """Recompute reported totals and retain every benchmark prompt, including caps."""
    if kind not in COUNTS:
        raise ValueError("Unknown instruction-following benchmark.")
    input_path, responses_path, scores = map(Path, (input_path, responses_path, scores))
    report = read_json(scores / "report.json")
    if (report["status"] != "audited_main_checkpoint_official_retention_scores"
            or report["benchmark"] != kind or report["checkpoint"] != checkpoint
            or report["audit_sha256"] != audit_sha256
            or report["scorer_adapter_sha256"] != scorer_adapter_sha256
            or report["responses_sha256"] != file_digest(responses_path)
            or report["input_sha256"] != file_digest(input_path)):
        raise ValueError("Saved score provenance differs from the audited checkpoint.")
    inputs, responses = list(read_jsonl(input_path)), list(read_jsonl(responses_path))
    prompts, instructions = COUNTS[kind]
    if (len(inputs) != len(responses) or len(inputs) != prompts
            or len({r["key"] for r in inputs}) != prompts
            or len({r["prompt"] for r in inputs}) != prompts
            or [(r["key"], r["prompt"]) for r in inputs] !=
            [(r["key"], r["prompt"]) for r in responses]
            or sum(len(r["instruction_id_list"]) for r in inputs) != instructions):
        raise ValueError("The complete ordered benchmark input/response frame is required.")
    if any(r["stop_reason"] not in {"eos", "token_limit"} for r in responses):
        raise ValueError("Unknown generation stop reason.")
    caps = sum(r["stop_reason"] == "token_limit" for r in responses)
    if caps != report["token_limit_count"]:
        raise ValueError("Capped responses were omitted or recounted incorrectly.")
    result = {}
    for mode in ("strict", "loose"):
        path = scores / (mode + "-scores.jsonl")
        if file_digest(path) != report["score_files_sha256"][mode]:
            raise ValueError("Saved official score bytes changed.")
        rows = list(read_jsonl(path))
        if len(rows) != prompts:
            raise ValueError("Every prompt needs its saved strict and loose score.")
        categories = defaultdict(lambda: {"correct": 0, "total": 0})
        prompt_correct = instruction_correct = 0
        for example, scored in zip(inputs, rows, strict=True):
            values = scored["follow_instruction_list"]
            if (scored["prompt"] != example["prompt"]
                    or scored["instruction_id_list"] != example["instruction_id_list"]
                    or len(values) != len(example["instruction_id_list"])
                    or any(type(value) is not bool for value in values)
                    or type(scored["follow_all_instructions"]) is not bool
                    or scored["follow_all_instructions"] != all(values)):
                raise ValueError("Score identity or prompt/instruction aggregation differs.")
            prompt_correct += int(scored["follow_all_instructions"])
            instruction_correct += sum(values)
            for name, value in zip(example["instruction_id_list"], values, strict=True):
                categories[name]["total"] += 1
                categories[name]["correct"] += int(value)
        reconstructed = {
            "prompt_correct": prompt_correct, "prompts": prompts,
            "prompt_accuracy": prompt_correct / prompts,
            "instruction_correct": instruction_correct, "instructions": instructions,
            "instruction_accuracy": instruction_correct / instructions,
            "by_instruction_category": dict(categories),
        }
        if reconstructed != report["metrics"][mode]:
            raise ValueError("Reported official benchmark totals do not reproduce.")
        result[mode] = reconstructed
    return {
        "status": "official_saved_scores_and_full_denominators_verified",
        "checkpoint": checkpoint, "benchmark": kind, "metrics": result,
        "token_limit_count": caps, "report_sha256": file_digest(scores / "report.json"),
        "input_sha256": file_digest(input_path), "responses_sha256": file_digest(responses_path),
        "score_files_sha256": report["score_files_sha256"],
        "audit_sha256": audit_sha256,
        "scope": "Saved official outcomes and aggregation checked; no new scoring rule or inference.",
    }
