"""Synthetic-only cached/uncached native Qwen generation equivalence check."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

TASK_IDS = (
    "familiarity-smoke:assertion:t0:w0",
    "smoke:familiarity-map:c0:p2:letter_to_category:f0",
    "qwen-smoke:answer_free",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh cache-check output directory.")
    from analysis.qwen_behavior import load_packet, model_identity, sources
    from exposurelab.qwen_chat import render_nonthinking, rendering_receipt
    from exposurelab.qwen_packing import load_text_model
    import torch
    from transformers import AutoTokenizer
    protocol, _ = load_packet(args.inputs)
    identity = model_identity(args.model, "original", protocol, False)
    tasks = {task["task_id"]: task for task in (
        json.loads(line) for line in (args.inputs / "smoke-tasks.jsonl").read_text().splitlines()
    )}
    if any(task_id not in tasks for task_id in TASK_IDS):
        raise ValueError("Synthetic task panel differs.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True)
    record = {
        "status": "loading", "synthetic_only": True, "task_ids": list(TASK_IDS),
        "model_identity": identity, "source_files": sources(),
        "diagnostic_source_sha256": sha(__file__),
        "smoke_tasks_sha256": sha(args.inputs / "smoke-tasks.jsonl"),
        "cap": 48, "do_sample": False, "dtype": "bfloat16", "tf32": False,
        "runtime": {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "tokenizers", "huggingface-hub")},
        "cases": [],
    }
    output = args.output / "cachecheck.json"
    write(output, record)
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                              trust_remote_code=False)
    record["tokenizer_load_seconds"] = time.monotonic() - started
    record["rendering_audit"] = rendering_receipt(tokenizer)
    write(output, record)
    started = time.monotonic()
    model = load_text_model(str(args.model), dtype=torch.bfloat16,
                            local_files_only=True).to(args.device).eval()
    torch.cuda.synchronize(args.device)
    record["model_load_seconds"] = time.monotonic() - started
    record["device_name"] = torch.cuda.get_device_name(args.device)
    record["status"] = "checking"
    write(output, record)
    for task_id in TASK_IDS:
        task = tasks[task_id]
        messages = [{"role": "user", "content": task["prompt"]}]
        prefix = render_nonthinking(tokenizer, messages, add_generation_prompt=True,
                                     tokenize=True)
        case = {
            "task_id": task_id, "prompt": task["prompt"],
            "rendered_prompt": render_nonthinking(tokenizer, messages, add_generation_prompt=True),
            "input_token_ids": prefix, "generations": {},
        }
        for cached in (True, False):
            ids = torch.tensor([prefix], device=args.device)
            torch.cuda.synchronize(args.device)
            started = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    use_cache=cached, max_new_tokens=48,
                    pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize(args.device)
            seconds = time.monotonic() - started
            tokens = generated[0, len(prefix):].tolist()
            case["generations"]["cached" if cached else "uncached"] = {
                "token_ids": tokens, "decoded_raw": tokenizer.decode(tokens, skip_special_tokens=False),
                "response": tokenizer.decode(tokens, skip_special_tokens=True),
                "seconds": seconds, "output_tokens_per_second": len(tokens) / seconds,
                "hit_token_cap": len(tokens) == 48,
            }
        left = case["generations"]["cached"]["token_ids"]
        right = case["generations"]["uncached"]["token_ids"]
        case["identical_tokens"] = left == right
        case["first_differing_token"] = next(
            (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
            min(len(left), len(right)) if len(left) != len(right) else None,
        )
        record["cases"].append(case)
        write(output, record)
    record["all_identical_tokens"] = all(case["identical_tokens"] for case in record["cases"])
    record["status"] = "complete" if record["all_identical_tokens"] else "failed_token_equivalence"
    write(output, record)
    print(json.dumps({
        "status": record["status"], "cases": len(record["cases"]),
        "output": str(output), "model_load_seconds": record["model_load_seconds"],
    }))
    if not record["all_identical_tokens"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
