"""GPU smoke/qualification for the access extension; no study outcomes selected.

Basic qualification replays a fixed original-model procedure-control subset.
Long qualification exercises native thinking boundaries and a 4,096-step cache.
Resource provisioning and workload scheduling are external to this module.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import time

from analysis.qwen_access_extension import final_answer, sha
from analysis.qwen_access_runtime import rendering, sources, write_json
from exposurelab.qwen_packing import load_text_model

POLICY_SHA = "17a762bdf7a9764dc6e9ffd8710453833bc7a672bbd47d42d072bdfd65a0223d"
HELPER_SHA = "024e85b66c88c0091a2167c62daec6e59afc1587feb905e6d61300c0964c3e5a"


def run(args):
    if args.output.exists():
        raise FileExistsError("Use a fresh qualification directory.")
    if sha(args.kernel_policy) != POLICY_SHA or sha(args.kernel_helper) != HELPER_SHA:
        raise ValueError("Numerical policy differs from the qualified native implementation.")
    identity = json.loads(args.checkpoint_receipt.read_text())
    model_path = Path(identity["path"])
    if args.phase == "basic" and model_path.name != "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0":
        raise ValueError("The baseline overlap must use the pinned original snapshot.")
    args.output.mkdir(parents=True)
    started = time.monotonic()
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    spec = importlib.util.spec_from_file_location("_fixed_native_cache", args.kernel_helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    model = load_text_model(str(model_path), dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    close = tokenizer.encode("</think>", add_special_tokens=False)
    if len(close) != 1:
        raise ValueError("Unexpected reasoning delimiter tokenization.")
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    rows, checks = [], {}

    def generate(messages, thinking, cap, minimum=0, raw_logits=False):
        text, ids = rendering(tokenizer, messages, thinking)
        tensor = torch.tensor([ids], device=args.device)
        t0 = time.monotonic()
        with torch.inference_mode():
            output = model.generate(
                input_ids=tensor, attention_mask=torch.ones_like(tensor),
                do_sample=False, use_cache=True, max_new_tokens=cap,
                min_new_tokens=minimum, pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True, output_logits=raw_logits,
            )
        tokens = output.sequences[0, len(ids):].tolist()
        row = {
            "messages": messages, "thinking": thinking, "cap": cap, "minimum": minimum,
            "rendered_prompt": text, "input_token_ids": ids, "generated_token_ids": tokens,
            "raw_response": tokenizer.decode(tokens, skip_special_tokens=False),
            "seconds": time.monotonic() - t0,
            "final": final_answer(tokens, thinking=thinking, max_new_tokens=cap,
                                  eos_ids=eos_ids, close_think_id=close[0],
                                  decode=lambda x: tokenizer.decode(x, skip_special_tokens=False)),
        }
        return row, output

    with helper.installed_policy(args.kernel_policy, POLICY_SHA) as guard:
        if args.phase == "basic":
            golden = [json.loads(line) for line in args.gold.read_text().splitlines()]
            if len(golden) != 8 or any(r["task"]["task"] != "frequency_control" for r in golden):
                raise ValueError("Require exactly the fixed eight procedure controls.")
            for item in golden:
                row, _ = generate([{"role": "user", "content": item["task"]["prompt"]}], False, 8)
                if (row["input_token_ids"] != item["input_token_ids"]
                        or row["generated_token_ids"] != item["generated_token_ids"]):
                    raise ValueError("Original non-thinking control does not reproduce exactly.")
                if row["final"]["status"] != "completed" or row["final"]["final_text"] != item["response"].strip():
                    raise ValueError("Final-output parsing does not reproduce the saved control response.")
                rows.append(row)
            repeated, _ = generate(rows[0]["messages"], False, 8)
            if repeated["generated_token_ids"] != rows[0]["generated_token_ids"]:
                raise ValueError("Fresh generation changed after unrelated intervening prompts.")
            rows.append(repeated)
            checks.update(native_rendering_verified=True, original_nonthinking_overlap_verified=True,
                          repeated_fresh_generation_verified=True, final_parser_verified=True)
        else:
            messages = [{"role": "user", "content":
                         "The supplied identifier is Navor7. Return only that identifier."}]
            for thinking in (False, True):
                row, _ = generate(messages, thinking, 4096)
                rows.append(row)
                if row["final"]["status"] != "completed":
                    raise ValueError("Native final-answer boundary did not complete on the supplied-answer smoke.")
            # This performance/cache probe is outside the study panel. Suppressing
            # early EOS only here guarantees coverage of 4,096 cache positions.
            probe_messages = [{"role": "user", "content":
                               "Write a sequence of simple observations about counting and ordering."}]
            row, output = generate(probe_messages, False, 4096, minimum=4096, raw_logits=True)
            if len(row["generated_token_ids"]) != 4096 or len(output.logits) != 4096:
                raise ValueError("Long cache probe did not cover its declared positions.")
            if not all(bool(torch.isfinite(x).all()) for x in output.logits):
                raise ValueError("Nonfinite unprocessed logits in the long cache probe.")
            cached = output.logits[-1].float()
            with torch.inference_mode():
                prefix = output.sequences[:, :-1]
                uncached = model(
                    input_ids=prefix, attention_mask=torch.ones_like(prefix),
                    use_cache=False, logits_to_keep=1,
                ).logits[:, -1, :].float()
            delta = (cached - uncached).abs()
            # BF16 chunked prefill and recurrent decoding need not be bit-identical.
            # Fix the tolerance before the probe, retain the full diagnostics,
            # and require agreement of the unprocessed top token as well.
            close_enough = torch.allclose(cached, uncached, rtol=.01, atol=.05)
            top_equal = torch.equal(cached.argmax(-1), uncached.argmax(-1))
            row["cache_comparison"] = {
                "max_absolute_logit_difference": float(delta.max()),
                "mean_absolute_logit_difference": float(delta.mean()),
                "rtol": .01, "atol": .05, "top_token_equal": bool(top_equal),
                "within_tolerance": bool(close_enough),
            }
            rows.append(row)
            if not close_enough or not top_equal:
                write_json(args.output / "cache-disagreement.json", row["cache_comparison"])
                raise ValueError("Long cached/uncached comparison needs investigation.")
            checks.update(native_rendering_verified=True, final_parser_verified=True,
                          long_output_cache_verified=True)
        receipt = guard.receipt()
        if len({c["kernel_id"] for c in receipt["calls"]}) != 7:
            raise ValueError("Expected native fused kernel path was not exercised.")
        checks["fixed_kernel_policy_verified"] = True
    (args.output / "observations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = {
        "status": "passed", "phase": args.phase, "checks": checks,
        "source_files": sources(), "qualification_source_sha256": sha(__file__),
        "checkpoint_receipt_sha256": sha(args.checkpoint_receipt),
        "kernel_policy_sha256": POLICY_SHA, "kernel_helper_sha256": HELPER_SHA,
        "kernel_guard_receipt": receipt, "elapsed_seconds": time.monotonic() - started,
        "observations_sha256": sha(args.output / "observations.jsonl"),
        "study_outcomes_used_for_selection": False,
    }
    write_json(args.output / "complete.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("basic", "long"), required=True)
    parser.add_argument("--checkpoint-receipt", type=Path, required=True)
    parser.add_argument("--kernel-policy", type=Path, required=True)
    parser.add_argument("--kernel-helper", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "basic" and args.gold is None:
        parser.error("--gold is required for basic qualification")
    run(args)


if __name__ == "__main__":
    main()
