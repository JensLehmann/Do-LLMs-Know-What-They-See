"""Compare reconstructed training examples to the independent saved evaluation records."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import accumulate
import json
import math
from pathlib import Path
from statistics import mean
import sys


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def timing(counts, logs, markers):
    boundaries = list(
        accumulate(counts[str(i)]["excluded_experimental_documents"] for i in range(len(logs)))
    )
    peak = max(r["lr"] for r in logs)
    out = {}
    for kind, ordinals in markers.items():
        steps = [bisect_left(boundaries, ordinal) for ordinal in ordinals]
        rates = [logs[step]["lr"] / peak for step in steps]
        out[kind] = dict(
            first_update=min(steps) + 1,
            last_update=max(steps) + 1,
            min_lr_share=min(rates),
            mean_lr_share=mean(rates),
            max_lr_share=max(rates),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "source",
        "tokenizer",
        "reconstructed",
        "provenance",
        "model-results",
        "runner-dir",
        "output",
    ):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--family", choices=["olmo", "qwen"], required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from exposurelab.packing import pack_documents
    from exposurelab.prepare import interleave_replay
    from exposurelab.retention import replay_target_mask
    from transformers import AutoTokenizer

    spec = spec_from_file_location("frozen_runner", args.runner_dir / "pcrun3.py")
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    model = runner.Model.__new__(runner.Model)
    model.family = args.family
    model.tok = AutoTokenizer.from_pretrained(
        str(args.tokenizer), local_files_only=True, trust_remote_code=False
    )
    source = json.loads((args.provenance / "source/source-variant.json").read_text())
    assert (
        sha256(model.tok.chat_template.encode()).hexdigest()
        == source["templates"]["chat_template_sha256"]
    )
    for module in ("packing", "prepare", "retention"):
        name = f"exposurelab/{module}.py"
        assert sha256((args.source / name).read_bytes()).hexdigest() == source["files"][name]
    result = {"family": args.family, "source_sha256": source["files_sha256"], "runs": {}}
    for run in (0, 1):
        key = f"run-{run:02d}"
        tasks = [
            t
            for t in read_jsonl(args.model_results / "probe" / f"tasks-P-run{run:02d}.jsonl")
            if t["family"] in ("mc_trained", "verify_trained")
        ]
        observations = {}
        for f in (args.model_results / "probe" / key).glob("shard-*/records.jsonl"):
            for row in read_jsonl(f):
                assert row["task_id"] not in observations
                observations[row["task_id"]] = row
        by_key = {}
        truth_prob = defaultdict(dict)
        for t in tasks:
            gold = (
                t["correct_code"]
                if t["family"] == "mc_trained"
                else ("Yes" if t["is_target"] else "No")
            )
            if t["family"] == "mc_trained":
                slot = t["task_id"].split(":")[-1].replace("mc-trained", "mc")
            else:
                slot = "verify0" if t["is_target"] else "verify1"
            k = t["unit_id"], slot
            assert k not in by_key
            by_key[k] = (t, gold, observations[t["task_id"]])
        logs = read_jsonl(args.provenance / "training" / key / "training.jsonl")
        assert all(r["update"] == i and r["packs"] == 32 * i for i, r in enumerate(logs, 1))
        if args.family == "olmo":
            maskmeta = json.loads((args.provenance / "masks" / key / "manifest.json").read_text())
            counts = maskmeta["totals"]
            assert (
                maskmeta["source_passages_sha256"]
                == json.loads((args.provenance / "design" / key / "text-audit.json").read_text())[
                    "passages_sha256"
                ]
            )
        else:
            counts = json.loads((args.provenance / "inputs/state.json").read_text())[
                "reference_mask_counts"
            ][run]
        assert counts["packs"] == logs[-1]["packs"] and counts["reference_tokens"] == sum(
            r["reference_tokens"] for r in logs
        )
        assert (
            counts["excluded_experimental_documents"]
            == json.loads((args.provenance / "design" / key / "text-audit.json").read_text())[
                "passages"
            ]
        )
        trained = read_jsonl(args.reconstructed / (key + ".jsonl"))
        assert len(trained) == len(by_key) == 4608
        markers = defaultdict(list)
        answer_counts = Counter()
        token_ids = {}
        nll = defaultdict(list)
        samples = Counter()
        correct_mass = defaultdict(list)
        d_probability = []

        def encode(text):
            return model.tok.encode(text, add_special_tokens=False)

        for row in trained:
            _, kind, index = row["template"].split(":")
            slot = kind + index
            t, gold, r = by_key.pop((row["unit_id"], slot))
            prompt, prefix_ids = model.render(t["messages"])
            assert (
                sha256(prompt.encode()).hexdigest() == r["prompt_sha256"]
                and len(prefix_ids) == r["prompt_tokens"]
            )
            assert row["text"].startswith(prompt + gold)
            suffix = row["text"][len(prompt + gold) :]
            assert suffix in ("<|endoftext|>", "<|im_end|>\n")
            doc = next(
                interleave_replay(
                    [row],
                    [[model.tok.eos_token_id] * 2],
                    encode,
                    model.tok.eos_token_id,
                    2048,
                    4,
                    Counter(),
                )
            )
            start = len(prefix_ids)
            target = encode(gold)
            assert len(target) == 1
            assert target == r["code_first_logprobs"][gold][gold]["ids"]
            assert (
                doc["token_ids"][:start] == prefix_ids
                and doc["token_ids"][start : start + len(target)] == target
            )
            # Surround the complete study record with two unrelated replay docs. The original
            # packer masks only the first token of each doc; the original KL helper selects replay.
            filler = {"token_ids": [model.tok.eos_token_id] * 2, "record": None}
            (pack,) = pack_documents([filler, doc, filler], 2048, model.tok.pad_token_id)
            end = len(doc["token_ids"]) + 2
            pos = start + 2
            assert (
                pack["labels"][pos] == target[0]
                and pack["document_ids"][pos - 1] == pack["document_ids"][pos]
            )
            mask = replay_target_mask(pack, [(0, 2), (end, end + 2)])
            assert not mask[pos] and mask[end + 1]
            markers[slot].append(row["ordinal"])
            answer_counts[gold] += 1
            token_ids[gold] = target[0]
            loss = -r["code_first_logprobs"][gold][gold]["first_logprob"]
            nll[kind].append(loss)
            probs = {}
            for option, spellings in r["code_first_logprobs"].items():
                forms = {
                    v["ids"][0]: v["first_logprob"]
                    for v in spellings.values()
                    if len(v["ids"]) == 1
                }
                assert forms
                probs[option] = sum(math.exp(v) for v in forms.values())
            total = sum(probs.values())
            correct_mass[kind].append(probs[gold] / total)
            if kind == "mc":
                d_probability.append(probs["D"] / total)
            if kind == "verify":
                truth_prob[t["unit_id"]][gold] = probs["Yes"] / total
            samples[(kind, r["response"].strip().rstrip("."))] += 1
        assert (
            not by_key
            and all(len(vals) == 1152 for vals in markers.values())
            and len(truth_prob) == 1152
        )
        gaps = [v["Yes"] - v["No"] for v in truth_prob.values()]
        assert all(set(v) == {"Yes", "No"} for v in truth_prob.values())
        run_result = dict(
            practice_exchanges=len(trained),
            gold_counts=answer_counts,
            target_ids=token_ids,
            total_loss_tokens=counts["nll_tokens"],
            study_loss_tokens=counts["nll_tokens"] - counts["reference_tokens"],
            practice_answer_tokens_per_million_loss_tokens=len(trained)
            / counts["nll_tokens"]
            * 1e6,
            final_updates=len(logs),
            full_supervised_target_mean_final_nll_nats={k: mean(v) for k, v in nll.items()},
            final_correct_option_conditional_mass={k: mean(v) for k, v in correct_mass.items()},
            final_mc_conditional_D_probability=mean(d_probability),
            emissions={
                k: {answer: n for (task, answer), n in samples.items() if task == k} for k in nll
            },
            verify_mean_conditional_yes_on_true=mean(v["Yes"] for v in truth_prob.values()),
            verify_mean_conditional_yes_on_practiced_false=mean(
                v["No"] for v in truth_prob.values()
            ),
            verify_mean_paired_truth_separation=mean(gaps),
            ordinal_bounds={k: [min(v), max(v)] for k, v in markers.items()},
        )
        if args.family == "olmo":
            with gzip.open(args.runner_dir / "olmo-update-counts.json.gz", "rt") as stream:
                stepcounts = json.load(stream)[key]
            original_bytes = (json.dumps(stepcounts, indent=2, sort_keys=True) + "\n").encode()
            assert sha256(original_bytes).hexdigest() == maskmeta["per_update_counts_sha256"]
            assert len(stepcounts) == len(logs)
            assert (
                sum(r["excluded_experimental_documents"] for r in stepcounts.values())
                == counts["excluded_experimental_documents"]
            )
            assert all(
                stepcounts[str(i)]["reference_tokens"] == r["reference_tokens"]
                for i, r in enumerate(logs)
            )
            run_result["practice_update_schedule"] = timing(stepcounts, logs, markers)
        result["runs"][key] = run_result
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
