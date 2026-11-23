"""Validate reference-regularized FSDP training and interrupted recovery."""

import argparse
from collections import Counter
from pathlib import Path
import random
import subprocess
import sys

from analysis.reference_masks import prepare
from .alignment import pack_totals, spread_masked_packs
from .checkpoints import model_files
from .io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from .packing import make_attention_mask, pack_documents
from .batching import rank_microbatches


def tiny_model(model_type):
    from transformers import (
        GPTNeoXConfig, GPTNeoXForCausalLM, Olmo2Config, Olmo2ForCausalLM,
        OlmoeConfig, OlmoeForCausalLM, Olmo3Config, Olmo3ForCausalLM,
    )
    common = dict(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=2048,
        eos_token_id=1, pad_token_id=0, bos_token_id=3, attention_dropout=.1,
    )
    if model_type == "olmo2":
        config, model_class = Olmo2Config(**common, num_key_value_heads=4), Olmo2ForCausalLM
    elif model_type == "olmo3":
        # Exercise both attention types in the released 3:1 layer pattern.
        # The scientific block size (2048) stays below the real 4096 window.
        config = Olmo3Config(
            **{**common, "num_hidden_layers": 4, "max_position_embeddings": 4096},
            num_key_value_heads=4, sliding_window=4096,
            layer_types=["sliding_attention"] * 3 + ["full_attention"])
        model_class = Olmo3ForCausalLM
    elif model_type == "olmoe":
        config = OlmoeConfig(**common, num_key_value_heads=4,
                            num_experts=4, num_experts_per_tok=2)
        model_class = OlmoeForCausalLM
    elif model_type == "gpt_neox":
        config, model_class = GPTNeoXConfig(**common, hidden_dropout=.1), GPTNeoXForCausalLM
    else:
        raise ValueError("Unsupported runtime-validation architecture.")
    config._attn_implementation = "sdpa"
    return model_class(config)


def check_document_isolation(model):
    """Compare packed logits to separate forwards with identical position IDs."""
    import torch
    model.eval()
    left, right = [4, 5, 6, 7, 1], [19, 20, 21, 22, 23, 1]
    packs = list(pack_documents(
        [{"token_ids": left}, {"token_ids": right}], 16, 0))
    pack = packs[0]
    ids = torch.tensor([pack["input_ids"]])
    documents = torch.tensor([pack["document_ids"]])
    positions = torch.tensor([pack["position_ids"]])
    with torch.inference_mode():
        packed = model(input_ids=ids, position_ids=positions,
                       attention_mask=make_attention_mask(documents, torch.float32)).logits
        separate = torch.cat([
            model(input_ids=torch.tensor([tokens]),
                  position_ids=torch.arange(len(tokens))[None]).logits
            for tokens in (left, right)
        ], dim=1)
        difference = (packed[:, :len(left) + len(right)] - separate).abs().max().item()
        if not torch.allclose(packed[:, :len(left) + len(right)], separate,
                              atol=1e-6, rtol=1e-5):
            raise RuntimeError(f"Packed attention crosses document boundaries: {difference}")
    return difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--microbatch-packs", type=int, default=1)
    parser.add_argument("--optimizer-foreach", choices=("auto", "false"), default="auto")
    parser.add_argument("--model-type", choices=("olmo2", "olmo3", "olmoe", "gpt_neox"),
                        default="olmo2")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh runtime-validation directory.")
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    if torch.cuda.device_count() != args.world_size:
        raise SystemExit("Visible GPU count differs from requested world size.")
    args.output.mkdir(parents=True)
    torch.manual_seed(9182)
    initial = tiny_model(args.model_type)
    config = initial.config
    isolation_difference = check_document_isolation(initial)
    base = args.output / "tiny-base"
    initial.save_pretrained(base, safe_serialization=True)
    del initial
    vocabulary = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "<bos>": 3,
                  **{f"t{i}": i for i in range(4, 256)}}
    tokenizer_core = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer_core.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_core, unk_token="<unk>", eos_token="<eos>",
        bos_token="<bos>", pad_token="<pad>")
    tokenizer.save_pretrained(base)
    initial_weights = model_files(base)
    rng, records, passages, documents = random.Random(817), [], [], []
    global_batch = args.world_size * 4
    for index in range(global_batch * 4):
        record = {"passage_id": f"smoke:{index}", "mentions": [f"entity:{index % 3}"],
                  "pair": None, "fact": None, "band": index % 16}
        tokens = [rng.randrange(4, 256) for _ in range(15)]
        text = " ".join(f"t{i}" for i in tokens)
        if tokenizer.encode(text, add_special_tokens=False) != tokens:
            raise RuntimeError("Synthetic fixture tokenizer changed its token identities.")
        records.append(record)
        passages.append({"passage_id": record["passage_id"],
                         "text": text})
        documents.append({"token_ids": tokens + [1], "record": record})
        if index % 3:
            documents.append({"token_ids": [rng.randrange(4, 256) for _ in range(7 + index % 9)] + [1],
                              "record": None})
    raw_packs = list(pack_documents(documents, 32, 0))
    total = ((len(raw_packs) + global_batch - 1) // global_batch + 1) * global_batch
    packs = spread_masked_packs(raw_packs, total, 32, 0)
    masked_group = set(rank_microbatches(
        global_batch, args.world_size, 0, args.microbatch_packs)[0])
    for target in sorted(masked_group):
        if any(label != -100 for label in packs[target]["labels"]):
            source = next(i for i, pack in enumerate(packs)
                          if i not in masked_group and all(x == -100 for x in pack["labels"]))
            packs[target], packs[source] = packs[source], packs[target]
    prepared = args.output / "prepared"
    write_jsonl(prepared / "packs.jsonl", packs)
    write_jsonl(prepared / "background-packs.jsonl",
                pack_documents([{"token_ids": [4, 5, 6, 1], "record": None}], 32, 0))
    write_jsonl(args.output / "passages.jsonl", passages)
    tokenizer.save_pretrained(prepared / "tokenizer")
    tokens, n_docs = pack_totals(packs)
    expected = {"entities": dict(Counter(entity for r in records for entity in r["mentions"])),
                "pairs": {}, "facts": {}, "passages": len(records)}
    atomic_json(prepared / "manifest.json", {
        "schema": 1, "purpose": "runtime_validation", "design": "smoke", "run": 0,
        "model": str(base.resolve()), "revision": "0" * 40, "block_size": 32,
        "packs": total, "pad_id": 0, "eos_id": 1,
        "packs_sha256": file_digest(prepared / "packs.jsonl"),
        "background_packs_sha256": file_digest(prepared / "background-packs.jsonl"),
        "source_passages_sha256": file_digest(args.output / "passages.jsonl"),
        "expected_counts": expected, "requires_cross_run_token_budget_alignment": False,
        "alignment": {"nonpadding_tokens": tokens, "documents": n_docs,
                      "supervised_tokens": tokens - n_docs,
                      "global_batch_packs": global_batch, "total_packs": total},
    })
    masks = args.output / "reference-masks"
    mask_manifest = prepare(prepared, args.output / "passages.jsonl", masks)
    common = [sys.executable, "-m", "torch.distributed.run", "--standalone",
              f"--nproc_per_node={args.world_size}", "-m", "exposurelab.train_reference",
              "--prepared", str(prepared), "--learning-rate", "0.0001", "--seed", "614",
              "--global-batch-packs", str(global_batch), "--total-packs", str(total),
              "--microbatch-packs", str(args.microbatch_packs),
              "--optimizer-foreach", args.optimizer_foreach,
              "--reference-masks", str(masks), "--reference-kl-coefficient", "10",
              "--reference-kl-chunk-size", "7", "--checkpoint-minutes", "60", "--max-hours", "0.25"]

    def run(name, extra):
        with (args.output / f"{name}.log").open("x") as log:
            subprocess.run(common + extra, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=900)

    uninterrupted, resumed = args.output / "uninterrupted", args.output / "resumed"
    run("uninterrupted", ["--output", str(uninterrupted)])
    run("interrupted", ["--output", str(resumed), "--stop-after-updates", "2"])
    partial = read_json(resumed / "latest.json")
    if partial["status"] != "incomplete_time_limit" or (resumed / "final-model").exists():
        raise RuntimeError("Incomplete run was not marked ineligible.")
    run("resumed", ["--output", str(resumed), "--resume", partial["checkpoint"]])
    left = AutoModelForCausalLM.from_pretrained(uninterrupted / "final-model")
    right = AutoModelForCausalLM.from_pretrained(resumed / "final-model")
    differences = []
    for name, value in left.state_dict().items():
        other = right.state_dict()[name]
        differences.append((value - other).abs().max().item())
        if not torch.allclose(value, other, rtol=1e-5, atol=1e-6):
            raise RuntimeError(f"Interrupted/resumed model differs: {name}")
    ledgers = [read_json(Path(read_json(path / "latest.json")["checkpoint"]) / "ledger.json")
               for path in (uninterrupted, resumed)]
    if ledgers[0] != ledgers[1] or initial_weights != model_files(base):
        raise RuntimeError("Resumed exposure ledger or original reference weights changed.")
    logs = list(read_jsonl(uninterrupted / "training.jsonl"))
    replay_counts = [row["reference_tokens"] for row in read_jsonl(masks / "spans.jsonl")]
    if not max(row["reference_kl_per_token"] for row in logs) > 0:
        raise RuntimeError("Reference penalty was never exercised.")
    atomic_json(args.output / "report.json", {
        "status": "passed", "purpose": "runtime_validation",
        "model_type": args.model_type,
        "packed_vs_separate_maximum_logit_difference": isolation_difference,
        "resumed_ledger_matches": True, "original_reference_weights_unchanged": True,
        "reference_parameters_checked_each_step": True,
        "maximum_weight_difference": max(differences), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu_count": args.world_size,
        "global_batch_packs": global_batch, "all_masked_rank_slot_exercised": True,
        "microbatch_packs": args.microbatch_packs,
        "optimizer_foreach": args.optimizer_foreach,
        "replay_targets_min_max": [min(replay_counts), max(replay_counts)],
        "mask_manifest": mask_manifest, "attention_dropout": config.attention_dropout,
        "tolerance": {"rtol": 1e-5, "atol": 1e-6},
    })
    print("Reference objective and interrupted/resumed FSDP validation passed.")


if __name__ == "__main__":
    main()
