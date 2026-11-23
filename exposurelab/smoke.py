"""Validate OLMo2 masking and exact interrupted/resumed FSDP training on a tiny model.

This is engineering validation, not an experiment on learned factual knowledge.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import subprocess
import sys

from .alignment import pack_totals, spread_masked_packs
from .batching import rank_microbatches
from .io import atomic_json, file_digest, read_json, write_jsonl
from .packing import make_attention_mask, pack_documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--microbatch-packs", type=int, default=1)
    parser.add_argument("--global-batch-packs", type=int,
                        help="Defaults to world size times microbatch packs.")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh smoke-test output directory.")
    global_batch = args.global_batch_packs or args.world_size * args.microbatch_packs
    rank_zero_groups = rank_microbatches(
        global_batch, args.world_size, 0, args.microbatch_packs)
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import Olmo2Config, Olmo2ForCausalLM, PreTrainedTokenizerFast

    if torch.cuda.device_count() != args.world_size:
        raise SystemExit("Visible GPU count differs from the requested world size.")
    torch.manual_seed(9182)
    config = Olmo2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
        eos_token_id=1, pad_token_id=0, bos_token_id=3, attention_dropout=.1,
    )
    config._attn_implementation = "sdpa"
    model = Olmo2ForCausalLM(config).cuda().eval()
    block = list(pack_documents([
        {"token_ids": [10, 11, 12, 1], "record": None},
        {"token_ids": [21, 22, 23, 1], "record": None},
    ], 12, 0))[0]
    ids = torch.tensor([block["input_ids"]], device="cuda")
    positions = torch.tensor([block["position_ids"]], device="cuda")
    docs = torch.tensor([block["document_ids"]], device="cuda")
    with torch.inference_mode():
        packed = model(input_ids=ids, position_ids=positions,
                       attention_mask=make_attention_mask(docs, torch.float32), use_cache=False).logits
        alone = model(input_ids=torch.tensor([[21, 22, 23, 1]], device="cuda"),
                      use_cache=False).logits
        changed = ids.clone()
        changed[:, :4] = torch.tensor([[100, 101, 102, 1]], device="cuda")
        alternative = model(input_ids=changed, position_ids=positions,
                            attention_mask=make_attention_mask(docs, torch.float32),
                            use_cache=False).logits
    if not torch.allclose(packed[:, 4:8], alone, rtol=1e-5, atol=1e-6):
        raise RuntimeError("Packed second document differs from independent evaluation.")
    if not torch.equal(packed[:, 4:8], alternative[:, 4:8]):
        raise RuntimeError("Changing an earlier document affected the isolated second document.")
    args.output.mkdir(parents=True)
    base = args.output / "tiny-base"
    model.cpu().save_pretrained(base, safe_serialization=True)
    del model
    torch.cuda.empty_cache()
    tokenizer_core = Tokenizer(WordLevel({f"t{i}": i for i in range(256)}, unk_token="t2"))
    tokenizer_core.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_core, unk_token="t2", eos_token="t1", bos_token="t3", pad_token="t0")
    tokenizer.save_pretrained(base)
    rng = random.Random(817)
    records, documents = [], []
    for index in range(global_batch * 8):
        record = {"passage_id": f"smoke:{index}", "mentions": [f"entity:{index % 3}"],
                  "pair": None, "fact": None, "band": index % 16}
        records.append(record)
        documents.append({"token_ids": [rng.randrange(4, 256) for _ in range(15)] + [1],
                          "record": record})
    raw_packs = list(pack_documents(documents, 32, 0))
    # Exercise all-masked per-rank slots as well as ordinary training.
    total = len(raw_packs) + global_batch
    packs = spread_masked_packs(raw_packs, total, 32, 0)
    # Ensure an entire rank's first microbatch is masked, including widths >1.
    # Reorder only this synthetic runtime fixture; retain every real pack once.
    masked_group = set(rank_zero_groups[0])
    for target in sorted(masked_group):
        if any(label != -100 for label in packs[target]["labels"]):
            source = next(i for i, pack in enumerate(packs)
                          if i not in masked_group and all(label == -100 for label in pack["labels"]))
            packs[target], packs[source] = packs[source], packs[target]
    prepared = args.output / "prepared"
    write_jsonl(prepared / "packs.jsonl", packs)
    write_jsonl(prepared / "background-packs.jsonl",
                pack_documents([{"token_ids": [4, 5, 6, 1], "record": None}], 32, 0))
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
        "expected_counts": expected, "requires_cross_run_token_budget_alignment": False,
        "alignment": {"nonpadding_tokens": tokens, "documents": n_docs,
                      "supervised_tokens": tokens - n_docs,
                      "global_batch_packs": global_batch, "total_packs": total},
    })
    common = [sys.executable, "-m", "torch.distributed.run", "--standalone",
              f"--nproc_per_node={args.world_size}", "-m", "exposurelab.train",
              "--prepared", str(prepared), "--learning-rate", "0.0001", "--seed", "614",
              "--global-batch-packs", str(global_batch),
              "--microbatch-packs", str(args.microbatch_packs), "--total-packs", str(total),
              "--checkpoint-minutes", "60", "--max-hours", "0.25"]

    def run(name, extra=()):
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run(common + list(extra), stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=900)

    uninterrupted = args.output / "uninterrupted"
    resumed = args.output / "resumed"
    run("uninterrupted", ["--output", str(uninterrupted)])
    run("interrupted", ["--output", str(resumed), "--stop-after-updates", "2"])
    restart = read_json(resumed / "latest.json")["checkpoint"]
    run("resumed", ["--output", str(resumed), "--resume", restart])
    left = Olmo2ForCausalLM.from_pretrained(uninterrupted / "final-model")
    right = Olmo2ForCausalLM.from_pretrained(resumed / "final-model")
    differences = []
    for name, tensor in left.state_dict().items():
        other = right.state_dict()[name]
        differences.append((tensor - other).abs().max().item())
        if not torch.allclose(tensor, other, rtol=1e-5, atol=1e-6):
            raise RuntimeError(f"Interrupted/resumed model differs: {name}")
    ledgers = []
    for output in (uninterrupted, resumed):
        checkpoint = Path(read_json(output / "latest.json")["checkpoint"])
        ledgers.append(read_json(checkpoint / "ledger.json"))
    if ledgers[0] != ledgers[1]:
        raise RuntimeError("Interrupted/resumed optimizer-consumption ledgers differ.")
    atomic_json(args.output / "report.json", {
        "status": "passed", "purpose": "runtime_validation",
        "mask_isolation": True, "resumed_ledger_matches": True,
        "maximum_weight_difference": max(differences), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu_count": args.world_size,
        "global_batch_packs": global_batch, "microbatch_packs": args.microbatch_packs,
        "all_masked_rank_microbatch_exercised": True,
        "attention_dropout": config.attention_dropout,
        "tolerance": {"rtol": 1e-5, "atol": 1e-6},
    })
    print("GPU attention isolation and interrupted/resumed FSDP validation passed.")


if __name__ == "__main__":
    main()
