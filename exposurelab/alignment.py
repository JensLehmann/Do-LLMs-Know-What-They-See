"""Match actual token and loss budgets across prepared training variants.

Only background text is added. Experimental packs and their records stay intact.
Fully masked packs align update counts and are spread through the stream.
"""

from __future__ import annotations

import argparse
from itertools import cycle, islice
import math
from pathlib import Path
import shutil

from .io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from .packing import pack_documents


def pack_totals(packs: list[dict]) -> tuple[int, int]:
    tokens = sum(pack["nonpadding_tokens"] for pack in packs)
    predicted = sum(sum(label != -100 for label in pack["labels"]) for pack in packs)
    return tokens, tokens - predicted


def shared_targets(totals: list[tuple[int, int]], block_size: int) -> tuple[int, int]:
    """Find feasible common token/document totals with background docs >=32 tokens."""
    if not totals or block_size < 4:
        raise ValueError("Need prepared runs and a block size of at least four.")
    minimum = min(32, block_size // 2)
    documents = max(d for _, d in totals) + 1
    while True:
        lower = max(n + minimum * (documents - d) for n, d in totals)
        upper = min(n + block_size * (documents - d) for n, d in totals)
        if lower <= upper:
            return lower, documents
        documents += max(1, math.ceil((lower - upper) / (block_size - minimum)))


def background_lengths(tokens: int, documents: int, block_size: int) -> list[int]:
    if documents < 1 or not 2 * documents <= tokens <= block_size * documents:
        raise ValueError("Background token/document budget is infeasible.")
    small, extra = divmod(tokens, documents)
    return [small + int(index < extra) for index in range(documents)]


def spread_masked_packs(packs: list[dict], total: int, block_size: int, pad_id: int) -> list[dict]:
    if not packs or total < len(packs):
        raise ValueError("Aligned pack count cannot drop training data.")
    empty = {"input_ids": [pad_id] * block_size, "labels": [-100] * block_size,
             "document_ids": [-1] * block_size, "position_ids": [0] * block_size,
             "records": [], "nonpadding_tokens": 0}
    result, source = [], 0
    for index in range(total):
        # Exact integer accumulator distributes masked slots instead of creating a
        # long tail of background-only or zero-gradient updates.
        if (index + 1) * len(packs) // total > index * len(packs) // total:
            result.append(packs[source])
            source += 1
        else:
            result.append(empty)
    assert source == len(packs)
    return result


def background_control(packs: list[dict], pool: list[int], eos_id: int) -> list[dict]:
    """Replace text while preserving every attention boundary and loss position."""
    if not pool:
        raise ValueError("Background control needs replay tokens.")
    source = cycle(pool)
    result = []
    for pack in packs:
        ids = []
        for index, doc in enumerate(pack["document_ids"]):
            if doc < 0:
                ids.append(pack["input_ids"][index])
            elif index + 1 == len(pack["document_ids"]) or pack["document_ids"][index + 1] != doc:
                ids.append(eos_id)
            else:
                ids.append(next(source))
        result.append({**pack, "input_ids": ids, "records": [],
                       "labels": [token if label != -100 else -100
                                  for token, label in zip(ids, pack["labels"], strict=True)]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--global-batch-packs", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists() or args.global_batch_packs < 1:
        raise SystemExit("Use a fresh output directory and a positive batch size.")
    manifests = [read_json(path / "manifest.json") for path in args.prepared]
    if len({m["run"] for m in manifests}) != len(manifests):
        raise SystemExit("Each prepared variant must have a distinct run identifier.")
    keys = ("design", "model", "revision", "block_size", "pad_id", "eos_id",
            "background_packs_sha256", "replay_provenance")
    if any(any(m[key] != manifests[0][key] for key in keys) for m in manifests):
        raise SystemExit("Compared variants must share model, tokenizer, and replay source.")
    streams = []
    for path, manifest in zip(args.prepared, manifests, strict=True):
        if file_digest(path / "packs.jsonl") != manifest["packs_sha256"]:
            raise SystemExit("Prepared data checksum mismatch.")
        streams.append(list(read_jsonl(path / "packs.jsonl")))
    block_size = manifests[0]["block_size"]
    totals = [pack_totals(stream) for stream in streams]
    target_tokens, target_documents = shared_targets(totals, block_size)
    pool_path = args.prepared[0] / "background-packs.jsonl"
    if file_digest(pool_path) != manifests[0]["background_packs_sha256"]:
        raise SystemExit("Replay pool checksum mismatch.")
    pool = [token for pack in read_jsonl(pool_path)
            for token, doc in zip(pack["input_ids"], pack["document_ids"], strict=True) if doc >= 0]
    if not pool:
        raise SystemExit("Empty replay pool.")
    for stream, (tokens, documents) in zip(streams, totals, strict=True):
        iterator = cycle(pool)
        lengths = background_lengths(target_tokens - tokens, target_documents - documents, block_size)
        additions = ({"token_ids": list(islice(iterator, length - 1)) + [manifests[0]["eos_id"]],
                      "record": None} for length in lengths)
        stream.extend(pack_documents(additions, block_size, manifests[0]["pad_id"]))
        if pack_totals(stream) != (target_tokens, target_documents):
            raise RuntimeError("Token/loss budget alignment failed.")
    total_packs = math.ceil(max(map(len, streams)) / args.global_batch_packs) * args.global_batch_packs
    alignment = {
        "schema": 1, "nonpadding_tokens": target_tokens,
        "supervised_tokens": target_tokens - target_documents, "documents": target_documents,
        "total_packs": total_packs, "global_batch_packs": args.global_batch_packs,
        "source_manifests_sha256": [digest(m) for m in manifests],
        "method": "append_background_then_spread_fully_masked_packs",
        "per_update_token_counts_matched": False,
    }
    for path, manifest, stream in zip(args.prepared, manifests, streams, strict=True):
        aligned = spread_masked_packs(stream, total_packs, block_size, manifest["pad_id"])
        for start in range(0, total_packs, args.global_batch_packs):
            n, d = pack_totals(aligned[start:start + args.global_batch_packs])
            if n <= d:
                raise RuntimeError("Alignment produced an update with no supervised tokens.")
        output = args.output / f"run-{manifest['run']:02d}"
        write_jsonl(output / "packs.jsonl", aligned)
        shutil.copyfile(pool_path, output / "background-packs.jsonl")
        shutil.copytree(path / "tokenizer", output / "tokenizer")
        atomic_json(output / "manifest.json", {
            **manifest, "unaligned_manifest_sha256": digest(manifest),
            "packs": total_packs, "packs_sha256": file_digest(output / "packs.jsonl"),
            "requires_cross_run_token_budget_alignment": False, "alignment": alignment,
        })
    atomic_json(args.output / "alignment.json", alignment)
    print(f"Aligned {len(streams)} runs: {total_packs} packs, {target_tokens} actual tokens, "
          f"{target_tokens - target_documents} supervised tokens each.")


if __name__ == "__main__":
    main()
