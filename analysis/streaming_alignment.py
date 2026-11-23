"""Parallel, bounded-memory implementation of the existing alignment algorithm.

Output data/manifest bytes must match exposurelab.alignment for the same inputs.
Only execution and memory use differ; no exposure, token or optimizer budget is
reduced. Per-run workers exchange scalar metadata, never complete token arrays.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import chain, cycle, islice
import json
import math
from pathlib import Path
import shutil

from exposurelab.alignment import background_lengths, shared_targets
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.packing import pack_documents


def totals(rows):
    tokens, predicted = 0, 0
    for row in rows:
        tokens += row["nonpadding_tokens"]
        # list.count runs in C, but implements the same integer comparison.
        predicted += len(row["labels"]) - row["labels"].count(-100)
    return tokens, tokens - predicted


def verified_rows(path, expected):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for line in f:
            hasher.update(line)
            if line.strip():
                yield json.loads(line)
    if hasher.hexdigest() != expected:
        raise ValueError("Input stream differs from its manifest: " + str(path))


def measure(spec):
    path = Path(spec["path"])
    manifest = read_json(path / "manifest.json")
    count = 0
    def rows():
        nonlocal count
        for row in verified_rows(path / "packs.jsonl", manifest["packs_sha256"]):
            count += 1
            yield row
    token_count, documents = totals(rows())
    if count != manifest["packs"]:
        raise ValueError("Prepared pack count differs.")
    return {"path": str(path), "manifest": manifest, "totals": (token_count, documents)}


def additions(spec):
    path, output = Path(spec["path"]), Path(spec["addition_path"])
    manifest = spec["manifest"]
    pool = [
        token for pack in verified_rows(path / "background-packs.jsonl",
                                       manifest["background_packs_sha256"])
        for token, doc in zip(pack["input_ids"], pack["document_ids"], strict=True) if doc >= 0
    ]
    if not pool:
        raise ValueError("Empty background pool.")
    n, d = spec["totals"]
    target_n, target_d = spec["target"]
    lengths = background_lengths(target_n - n, target_d - d, manifest["block_size"])
    iterator = cycle(pool)
    docs = (
        {"token_ids": list(islice(iterator, length - 1)) + [manifest["eos_id"]], "record": None}
        for length in lengths
    )
    count = write_jsonl(output, pack_documents(docs, manifest["block_size"], manifest["pad_id"]))
    added_n, added_d = totals(read_jsonl(output))
    if (n + added_n, d + added_d) != tuple(spec["target"]):
        raise ValueError("Additional token/document budget differs.")
    return {**spec, "addition_packs": count, "addition_sha256": file_digest(output)}


def spread(rows, source_count, total_count, block_size, pad_id):
    if source_count <= 0 or total_count < source_count:
        raise ValueError("Aligned packs cannot drop input data.")
    empty = {"input_ids": [pad_id] * block_size, "labels": [-100] * block_size,
             "document_ids": [-1] * block_size, "position_ids": [0] * block_size,
             "records": [], "nonpadding_tokens": 0}
    iterator = iter(rows)
    delivered = 0
    for index in range(total_count):
        if (index + 1) * source_count // total_count > index * source_count // total_count:
            try:
                row = next(iterator)
            except StopIteration as error:
                raise ValueError("Input stream ended before its declared pack count.") from error
            delivered += 1
            yield row
        else:
            yield empty
    sentinel = object()
    if delivered != source_count or next(iterator, sentinel) is not sentinel:
        raise ValueError("Input stream contains an unexpected number of packs.")


def emit(spec):
    manifest, alignment = spec["manifest"], spec["alignment"]
    path = Path(spec["path"])
    output = Path(spec["output"]) / f"run-{manifest['run']:02d}"
    source_count = manifest["packs"] + spec["addition_packs"]
    stream = chain(
        verified_rows(path / "packs.jsonl", manifest["packs_sha256"]),
        verified_rows(Path(spec["addition_path"]), spec["addition_sha256"]),
    )
    token_count, document_count, batch_tokens = 0, 0, 0
    def checked():
        nonlocal token_count, document_count, batch_tokens
        for index, row in enumerate(spread(
                stream, source_count, alignment["total_packs"],
                manifest["block_size"], manifest["pad_id"])):
            n = row["nonpadding_tokens"]
            predicted = len(row["labels"]) - row["labels"].count(-100)
            token_count += n
            document_count += n - predicted
            batch_tokens += predicted
            if (index + 1) % alignment["global_batch_packs"] == 0:
                if batch_tokens <= 0:
                    raise ValueError("An optimizer update has no supervised tokens.")
                batch_tokens = 0
            yield row
        if (token_count, document_count) != (alignment["nonpadding_tokens"], alignment["documents"]):
            raise ValueError("Emitted totals differ from alignment targets.")
    count = write_jsonl(output / "packs.jsonl", checked())
    if count != alignment["total_packs"]:
        raise ValueError("Emitted pack count differs.")
    shutil.copyfile(path / "background-packs.jsonl", output / "background-packs.jsonl")
    shutil.copytree(path / "tokenizer", output / "tokenizer")
    atomic_json(output / "manifest.json", {
        **manifest, "unaligned_manifest_sha256": digest(manifest),
        "packs": alignment["total_packs"], "packs_sha256": file_digest(output / "packs.jsonl"),
        "requires_cross_run_token_budget_alignment": False, "alignment": alignment,
    })
    return {"run": manifest["run"], "packs_sha256": file_digest(output / "packs.jsonl"),
            "manifest_sha256": file_digest(output / "manifest.json")}


def align(prepared, output, batch=32, workers=6):
    if output.exists() or batch < 1 or workers < 1:
        raise ValueError("Use a fresh output, positive batch and worker count.")
    manifests = [read_json(path / "manifest.json") for path in prepared]
    if len({m["run"] for m in manifests}) != len(manifests):
        raise ValueError("Prepared runs must have distinct IDs.")
    keys = ("design", "model", "revision", "block_size", "pad_id", "eos_id",
            "background_packs_sha256", "replay_provenance")
    if any(any(m[k] != manifests[0][k] for k in keys) for m in manifests):
        raise ValueError("All runs must share model, tokenizer and background.")
    output.mkdir(parents=True)
    def state(phase):
        atomic_json(output / "streaming-state.json", {"status": phase, "workers": workers})
    state("measuring_streams")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured = list(pool.map(measure, ({"path": str(p)} for p in prepared)))
        target = shared_targets([m["totals"] for m in measured], manifests[0]["block_size"])
        state("packing_background_additions")
        extended = list(pool.map(additions, (
            {**spec, "target": target,
             "addition_path": str(output / "additions" / f"run-{spec['manifest']['run']:02d}.jsonl")}
            for spec in measured
        )))
        total_packs = math.ceil(max(
            x["manifest"]["packs"] + x["addition_packs"] for x in extended) / batch) * batch
        alignment = {
            "schema": 1, "nonpadding_tokens": target[0],
            "supervised_tokens": target[0] - target[1], "documents": target[1],
            "total_packs": total_packs, "global_batch_packs": batch,
            "source_manifests_sha256": [digest(m) for m in manifests],
            "method": "append_background_then_spread_fully_masked_packs",
            "per_update_token_counts_matched": False,
        }
        state("emitting_and_verifying_aligned_streams")
        verified = list(pool.map(emit, (
            {**spec, "alignment": alignment, "output": str(output)} for spec in extended
        )))
    atomic_json(output / "alignment.json", alignment)
    atomic_json(output / "streaming-engine.json", {
        "status": "complete", "source_sha256": file_digest(Path(__file__)),
        "algorithm": "Byte-equivalent streaming implementation of exposurelab.alignment",
        "runs": verified, "workers": workers,
    })
    state("complete")
    return alignment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--global-batch-packs", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    print(align(a.prepared, a.output, a.global_batch_packs, a.workers))


if __name__ == "__main__":
    main()
