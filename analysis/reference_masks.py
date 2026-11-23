"""Identify background-only regularization targets without changing packed data."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from analysis.coherent_background import document_spans
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.retention import replay_target_mask


def classify_replay(pack, passage_tokens, experimental_tokens):
    records = pack["records"]
    offset, spans, used = 0, [], []
    for start, end in document_spans(pack):
        tokens = tuple(pack["input_ids"][start:end])
        if tokens not in experimental_tokens:
            spans.append([start, end])
            continue
        if offset >= len(records):
            raise ValueError("Experimental tokens lack a corresponding passage record.")
        passage = records[offset]["passage_id"]
        if passage_tokens.get(passage) != tokens:
            raise ValueError("Experimental tokens and ordered passage record differ.")
        offset += 1
        used.append(passage)
    if offset != len(records):
        raise ValueError("Some experimental records have no matching document.")
    return spans, used


def independent_mask(pack, experimental_tokens):
    """Reference reconstruction by grouping document IDs, not stored intervals."""
    positions = defaultdict(list)
    for position, doc in enumerate(pack["document_ids"]):
        if doc >= 0:
            positions[doc].append(position)
    result = [False] * len(pack["input_ids"])
    for values in positions.values():
        tokens = tuple(pack["input_ids"][position] for position in values)
        if tokens not in experimental_tokens:
            for position in values:
                result[position] = pack["labels"][position] != -100
    return result


def prepare(prepared, passages, output, *, maximum_packs=150000):
    from transformers import AutoTokenizer

    manifest = read_json(prepared / "manifest.json")
    if (file_digest(prepared / "packs.jsonl") != manifest["packs_sha256"]
            or file_digest(passages) != manifest["source_passages_sha256"]
            or manifest["packs"] > maximum_packs):
        raise ValueError("Prepared data identity or preparation bound differs.")
    if output.exists():
        raise ValueError("Preserve an existing mask attempt.")
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer", local_files_only=True)
    if tokenizer.eos_token_id != manifest["eos_id"]:
        raise ValueError("Prepared tokenizer EOS differs.")
    by_text, passage_tokens = {}, {}
    for row in read_jsonl(passages):
        if row["passage_id"] in passage_tokens:
            raise ValueError("Duplicate source passage ID.")
        if row["text"] not in by_text:
            by_text[row["text"]] = tuple(
                tokenizer.encode(row["text"], add_special_tokens=False) + [manifest["eos_id"]])
        passage_tokens[row["passage_id"]] = by_text[row["text"]]
    experimental = set(by_text.values())
    output.mkdir(parents=True, exist_ok=False)
    totals, used, updates = Counter(), set(), defaultdict(Counter)

    def rows():
        for index, pack in enumerate(read_jsonl(prepared / "packs.jsonl")):
            spans, ids = classify_replay(pack, passage_tokens, experimental)
            if used.intersection(ids) or len(set(ids)) != len(ids):
                raise ValueError("Repeated experimental presentation.")
            used.update(ids)
            mask = replay_target_mask(pack, spans)
            nll = sum(label != -100 for label in pack["labels"][1:])
            reference = sum(mask[1:])
            counts = {"packs": 1, "nll_tokens": nll, "reference_tokens": reference,
                      "excluded_experimental_documents": len(ids)}
            totals.update(counts)
            updates[index // manifest["alignment"]["global_batch_packs"]].update(counts)
            yield {"pack_index": index, "replay_spans": spans,
                   "nll_tokens": nll, "reference_tokens": reference}

    write_jsonl(output / "spans.jsonl", rows())
    if used != passage_tokens.keys() or totals["packs"] != manifest["packs"]:
        raise ValueError("Incomplete pack or experimental coverage.")
    checked = 0
    for index, (pack, row) in enumerate(zip(
            read_jsonl(prepared / "packs.jsonl"), read_jsonl(output / "spans.jsonl"), strict=True)):
        mask = replay_target_mask(pack, row["replay_spans"])
        if (row["pack_index"] != index or mask != independent_mask(pack, experimental)
                or row["reference_tokens"] != sum(mask[1:])
                or row["nll_tokens"] != sum(label != -100 for label in pack["labels"][1:])):
            raise ValueError("Independent mask readback differs.")
        checked += 1
    atomic_json(output / "per-update-counts.json", {str(k): dict(v) for k, v in updates.items()})
    result = {
        "status": "reference_masks_verified_not_trained",
        "packed_input_sha256": manifest["packs_sha256"],
        "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
        "source_passages_sha256": file_digest(passages),
        "spans_sha256": file_digest(output / "spans.jsonl"),
        "per_update_counts_sha256": file_digest(output / "per-update-counts.json"),
        "totals": dict(totals), "independently_reconstructed_packs": checked,
        "minimum_reference_tokens_per_update": min(x["reference_tokens"] for x in updates.values()),
        "maximum_reference_tokens_per_update": max(x["reference_tokens"] for x in updates.values()),
        "processor_sha256": file_digest(Path(__file__)),
        "retention_helper_sha256": file_digest(
            Path(__file__).parent.parent / "exposurelab/retention.py"),
        "document_spans_helper_sha256": file_digest(
            Path(__file__).with_name("coherent_background.py")),
        "input_packs_unchanged": file_digest(prepared / "packs.jsonl") == manifest["packs_sha256"],
    }
    if not result["input_packs_unchanged"]:
        raise ValueError("Packed source changed during preparation.")
    atomic_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "passages", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--maximum-packs", type=int, default=150000)
    args = parser.parse_args()
    prepare(args.prepared, args.passages, args.output, maximum_packs=args.maximum_packs)


if __name__ == "__main__":
    main()
