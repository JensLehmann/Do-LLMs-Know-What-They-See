"""Keep reference regularization on identical replay positions in a control."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

from analysis.coherent_background import document_spans
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.retention import replay_target_mask


def paired_mask(original, control, row, replacements):
    """Check layout, unchanged replay, and complete replacement-slot coverage."""
    for field in ("document_ids", "position_ids", "nonpadding_tokens"):
        if original[field] != control[field]:
            raise ValueError("Control changes document layout or token budget.")
    if (len(original["input_ids"]) != len(control["input_ids"])
            or [x == -100 for x in original["labels"]] !=
               [x == -100 for x in control["labels"]]
            or control["records"]):
        raise ValueError("Control changes the loss mask or retains experimental records.")
    mask = replay_target_mask(original, row["replay_spans"])
    if replay_target_mask(control, row["replay_spans"]) != mask:
        raise ValueError("Control changes reference targets.")
    spans = list(document_spans(original))
    replay = {tuple(span) for span in row["replay_spans"]}
    excluded = [span for span in spans if span not in replay]
    if ([(r["start"], r["end"]) for r in replacements] != excluded
            or [r["passage_id"] for r in replacements] !=
               [r["passage_id"] for r in original["records"]]):
        raise ValueError("Replacement inventory does not cover exactly the experimental slots.")
    for start, end in replay:
        for field in ("input_ids", "labels"):
            if original[field][start:end] != control[field][start:end]:
                raise ValueError("Control changes an original replay document.")
    for position, doc in enumerate(original["document_ids"]):
        if doc < 0 and any(original[key][position] != control[key][position]
                           for key in ("input_ids", "labels")):
            raise ValueError("Control changes padding.")
    if (row["reference_tokens"] != sum(mask[1:])
            or row["nll_tokens"] != sum(label != -100 for label in original["labels"][1:])):
        raise ValueError("Original mask token counts differ.")
    return mask


def prepare(original, control, masks, replacements, output, *, maximum_packs=150000):
    parent = read_json(original / "manifest.json")
    changed = read_json(control / "manifest.json")
    reference = read_json(masks / "manifest.json")
    construction = changed["control_construction"]
    inputs = {
        original / "manifest.json": reference["prepared_manifest_sha256"],
        original / "packs.jsonl": reference["packed_input_sha256"],
        control / "packs.jsonl": changed["packs_sha256"],
        masks / "spans.jsonl": reference["spans_sha256"],
        masks / "per-update-counts.json": reference["per_update_counts_sha256"],
        replacements: construction["replacement_file_sha256"],
    }
    if (output.exists() or parent["packs"] > maximum_packs
            or reference["status"] != "reference_masks_verified_not_trained"
            or construction["status"] != "prepared_and_readback_verified_not_trained"
            or construction["parent_manifest_sha256"] != file_digest(original / "manifest.json")
            or not construction["existing_replay_preserved"]
            or not construction["attention_and_loss_mask_preserved"]
            or any(file_digest(path) != expected for path, expected in inputs.items())
            or parent["packs_sha256"] != reference["packed_input_sha256"]
            or reference["retention_helper_sha256"] != file_digest(
                Path(__file__).parent.parent / "exposurelab/retention.py")):
        raise ValueError("Unverified or changed control/mask inputs, existing output, or exceeded bound.")
    for field in ("packs", "block_size", "model", "revision", "alignment", "eos_id", "pad_id"):
        if changed[field] != parent[field]:
            raise ValueError("Control and treatment preparation differ: " + field)
    if changed["expected_counts"] != {"entities": {}, "facts": {}, "pairs": {}, "passages": 0}:
        raise ValueError("Control must contain zero experimental presentations.")
    grouped, passage_ids = defaultdict(list), set()
    for row in read_jsonl(replacements):
        index = row["pack_index"]
        if (not isinstance(index, int) or isinstance(index, bool)
                or not 0 <= index < parent["packs"] or row["passage_id"] in passage_ids):
            raise ValueError("Repeated replacement presentation or invalid pack index.")
        passage_ids.add(row["passage_id"])
        grouped[index].append(row)
    totals, updates = Counter(), defaultdict(Counter)
    for index, (old, new, row) in enumerate(zip(
            read_jsonl(original / "packs.jsonl"), read_jsonl(control / "packs.jsonl"),
            read_jsonl(masks / "spans.jsonl"), strict=True)):
        if row["pack_index"] != index:
            raise ValueError("Mask pack order differs.")
        selected = paired_mask(old, new, row, grouped[index])
        counts = {"packs": 1, "nll_tokens": row["nll_tokens"],
                  "reference_tokens": sum(selected[1:]),
                  "excluded_experimental_documents": len(grouped[index])}
        totals.update(counts)
        updates[index // parent["alignment"]["global_batch_packs"]].update(counts)
    expected_updates = {str(key): dict(value) for key, value in updates.items()}
    if (dict(totals) != reference["totals"] or totals["packs"] != parent["packs"]
            or expected_updates != read_json(masks / "per-update-counts.json")
            or totals["excluded_experimental_documents"] !=
               construction["totals"]["replaced_documents"]):
        raise ValueError("Paired control changes reference or supervised token counts.")
    if any(file_digest(path) != expected for path, expected in inputs.items()):
        raise ValueError("Input changed during verification.")
    output.mkdir(parents=True)
    for name in ("spans.jsonl", "per-update-counts.json"):
        shutil.copyfile(masks / name, output / name)
        if file_digest(output / name) != file_digest(masks / name):
            raise ValueError("Transferred mask bytes differ.")
    result = {
        **reference,
        "packed_input_sha256": changed["packs_sha256"],
        "prepared_manifest_sha256": file_digest(control / "manifest.json"),
        "processor_sha256": file_digest(Path(__file__)),
        "parent_mask_manifest_sha256": file_digest(masks / "manifest.json"),
        "parent_prepared_manifest_sha256": file_digest(original / "manifest.json"),
        "replacement_inventory_sha256": file_digest(replacements),
        "independently_reconstructed_packs": totals["packs"],
        "scope": "Reference targets are the original unchanged replay documents only. "
                 "Replacement documents receive the usual CE loss but no reference penalty.",
        "control_construction_scope": construction["scope"],
        "limitations": construction["limitations"],
        "training_started": False,
    }
    atomic_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "control", "masks", "replacements", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--maximum-packs", type=int, default=150000)
    args = parser.parse_args()
    prepare(args.original, args.control, args.masks, args.replacements,
            args.output, maximum_packs=args.maximum_packs)


if __name__ == "__main__":
    main()
