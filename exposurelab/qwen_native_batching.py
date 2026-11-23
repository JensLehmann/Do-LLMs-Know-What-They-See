"""Native row-isolated batching of one immutable packed global update.

This module does not import torch, tokenize, truncate, change loss targets, or
modify a model. Pack assignment to ranks and optimizer-update membership remain
unchanged. Only the forward batching within that update changes.
"""
from __future__ import annotations

from collections import defaultdict
from math import ceil

from .retention import replay_target_mask

BUCKET_LENGTHS = (64, 128, 256, 512, 1024, 2048)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _documents(packs, reference_rows):
    if not packs or len(packs) != len(reference_rows):
        raise ValueError("Packs and reference rows must cover the same nonempty update")
    documents, padding_ids, terminal_ids = [], set(), set()
    first_index = reference_rows[0]["pack_index"]
    _integer(first_index, "first pack index")
    for offset, (pack, reference) in enumerate(zip(packs, reference_rows, strict=True)):
        if reference["pack_index"] != first_index + offset:
            raise ValueError("Reference rows must retain contiguous original pack order")
        keys = ("input_ids", "labels", "document_ids", "position_ids")
        size = len(pack["input_ids"])
        if not size or any(len(pack[key]) != size for key in keys):
            raise ValueError("Packed fields have inconsistent lengths")
        for value in pack["input_ids"]:
            _integer(value, "input token")
        for value in pack["document_ids"]:
            if isinstance(value, bool) or not isinstance(value, int) or value < -1:
                raise ValueError("Invalid document ID")
        mask = replay_target_mask(pack, reference["replay_spans"])
        nll_count = sum(label != -100 for label in pack["labels"][1:])
        if nll_count != reference["nll_tokens"] or sum(mask[1:]) != reference["reference_tokens"]:
            raise ValueError("Stored reference/NLL counts differ from the original pack")
        cursor, seen, real_tokens = 0, set(), 0
        while cursor < size and pack["document_ids"][cursor] >= 0:
            doc = pack["document_ids"][cursor]
            if doc in seen:
                raise ValueError("Document ID is repeated in noncontiguous spans")
            seen.add(doc)
            end = cursor + 1
            while end < size and pack["document_ids"][end] == doc:
                end += 1
            ids = pack["input_ids"][cursor:end]
            labels = pack["labels"][cursor:end]
            positions = pack["position_ids"][cursor:end]
            reference_mask = mask[cursor:end]
            if len(ids) < 2 or labels[0] != -100 or positions != list(range(len(ids))):
                raise ValueError("Require complete documents with reset positions and masked first labels")
            if any(label != -100 and label != token for label, token in zip(labels, ids)):
                raise ValueError("A supervised label differs from its original input token")
            if any(isinstance(label, bool) or not isinstance(label, int) for label in labels):
                raise ValueError("Labels must be integers")
            if reference_mask[0]:
                raise ValueError("A document's first label cannot be a reference target")
            terminal_ids.add(ids[-1])
            stable_id = f"pack-{reference['pack_index']}:doc-{doc}"
            provenance = {
                "pack_offset": offset, "pack_index": reference["pack_index"],
                "source_document_id": doc, "start": cursor, "end": end,
                "nll_tokens": sum(label != -100 for label in labels),
                "reference_tokens": sum(reference_mask),
            }
            documents.append({
                "id": stable_id, "ids": list(ids), "labels": list(labels),
                "positions": list(positions), "reference_mask": list(reference_mask),
                "provenance": provenance,
            })
            real_tokens += len(ids)
            cursor = end
        if any(doc != -1 for doc in pack["document_ids"][cursor:]):
            raise ValueError("Only trailing padding is allowed")
        if any(label != -100 for label in pack["labels"][cursor:]) or any(mask[cursor:]):
            raise ValueError("Padding must have no NLL or reference targets")
        if any(position != 0 for position in pack["position_ids"][cursor:]):
            raise ValueError("Original padding positions must be zero")
        padding_ids.update(pack["input_ids"][cursor:])
        if pack.get("nonpadding_tokens", real_tokens) != real_tokens:
            raise ValueError("Nonpadding token count differs")
        if not real_tokens and pack.get("records"):
            raise ValueError("An all-padding pack cannot carry exposure records")
    if not documents:
        raise ValueError("An optimizer update must contain at least one real document")
    if len(terminal_ids) != 1:
        raise ValueError("Documents do not share one verified terminal EOS token")
    if len(padding_ids) > 1:
        raise ValueError("Original packs use inconsistent padding token IDs")
    return documents, next(iter(terminal_ids)), next(iter(padding_ids), None)


def _batch(documents, length, eos_id, pad_id):
    output = {key: [] for key in ("input_ids", "labels", "attention_mask", "position_ids",
                                 "reference_mask", "real_document_ids", "provenance")}
    if not documents:
        output.update(
            input_ids=[[eos_id] + [pad_id] * (length - 1)],
            labels=[[-100] * length],
            attention_mask=[[1] + [0] * (length - 1)],
            position_ids=[[0] * length],
            reference_mask=[[False] * length],
            real_document_ids=[None], provenance=[None],
        )
    for doc in documents:
        padding = length - len(doc["ids"])
        if padding < 0:
            raise ValueError("Never truncate a document to fit a bucket")
        output["input_ids"].append(doc["ids"] + [pad_id] * padding)
        output["labels"].append(doc["labels"] + [-100] * padding)
        output["attention_mask"].append([1] * len(doc["ids"]) + [0] * padding)
        output["position_ids"].append(doc["positions"] + [0] * padding)
        output["reference_mask"].append(doc["reference_mask"] + [False] * padding)
        output["real_document_ids"].append(doc["id"])
        output["provenance"].append(dict(doc["provenance"]))
    output.update(
        bucket_length=length, dummy_batch=not bool(documents),
        nll_tokens=sum(sum(value != -100 for value in row[1:]) for row in output["labels"]),
        reference_tokens=sum(sum(row[1:]) for row in output["reference_mask"]),
    )
    return output


def plan_update(packs, reference_rows, world_size, token_budget=2048, max_rows=32,
                *, eos_id=None, pad_id=None):
    """Return equal-length native-forward schedules indexed by rank.

    Each original pack stays on ``pack_offset % world_size``. Within each length
    bucket rows are stably sorted by length and original position. Every rank
    executes the largest rank's number of calls for that bucket, using connected
    zero-loss dummy rows where needed. ``token_budget`` bounds padded tokens per
    rank/forward, rather than changing any optimizer-update token denominator.
    """
    for value, name in ((world_size, "world_size"), (token_budget, "token_budget"), (max_rows, "max_rows")):
        _integer(value, name, 1)
    if len(packs) < world_size or len(packs) % world_size:
        raise ValueError("Global pack count must be a positive multiple of world size")
    documents, inferred_eos, inferred_pad = _documents(packs, reference_rows)
    eos_id = inferred_eos if eos_id is None else eos_id
    pad_id = (inferred_pad if inferred_pad is not None else eos_id) if pad_id is None else pad_id
    _integer(eos_id, "eos_id")
    _integer(pad_id, "pad_id")
    if eos_id != inferred_eos or (inferred_pad is not None and pad_id != inferred_pad):
        raise ValueError("Explicit EOS/pad IDs differ from the immutable input stream")
    buckets = [defaultdict(list) for _ in range(world_size)]
    for doc in documents:
        length = len(doc["ids"])
        bucket = next((n for n in BUCKET_LENGTHS if length <= n), None)
        if bucket is None or bucket > token_budget:
            raise ValueError("A complete document does not fit the declared native token budget")
        rank = doc["provenance"]["pack_offset"] % world_size
        buckets[rank][bucket].append(doc)
    plans = [[] for _ in range(world_size)]
    for length in BUCKET_LENGTHS:
        rows_per_batch = min(max_rows, token_budget // length)
        if not rows_per_batch:
            continue
        calls = 0
        for rank in range(world_size):
            buckets[rank][length].sort(key=lambda doc: (
                len(doc["ids"]), doc["provenance"]["pack_offset"], doc["provenance"]["start"]))
            calls = max(calls, ceil(len(buckets[rank][length]) / rows_per_batch))
        for call in range(calls):
            for rank in range(world_size):
                rows = buckets[rank][length][call * rows_per_batch:(call + 1) * rows_per_batch]
                plans[rank].append(_batch(rows, length, eos_id, pad_id))
    summary = summarize_plan(plans)
    if (summary["documents"] != len(documents)
            or summary["nonpadding_tokens"] != sum(len(doc["ids"]) for doc in documents)
            or summary["nll_tokens"] != sum(row["nll_tokens"] for row in reference_rows)
            or summary["reference_tokens"] != sum(row["reference_tokens"] for row in reference_rows)):
        raise ValueError("Native batching changed document or global loss/reference totals")
    return plans


def summarize_plan(plans):
    """Verify a native schedule and return global objective denominators."""
    if not plans or not plans[0] or len({len(rank) for rank in plans}) != 1:
        raise ValueError("Every rank must execute the same nonzero number of forwards")
    per_rank, seen = [], set()
    for rank_index, batches in enumerate(plans):
        counts = dict(documents=0, nonpadding_tokens=0, nll_tokens=0, reference_tokens=0,
                      padded_tokens=0, dummy_batches=0, dummy_rows=0)
        for call, batch in enumerate(batches):
            length = batch["bucket_length"]
            if any(plans[rank][call]["bucket_length"] != length for rank in range(len(plans))):
                raise ValueError("Ranks must execute buckets in the same order")
            size = len(batch["input_ids"])
            for key in ("labels", "attention_mask", "position_ids", "reference_mask"):
                if len(batch[key]) != size:
                    raise ValueError("Native batch row counts differ")
            if len(batch["real_document_ids"]) != size or len(batch["provenance"]) != size:
                raise ValueError("Native row provenance is incomplete")
            batch_nll = batch_ref = 0
            for row in range(size):
                if any(len(batch[key][row]) != length for key in
                       ("input_ids", "labels", "attention_mask", "position_ids", "reference_mask")):
                    raise ValueError("Native batch is not rectangular")
                labels, reference = batch["labels"][row], batch["reference_mask"][row]
                nll, ref = sum(value != -100 for value in labels[1:]), sum(reference[1:])
                if labels[0] != -100 or reference[0]:
                    raise ValueError("Native row introduced a cross-document target")
                if any(flag and label == -100 for flag, label in zip(reference, labels)):
                    raise ValueError("Reference mask contains an unsupervised target")
                stable_id, provenance = batch["real_document_ids"][row], batch["provenance"][row]
                if stable_id is None:
                    if provenance is not None or nll or ref:
                        raise ValueError("Dummy rows cannot add provenance or loss targets")
                    counts["dummy_rows"] += 1
                else:
                    if stable_id in seen or provenance["pack_offset"] % len(plans) != rank_index:
                        raise ValueError("Document repeated or assigned to the wrong rank")
                    seen.add(stable_id)
                    real_length = provenance["end"] - provenance["start"]
                    if (batch["attention_mask"][row] != [1] * real_length + [0] * (length - real_length)
                            or batch["position_ids"][row] != list(range(real_length)) + [0] * (length - real_length)
                            or any(value != -100 for value in labels[real_length:])
                            or any(reference[real_length:])
                            or nll != provenance["nll_tokens"] or ref != provenance["reference_tokens"]):
                        raise ValueError("Real document masks, positions or objective counts changed")
                    counts["documents"] += 1
                    counts["nonpadding_tokens"] += real_length
                batch_nll += nll
                batch_ref += ref
            if batch_nll != batch["nll_tokens"] or batch_ref != batch["reference_tokens"]:
                raise ValueError("Batch objective counts differ")
            counts["nll_tokens"] += batch_nll
            counts["reference_tokens"] += batch_ref
            counts["padded_tokens"] += size * length
            counts["dummy_batches"] += int(batch["dummy_batch"])
        per_rank.append(counts)
    return {
        **{key: sum(rank[key] for rank in per_rank) for key in per_rank[0]},
        "forwards_per_rank": len(plans[0]), "per_rank": per_rank,
    }
