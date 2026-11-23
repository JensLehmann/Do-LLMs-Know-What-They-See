"""Reconstruct prepared exposure streams without using their packer or scheduler."""

from collections import Counter
from itertools import cycle, islice

from exposurelab.io import digest, file_digest, read_json, read_jsonl


def unpack_checked(pack, manifest):
    block, eos, pad = (manifest[key] for key in ("block_size", "eos_id", "pad_id"))
    if any(len(pack[key]) != block for key in
           ("input_ids", "labels", "document_ids", "position_ids")):
        raise ValueError("Packed field lengths differ.")
    n = pack["nonpadding_tokens"]
    if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= block:
        raise ValueError("Invalid nonpadding token count.")
    tails = {"input_ids": pad, "labels": -100, "document_ids": -1, "position_ids": 0}
    if any(pack[key][n:] != [value] * (block - n) for key, value in tails.items()):
        raise ValueError("Padding is not fully masked and isolated.")
    start, documents = 0, []
    while start < n:
        doc = len(documents)
        if pack["document_ids"][start] != doc:
            raise ValueError("Document IDs are not contiguous and ordered.")
        end = start + 1
        while end < n and pack["document_ids"][end] == doc:
            end += 1
        tokens = pack["input_ids"][start:end]
        if (not 2 <= len(tokens) <= block or tokens[-1] != eos
                or pack["position_ids"][start:end] != list(range(end - start))
                or pack["labels"][start:end] != [-100] + tokens[1:]):
            raise ValueError("Document tokens, boundary, positions or next-token targets differ.")
        documents.append(tokens)
        start = end
    return documents


def verify_stream(raw, aligned, passages, replay, tokenize, *, tick=lambda: None):
    """Check every raw/realigned token and independently reconstruct all counts.

    ``replay`` is the already retokenized, ordered list of whole replay documents.
    ``tokenize`` returns a source passage's tokens including its terminating EOS.
    This audit expects the all-next-token loss used by the current full-parameter
    exposure design; it must not be reused for a response-only loss unchecked.
    """
    manifest, final = read_json(raw / "manifest.json"), read_json(aligned / "manifest.json")
    hashes = {raw / "manifest.json": file_digest(raw / "manifest.json"),
              aligned / "manifest.json": file_digest(aligned / "manifest.json"),
              raw / "packs.jsonl": manifest["packs_sha256"],
              aligned / "packs.jsonl": final["packs_sha256"],
              passages: manifest["source_passages_sha256"],
              raw / "background-packs.jsonl": manifest["background_packs_sha256"]}
    if (any(file_digest(path) != value for path, value in hashes.items())
            or digest(manifest) != final["unaligned_manifest_sha256"]
            or final["requires_cross_run_token_budget_alignment"] or not replay):
        raise ValueError("Prepared inputs differ from their manifests.")
    for key in ("model", "revision", "block_size", "eos_id", "pad_id", "expected_counts",
                "source_passages_sha256", "replay_tokens_per_experimental_token"):
        if manifest[key] != final[key]:
            raise ValueError("Alignment changes a source setting: " + key)
    ratio = manifest["replay_tokens_per_experimental_token"]
    if ratio <= 0:
        raise ValueError("This reconstruction requires positive whole-document replay.")
    counts, entities, pairs, facts = Counter(), Counter(), Counter(), Counter()
    seen, token_cache = set(), {}

    def expected_documents():
        cursor = 0
        for row in read_jsonl(passages):
            tick()
            if row["text"] not in token_cache:
                token_cache[row["text"]] = tokenize(row["text"])
            tokens = token_cache[row["text"]]
            counts["experimental_tokens"] += len(tokens)
            counts["experimental_passages"] += 1
            record = {key: row[key] for key in ("passage_id", "mentions", "pair", "fact", "band")}
            if row["passage_id"] in seen:
                raise ValueError("Duplicate experimental presentation.")
            seen.add(row["passage_id"])
            entities.update(row["mentions"])
            if row["pair"]:
                pairs[row["pair"]] += 1
            if row["fact"]:
                facts[row["fact"]] += 1
            yield tokens, record
            while counts["replay_tokens"] < ratio * counts["experimental_tokens"]:
                tokens = replay[cursor % len(replay)]
                cursor += 1
                counts["replay_tokens"] += len(tokens)
                counts["replay_presentations"] += 1
                yield tokens, None

    expected = iter(expected_documents())
    raw_tokens = raw_docs = raw_packs = 0
    for pack in read_jsonl(raw / "packs.jsonl"):
        tick()
        documents, records = unpack_checked(pack, manifest), []
        for tokens in documents:
            item = next(expected, None)
            if item is None or tokens != item[0]:
                raise ValueError("Packed document differs from independent source reconstruction.")
            if item[1] is not None:
                records.append(item[1])
        if records != pack["records"]:
            raise ValueError("Packed exposure records differ from their source order.")
        raw_tokens += pack["nonpadding_tokens"]
        raw_docs += len(documents)
        raw_packs += 1
    exp = manifest["expected_counts"]
    if (next(expected, None) is not None or raw_packs != manifest["packs"]
            or dict(counts) != {key: value for key, value in manifest["counts"].items()
                               if key != "replay_pool_chunks"}
            or manifest["counts"]["replay_pool_chunks"] != len(replay)
            or entities != Counter(exp["entities"]) or pairs != Counter(exp["pairs"])
            or facts != Counter(exp["facts"]) or len(seen) != exp["passages"]):
        raise ValueError("Delivered source schedule does not reproduce expected counts.")

    alignment = final["alignment"]
    extra_tokens, extra_docs = alignment["nonpadding_tokens"] - raw_tokens, alignment["documents"] - raw_docs
    if extra_docs < 1 or not 2 * extra_docs <= extra_tokens <= manifest["block_size"] * extra_docs:
        raise ValueError("Invalid alignment background budget.")
    small, remainder = divmod(extra_tokens, extra_docs)
    pool = [token for pack in read_jsonl(raw / "background-packs.jsonl")
            for token, doc in zip(pack["input_ids"], pack["document_ids"], strict=True) if doc >= 0]
    if not pool:
        raise ValueError("Empty alignment replay pool.")
    iterator = cycle(pool)
    expected_additions = (
        list(islice(iterator, small + int(index < remainder) - 1)) + [manifest["eos_id"]]
        for index in range(extra_docs))
    original = iter(read_jsonl(raw / "packs.jsonl"))
    next_original = next(original, None)
    totals, occupied = Counter(), []
    for pack in read_jsonl(aligned / "packs.jsonl"):
        tick()
        documents = unpack_checked(pack, final)
        occupied.append(bool(documents))
        totals.update(packs=1, nonpadding_tokens=pack["nonpadding_tokens"],
                      documents=len(documents), supervised_tokens=sum(x != -100 for x in pack["labels"]))
        if not documents:
            if pack["records"]:
                raise ValueError("Masked alignment pack carries exposure records.")
            totals["masked_packs"] += 1
        elif next_original is not None:
            if pack != next_original:
                raise ValueError("Alignment changed or reordered a source pack.")
            next_original = next(original, None)
        else:
            if pack["records"]:
                raise ValueError("Alignment added experimental records.")
            for tokens in documents:
                if tokens != next(expected_additions, None):
                    raise ValueError("Alignment background differs from the pinned replay tokens.")
            totals["added_background_packs"] += 1
    if next_original is not None or next(expected_additions, None) is not None:
        raise ValueError("Alignment omitted source packs or background documents.")
    total, nonempty = len(occupied), sum(occupied)
    if (not total or total != final["packs"] or total != alignment["total_packs"]
            or any(totals[key] != alignment[key]
                   for key in ("nonpadding_tokens", "documents", "supervised_tokens"))
            or any(use != ((i + 1) * nonempty // total > i * nonempty // total)
                   for i, use in enumerate(occupied))):
        raise ValueError("Aligned token budgets or masked-pack distribution differ.")
    if any(file_digest(path) != value for path, value in hashes.items()):
        raise ValueError("Input changed during verification.")
    return {
        "run": manifest["run"], "packed_input_sha256": final["packs_sha256"],
        "manifest_sha256": file_digest(aligned / "manifest.json"),
        "source_passages_sha256": manifest["source_passages_sha256"],
        "counts": dict(counts), "aligned_totals": dict(totals),
        "raw_tokens": raw_tokens, "raw_documents": raw_docs, "raw_packs": raw_packs,
        "unique_passage_texts_retokenized": len(token_cache),
        "added_alignment_tokens": extra_tokens, "added_alignment_documents": extra_docs,
    }
