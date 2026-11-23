"""Prepare a separate replay control without re-cutting existing replay.

This pilot repair does not modify the frozen training implementation. Sentence
boundaries use an explicit heuristic; candidate text and source offsets remain
available for inspection. A missing exact token length is an error.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import shutil

from exposurelab.__main__ import load_design
from exposurelab.audit import TextAuditor
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.provenance import source_snapshot

SENTENCE_METHOD = "guarded-abbreviations-balanced-delimiters-v2"
ABBREVIATION = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|Gen|Lt|Col|Capt|No|Vol)\s*\."
    r"|(?<![A-Za-z])(?:[A-Za-z]\s*\.\s*)+)$")


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_replay_text(row):
    # exposurelab.sources hashes the canonical JSON string, not raw UTF-8 text.
    if row["text_sha256"] != digest(row["text"]):
        raise ValueError("Replay row text checksum mismatch.")


def sentence_spans(text):
    """Conservative, reproducible candidates, not linguistic certification.

    Split only after terminal punctuation followed by an uppercase start,
    allowing opening quotes/brackets. Reject headings, short fragments and
    frequent abbreviation endings. Keep exact character offsets into replay.
    """
    boundaries = [0]
    for match in re.finditer(r"""(?<=[.!?])\s+(?=(?:["'(\[]\s*)?[A-Z])""", text):
        if not ABBREVIATION.search(text[:match.start()]):
            boundaries.append(match.end())
    boundaries.append(len(text))
    for start, end in zip(boundaries, boundaries[1:]):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        sentence = text[start:end]
        if (not re.match(r"""^["'(\[]?\s*[A-Z]""", sentence)
                or not re.search(r"""[.!?](?:\s*["')\]])*$""", sentence)
                or len(re.findall(r"[A-Za-z]+", sentence)) < 5
                or ABBREVIATION.search(sentence)
                or sentence.count('"') % 2
                or any(sentence.count(a) != sentence.count(b) for a, b in (("(", ")"), ("[", "]")))
                or sentence.startswith("=")):
            continue
        yield start, end, sentence


def document_spans(pack):
    ids = pack["document_ids"]
    cursor, seen = 0, set()
    while cursor < len(ids):
        doc = ids[cursor]
        if doc < 0:
            if any(value >= 0 for value in ids[cursor:]):
                raise ValueError("Noncontiguous pack padding.")
            break
        if doc in seen:
            raise ValueError("Document ID recurs after another document.")
        seen.add(doc)
        end = cursor + 1
        while end < len(ids) and ids[end] == doc:
            end += 1
        yield cursor, end
        cursor = end


def replace_pack(pack, passage_tokens, experimental_tokens, choose):
    """Identify experimental documents by exact tokens AND ordered records."""
    result = {**pack, "input_ids": list(pack["input_ids"]),
              "labels": list(pack["labels"]), "records": []}
    records = pack["records"]
    next_record, replacements, retained = 0, [], []
    for start, end in document_spans(pack):
        tokens = tuple(pack["input_ids"][start:end])
        if tokens not in experimental_tokens:
            retained.append((start, end, tokens))
            continue
        if next_record >= len(records):
            raise ValueError("Experimental tokens have no corresponding record.")
        record = records[next_record]
        if passage_tokens.get(record["passage_id"]) != tokens:
            raise ValueError("Experimental document and ordered record disagree.")
        donor = choose(len(tokens))
        replacement = donor["token_ids"]
        if len(replacement) != len(tokens):
            raise ValueError("Replacement changes document length.")
        result["input_ids"][start:end] = replacement
        result["labels"][start:end] = [
            token if old != -100 else -100
            for token, old in zip(replacement, pack["labels"][start:end], strict=True)]
        replacements.append({"start": start, "end": end,
                             "passage_id": record["passage_id"], "donor_id": donor["donor_id"]})
        next_record += 1
    if next_record != len(records):
        raise ValueError("Some experimental records have no matching document.")
    for key in ("document_ids", "position_ids", "nonpadding_tokens"):
        if result[key] != pack[key]:
            raise AssertionError("Control changed attention or token budget.")
    if [x == -100 for x in result["labels"]] != [x == -100 for x in pack["labels"]]:
        raise AssertionError("Control changed the loss mask.")
    for start, end, tokens in retained:
        if (tuple(result["input_ids"][start:end]) != tokens
                or result["labels"][start:end] != pack["labels"][start:end]):
            raise AssertionError("Control changed existing replay.")
    return result, replacements, len(retained)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=202610259)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh control root.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This control repair is restricted to the pilot.")
    initial = read_json(args.initial_pilot / "pilot-run.json")
    if initial["source_snapshot"] != source_snapshot():
        raise SystemExit("The frozen scientific source changed.")
    policy = read_json(args.policy)
    if policy["status"] != "prospective_pilot_control_repair_before_execution":
        raise SystemExit("Expected the recorded pilot control policy.")
    if policy.get("sentence_segmentation") != SENTENCE_METHOD:
        raise SystemExit("Sentence method differs from the recorded policy.")
    parent = args.initial_pilot / "aligned/run-00"
    manifest = read_json(parent / "manifest.json")
    paths = {"packs.jsonl": manifest["packs_sha256"],
             "background-packs.jsonl": manifest["background_packs_sha256"]}
    for name, expected in paths.items():
        if file_digest(parent / name) != expected:
            raise SystemExit("Prepared parent data changed.")
    passages = args.design / "run-00/passages.jsonl"
    replay = args.initial_pilot / "sources/replay.jsonl"
    if (file_digest(passages) != manifest["source_passages_sha256"]
            or file_digest(replay) != manifest["replay_provenance"]["sha256"]):
        raise SystemExit("Source passage or replay identity mismatch.")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(parent / "tokenizer", trust_remote_code=False)
    eos = manifest["eos_id"]
    if tokenizer.eos_token_id != eos:
        raise ValueError("Tokenizer EOS mismatch.")
    by_text, passage_tokens = {}, {}
    for row in read_jsonl(passages):
        text = row["text"]
        if text not in by_text:
            by_text[text] = tuple(tokenizer.encode(text, add_special_tokens=False) + [eos])
        if row["passage_id"] in passage_tokens:
            raise ValueError("Duplicate source passage.")
        passage_tokens[row["passage_id"]] = by_text[text]
    experimental_tokens = set(by_text.values())
    lengths = {len(tokens) for tokens in experimental_tokens}
    auditor = TextAuditor(units)
    donors = defaultdict(list)
    seen_text, exclusions = set(), Counter()
    for replay_index, row in enumerate(read_jsonl(replay)):
        if row["kind"] != "prose":
            continue
        verify_replay_text(row)
        if auditor.inspect(row["text"])[0]:
            raise ValueError("An experimental name appears in replay.")
        for start, end, text in sentence_spans(row["text"]):
            if text in seen_text:
                exclusions["duplicate_text"] += 1
                continue
            seen_text.add(text)
            tokens = tokenizer.encode(text, add_special_tokens=False) + [eos]
            if len(tokens) not in lengths:
                exclusions["unneeded_length"] += 1
                continue
            if eos in tokens[:-1] or tuple(tokens) in experimental_tokens:
                raise ValueError("Unexpected special or experimental tokens in donor.")
            provenance = {"replay_row": replay_index, "source": row["source"],
                          "source_id": row["source_id"], "revision": row["revision"],
                          "document_text_sha256": row["text_sha256"],
                          "document_text_hash_encoding": "exposurelab.io.digest canonical JSON",
                          "start_character": start, "end_character": end,
                          "text_sha256": text_hash(text), "text_hash_encoding": "raw UTF-8"}
            donor_id = digest(provenance)
            donors[len(tokens)].append({
                "donor_id": donor_id, "provenance": provenance,
                "text": text, "token_ids": tokens, "token_count": len(tokens)})
    missing = sorted(lengths - donors.keys())
    if missing:
        raise SystemExit(f"No complete sentence candidates for lengths {missing}; no truncation allowed.")
    for values in donors.values():
        values.sort(key=lambda row: (digest([args.seed, row["donor_id"]]), row["donor_id"]))
    output = args.output / "aligned/run-00"
    output.mkdir(parents=True)
    write_jsonl(args.output / "donors.jsonl",
                (row for length in sorted(donors) for row in donors[length]))
    cursor, multiplicities, totals = Counter(), Counter(), Counter()
    replacement_rows, seen_passages = [], set()
    def choose(length):
        values = donors[length]
        donor = values[cursor[length] % len(values)]
        cursor[length] += 1
        multiplicities[donor["donor_id"]] += 1
        return donor
    def converted():
        for pack_index, pack in enumerate(read_jsonl(parent / "packs.jsonl")):
            changed, replacements, kept = replace_pack(
                pack, passage_tokens, experimental_tokens, choose)
            for row in replacements:
                if row["passage_id"] in seen_passages:
                    raise ValueError("Duplicate experimental presentation in prepared input.")
                seen_passages.add(row["passage_id"])
                replacement_rows.append({"pack_index": pack_index, **row})
            totals["packs"] += 1
            totals["replaced_documents"] += len(replacements)
            totals["retained_documents"] += kept
            totals["nonpadding_tokens"] += changed["nonpadding_tokens"]
            totals["supervised_tokens"] += sum(x != -100 for x in changed["labels"])
            yield changed
    write_jsonl(output / "packs.jsonl", converted())
    if seen_passages != passage_tokens.keys():
        raise ValueError("Control conversion did not cover the exact source passages.")
    alignment = manifest["alignment"]
    for observed, expected in (("packs", "total_packs"),
                               ("nonpadding_tokens", "nonpadding_tokens"),
                               ("supervised_tokens", "supervised_tokens")):
        if totals[observed] != alignment[expected]:
            raise ValueError("The corrected control has a different aligned budget.")
    if totals["replaced_documents"] + totals["retained_documents"] != alignment["documents"]:
        raise ValueError("Document count changed.")
    write_jsonl(args.output / "replacements.jsonl", replacement_rows)
    atomic_json(args.output / "multiplicities.json", dict(sorted(multiplicities.items())))
    shutil.copyfile(parent / "background-packs.jsonl", output / "background-packs.jsonl")
    shutil.copytree(parent / "tokenizer", output / "tokenizer")
    control = {
        "status": "prepared_not_trained", "policy_sha256": file_digest(args.policy),
        "processor_sha256": file_digest(Path(__file__)), "seed": args.seed,
        "parent_manifest_sha256": file_digest(parent / "manifest.json"),
        "parent_packs_sha256": manifest["packs_sha256"], "totals": dict(totals),
        "donors_per_token_length": {str(k): len(v) for k, v in sorted(donors.items())},
        "donor_selection": "cycle seeded-hash order separately within each exact token length",
        "donor_exclusions": dict(exclusions), "donor_pool_distinct_texts": sum(map(len, donors.values())),
        "used_donors": len(multiplicities), "maximum_presentations_per_donor": max(multiplicities.values()),
        "donors_sha256": file_digest(args.output / "donors.jsonl"),
        "replacements_sha256": file_digest(args.output / "replacements.jsonl"),
        "multiplicities_sha256": file_digest(args.output / "multiplicities.json"),
        "sentence_status": "deterministic heuristic candidates; text inspection required before training",
        "sentence_method": SENTENCE_METHOD,
        "existing_replay_preserved": True,
        "limitation": "Original replay chunking and cross-run alignment additions are preserved, including any pre-existing fragmentation.",
    }
    atomic_json(output / "manifest.json", {
        **manifest, "packs_sha256": file_digest(output / "packs.jsonl"),
        "expected_counts": {"entities": {}, "pairs": {}, "facts": {}, "passages": 0},
        "parent_counts": manifest["counts"],
        "counts": {"experimental_passages": 0, "experimental_tokens": 0,
                   "replay_tokens": totals["nonpadding_tokens"],
                   "replay_presentations": alignment["documents"]},
        "control_construction": control,
    })
    atomic_json(args.output / "aligned/alignment.json", alignment)
    (args.output / "sources").symlink_to((args.initial_pilot / "sources").resolve(), target_is_directory=True)
    atomic_json(args.output / "pilot-run.json", {
        "status": "coherent_background_prepared_not_trained",
        "design_sha256": initial["design_sha256"], "source_snapshot": initial["source_snapshot"],
        "control_construction": control,
    })
    atomic_json(args.output / "control.json", control)
    print(f"Prepared {totals['replaced_documents']:,} exact-length replacements; "
          f"preserved {totals['retained_documents']:,} replay documents.", flush=True)


if __name__ == "__main__":
    main()
