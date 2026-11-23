"""Build a bounded, provenance-preserving sentence pool for the compact control.

This prepares text only. It neither changes the treatment/replay schedule nor
selects or trains a control. Downstream construction must check its own actual
length demand, reuse limit, text inspection and selected-treatment provenance.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import math
from pathlib import Path
import re
import shutil
import time

from analysis.coherent_background import SENTENCE_METHOD, sentence_spans, text_hash
from analysis.donor_text import TEXT_FILTER, load_tagger, sentence_exclusion, source_exclusion
from exposurelab.__main__ import load_design
from exposurelab.audit import TextAuditor
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.provenance import source_snapshot
from exposurelab.sources import replay_exclusion

SOURCE_FILTER = "exclude_bibliographic_source_documents_v1"
BIBLIOGRAPHIC_MARKER = re.compile(
    r"\b(?:ISBN(?:\s*-\s*1[03])?|ISSN|LCCN|OCLC)\b"
    r"|\bdoi\s*[:=/]|\b10\s*\.\s*\d{4,9}\s*/", re.I)


def required_donors(demand, maximum_reuse):
    if maximum_reuse <= 0 or not demand or any(
            not isinstance(k, int) or k < 2 or not isinstance(v, int) or v <= 0
            for k, v in demand.items()):
        raise ValueError("Positive integer demand and a positive reuse cap are required.")
    return {length: math.ceil(count / maximum_reuse) for length, count in demand.items()}


class DonorPool:
    def __init__(self, tokenizer, demand, maximum_reuse, token_budget, auditor, controls,
                 source, experimental_tokens, source_filter=None, text_filter=None, tag=None):
        self.tokenizer, self.eos = tokenizer, tokenizer.eos_token_id
        self.required = required_donors(demand, maximum_reuse)
        self.token_budget, self.auditor, self.controls = token_budget, auditor, controls
        self.source, self.experimental_tokens = source, experimental_tokens
        if source_filter not in (None, SOURCE_FILTER):
            raise ValueError("Unknown source-document filter.")
        self.source_filter = source_filter
        if text_filter not in (None, TEXT_FILTER) or (text_filter is not None and tag is None):
            raise ValueError("Unknown text filter or missing pinned tagger.")
        self.text_filter, self.tag = text_filter, tag
        self.documents, self.donors = [], []
        self.seen_documents, self.seen_text, self.seen_tokens = set(), set(), set()
        self.available, self.exclusions = Counter(), Counter()
        self.source_tokens = 0
        if self.eos is None or token_budget <= 0:
            raise ValueError("A valid EOS and positive source-token budget are required.")

    def sufficient(self):
        return all(self.available[length] >= count for length, count in self.required.items())

    def add_document(self, row, origin):
        """Return False only when accepting this document would exceed the budget."""
        text = row["text"]
        if (row["source"] != self.source["repository"]
                or row["revision"] != self.source["revision"]
                or row["kind"] != "prose"
                or row["text_sha256"] != digest(text)):
            raise ValueError("Document source or text identity differs from the pinned source.")
        if row["text_sha256"] in self.seen_documents:
            self.exclusions["duplicate_document"] += 1
            return True
        if self.source_filter and BIBLIOGRAPHIC_MARKER.search(text):
            # Filter the entire source paragraph, before extracting sentences.
            # Removing just a reviewed title would leave the same failure mode.
            self.exclusions["bibliographic_source_document"] += 1
            return True
        if self.text_filter:
            reason = source_exclusion(text)
            if reason:
                self.exclusions[reason] += 1
                return True
        if len(text.strip()) < 200:
            self.exclusions["short_prose_fragment"] += 1
            return True
        reason = replay_exclusion(text, self.auditor, self.controls)
        if reason:
            self.exclusions[reason] += 1
            return True
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        count = len(tokens) + 1
        if "token_count" in row and row["token_count"] != count:
            raise ValueError("Recorded document token count changed.")
        if not 2 <= count <= 8192 or self.eos in tokens:
            self.exclusions["invalid_length_or_internal_eos"] += 1
            return True
        if self.source_tokens + count > self.token_budget:
            return False
        self.seen_documents.add(row["text_sha256"])
        self.source_tokens += count
        document = {**row, "token_count": count, "origin": origin}
        document_id = digest({
            "source": row["source"], "revision": row["revision"],
            "source_id": row["source_id"], "shuffled_stream_index": row["shuffled_stream_index"],
            "text_sha256": row["text_sha256"],
        })
        document["document_id"] = document_id
        self.documents.append(document)
        for start, end, sentence in sentence_spans(text):
            raw_hash = text_hash(sentence)
            if raw_hash in self.seen_text:
                self.exclusions["duplicate_sentence_text"] += 1
                continue
            self.seen_text.add(raw_hash)
            ids = tuple(self.tokenizer.encode(sentence, add_special_tokens=False) + [self.eos])
            if len(ids) not in self.required:
                self.exclusions["unneeded_sentence_length"] += 1
                continue
            if self.text_filter:
                reason = sentence_exclusion(sentence, self.tag)
                if reason:
                    self.exclusions[reason] += 1
                    continue
            if self.eos in ids[:-1] or ids in self.experimental_tokens:
                raise ValueError("Unexpected special or experimental tokens in a donor.")
            if ids in self.seen_tokens:
                self.exclusions["duplicate_sentence_tokens"] += 1
                continue
            self.seen_tokens.add(ids)
            provenance = {
                "source_document_id": document_id, "source": row["source"],
                "revision": row["revision"], "source_id": row["source_id"],
                "shuffled_stream_index": row["shuffled_stream_index"],
                "document_text_sha256": row["text_sha256"],
                "document_hash_encoding": "exposurelab.io.digest canonical JSON",
                "start_character": start, "end_character": end,
                "text_sha256": raw_hash, "text_hash_encoding": "raw UTF-8",
            }
            self.donors.append({
                "donor_id": digest(provenance), "provenance": provenance,
                "text": sentence, "token_ids": list(ids), "token_count": len(ids),
            })
            self.available[len(ids)] += 1
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original-pilot", "repair-root", "design", "audit", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--controls", type=Path, nargs="+", required=True)
    parser.add_argument("--language-resources", type=Path)
    args = parser.parse_args()
    policy = read_json(args.policy)
    if (policy["status"] != "prospective_compact_control_donor_pool"
            or policy["sentence_method"] != SENTENCE_METHOD
            or policy["maximum_presentations_per_donor_at_4x"] != 128
            or policy["maximum_source_tokens"] != 10_000_000
            or policy["maximum_stream_rows"] != 500_000
            or policy["maximum_wall_seconds"] != 1200):
        raise ValueError("Unexpected donor-pool policy or resource envelope.")
    parent = args.repair_root / "aligned/run-00"
    source = args.original_pilot / "sources"
    checks = {
        args.audit: "audit_sha256",
        parent / "manifest.json": "parent_manifest_sha256",
        args.design / "manifest.json": "initial_design_sha256",
        source / "replay.jsonl": "parent_replay_sha256",
        Path(__file__): "processor_sha256",
        Path(__file__).with_name("coherent_background.py"): "sentence_processor_sha256",
    }
    for path, key in checks.items():
        if file_digest(path) != policy[key]:
            raise ValueError(f"Recorded input changed: {path}")
    if [file_digest(p) for p in args.controls] != policy["controls_sha256"]:
        raise ValueError("Control prompt identities changed.")
    tag = None
    if policy.get("text_filter"):
        if (policy["text_filter"] != TEXT_FILTER or args.language_resources is None
                or file_digest(Path(__file__).with_name("donor_text.py"))
                != policy["text_processor_sha256"]):
            raise ValueError("Text filter, resource directory or processor differs from policy.")
        tag = load_tagger(args.language_resources, policy["language_resource_manifest_sha256"])
    elif args.language_resources is not None:
        raise ValueError("Language resources require an explicit text-filter policy.")
    if source_snapshot()["sha256"] != policy["scientific_source_sha256"]:
        raise ValueError("Frozen scientific source changed.")
    pins = read_json(source / "pins.json")
    prose_source = pins["datasets"]["prose"]
    if prose_source != policy["dataset"] or pins["settings"]["seed"] != policy["seed"]:
        raise ValueError("Source pin or deterministic ordering differs.")
    audit, manifest = read_json(args.audit), read_json(parent / "manifest.json")
    if audit["parent_manifest_sha256"] != file_digest(parent / "manifest.json"):
        raise ValueError("Length audit was made against another treatment.")
    passages = args.repair_root / "design/run-00/passages.jsonl"
    if file_digest(passages) != manifest["source_passages_sha256"]:
        raise ValueError("Experimental source passages changed.")
    if args.output.exists():
        raise ValueError("Preserve the existing attempt; do not restart over it.")
    args.output.mkdir(parents=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        parent / "tokenizer", trust_remote_code=False, local_files_only=True)
    if tokenizer.eos_token_id != manifest["eos_id"]:
        raise ValueError("Tokenizer EOS changed.")
    by_text, demand = {}, Counter()
    for row in read_jsonl(passages):
        if row["text"] not in by_text:
            by_text[row["text"]] = tuple(
                tokenizer.encode(row["text"], add_special_tokens=False) + [tokenizer.eos_token_id])
        demand[len(by_text[row["text"]])] += 1
    if (dict(demand) != {int(k): v for k, v in audit["experimental_lengths"].items()}
            or sum(demand.values()) != manifest["expected_counts"]["passages"]):
        raise ValueError("Actual length demand differs from the recorded audit.")
    _, units = load_design(args.design)
    controls = [row["prompt"] for path in args.controls for row in read_jsonl(path)]
    pool = DonorPool(
        tokenizer, demand, policy["maximum_presentations_per_donor_at_4x"],
        policy["maximum_source_tokens"], TextAuditor(units), controls,
        prose_source, set(by_text.values()), policy.get("source_filter"),
        policy.get("text_filter"), tag)
    scanned, stop_reason = 0, None

    def progress(status):
        atomic_json(args.output / "state.json", {
            "status": status, "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - started,
            "accepted_source_tokens": pool.source_tokens,
            "accepted_documents": len(pool.documents), "scanned_stream_rows": scanned,
            "unique_donors_by_length": dict(pool.available),
            "required_donors_by_length": pool.required, "exclusions": dict(pool.exclusions),
        })

    def check_time():
        if time.monotonic() - started >= policy["maximum_wall_seconds"]:
            raise TimeoutError("Donor-pool preparation reached its finite wall-time budget.")

    progress("building_from_existing_prose")
    for replay_index, row in enumerate(read_jsonl(source / "replay.jsonl")):
        check_time()
        if row["kind"] == "prose" and not pool.add_document(row, {"parent_replay_row": replay_index}):
            raise ValueError("Existing source alone exceeded the expansion budget.")
    progress("extending_from_same_pinned_source")
    from datasets import load_dataset
    dataset = load_dataset(
        prose_source["repository"], prose_source["configuration"], split="train",
        revision=prose_source["revision"], streaming=True)
    dataset = dataset.shuffle(seed=policy["seed"], buffer_size=10_000)
    for index, example in enumerate(dataset):
        check_time()
        if pool.sufficient():
            stop_reason = "required_distinct_donors_reached"
            break
        if index >= policy["maximum_stream_rows"]:
            stop_reason = "stream_row_budget"
            break
        scanned = index + 1
        text = example["text"]
        row = {
            "text": text, "kind": "prose", "source": prose_source["repository"],
            "revision": prose_source["revision"], "source_id": str(example.get("id", index)),
            "shuffled_stream_index": index, "text_sha256": digest(text),
            "upstream_subsource": example.get("source"),
        }
        if not pool.add_document(row, {"expanded_stream_index": index}):
            stop_reason = "source_token_budget"
            break
        if scanned % 500 == 0:
            progress("extending_from_same_pinned_source")
    if stop_reason is None:
        stop_reason = "required_distinct_donors_reached" if pool.sufficient() else "source_exhausted"
    write_jsonl(args.output / "source-documents.jsonl", pool.documents)
    write_jsonl(args.output / "donors.jsonl", pool.donors)
    shutil.copyfile(source / "prose-dataset-card.md", args.output / "prose-dataset-card.md")
    status = "donor_pool_ready_requires_text_inspection" if pool.sufficient() else "insufficient_donors"
    report = {
        "status": status, "stop_reason": stop_reason, "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": file_digest(args.policy), "processor_sha256": file_digest(Path(__file__)),
        "parent_manifest_sha256": file_digest(parent / "manifest.json"),
        "scientific_source_sha256": source_snapshot()["sha256"],
        "dataset": prose_source, "seed": policy["seed"], "shuffle_buffer_size": 10_000,
        "sentence_method": SENTENCE_METHOD, "source_filter": pool.source_filter,
        "text_filter": pool.text_filter,
        "language_resource_manifest_sha256": policy.get("language_resource_manifest_sha256"),
        "experimental_length_demand": dict(demand),
        "maximum_presentations_per_donor_at_4x": policy["maximum_presentations_per_donor_at_4x"],
        "required_donors_by_length": pool.required,
        "unique_donors_by_length": dict(pool.available),
        "maximum_presentations_at_each_length": {
            length: math.ceil(count / pool.available[length]) if pool.available[length] else None
            for length, count in demand.items()},
        "source_tokens": pool.source_tokens, "source_documents": len(pool.documents),
        "scanned_stream_rows": scanned, "exclusions": dict(pool.exclusions),
        "source_documents_sha256": file_digest(args.output / "source-documents.jsonl"),
        "donors_sha256": file_digest(args.output / "donors.jsonl"),
        "dataset_card_sha256": file_digest(args.output / "prose-dataset-card.md"),
        "tokenizer_file_sha256": file_digest(parent / "tokenizer/tokenizer.json"),
        "package_versions": {p: version(p) for p in ("datasets", "transformers", "tokenizers")},
        "limitations": [
            "Sentence completeness is heuristic and requires inspection before control training.",
            "Length matching selects a particular prose distribution; this does not reproduce pretraining.",
            "The reuse cap bounds new replacement positions, not prior occurrences in the base model or retained replay.",
            "A downstream 8x or main-study control must recompute its own demand and reuse limits.",
            "No treatment data, actual replay, selection rule or model is modified by this preparation.",
        ],
    }
    if pool.text_filter:
        report["package_versions"]["nltk"] = version("nltk")
    atomic_json(args.output / "report.json", report)
    progress(status)
    if not pool.sufficient():
        raise RuntimeError(f"Donor requirements were not met: {stop_reason}")
    print(f"Prepared {len(pool.donors):,} distinct donors from {pool.source_tokens:,} source tokens.",
          flush=True)


if __name__ == "__main__":
    main()
