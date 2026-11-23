"""Tokenizer-dependent preparation, with a required provenance-pinned replay file."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

from .__main__ import load_design
from .audit import TextAuditor
from .io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from .packing import pack_documents


def interleave_replay(rows, background, encode, eos, block_size, ratio, counts):
    """Deliver each experimental passage once, interleaving whole replay chunks."""
    if not isinstance(ratio, int) or ratio < 1 or not background:
        raise ValueError("Use a positive integer replay ratio and nonempty replay.")
    cursor = 0
    for row in rows:
        tokens = encode(row["text"]) + [eos]
        if len(tokens) > block_size:
            raise ValueError("Experimental passage would be truncated; preparation stopped.")
        counts["experimental_tokens"] += len(tokens)
        counts["experimental_passages"] += 1
        record = {key: row[key] for key in ("passage_id", "mentions", "pair", "fact", "band")}
        yield {"token_ids": tokens, "record": record}
        while counts["replay_tokens"] < ratio * counts["experimental_tokens"]:
            chunk = background[cursor % len(background)]
            cursor += 1
            counts["replay_tokens"] += len(chunk)
            counts["replay_presentations"] += 1
            yield {"token_ids": chunk, "record": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--replay-provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--replay-ratio", type=int, default=1,
                        help="Minimum replay tokens per experimental token; whole chunks may overshoot.")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise SystemExit("Provide an immutable 40-character Hugging Face commit SHA.")
    if args.replay_ratio < 1:
        raise SystemExit("Replay ratio must be a positive integer.")
    if (args.output / "packs.jsonl").exists():
        raise SystemExit("Output already exists; use a new directory.")
    provenance = read_json(args.replay_provenance)
    if provenance.get("sha256") != file_digest(args.replay):
        raise SystemExit("Replay file checksum does not match provenance.")
    if not provenance.get("source") or not provenance.get("revision"):
        raise SystemExit("Replay provenance needs source and revision.")
    design, units = load_design(args.design)
    auditor = TextAuditor(units)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise SystemExit("Tokenizer needs an EOS token.")
    eos = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    background = []
    for row in read_jsonl(args.replay):
        if auditor.inspect(row["text"])[0]:
            raise SystemExit("Experimental name found in replay corpus.")
        tokens = tokenizer.encode(row["text"], add_special_tokens=False)
        for start in range(0, len(tokens), args.block_size - 1):
            chunk = tokens[start:start + args.block_size - 1]
            if chunk:
                background.append(chunk + [eos])
    if not background:
        raise SystemExit("Replay corpus is empty.")
    passage_path = args.design / f"run-{args.run:02d}" / "passages.jsonl"
    audit = read_json(passage_path.parent / "text-audit.json")
    if audit["status"] != "passed" or audit["passages_sha256"] != file_digest(passage_path):
        raise SystemExit("Rendered source must pass its text audit before tokenization.")
    counts = {"experimental_tokens": 0, "replay_tokens": 0, "experimental_passages": 0,
              "replay_presentations": 0, "replay_pool_chunks": len(background)}

    documents = interleave_replay(
        read_jsonl(passage_path), background,
        lambda text: tokenizer.encode(text, add_special_tokens=False),
        eos, args.block_size, args.replay_ratio, counts)
    n = write_jsonl(args.output / "packs.jsonl",
                    pack_documents(documents, args.block_size, pad_id))
    # A background-only pool supports batch padding without repeating experimental exposures.
    write_jsonl(args.output / "background-packs.jsonl",
                pack_documents(({"token_ids": row, "record": None} for row in background),
                               args.block_size, pad_id))
    manifest = {
        "schema": 1, "design": design.name, "run": args.run,
        "model": args.model, "revision": args.revision,
        "block_size": args.block_size, "packs": n, "pad_id": pad_id, "eos_id": eos,
        "counts": counts, "replay_provenance": provenance,
        "replay_tokens_per_experimental_token": args.replay_ratio,
        "source_passages_sha256": audit["passages_sha256"],
        "packs_sha256": file_digest(args.output / "packs.jsonl"),
        "background_packs_sha256": file_digest(args.output / "background-packs.jsonl"),
        "expected_counts": read_json(passage_path.parent / "expected-counts.json"),
        "requires_cross_run_token_budget_alignment": True,
    }
    atomic_json(args.output / "manifest.json", manifest)
    tokenizer.save_pretrained(args.output / "tokenizer")
    print(f"Prepared {n} isolated-document packs. Experimental token count: {counts['experimental_tokens']}.")


if __name__ == "__main__":
    main()
