"""Re-render pinned replay conversations using another model's native template.

Recover structured messages from the immutable upstream dataset and verify exact
reconstruction of every selected original conversation before changing rendering.
Do not infer conversation boundaries by splitting serialized marker strings.
"""
import argparse
from collections import Counter
from pathlib import Path

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl


def rerender(replay, provenance_path, model, revision, output):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    if output.exists():
        raise ValueError("Use a fresh replay directory.")
    parent = read_json(provenance_path)
    if file_digest(replay) != parent["sha256"]:
        raise ValueError("Original replay bytes changed.")
    rows = list(read_jsonl(replay))
    source = parent["pins"]["datasets"]["instruction"]
    original_model = parent["pins"]["model"]
    old_tokenizer = AutoTokenizer.from_pretrained(
        original_model["repository"], revision=original_model["revision"], trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)
    wanted = {r["shuffled_stream_index"]: r for r in rows if r["kind"] == "instruction"}
    if len(wanted) != sum(r["kind"] == "instruction" for r in rows) or max(wanted) > 100000:
        raise ValueError("Duplicate source rows or unexpected recovery scan size.")
    output.mkdir(parents=True)
    atomic_json(output / "state.json", {"status": "recovering_pinned_messages",
                                      "requested": len(wanted), "maximum_stream_index": max(wanted)})
    data = load_dataset(source["repository"], source["configuration"], split="train",
                        revision=source["revision"], streaming=True, token=False).shuffle(
                            seed=parent["pins"]["settings"]["seed"], buffer_size=10000)
    recovered = {}
    for index, example in enumerate(data):
        if index in wanted:
            row = wanted[index]
            if str(example.get("id", index)) != row["source_id"]:
                raise ValueError("Upstream row identity changed.")
            messages = [{"role": m["role"], "content": m["content"]} for m in example["messages"]]
            old = old_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False)
            if old != row["text"] or digest(old) != row["text_sha256"]:
                raise ValueError("Structured messages do not reconstruct the original selected text.")
            new = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False)
            recovered[index] = (messages, new)
        if index >= max(wanted):
            break
    if set(recovered) != set(wanted):
        raise ValueError("Incomplete original-conversation recovery.")
    result, excluded, token_counts, document_counts = [], [], Counter(), Counter()
    for row in rows:
        extra = {}
        if row["kind"] == "instruction":
            messages, text = recovered[row["shuffled_stream_index"]]
            extra = {"messages": messages, "parent_text_sha256": row["text_sha256"]}
        else:
            text = row["text"]
        tokens = len(tokenizer.encode(text, add_special_tokens=False)) + 1
        if not 2 <= tokens <= 2048:
            excluded.append({"source_id": row["source_id"], "kind": row["kind"],
                             "new_token_count": tokens, "reason": "whole_document_length"})
            continue
        result.append({**row, **extra, "text": text, "text_sha256": digest(text),
                       "token_count": tokens})
        token_counts[row["kind"]] += tokens
        document_counts[row["kind"]] += 1
    if document_counts["instruction"] < 2500:
        raise ValueError("Unexpectedly large replay-population change.")
    write_jsonl(output / "replay.jsonl", result)
    record = {
        "schema": 1, "source": "native_rerendering_of_verified_pinned_replay",
        "revision": digest({"parent": file_digest(provenance_path), "model": model,
                            "model_revision": revision}),
        "sha256": file_digest(output / "replay.jsonl"),
        "parent_provenance_sha256": file_digest(provenance_path),
        "parent_replay_sha256": parent["sha256"], "parent_pins": parent["pins"],
        "model": {"repository": model, "revision": revision},
        "chat_template_sha256": __import__("hashlib").sha256(
            tokenizer.chat_template.encode()).hexdigest(),
        "structured_conversations_reconstructed_exactly": len(recovered),
        "documents": dict(document_counts), "tokens": dict(token_counts),
        "instruction_fraction": token_counts["instruction"] / sum(token_counts.values()),
        "excluded": excluded, "order": "Original selected order after whole-document eligibility",
        "limitation": "Native serialization changes token lengths; documents exceeding 2048 "
                      "tokens are excluded intact. No text fragments are introduced.",
    }
    atomic_json(output / "replay-provenance.json", record)
    atomic_json(output / "state.json", {"status": "complete", "documents": len(result)})
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rerender(a.replay, a.provenance, a.model, a.revision, a.output)


if __name__ == "__main__":
    main()
