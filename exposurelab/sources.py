"""Pin a model and prepare a reproducible, bounded background replay mixture."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re

from .__main__ import load_design
from .audit import TextAuditor
from .io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl

MODEL = "allenai/OLMo-2-1124-7B-Instruct"
DATASETS = {
    "prose": {"repository": "Salesforce/wikitext", "configuration": "wikitext-103-raw-v1"},
    "instruction": {"repository": "allenai/tulu-3-sft-olmo-2-mixture-0225", "configuration": "default"},
}
META_SUPERVISION = re.compile(
    r"training (?:data|corpus|set)|during (?:your |my )?training|"
    r"how (?:many times|often).{0,80}(?:seen|encountered)|familiarity", re.I | re.S)


def replay_exclusion(text: str, auditor: TextAuditor, control_prompts: list[str]) -> str | None:
    if not text.strip():
        return "empty"
    if auditor.inspect(text)[0]:
        return "experimental_entity"
    if META_SUPERVISION.search(text):
        return "training_memory_supervision"
    if any(prompt in text for prompt in control_prompts):
        return "control_prompt"
    return None


def interleave_by_tokens(groups: dict[str, list[dict]]) -> list[dict]:
    cursors, tokens, rows = dict.fromkeys(groups, 0), dict.fromkeys(groups, 0), []
    while any(cursors[key] < len(group) for key, group in groups.items()):
        key = min((key for key in groups if cursors[key] < len(groups[key])),
                  key=lambda key: (tokens[key], key))
        row = groups[key][cursors[key]]
        rows.append(row)
        tokens[key] += row["token_count"]
        cursors[key] += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens-per-source", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()
    if args.tokens_per_source <= 0:
        raise SystemExit("Replay token target must be positive.")
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    settings = {"model": MODEL, "datasets": DATASETS, "seed": args.seed,
                "tokens_per_source": args.tokens_per_source,
                "design_manifest_sha256": file_digest(args.design / "manifest.json"),
                "controls_sha256": file_digest(args.controls)}
    pins_path = args.output / "pins.json"
    if pins_path.exists():
        pins = read_json(pins_path)
        if pins["settings"] != settings:
            raise SystemExit("Partial preparation has different settings; use a new output directory.")
    else:
        api = HfApi()
        pins = {
            "schema": 1, "settings": settings,
            "model": {"repository": MODEL, "revision": api.model_info(MODEL).sha},
            "datasets": {key: {**value, "revision": api.dataset_info(value["repository"]).sha}
                         for key, value in DATASETS.items()},
        }
        if not all(re.fullmatch(r"[0-9a-f]{40}", item["revision"])
                   for item in [pins["model"], *pins["datasets"].values()]):
            raise SystemExit("Repository metadata did not supply immutable revisions.")
        atomic_json(pins_path, pins)
    revision = pins["model"]["revision"]

    def download_model():
        snapshot = snapshot_download(MODEL, revision=revision,
                                     allow_patterns=["*.json", "*.safetensors", "*.model"])
        atomic_json(args.output / "model-download.json",
                    {"repository": MODEL, "revision": revision, "cache_snapshot": snapshot})

    frozen = args.output / "replay-provenance.json"
    if frozen.exists():
        provenance = read_json(frozen)
        if provenance["pins"] != pins or provenance["sha256"] != file_digest(args.output / "replay.jsonl"):
            raise SystemExit("Existing frozen replay has changed; do not overwrite it.")
        if args.download_model:
            download_model()
        print("Reused intact frozen replay.")
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, trust_remote_code=False)
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        raise SystemExit("The instruction checkpoint needs EOS and a native chat template.")
    _, units = load_design(args.design)
    auditor = TextAuditor(units)
    control_prompts = [row["prompt"] for row in read_jsonl(args.controls)]
    groups, stats, seen = {}, {}, set()
    for kind in ("prose", "instruction"):
        source = pins["datasets"][kind]
        # Keep the original dataset documentation beside the selected sample.
        card = Path(hf_hub_download(source["repository"], "README.md", repo_type="dataset",
                                    revision=source["revision"]))
        destination = args.output / f"{kind}-dataset-card.md"
        destination.write_bytes(card.read_bytes())
        dataset = load_dataset(source["repository"], source["configuration"], split="train",
                               revision=source["revision"], streaming=True)
        dataset = dataset.shuffle(seed=args.seed, buffer_size=10_000)
        accepted, exclusions, tokens = [], Counter(), 0
        for index, example in enumerate(dataset):
            if kind == "instruction":
                messages = example.get("messages", [])
                if not messages or any(m.get("role") not in ("system", "user", "assistant") or
                                       not isinstance(m.get("content"), str) for m in messages):
                    exclusions["unsupported_message_structure"] += 1
                    continue
                if not any(m["role"] == "assistant" for m in messages):
                    exclusions["no_assistant_response"] += 1
                    continue
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            else:
                text = example["text"]
                if len(text.strip()) < 200:
                    exclusions["short_prose_fragment"] += 1
                    continue
            reason = replay_exclusion(text, auditor, control_prompts)
            if reason:
                exclusions[reason] += 1
                continue
            content_hash = digest(text)
            if content_hash in seen:
                exclusions["duplicate_text"] += 1
                continue
            token_count = len(tokenizer.encode(text, add_special_tokens=False)) + 1
            if not 2 <= token_count <= 8192:
                exclusions["length_outside_2_8192_tokens"] += 1
                continue
            seen.add(content_hash)
            accepted.append({
                "text": text, "kind": kind, "token_count": token_count,
                "source_id": str(example.get("id", index)),
                "source": source["repository"], "revision": source["revision"],
                "upstream_subsource": example.get("source"),
                "shuffled_stream_index": index, "text_sha256": content_hash,
            })
            tokens += token_count
            if tokens >= args.tokens_per_source:
                break
        if tokens < args.tokens_per_source:
            raise RuntimeError(f"{kind} did not supply the required eligible replay tokens.")
        groups[kind] = accepted
        stats[kind] = {"selected_documents": len(accepted), "selected_tokens_before_chunking": tokens,
                       "exclusions": dict(exclusions), "dataset_card_sha256": file_digest(destination)}
    replay = args.output / "replay.jsonl"
    write_jsonl(replay, interleave_by_tokens(groups))
    provenance = {
        "schema": 1, "source": "pinned_prose_and_instruction_replay",
        "revision": digest(pins), "sha256": file_digest(replay), "pins": pins,
        "statistics": stats, "source_selection": "seeded_10000_row_buffer_shuffle",
        "mixture": "approximately_equal_prose_and_instruction_tokens",
        "instruction_rendering": "checkpoint_native_chat_template",
        "experimental_entity_collision_check": "passed",
        "control_prompt_collision_check": "passed",
        "limitations": [
            "This is a small background mixture, not a reproduction of the original training distribution.",
            "Dataset terms and attribution are retained in the copied upstream dataset cards.",
            "The preparation stage chunks background documents and records actual presented token counts.",
        ],
    }
    atomic_json(args.output / "replay-provenance.json", provenance)
    if args.download_model:
        download_model()
    print(f"Pinned {MODEL}@{revision}; prepared {sum(len(g) for g in groups.values())} replay documents.")


if __name__ == "__main__":
    main()
