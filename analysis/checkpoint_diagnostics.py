"""Batched pilot likelihoods and activations, loaded once per checkpoint."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.provenance import environment_record, source_snapshot
from exposurelab.runtime import load_model, prompt_tokens


def encode_task(task, tokenizer):
    if task["mode"] == "chat_continuation":
        prefix = prompt_tokens(tokenizer, task["text"], "chat")
        target = tokenizer.encode(task["continuation"], add_special_tokens=False)
        if not prefix or not target:
            raise ValueError("Empty answer prefix or candidate.")
        return prefix + target, len(prefix)
    ids = tokenizer.encode(task["text"], add_special_tokens=False)
    if len(ids) < 2:
        raise ValueError("Need at least two content tokens.")
    return ids, len(ids) if task["mode"] == "cue" else 1


def score_batch(model, encoded, device, pad_id, capture_layers=()):
    """Score only causal target positions, excluding padding and all prefix tokens."""
    import torch
    lengths = [len(ids) for ids, _ in encoded]
    width = max(lengths)
    ids = torch.full((len(encoded), width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for i, (tokens, start) in enumerate(encoded):
        if not 1 <= start <= len(tokens):
            raise ValueError("Target start must follow a nonempty prefix.")
        ids[i, :len(tokens)] = torch.tensor(tokens, device=device)
        attention[i, :len(tokens)] = 1
    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=attention, use_cache=False,
                       output_hidden_states=bool(capture_layers))
        # Cross entropy avoids keeping a second dense log-softmax tensor.
        losses = torch.nn.functional.cross_entropy(
            output.logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none")
        scores, vectors = [], []
        for i, ((tokens, start), length) in enumerate(zip(encoded, lengths, strict=True)):
            count = length - start
            total = -losses[i, start - 1:length - 1].sum().item() if count else None
            scores.append({"log_probability": total, "scored_tokens": count,
                           "mean_log_probability": total / count if count else None,
                           "input_tokens": length, "target_start": start})
            if capture_layers:
                vectors.append(torch.stack([
                    output.hidden_states[layer][i, [length - 1, length - 2]]
                    for layer in capture_layers
                ]).float().cpu().numpy())
    return scores, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("Pilot-only diagnostic; no confirmatory data allowed.")
    if args.run not in range(6) or args.batch_size <= 0:
        raise SystemExit("Invalid run or batch size.")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Use a fresh output; partial activation exports are not resumable.")
    manifest = read_json(args.tasks.parent / "manifest.json")
    if (manifest["tasks_sha256"] != file_digest(args.tasks) or
            manifest["design_sha256"] != file_digest(args.design / "manifest.json")):
        raise SystemExit("Diagnostic input provenance differs.")
    tasks = list(read_jsonl(args.tasks))
    if len({row["task_id"] for row in tasks}) != len(tasks):
        raise SystemExit("Duplicate diagnostic tasks.")
    by_id = {u.unit_id: u for u in units}
    if {row["unit_id"] for row in tasks} != set(by_id):
        raise SystemExit("Diagnostic unit coverage differs.")
    import numpy as np
    model, tokenizer, identity = load_model(args.model, args.revision, args.device)
    depth = model.config.num_hidden_layers
    layers = sorted({max(1, round(depth * f)) for f in (.25, .5, .75, 1)})
    metadata = {
        "schema": 1, "model": identity, "run": args.run, "design": design.name,
        "tasks_sha256": file_digest(args.tasks),
        "source_snapshot_sha256": source_snapshot()["sha256"],
        "analysis_source_sha256": file_digest(Path(__file__)),
        "environment": environment_record(), "layers": layers, "positions": [-1, -2],
        "batch_size": args.batch_size, "definitions": manifest["definitions"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "metadata.json", metadata)
    features, feature_rows = defaultdict(list), defaultdict(list)
    predictions = args.output / "scores.jsonl"
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise SystemExit("Tokenizer must define a padding or EOS token.")
    with predictions.open("w") as target:
        for start in range(0, len(tasks), args.batch_size):
            batch = tasks[start:start + args.batch_size]
            encoded = [encode_task(task, tokenizer) for task in batch]
            capture = any(t["is_target"] and t["family"] in ("heldout_assertion", "entity_cue")
                          for t in batch)
            scores, vectors = score_batch(model, encoded, args.device, pad,
                                          layers if capture else ())
            for i, (task, score) in enumerate(zip(batch, scores, strict=True)):
                target.write(json.dumps({
                    **{k: v for k, v in task.items() if k not in ("text", "continuation")},
                    **score, "text_sha256": digest([task["text"], task["continuation"]]),
                }, allow_nan=False) + "\n")
                if task["is_target"] and task["family"] in ("heldout_assertion", "entity_cue"):
                    key = "cue-only" if task["family"] == "entity_cue" else "assertions"
                    unit = by_id[task["unit_id"]]
                    m, f = assigned_cell(design, unit, args.run)
                    features[key].append(vectors[i].astype(np.float16))
                    feature_rows[key].append({
                        "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                        "entity_dose": m, "fact_dose": f, "template": task["template"],
                        "last_token_ids": encoded[i][0][-2:][::-1],
                        "text_sha256": digest(task["text"]),
                    })
            target.flush()
            os.fsync(target.fileno())
    exports = {}
    for name, expected_rows in (("assertions", 2 * len(units)), ("cue-only", len(units))):
        if len(features[name]) != expected_rows:
            raise RuntimeError("Incomplete activation coverage.")
        folder = args.output / name
        folder.mkdir()
        np.savez_compressed(folder / "features.npz", features=np.stack(features[name]))
        write_jsonl(folder / "rows.jsonl", feature_rows[name])
        record = {**metadata, "cue_only": name == "cue-only",
                  "features_sha256": file_digest(folder / "features.npz"),
                  "rows_sha256": file_digest(folder / "rows.jsonl")}
        atomic_json(folder / "metadata.json", record)
        exports[name] = file_digest(folder / "metadata.json")
    atomic_json(args.output / "complete.json", {
        "status": "complete", "tasks": len(tasks), "scores_sha256": file_digest(predictions),
        "metadata_sha256": digest(metadata), "activation_exports_sha256": exports,
    })
    print(f"Completed {len(tasks)} likelihood/cue inputs and both activation exports.")


if __name__ == "__main__":
    main()
