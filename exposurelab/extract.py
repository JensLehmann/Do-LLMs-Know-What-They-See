"""Extract selected activation positions from assertions or entity-only cues."""

from __future__ import annotations

import argparse
from pathlib import Path

from .__main__ import load_design
from .design import assigned_cell
from .io import atomic_json, digest, file_digest, write_jsonl
from .prompts import assertion
from .runtime import check_confirmation_gate, load_model
from .provenance import environment_record, source_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cue-only", action="store_true")
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    design, units = load_design(args.design)
    check_confirmation_gate([{"unit_id": u.unit_id, "split": u.split} for u in units], args.protocol)
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Output exists; extraction must use a fresh destination.")
    import numpy as np
    import torch
    model, tokenizer, identity = load_model(args.model, args.revision, args.device)
    depth = model.config.num_hidden_layers
    # hidden_states[0] is the embedding output; layer k is hidden_states[k].
    layers = sorted({max(1, round(depth * fraction)) for fraction in (.25, .5, .75, 1.0)})
    vectors, rows = [], []
    with torch.inference_mode():
        for unit in units:
            m, f = assigned_cell(design, unit, args.run)
            for template in range(1 if args.cue_only else 2):
                text = f"{unit.subject}\n{unit.target}" if args.cue_only else assertion(unit, template)
                encoded = tokenizer(text, add_special_tokens=True, return_tensors="pt").to(args.device)
                output = model(**encoded, output_hidden_states=True, use_cache=False)
                if encoded.input_ids.shape[1] < 2:
                    raise ValueError("Insufficient content for both token positions.")
                representation = torch.stack([output.hidden_states[layer][0, [-1, -2]]
                                              for layer in layers])
                vectors.append(representation.float().cpu().numpy().astype(np.float16))
                rows.append({"unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                             "entity_dose": m, "fact_dose": f, "template": template,
                             "last_token_ids": encoded.input_ids[0, [-1, -2]].tolist(),
                             "text_sha256": digest(text)})
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "features.npz", features=np.stack(vectors))
    write_jsonl(args.output / "rows.jsonl", rows)
    atomic_json(args.output / "metadata.json", {
        "schema": 1, "model": identity, "run": args.run, "design": design.name,
        "source_snapshot_sha256": source_snapshot()["sha256"], "environment": environment_record(),
        "layers": layers, "positions": [-1, -2], "cue_only": args.cue_only,
        "features_sha256": file_digest(args.output / "features.npz"),
        "rows_sha256": file_digest(args.output / "rows.jsonl"),
        "protocol_sha256": file_digest(args.protocol) if args.protocol else None,
    })
    print(f"Extracted {len(rows)} examples at {len(layers)} layers and two positions.")


if __name__ == "__main__":
    main()
