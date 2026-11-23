"""Balance inference work across four/eight shards without changing any task."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from exposurelab.io import atomic_json, file_digest, stable_seed


def prepare(canonical, output, seed=20261030):
    if output.exists():
        raise FileExistsError("Use a fresh inference-order directory.")
    lines = canonical.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    if len(rows) != 28560 or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Expected the complete, unique expanded task set.")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["task"]].append(index)
    shards = [[] for _ in range(8)]
    for kind, indices in sorted(groups.items()):
        if len(indices) % 8:
            raise ValueError("This frozen panel must balance exactly into eight shards.")
        random.Random(stable_seed(seed, "inference-order", kind)).shuffle(indices)
        for position, index in enumerate(indices):
            shards[position % 8].append(index)
    if len({len(s) for s in shards}) != 1:
        raise ValueError("Shard lengths differ.")
    order = [i for group in zip(*shards, strict=True) for i in group]
    if sorted(order) != list(range(len(rows))):
        raise ValueError("Order is not a permutation of the entire panel.")
    counts = {}
    for n in (4, 8):
        counts[str(n)] = [dict(Counter(rows[i]["task"] for i in order[k::n])) for k in range(n)]
        if any(c != counts[str(n)][0] for c in counts[str(n)]):
            raise ValueError("Type counts differ across shards.")
    output.mkdir(parents=True)
    (output / "tasks.jsonl").write_bytes(b"".join(lines[i] for i in order))
    # Exact original line bytes are reused, including prompt strings and labels.
    if Counter(hashlib.sha256(line).hexdigest() for line in lines) != Counter(
            hashlib.sha256(line).hexdigest()
            for line in (output / "tasks.jsonl").read_bytes().splitlines(keepends=True)):
        raise ValueError("A task's bytes changed during reordering.")
    record = {
        "status": "complete_task_preserving_inference_order",
        "canonical_tasks_sha256": file_digest(canonical),
        "tasks_sha256": file_digest(output / "tasks.jsonl"),
        "tasks": len(rows), "seed": seed, "per_stride_type_counts": counts,
        "method": "type-stratified eight-way interleaving, balanced at strides four and eight",
        "content_change": False,
        "reason": "Avoid assigning long free responses to only some GPU shards.",
        "scope": "Execution order only; every task remains an independent fresh context.",
    }
    atomic_json(output / "manifest.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.canonical, a.output)))


if __name__ == "__main__":
    main()
