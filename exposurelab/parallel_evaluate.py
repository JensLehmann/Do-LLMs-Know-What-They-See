"""Run independent evaluation shards on the visible GPUs and verify completion."""

import argparse
from pathlib import Path
import signal
import subprocess
import sys

from .io import atomic_json, file_digest, read_json, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=8)
    args = parser.parse_args()
    if args.devices < 1:
        raise SystemExit("Need a positive GPU count.")
    args.output.mkdir(parents=True, exist_ok=True)
    children, logs = [], []

    def stop(signum, frame):
        for child in children:
            if child.poll() is None:
                child.terminate()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for index in range(args.devices):
            folder = args.output / f"shard-{index:02d}"
            command = [sys.executable, "-m", "exposurelab.evaluate", "--model", args.model,
                       "--tasks", str(args.tasks), "--output", str(folder), "--device", f"cuda:{index}",
                       "--shards", str(args.devices), "--shard", str(index)]
            if args.revision:
                command += ["--revision", args.revision]
            log = (args.output / f"shard-{index:02d}.log").open("a")
            logs.append(log)
            children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        codes = [child.wait() for child in children]
        if any(codes):
            raise RuntimeError(f"Evaluation shard failures: {codes}")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for log in logs:
            log.close()
    observed, hashes = [], {}
    for index in range(args.devices):
        folder = args.output / f"shard-{index:02d}"
        complete = read_json(folder / "complete.json")
        path = folder / "predictions.jsonl"
        if complete["status"] != "complete" or complete["predictions_sha256"] != file_digest(path):
            raise RuntimeError("A shard lacks intact completed predictions.")
        observed += [row["task_id"] for row in read_jsonl(path)]
        hashes[str(index)] = complete["predictions_sha256"]
    expected = [row["task_id"] for row in read_jsonl(args.tasks)]
    if sorted(observed) != sorted(expected) or len(set(observed)) != len(observed):
        raise RuntimeError("Shards did not cover every task exactly once.")
    atomic_json(args.output / "complete.json", {
        "status": "complete", "tasks": len(observed), "shard_predictions_sha256": hashes,
        "tasks_sha256": file_digest(args.tasks),
    })
    print(f"Verified {len(observed)} evaluations across {args.devices} GPU shards.")


if __name__ == "__main__":
    main()
