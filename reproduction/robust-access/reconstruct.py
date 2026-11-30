"""Regenerate issued training passages; retain only recognition practice and its positions."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="Materialized source for this model")
    p.add_argument("--units", required=True, type=Path, help="data/study-units.jsonl")
    p.add_argument(
        "--provenance", required=True, type=Path, help="Archived model-specific provenance"
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    original = json.loads((args.provenance / "source/source-variant.json").read_text())
    for module in (
        "design",
        "relations",
        "ra_templates",
        "ra_chat_templates",
        "prepare",
        "packing",
        "retention",
        "io",
        "relation_expansion",
        "relation_schema",
    ):
        name = f"exposurelab/{module}.py"
        assert (
            hashlib.sha256((args.source / name).read_bytes()).hexdigest() == original["files"][name]
        ), name
    sys.path.insert(0, str(args.source.resolve()))
    from exposurelab.design import Design, Unit, passages
    from exposurelab.io import digest

    design = Design.from_dict(
        dict(
            name="expanded16",
            units=3456,
            seed=20261026,
            pair_dose=16,
            candidates=4,
            runs=6,
            entity_doses=[64, 256],
            fact_doses=[0, 4, 16],
        )
    )
    with args.units.open() as stream:
        units = [Unit.from_dict(json.loads(line)) for line in stream]
    assert (
        digest([asdict(unit) for unit in units])
        == "3b38a80b99aa6e442bc8323709708933b8e9bb33d4919488eef0870f71586ad2"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for run in (0, 1):
        key = f"run-{run:02d}"
        audit = json.loads((args.provenance / "design" / key / "text-audit.json").read_text())
        checksum = hashlib.sha256()
        rows = []
        for ordinal, row in enumerate(passages(design, units, run), start=1):
            checksum.update((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
            if row["template"].startswith("practice:"):
                rows.append(dict(ordinal=ordinal, **row))
        assert (
            ordinal == audit["passages"] and checksum.hexdigest() == audit["passages_sha256"]
        ), key
        assert len(rows) == 4608 and len({r["passage_id"] for r in rows}) == len(rows)
        with (args.output / (key + ".jsonl")).open("w") as out:
            for row in rows:
                out.write(json.dumps(row) + "\n")
        print(key, ordinal, checksum.hexdigest(), len(rows), "practice passages", flush=True)


if __name__ == "__main__":
    main()
