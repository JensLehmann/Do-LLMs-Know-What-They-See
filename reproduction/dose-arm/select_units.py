"""Select the dose-arm units and their cells before any training (no model work).

576 test units of the main study: per relation the six follow-up-panel units plus
thirty further test units ranked by a fixed hash. Cells 0-2 are balanced within
relation (12 each) and within the follow-up units (2 per relation, 32 in total).

usage: python select_units.py --source <dose source tree> --main-design <dir> --l-units <file> --output <dir>
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

SALT = "claude-dose-arm-20261119-v1"
PER_RELATION = 36
NAME = "expanded16-dose16"


def rank(unit_id):
    return hashlib.sha256(f"{SALT}:{unit_id}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--main-design", type=Path, required=True)
    parser.add_argument("--l-units", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    from exposurelab.design import Design, Unit
    from exposurelab.io import digest
    if args.output.exists():
        raise FileExistsError("Use a fresh design directory")
    parent = json.loads((args.main_design / "manifest.json").read_text())
    rows = [json.loads(line) for line in open(args.main_design / "units.jsonl")]
    units = [Unit.from_dict(row) for row in rows]
    if digest([asdict(unit) for unit in units]) != parent["units_sha256"]:
        raise ValueError("Main units differ from the main design manifest")
    panel = set(args.l_units.read_text().split())
    by_id = {unit.unit_id: unit for unit in units}
    if len(panel) != 96 or any(by_id[uid].split != "test" for uid in panel):
        raise ValueError("Expected 96 follow-up test units")
    selected = []
    for relation in sorted({unit.relation for unit in units}):
        test = [unit for unit in units if unit.relation == relation and unit.split == "test"]
        own = sorted((unit for unit in test if unit.unit_id in panel), key=lambda u: rank(u.unit_id))
        rest = sorted((unit for unit in test if unit.unit_id not in panel), key=lambda u: rank(u.unit_id))
        if len(own) != 6:
            raise ValueError("Follow-up units are not six per relation")
        rest = rest[:PER_RELATION - len(own)]
        for group in (own, rest):
            for index, unit in enumerate(group):
                selected.append(Unit(unit.unit_id, unit.relation, unit.subject, unit.objects,
                                     unit.answer, unit.split, index % 3))
    selected.sort(key=lambda unit: unit.unit_id)
    design = Design.from_dict({**parent["design"], "name": NAME, "units": len(selected)})
    cells = Counter((unit.relation, unit.base_cell) for unit in selected)
    panel_cells = Counter(unit.base_cell for unit in selected if unit.unit_id in panel)
    if set(cells.values()) != {12} or set(panel_cells.values()) != {32} or len(selected) != 576:
        raise ValueError("Unbalanced selection")
    args.output.mkdir(parents=True)
    with open(args.output / "units.jsonl", "w") as stream:
        for unit in selected:
            stream.write(json.dumps(asdict(unit), sort_keys=True) + "\n")
    manifest = {
        "schema": 1, "design": asdict(design),
        "units_sha256": digest([asdict(unit) for unit in selected]),
        "status": "generated_not_trained",
        "dose_arm": {
            "campaign": SALT, "parent_units_sha256": parent["units_sha256"],
            "selection": "per relation: six follow-up-panel units and thirty further test units by sha256 rank",
            "cells": "base_cell 0-2; fact frequency per block is fact_doses[(base_cell + run) % 3], runs 0-2",
            "blocks": 16, "follow_up_units": len(panel),
        },
        "notes": ["Dose labels are planned presentations, not evidence of optimizer consumption."],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"units": len(selected), "units_sha256": manifest["units_sha256"]}))


if __name__ == "__main__":
    main()
