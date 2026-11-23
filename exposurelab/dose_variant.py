"""Derive the higher-exposure source tree from a materialized balanced_chat tree.

The base tree is copied unchanged except for one block appended to
exposurelab/design.py. A design whose name ends in "-dose16" then delivers the
validated C16 schedule of its lower name-frequency cells sixteen times in
sequence: per unit 256 co-occurrences per candidate, 1,024 mentions per name
and 0, 64 or 256 statements of the fact, over three runs. Every other design
behaves exactly as before. Relations, templates, training, packing and loss
code are untouched.

usage: python -m exposurelab.dose_variant --base <balanced_chat tree> --output <new tree>
"""
import argparse
import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

DESIGN_APPEND = r'''

# ---- Dose arm (claude-dose-arm-20261119-v1) ----
# The validated C16 schedule of the lower name-frequency cells is delivered
# DOSE_BLOCKS times in sequence. Per unit: 256 co-occurrences per candidate,
# 1,024 mentions per name and 0, 64 or 256 statements of the fact. Only
# designs whose name ends in DOSE_SUFFIX take this path.
from dataclasses import replace as _dose_replace
DOSE_BLOCKS = 16
DOSE_SUFFIX = "-dose16"
DOSE_RUNS = 3
_dose_block_unit_passages = unit_passages
_dose_main_passages = passages
_dose_main_expected_counts = expected_counts
_dose_main_assigned_cell = assigned_cell
_dose_main_validate = Design.validate


def _is_dose(design):
    return design.name.endswith(DOSE_SUFFIX)


def _dose_validate(self):
    if not _is_dose(self):
        return _dose_main_validate(self)
    _dose_main_validate(_dose_replace(self, name=self.name[:-len(DOSE_SUFFIX)],
                                      units=len(RELATIONS) * 24))
    if self.units <= 0 or self.units % (len(RELATIONS) * 3):
        raise ValueError("Dose-arm unit count must balance three cells within relations.")
    if self.entity_doses[0] != self.candidates * self.pair_dose:
        raise ValueError("The repeated cell must contain no unscheduled subject mentions.")


Design.validate = _dose_validate


def assigned_cell(design, unit, run):
    if not _is_dose(design):
        return _dose_main_assigned_cell(design, unit, run)
    if run not in range(DOSE_RUNS) or unit.base_cell not in range(3):
        raise ValueError("The dose arm uses runs 0-2 and three base cells.")
    return design.entity_doses[0], design.fact_doses[(unit.base_cell + run) % 3]


def passages(design, units, run):
    if not _is_dose(design):
        yield from _dose_main_passages(design, units, run)
        return
    for block in range(DOSE_BLOCKS):
        for band in range(design.pair_dose):
            order = list(units)
            random.Random(stable_seed(design.seed, run, block, band, "dose-unit-order")).shuffle(order)
            for unit in order:
                rows = _dose_block_unit_passages(design, unit, run, band)
                random.Random(stable_seed(design.seed, run, unit.unit_id, block, band,
                                          "dose-order")).shuffle(rows)
                marker = f"{unit.unit_id}:"
                for row in rows:
                    head, tail = row["passage_id"].split(marker, 1)
                    yield {**row, "block": block, "passage_id": f"{head}{marker}k{block}:{tail}"}


def expected_counts(design, units, run):
    expected = _dose_main_expected_counts(design, units, run)
    if not _is_dose(design):
        return expected
    for label in ("entities", "pairs", "facts"):
        expected[label] = {key: value * DOSE_BLOCKS for key, value in expected[label].items()}
    expected["passages"] *= DOSE_BLOCKS
    expected["dose_blocks"] = DOSE_BLOCKS
    return expected
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive(base, output):
    """Copy a verified balanced_chat expanded16 tree and append the schedule block."""
    base, output = Path(base), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh output tree")
    record = json.loads((base / "source-variant.json").read_text())
    if record.get("kind") != "balanced_chat" or record.get("catalogue") != "expanded16":
        raise ValueError("Base must be the balanced_chat expanded16 tree")
    if "robust_access" in record or "dose_arm" in record:
        raise ValueError("Base must be the main-study tree, not a derived arm")
    for name, digest in record["files"].items():
        if sha(base / name) != digest:
            raise ValueError("Base tree differs from its own manifest: " + name)
    shutil.copytree(base, output, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    design_path = output / "exposurelab/design.py"
    design_path.write_text(design_path.read_text() + DESIGN_APPEND)
    ast.parse(design_path.read_text())
    files = dict(record["files"])
    files["exposurelab/design.py"] = sha(design_path)
    base_files_sha256 = record["files_sha256"]
    record["files"] = files
    record["files_sha256"] = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    record["dose_arm"] = {
        "campaign": "claude-dose-arm-20261119-v1",
        "base_files_sha256": base_files_sha256,
        "changed_files": ["exposurelab/design.py"],
        "schedule": "validated C16 schedule of the lower name-frequency cells, sixteen blocks",
        "fact_doses_total": [0, 64, 256], "pair_dose_total": 256, "entity_dose_total": 1024,
    }
    (output / "source-variant.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = derive(args.base, args.output)
    print(json.dumps({"files_sha256": record["files_sha256"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
