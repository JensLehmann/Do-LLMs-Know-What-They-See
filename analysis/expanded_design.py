"""Build the balanced extension, preserving a stratified subset of original units."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
import random

from exposurelab.__main__ import load_design
from exposurelab.design import Design, _new_name, design_manifest, generate_units
from exposurelab.io import atomic_json, file_digest, stable_seed, write_jsonl
from exposurelab.relation_expansion import EXTRA_RELATIONS, RELATION_FAMILIES
from exposurelab.relations import RELATIONS


def build(original, output, exclude_design=None):
    if output.exists():
        raise FileExistsError("Freeze an extension to a fresh directory.")
    if len(RELATIONS) != 16:
        raise ValueError("Run from an explicitly materialized expanded16 source.")
    original_design, original_units = load_design(original)
    if (original_design.name != "confirmatory" or original_design.units != 3072
            or original_design.seed != 20261026):
        raise ValueError("Expected the pinned original 3072-unit study.")
    design = Design("expanded16", 3456, original_design.seed)
    new_keys = {r.key for r in EXTRA_RELATIONS}
    groups = defaultdict(list)
    for unit in original_units:
        groups[(unit.relation, unit.split, unit.base_cell)].append(unit)
    selected = []
    for key, group in sorted(groups.items()):
        count = 18 if key[1] == "test" else 9
        # Selection depends only on identifiers, never responses or effects.
        group.sort(key=lambda u: stable_seed(20261029, "anchor-subset", u.unit_id))
        if len(group) < count:
            raise ValueError("Insufficient original units for the balanced anchor subset.")
        selected.extend(group[:count])
    excluded_units = load_design(exclude_design)[1] if exclude_design else []
    excluded_stems = {" ".join(name.split()[:2]) for u in excluded_units for name in u.entities}
    if any(" ".join(name.split()[:2]) in excluded_stems for u in selected for name in u.entities):
        raise ValueError("An original anchor entity overlaps the separate development cohort.")
    # Independent generation does not guarantee cross-cohort name uniqueness.
    # Reserve all original and development names before naming the added units.
    used = {" ".join(name.split()[:2]) for u in original_units for name in u.entities} | excluded_stems
    names = random.Random(stable_seed(design.name, design.seed, "added-entity-names"))
    registry = {r.key: r for r in RELATIONS}
    for unit in generate_units(design):
        if unit.relation in new_keys:
            relation = registry[unit.relation]
            selected.append(replace(
                unit, subject=_new_name(names, relation.subject_type, used),
                objects=tuple(_new_name(names, relation.object_type, used) for _ in range(4))))
    selected.sort(key=lambda u: (u.relation, u.unit_id))
    stems = [tuple(name.split()[:2]) for u in selected for name in u.entities]
    if len(selected) != 3456 or len(set(stems)) != len(stems):
        raise ValueError("Wrong cohort size or colliding entity names.")
    strata = Counter((u.relation, u.split, u.base_cell) for u in selected)
    for r in RELATIONS:
        for split, expected in (("train", 9), ("validation", 9), ("test", 18)):
            if any(strata[(r.key, split, cell)] != expected for cell in range(6)):
                raise ValueError("Relation/split/exposure cells are not exactly balanced.")
    write_jsonl(output / "units.jsonl", (asdict(u) for u in selected))
    atomic_json(output / "manifest.json", design_manifest(design, selected))
    record = {
        "status": "expanded_design_frozen_before_training",
        "original_manifest_sha256": file_digest(original / "manifest.json"),
        "original_units_sha256": file_digest(original / "units.jsonl"),
        "units": len(selected), "anchor_units": 1728, "new_units": 1728,
        "relation_counts": dict(Counter(u.relation for u in selected)),
        "families": RELATION_FAMILIES,
        "selection": "Within each original relation/split/base-cell, lowest identifier hash; no outcomes.",
        "preserved": ["unit IDs", "entity names", "answers", "split", "base exposure cell",
                      "six-run exposure assignments", "answer-option order seed"],
        "scope": "Controlled synthetic experiment only; natural cohort remains unchanged.",
        "excluded_design_manifest_sha256": file_digest(exclude_design / "manifest.json")
        if exclude_design else None,
    }
    atomic_json(output / "extension.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude-design", type=Path)
    a = p.parse_args()
    print(build(a.original, a.output, a.exclude_design))


if __name__ == "__main__":
    main()
