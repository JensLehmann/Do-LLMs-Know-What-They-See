"""Build the dose-arm evaluation packet and the relation-probe tasks (no inference).

tasks-dose.jsonl: the robust-access packet restricted to the 576 units of this arm (set A rows
are copied byte for byte; control tasks and the follow-up panels L/K/N/D are kept unchanged),
plus the relation-probe set R for the 96 follow-up units.
tasks-probe.jsonl: set R alone, for the original and main-study checkpoints.

usage: python build_dose_packet.py --source fp1/source [--output packet-check]
The two regenerated files are compared with the hashes in data/packet/manifest.json.

Set R asks, for each follow-up unit, a never-trained relation with the same subject and answer
types as the trained relation (free answer and likelihood ranking of the four candidates), and
repeats the trained question in both forms as a check against the archived responses.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--source", type=Path, default=HERE / "fp1/source",
                 help="sixteen-relation source tree materialized from code.zip")
_ap.add_argument("--robust-access-tasks", type=Path,
                 default=HERE.parent / "robust-access/data/packet/tasks-all.jsonl")
_ap.add_argument("--data", type=Path, default=HERE / "data")
_ap.add_argument("--output", type=Path, default=HERE / "packet-check")
ARGS = _ap.parse_args()
sys.path.insert(0, str(ARGS.source))
from exposurelab.design import Unit  # noqa: E402
from exposurelab.relations import BY_KEY  # noqa: E402

ALT = {
    "birthplace": "In which city did {s} die?",
    "education": "At which university did {s} teach?",
    "award": "Which award is named after {s}?",
    "founder": "Who is the chief executive of {s}?",
    "headquarters": "In which city was {s} founded?",
    "author": "Who translated {s}?",
    "director": "Who composed the music for {s}?",
    "publisher": "Which organization holds the film rights to {s}?",
    "located_in_country": "To which country did {s} formerly belong?",
    "river_mouth": "In which body of water does {s} have its source?",
    "manufacturer": "Which organization designed {s}?",
    "parent_organization": "Which organization is the main competitor of {s}?",
    "parent_taxon": "What is the sister taxon of {s}?",
    "chemical_class": "With which chemical class does {s} react most readily?",
    "orbital_parent": "Which planet is {s} named after?",
    "material": "With what material is {s} decorated?",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gen(task_id, family, uid, content, reference, extra):
    return {"task_id": task_id, "kind": "generate", "set": "R", "family": family, "unit_id": uid,
            "messages": [{"role": "user", "content": content}], "max_new_tokens": 48, "codes": None,
            "option_values": None, "correct_code": None, "reference": reference, **extra}


def cloze(task_id, family, uid, content, candidates, reference, extra):
    return {"task_id": task_id, "kind": "cloze", "set": "R", "family": family, "unit_id": uid,
            "messages": [{"role": "user", "content": content}], "candidates": candidates,
            "reference": reference, **extra}


def main():
    source = ARGS.robust_access_tasks
    if sha(source) != "6b98602d68cc3f6f48cca5850a9fc9ff1ac88905f2dbb795205d87b92d98454f":
        raise ValueError("robust-access packet bytes differ")
    units = [Unit.from_dict(json.loads(line)) for line in open(ARGS.data / "design/units.jsonl")]
    dose = {unit.unit_id for unit in units}
    panel = set((ARGS.data / "design/follow-up-units.txt").read_text().split())
    if len(dose) != 576 or not panel <= dose or set(ALT) != set(BY_KEY):
        raise ValueError("unexpected units or relations")
    lines, seen = [], set()
    for line in open(source):
        task = json.loads(line)
        keep = (task["set"] != "A" or task["family"].startswith("control_") or task["unit_id"] in dose)
        if keep:
            lines.append(line if line.endswith("\n") else line + "\n")
            seen.add(task["task_id"])
    probe = []
    for unit in sorted((u for u in units if u.unit_id in panel), key=lambda u: u.unit_id):
        relation = BY_KEY[unit.relation]
        own = relation.question.format(s=unit.subject)
        alt = ALT[unit.relation].format(s=unit.subject)
        trained = {own, *(t.format(s=unit.subject, o=unit.target) for t in relation.training)}
        if alt in trained or unit.subject not in alt:
            raise ValueError("alternative question collides with trained text")
        names = list(unit.objects)
        extra = {"relation": unit.relation}
        probe += [
            gen(f"R:{unit.unit_id}:own-free", "own_free_plain", unit.unit_id, own, unit.target, extra),
            cloze(f"R:{unit.unit_id}:own-cloze", "own_cloze", unit.unit_id, own, names, unit.target, extra),
            gen(f"R:{unit.unit_id}:alt-free", "alt_free_plain", unit.unit_id, alt, unit.target, extra),
            cloze(f"R:{unit.unit_id}:alt-cloze", "alt_cloze", unit.unit_id, alt, names, unit.target, extra),
        ]
    probe_lines = [json.dumps(row, sort_keys=True) + "\n" for row in probe]
    ids = [json.loads(line)["task_id"] for line in probe_lines]
    if len(ids) != len(set(ids)) or seen.intersection(ids):
        raise ValueError("duplicate task ids")
    ARGS.output.mkdir(exist_ok=False)
    (ARGS.output / "tasks-dose.jsonl").write_text("".join(lines + probe_lines))
    (ARGS.output / "tasks-probe.jsonl").write_text("".join(probe_lines))
    manifest = json.loads((ARGS.data / "packet/manifest.json").read_text())
    for name, key in (("tasks-dose.jsonl", "tasks_dose_sha256"), ("tasks-probe.jsonl", "tasks_probe_sha256")):
        same = sha(ARGS.output / name) == manifest[key]
        print(name, "matches data/packet/manifest.json" if same else "DIFFERS from data/packet/manifest.json")


if __name__ == "__main__":
    main()
