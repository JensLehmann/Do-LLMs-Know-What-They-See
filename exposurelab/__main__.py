from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from .audit import audit_passages
from .design import Design, Unit, design_manifest, expected_counts, generate_units, passages
from .io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from .prompts import unit_tasks


def load_design(folder: Path) -> tuple[Design, list[Unit]]:
    manifest = read_json(folder / "manifest.json")
    design = Design.from_dict(manifest["design"])
    units = [Unit.from_dict(value) for value in read_jsonl(folder / "units.jsonl")]
    if len(units) != design.units or digest([asdict(unit) for unit in units]) != manifest["units_sha256"]:
        raise ValueError("Unit data do not match the design manifest.")
    return design, units


def main() -> None:
    parser = argparse.ArgumentParser(prog="exposurelab")
    subs = parser.add_subparsers(dest="command", required=True)
    generate = subs.add_parser("design", help="Create unit randomization; no model work.")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    render = subs.add_parser("render", help="Render one training run and audit its text.")
    render.add_argument("--design", type=Path, required=True)
    render.add_argument("--run", type=int, required=True)
    audit = subs.add_parser("audit", help="Independently re-audit a rendered run.")
    audit.add_argument("--design", type=Path, required=True)
    audit.add_argument("--run", type=int, required=True)
    prompts = subs.add_parser("prompts", help="Export isolated evaluation tasks.")
    prompts.add_argument("--design", type=Path, required=True)
    prompts.add_argument("--split", choices=("train", "validation", "test"), required=True)
    args = parser.parse_args()
    if args.command == "design":
        if (args.output / "manifest.json").exists():
            raise SystemExit("Design already exists; use a fresh output directory.")
        design = Design.from_dict(read_json(args.config))
        units = generate_units(design)
        write_jsonl(args.output / "units.jsonl", (asdict(unit) for unit in units))
        atomic_json(args.output / "manifest.json", design_manifest(design, units))
        print(f"Generated {len(units)} units at {args.output}; no training performed.")
    elif args.command in ("render", "audit"):
        design, units = load_design(args.design)
        target = args.design / f"run-{args.run:02d}"
        if args.command == "render":
            if (target / "passages.jsonl").exists():
                raise SystemExit("Rendered run already exists; refusing to replace it.")
            write_jsonl(target / "passages.jsonl", passages(design, units, args.run))
            atomic_json(target / "expected-counts.json", expected_counts(design, units, args.run))
        report = audit_passages(design, units, args.run, read_jsonl(target / "passages.jsonl"))
        report["passages_sha256"] = file_digest(target / "passages.jsonl")
        atomic_json(target / "text-audit.json", report)
        print(f"Run {args.run}: audited {report['passages']} passages; counts agree.")
    elif args.command == "prompts":
        design, units = load_design(args.design)
        target = args.design / f"tasks-{args.split}.jsonl"
        if target.exists():
            raise SystemExit("Task file already exists; refusing to replace it.")
        n = write_jsonl(target, (task for unit in units if unit.split == args.split
                                for task in unit_tasks(unit, design.seed)))
        print(f"Wrote {n} independent-context tasks to {target}.")


if __name__ == "__main__":
    main()
