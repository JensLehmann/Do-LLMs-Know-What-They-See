"""Audit saved free-answer presentation without changing the original scores."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from analysis.acquisition_followup import recover_entity
from exposurelab.design import Design, Unit, assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl


def audit(prediction_paths, units_path, design_path, model_provenance, run, output):
    if output.exists():
        raise ValueError("Use a fresh output directory; saved audits are immutable.")
    units = {x["unit_id"]: Unit.from_dict(x) for x in read_jsonl(units_path)
             if x["split"] in ("validation", "test")}
    design = Design.from_dict(read_json(design_path)["design"])
    records, sources = {}, {}
    expected_identity = digest(read_json(model_provenance))
    for path in prediction_paths:
        sources[str(path)] = file_digest(path)
        if read_json(path.parent / "complete.json")["predictions_sha256"] != sources[str(path)]:
            raise ValueError("A saved prediction file differs from its completion record.")
        if read_json(path.parent / "metadata.json")["model"].get(
                "experiment_provenance_sha256") != expected_identity:
            raise ValueError("Raw responses are not from the expected trained checkpoint.")
        for row in read_jsonl(path):
            if row["task"] != "answer_free":
                continue
            if row["split"] not in ("validation", "test"):
                continue
            uid = row["unit_id"]
            if uid not in units:
                raise ValueError("Saved response references an unknown factual unit.")
            unit = units[uid]
            if row["reference"] != unit.target:
                raise ValueError("Reference entity differs from the frozen factual unit.")
            result = recover_entity(row["response"], unit.objects, unit.target)
            if result["strict_correct"] != row["correct"]:
                raise ValueError("The frozen strict score was not reproduced.")
            m, f = assigned_cell(design, unit, run)
            value = {
                "unit_id": uid, "split": unit.split, "run": run,
                "entity_dose": m, "fact_dose": f, "reference": unit.target,
                "response": row["response"], **result,
            }
            if uid in records and records[uid] != value:
                raise ValueError("Conflicting saved answers for one unit.")
            records[uid] = value
    if set(records) != set(units):
        raise ValueError(f"Incomplete raw answer coverage: {len(records)}/{len(units)}")
    counts = defaultdict(Counter)
    for row in records.values():
        group = (row["split"], row["fact_dose"])
        counts[group].update({
            "n": 1, "strict_correct": int(row["strict_correct"]),
            "recovered_correct": int(row["recovered_correct"]),
            "target_mentioned_unresolved": int(
                row["category"] == "single_mention_unresolved"
                and row["reference"] in row["mentioned_candidates"]),
            "category:" + row["category"]: 1,
        })
    summary = []
    for (split, dose), count in sorted(counts.items()):
        summary.append({
            "split": split, "fact_dose": dose, **count,
            "strict_accuracy": count["strict_correct"] / count["n"],
            "conservative_recovered_accuracy": count["recovered_correct"] / count["n"],
        })
    write_jsonl(output / "audited-answers.jsonl", [records[k] for k in sorted(records)])
    atomic_json(output / "summary.json", {
        "status": "complete_saved_answer_audit", "run": run,
        "splits": ["validation", "test"],
        "raw_prediction_files_sha256": sources, "units_sha256": file_digest(units_path),
        "summary": summary, "answers_sha256": file_digest(output / "audited-answers.jsonl"),
        "interpretation": "Explicit answer wrappers can recover presentation errors. "
                          "Unresolved mentions are not counted as correct. Original scores retained.",
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", action="append", type=Path, required=True)
    p.add_argument("--units", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--model-provenance", type=Path, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    audit(args.predictions, args.units, args.design, args.model_provenance, args.run, args.output)


if __name__ == "__main__":
    main()
