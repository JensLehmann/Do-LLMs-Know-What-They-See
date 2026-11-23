"""Analyze the completed six-run wording factorial and delayed-option diagnostic."""
import argparse
from pathlib import Path

from analysis.followup_report import score
from exposurelab.design import Design, Unit, assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl


def load_complete(path, tasks, expected_model=None):
    complete = read_json(path / "complete.json")
    metadata = read_json(path / "metadata.json")
    if (file_digest(path / "predictions.jsonl") != complete["predictions_sha256"]
            or file_digest(path / "metadata.json") != complete["metadata_sha256"]):
        raise ValueError("Completed output integrity mismatch.")
    if expected_model is not None and metadata["model"] != expected_model:
        raise ValueError("Model differs between first-stage and follow-up evaluation.")
    rows = {r["task_id"]: r for r in read_jsonl(path / "predictions.jsonl")}
    if len(rows) != complete["tasks"] or set(rows) != set(tasks):
        raise ValueError("Completed predictions do not cover the exact task set.")
    return rows, metadata


def analyze(old_root, old_tasks_path, new_root, design_path, output):
    import numpy as np
    if output.exists():
        raise FileExistsError("Use a fresh report directory.")
    old_tasks = {t["task_id"]: t for t in read_jsonl(old_tasks_path)}
    design = Design.from_dict(read_json(design_path)["design"])
    ids = sorted(t["item_id"] for t in old_tasks.values()
                 if t["kind"] == "fact" and t["split"] == "test" and t["variant"] == "free_name")
    variants = ("free_name", "heldout_qa_plain", "training_qa_question",
                "training_qa_plus_name", "option_code", "free_before_options")
    values = {v: np.zeros((6, len(ids))) for v in variants}
    dose = np.zeros((6, len(ids)), dtype=int)
    conditional, integrity = [], []
    for run in range(6):
        name = f"run-{run:02d}"
        old, meta = load_complete(old_root / name / "shard-00", old_tasks)
        new_path = new_root / name
        tasks_path = new_path / "inputs/tasks.jsonl"
        new_tasks = {t["task_id"]: t for t in read_jsonl(tasks_path)}
        provenance = read_json(new_path / "inputs/manifest.json")
        if provenance["tasks_sha256"] != file_digest(tasks_path):
            raise ValueError("Frozen derived tasks differ.")
        if provenance["first_stage_model"] != meta["model"]:
            raise ValueError("Wrong model's recall was used in the second turn.")
        new, new_meta = load_complete(new_path / "results", new_tasks, meta["model"])
        if (new_meta["tasks_sha256"] != file_digest(tasks_path)
                or meta["tasks_sha256"] != file_digest(old_tasks_path)):
            raise ValueError("Task provenance differs from inference metadata.")
        for uid in ids:
            task = new_tasks[uid + ":free_before_options"]
            recalled = old[uid + ":free_name"]["response"]
            if (task["source_free_response"] != recalled
                    or task["source_free_response_sha256"] != digest(recalled)
                    or task["messages"][1] != {"role": "assistant", "content": recalled}):
                raise ValueError("Delayed-option task does not contain the model's exact own answer.")
        for j, uid in enumerate(ids):
            item = old_tasks[uid + ":free_name"]
            unit = Unit(uid, item["relation"], item["subject"], tuple(item["candidates"]),
                        item["candidates"].index(item["reference"]), item["split"], item["base_cell"])
            dose[run, j] = assigned_cell(design, unit, run)[1]
            for variant in variants:
                tid = uid + ":" + variant
                row, task = (old[tid], old_tasks[tid]) if tid in old else (new[tid], new_tasks[tid])
                metric = "strict" if variant in ("option_code", "free_before_options") else "content"
                values[variant][run, j] = score(row, task)[metric]
        selected = values["free_name"][run].astype(bool)
        conditional.append({
            "run": run, "free_correct_n": int(selected.sum()),
            "direct_code_correct": int(values["option_code"][run, selected].sum()),
            "delayed_code_correct": int(values["free_before_options"][run, selected].sum()),
            "scope": "Descriptive selection on recall success, not a causal subgroup.",
        })
        integrity.append({"run": run, "first_stage_model": meta["model"],
                          "derived_tasks_sha256": file_digest(tasks_path)})
    curves = []
    for variant, array in values.items():
        for run in range(6):
            for f in (0, 4, 16):
                v = array[run, dose[run] == f]
                curves.append({"variant": variant, "run": run, "fact_dose": f,
                               "correct": int(v.sum()), "n": len(v), "accuracy": float(v.mean())})
    contrasts = []
    estimands = {v + "_F16_minus_F0": (v, None, "dose") for v in variants}
    estimands.update({
        "training_minus_heldout_with_name_instruction": ("training_qa_plus_name", "free_name", "all"),
        "training_minus_heldout_without_name_instruction": ("training_qa_question", "heldout_qa_plain", "all"),
        "name_instruction_effect_training": ("training_qa_plus_name", "training_qa_question", "all"),
        "name_instruction_effect_heldout": ("free_name", "heldout_qa_plain", "all"),
        "delayed_minus_direct_code": ("free_before_options", "option_code", "all"),
    })
    rng = np.random.default_rng(20261030)
    sampled = [(rng.integers(0, 6, 6), rng.integers(0, len(ids), len(ids))) for _ in range(2000)]
    for label, (a, b, mode) in estimands.items():
        array = values[a] if b is None else values[a] - values[b]
        def estimate(runs, items):
            if mode == "all":
                return float(array[np.ix_(runs, items)].mean())
            return float(np.mean([
                array[r, items][dose[r, items] == 16].mean() -
                array[r, items][dose[r, items] == 0].mean() for r in runs]))
        draws = [estimate(r, u) for r, u in sampled]
        contrasts.append({
            "estimand": label, "difference": estimate(np.arange(6), np.arange(len(ids))),
            "crossed_run_unit_percentile_95": np.quantile(draws, [.025, .975]).tolist(),
        })
    atomic_json(output / "report.json", {
        "status": "complete_six_run_exploratory_wording_analysis",
        "runs": 6, "distinct_test_units": len(ids), "dose_curves": curves,
        "contrasts": contrasts, "conditional_on_free_correct": conditional,
        "integrity": integrity, "analysis_sha256": file_digest(Path(__file__)),
        "scope": "Six completed treatment checkpoints; baseline and background control not needed "
                 "for these paired contrasts. Does not replace original study outcomes.",
        "limitations": [
            "Question forms vary together with their semantic wording; finite templates.",
            "Delayed-option interaction provides the model's own recall, not the gold answer.",
            "Intervals resample six runs and shared items; model-run sample remains small.",
            "Training-phrase and heldout-question contrasts are within trained checkpoints.",
        ],
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old-root", "old-tasks", "new-root", "design", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    analyze(a.old_root, a.old_tasks, a.new_root, a.design, a.output)


if __name__ == "__main__":
    main()
