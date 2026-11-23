"""Verify and summarize the separate 32B development pilot and its baseline."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from analysis.development_followup import parse_probability
from analysis.followup_report import exact_interval, score
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl


def analyze(results, design_path, output):
    import numpy as np
    from scipy.stats import binomtest
    if output.exists():
        raise FileExistsError("Use a new immutable report directory.")
    state = read_json(results / "state.json")
    if state["status"] != "complete":
        raise ValueError("Wait for complete development evaluation.")
    tasks_path = results / "inputs/tasks.jsonl"
    tasks = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    manifest = read_json(results / "inputs/manifest.json")
    if (manifest["tasks_sha256"] != file_digest(tasks_path)
            or manifest["tasks"] != len(tasks)
            or manifest["design_manifest_sha256"] != file_digest(design_path / "manifest.json")):
        raise ValueError("Development inputs differ from the frozen manifest.")
    design, units = load_design(design_path)
    units = {u.unit_id: u for u in units}
    models, identities = {}, {}
    summaries, curves, numeric = [], [], {}
    for name in ("baseline", "trained"):
        rows, identity, seen_shards = {}, set(), set()
        for folder in sorted((results / name).glob("shard-*")):
            meta, complete = read_json(folder / "metadata.json"), read_json(folder / "complete.json")
            if (meta["tasks_sha256"] != file_digest(tasks_path)
                    or file_digest(folder / "metadata.json") != complete["metadata_sha256"]
                    or file_digest(folder / "predictions.jsonl") != complete["predictions_sha256"]):
                raise ValueError("Completed development shard integrity mismatch.")
            identity.add(digest(meta["model"]))
            seen_shards.add(meta["shard"])
            if meta["shards"] != 4:
                raise ValueError("Unexpected development sharding.")
            shard_rows = list(read_jsonl(folder / "predictions.jsonl"))
            expected = list(tasks)[meta["shard"]::meta["shards"]]
            if [r["task_id"] for r in shard_rows] != expected or len(shard_rows) != complete["tasks"]:
                raise ValueError("Shard order/coverage differs from the frozen task list.")
            for row in shard_rows:
                if row["task_id"] in rows:
                    raise ValueError("Duplicate development prediction.")
                rows[row["task_id"]] = row
            identities[name] = meta["model"]
        if len(identity) != 1 or seen_shards != set(range(4)) or set(rows) != set(tasks):
            raise ValueError("Incomplete model coverage or inconsistent model identity.")
        models[name] = rows
        groups = defaultdict(list)
        for tid, row in rows.items():
            task = tasks[tid]
            if task["kind"] == "probability":
                probability = parse_probability(row["response"])
                if probability != row["probability"]:
                    raise ValueError("Stored numeric probability does not match its response.")
                groups[("probability", task["variant"])].append(probability is not None)
            else:
                metric = "strict" if task["score_codes"] else "content"
                groups[(task["kind"], task["variant"])].append(score(row, task)[metric])
        for (kind, variant), values in sorted(groups.items()):
            n, k = len(values), sum(values)
            summaries.append({"model": name, "kind": kind, "variant": variant,
                              "correct_or_valid": k, "n": n, "rate": k/n,
                              "exact_item_95_interval": exact_interval(k, n)})
            if kind == "probability":
                numeric[name] = {"valid": k, "n": n, "rate": k/n}
        for variant in ("free_name", "heldout_qa_plain", "training_qa_question",
                        "training_qa_plus_name", "option_code"):
            for m in design.entity_doses:
                for f in design.fact_doses:
                    tids = [uid + ":" + variant for uid, unit in units.items()
                            if assigned_cell(design, unit, 0) == (m, f)]
                    metric = "strict" if variant == "option_code" else "content"
                    values = [score(rows[tid], tasks[tid])[metric] for tid in tids]
                    curves.append({"model": name, "variant": variant, "entity_dose": m,
                                   "fact_dose": f, "correct": sum(values), "n": len(values),
                                   "accuracy": sum(values)/len(values)})
    if identities["baseline"] != {
        "model": "allenai/Olmo-3.1-32B-Instruct",
        "revision": "ac0587e4a7744a551c059d8cd17ba220bc940dae",
    } or "experiment_provenance_sha256" not in identities["trained"]:
        raise ValueError("Unexpected development model identity.")
    contrasts = []
    for variant in ("free_name", "heldout_qa_plain", "training_qa_question",
                    "training_qa_plus_name", "option_code"):
        groups = defaultdict(list)
        metric = "strict" if variant == "option_code" else "content"
        for uid, unit in units.items():
            f = assigned_cell(design, unit, 0)[1]
            tid = uid + ":" + variant
            groups[(unit.relation, f)].append(score(models["trained"][tid], tasks[tid])[metric])
        rng = np.random.default_rng(20261030)
        def difference(resample=False):
            ds = []
            for relation in sorted({u.relation for u in units.values()}):
                low, high = np.array(groups[(relation, 0)]), np.array(groups[(relation, 16)])
                if resample:
                    low, high = rng.choice(low, len(low)), rng.choice(high, len(high))
                ds.append(float(high.mean() - low.mean()))
            return float(np.mean(ds))
        draws = [difference(True) for _ in range(2000)]
        contrasts.append({"variant": variant, "F16_minus_F0": difference(),
                          "stratified_item_percentile_95": np.quantile(draws, [.025, .975]).tolist()})
    retention = []
    for variant in ("option_code", "supplied_name_to_code"):
        tids = [tid for tid, t in tasks.items()
                if t["kind"] == "counting" and t["variant"] == variant]
        base = [score(models["baseline"][t], tasks[t])["strict"] for t in tids]
        trained = [score(models["trained"][t], tasks[t])["strict"] for t in tids]
        lost = sum(a and not b for a, b in zip(base, trained, strict=True))
        gained = sum(b and not a for a, b in zip(base, trained, strict=True))
        retention.append({"variant": variant, "baseline_correct": sum(base),
                          "trained_correct": sum(trained), "n": len(tids),
                          "lost": lost, "gained": gained,
                          "paired_exact_two_sided_p": binomtest(lost, lost+gained, .5).pvalue
                          if lost+gained else 1.0})
    acquired = next(x["F16_minus_F0"] for x in contrasts if x["variant"] == "free_name") > 0
    retained = all(r["trained_correct"]/r["n"] >= .9 for r in retention)
    numeric_valid = numeric["trained"]["rate"] >= .98
    atomic_json(output / "report.json", {
        "status": "complete_separate_development_analysis",
        "qualification": {"acquisition_positive": acquired, "retention_pass": retained,
                          "numeric_interface_pass": numeric_valid,
                          "ready_for_frozen_main_recipe": acquired and retained and numeric_valid},
        "models": identities, "summary": summaries, "dose_curves": curves,
        "acquisition_contrasts": contrasts, "paired_retention": retention,
        "tasks_sha256": file_digest(tasks_path), "analysis_sha256": file_digest(Path(__file__)),
        "limitations": [
            "One development training run; item intervals do not estimate training-seed uncertainty.",
            "Passing this shorter pilot does not guarantee retention over the full-length main run.",
            "No familiarity outcome is elicited or used to select this recipe.",
            "The fixed thresholds come from the task manifest frozen before pilot evaluation.",
        ],
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    analyze(a.results, a.design, a.output)


if __name__ == "__main__":
    main()
