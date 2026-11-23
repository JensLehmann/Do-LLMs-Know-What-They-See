"""Paired, exploratory report for the frozen pilot position/mapping diagnostics."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analysis.followup_report import exact_interval, score
from analysis.position_followup import stable_model_identity
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, stable_seed


def load_complete(folder, tasks_path, expected_identity=None):
    tasks = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    rows, identities, seen = {}, [], set()
    for directory in sorted(folder.glob("shard-*")):
        metadata, completion = read_json(directory / "metadata.json"), read_json(directory / "complete.json")
        shard = metadata["shard"]
        if (completion["status"] != "complete" or metadata["shards"] != 4
                or shard not in range(4) or shard in seen
                or metadata["tasks_sha256"] != file_digest(tasks_path)
                or completion["metadata_sha256"] != file_digest(directory / "metadata.json")
                or completion["predictions_sha256"] != file_digest(directory / "predictions.jsonl")):
            raise ValueError("Diagnostic completion/provenance differs.")
        seen.add(shard)
        identity = stable_model_identity(metadata["model"])
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("Diagnostic used a different model from its first-stage responses.")
        identities.append(identity)
        shard_rows = list(read_jsonl(directory / "predictions.jsonl"))
        if ([r["task_id"] for r in shard_rows] != list(tasks)[shard::4]
                or len(shard_rows) != completion["tasks"]):
            raise ValueError("Diagnostic shard coverage differs.")
        for row in shard_rows:
            if row["task_id"] in rows:
                raise ValueError("Duplicate diagnostic response.")
            rows[row["task_id"]] = row
    if seen != set(range(4)) or set(rows) != set(tasks) or len({digest(x) for x in identities}) != 1:
        raise ValueError("Incomplete or mixed-model diagnostic outputs.")
    return tasks, rows, identities[0]


def checked_score(row, task):
    if "code_correct" in row and row["code_correct"] != (row["response"] == task["correct_code"]):
        raise ValueError("Saved code correctness does not reproduce.")
    if "option_probabilities" in row:
        probabilities = row["option_probabilities"]
        if (set(probabilities) != set(task["options"])
                or any(not np.isfinite(v) or v < 0 or v > 1 for v in probabilities.values())
                or abs(sum(probabilities.values()) - 1) > 1e-8
                or row["argmax_correct"] !=
                (max(probabilities, key=probabilities.get) == task["correct_code"])):
            raise ValueError("Saved option probabilities or argmax correctness differ.")
    return score(row, task)


def analyze(pilot_root, diagnostic_root, design_path, output, draws=2000):
    if output.exists():
        raise FileExistsError("Reports are immutable.")
    state = read_json(diagnostic_root / "state.json")
    if state["status"] != "complete":
        raise ValueError("Both diagnostic model groups must finish.")
    policy = read_json(diagnostic_root / "policy.json")
    if state["policy_sha256"] != file_digest(diagnostic_root / "policy.json"):
        raise ValueError("Diagnostic execution policy changed.")
    design, units = load_design(design_path)
    if len(units) != 384 or design.name != "followup32-development":
        raise ValueError("Use the complete separate development cohort.")
    pilot_manifest = read_json(pilot_root / "inputs/manifest.json")
    if (pilot_manifest["design_manifest_sha256"] != file_digest(design_path / "manifest.json")
            or pilot_manifest["tasks_sha256"] != file_digest(pilot_root / "inputs/tasks.jsonl")):
        raise ValueError("Pilot facts or source task definitions changed.")
    units.sort(key=lambda u: u.unit_id)
    ids = [u.unit_id for u in units]
    dose = np.array([assigned_cell(design, u, 0)[1] for u in units])
    groups = defaultdict(list)
    for i, unit in enumerate(units):
        groups[(unit.relation, unit.base_cell)].append(i)
    rng = np.random.default_rng(stable_seed(20261030, "position_mapping_diagnostics"))
    weights = np.zeros((draws, len(units)), dtype=np.int16)
    for _, group in sorted(groups.items()):
        weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=draws)
    metrics = (
        ("free_name", "content"), ("heldout_qa_plain", "content"), ("option_code", "strict"),
        ("option_code", "content"), ("instruction_first_free", "content"),
        ("options_first_code", "strict"), ("options_first_code", "content"),
        ("supplied_fact_name_to_code", "strict"), ("supplied_fact_name_to_code", "content"),
        ("own_plain_before_options", "strict"), ("own_plain_before_options", "content"),
    )
    models, identities, summaries, dose_results, effects, conditional = {}, {}, [], [], [], []
    for name in ("baseline", "trained"):
        old_tasks, old_rows, identity = load_complete(
            pilot_root / name, pilot_root / "inputs/tasks.jsonl")
        inp = diagnostic_root / name / "inputs"
        manifest = read_json(inp / "manifest.json")
        if (manifest["first_stage_model"] != identity
                or manifest["tasks_sha256"] != file_digest(inp / "tasks.jsonl")
                or manifest["source_tasks_sha256"] != pilot_manifest["tasks_sha256"]
                or identity != policy["models"][name]["identity"]
                or manifest["tasks_sha256"] != policy["models"][name]["tasks_sha256"]):
            raise ValueError("Frozen diagnostic manifest differs.")
        new_tasks, new_rows, new_identity = load_complete(
            diagnostic_root / name / "results", inp / "tasks.jsonl", identity)
        identities[name] = new_identity
        for unit in units:
            task = old_tasks[unit.unit_id + ":free_name"]
            if (task["subject"] != unit.subject or task["relation"] != unit.relation
                    or task["reference"] != unit.target or task["candidates"] != list(unit.objects)
                    or task["base_cell"] != unit.base_cell or task["split"] != unit.split):
                raise ValueError("Pilot task does not match the frozen unit assignment.")
        for uid in ids:
            delayed = new_tasks[uid + ":own_plain_before_options"]
            original = old_rows[uid + ":heldout_qa_plain"]["response"]
            if (delayed["source_plain_response"] != original
                    or delayed["source_plain_response_sha256"] != digest(original)
                    or delayed["messages"][1] != {"role": "assistant", "content": original}):
                raise ValueError("Delayed options did not use this model's exact saved answer.")
        all_tasks, all_rows = {**old_tasks, **new_tasks}, {**old_rows, **new_rows}
        arrays = {}
        for variant, metric in metrics:
            key = variant + "/" + metric
            scored = [checked_score(all_rows[uid+":"+variant], all_tasks[uid+":"+variant]) for uid in ids]
            values = np.array([x[metric] for x in scored])
            arrays[key] = values
            summaries.append({
                "model": name, "variant": variant, "metric": metric,
                "correct": int(values.sum()), "n": len(values), "accuracy": float(values.mean()),
                "item_binomial_reference_95": exact_interval(int(values.sum()), len(values)),
                "response_categories": dict(Counter(x["category"] for x in scored)),
            })
            if name == "trained":
                high, low = dose == 16, dose == 0
                samples = weights @ (values * high) / high.sum() - weights @ (values * low) / low.sum()
                dose_results.append({
                    "variant": variant, "metric": metric,
                    "F16_minus_F0": float(values[high].mean() - values[low].mean()),
                    "paired_stratified_item_95": np.quantile(samples, [.025, .975]).tolist(),
                    "dose_means": {str(f): float(values[dose == f].mean()) for f in (0, 4, 16)},
                })
        models[name] = arrays
        for label, left, right in (
            ("instruction_before_minus_after", "instruction_first_free/content", "free_name/content"),
            ("options_before_minus_after_strict", "options_first_code/strict", "option_code/strict"),
            ("options_before_minus_after_content", "options_first_code/content", "option_code/content"),
            ("own_plain_then_options_minus_direct_strict", "own_plain_before_options/strict", "option_code/strict"),
        ):
            difference = arrays[left] - arrays[right]
            samples = weights @ difference / len(ids)
            effects.append({"model": name, "contrast": label, "difference": float(difference.mean()),
                            "paired_stratified_item_95": np.quantile(samples, [.025, .975]).tolist()})
        selected = arrays["heldout_qa_plain/content"].astype(bool)
        conditional.append({
            "model": name, "plain_correct_n": int(selected.sum()),
            "direct_code_correct": int(arrays["option_code/strict"][selected].sum()),
            "options_first_code_correct": int(arrays["options_first_code/strict"][selected].sum()),
            "own_plain_then_options_correct": int(arrays["own_plain_before_options/strict"][selected].sum()),
            "supplied_name_mapping_correct": int(arrays["supplied_fact_name_to_code/strict"][selected].sum()),
            "scope": "Descriptive conditioning on a post-treatment answer, not a causal subgroup.",
        })
    before, after = (models[name]["supplied_fact_name_to_code/strict"] for name in ("baseline", "trained"))
    difference = after - before
    samples = weights @ difference / len(ids)
    report = {
        "status": "complete_exploratory_position_mapping_analysis",
        "models": identities, "units": len(ids), "bootstrap_draws": draws,
        "summary": summaries, "trained_dose_contrasts": dose_results,
        "paired_format_effects": effects, "conditional_on_plain_correct": conditional,
        "four_option_mapping_retention": {
            "difference": float(difference.mean()), "lost": int(((before == 1) & (after == 0)).sum()),
            "gained": int(((before == 0) & (after == 1)).sum()),
            "paired_stratified_item_95": np.quantile(samples, [.025, .975]).tolist(),
        },
        "analysis_sha256": file_digest(Path(__file__)),
        "limits": [
            "One trained pilot; item intervals do not establish training-seed robustness.",
            "Prompt-order changes move multiple parts together and do not isolate a unique mechanism.",
            "Supplied-name control provides gold explicitly; delayed options use only the model's own answer.",
            "Main training recipe and primary analysis are not selected or replaced using these results.",
        ],
    }
    atomic_json(output / "report.json", report)
    lines = ["# Pilot question-order and four-option mapping diagnostics", "",
             "One qualified 32B pilot and its original checkpoint, using all 384 development facts.", "",
             "| Model | Route | Scoring | Correct /384 |", "|---|---|---|---:|"]
    lines.extend(f"| {x['model']} | {x['variant']} | {x['metric']} | {x['correct']} |" for x in summaries)
    lines.extend(["", "Comparisons are paired over the same facts. Item intervals and exposure contrasts "
                  "are in [report.json](report.json). These are exploratory results from one trained pilot; "
                  "they do not provide a unique mechanistic explanation or training-seed replication.", ""])
    (output / "README.md").write_text("\n".join(lines))
    atomic_json(output / "complete.json", {"status": report["status"], "report_sha256": file_digest(output / "report.json")})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--diagnostic-root", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    analyze(a.pilot_root, a.diagnostic_root, a.design, a.output)


if __name__ == "__main__":
    main()
