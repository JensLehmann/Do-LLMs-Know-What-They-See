"""Paired, exploratory analysis of frozen acquisition diagnostics."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from exposurelab.design import Design, Unit, assigned_cell
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.metrics import normalize_answer
from exposurelab.relations import BY_KEY


def interpret(response, task, *, second=False, relation_registry=None, aliases=None):
    """Closed answer grammar: never select a convenient entity from arbitrary prose."""
    text = normalize_answer(response).strip("`* ")
    candidates = {normalize_answer(x): x for x in task["candidates"]}
    for alias, canonical in (aliases or {}).items():
        if canonical not in task["candidates"]:
            raise ValueError("An alias must identify a candidate in this task.")
        key = normalize_answer(alias)
        if key in candidates and candidates[key] != canonical:
            raise ValueError("Ambiguous candidate alias.")
        candidates[key] = canonical
    options = {k.casefold(): v for k, v in task["options"].items()}
    shown = second or task.get("options_shown", task["variant"] not in (
        "free_name", "training_qa_question", "training_declarative_prefix"))
    result = {"entity": None, "named_entity": None, "code": None, "category": "unparsed"}
    if text in candidates:
        return {**result, "entity": candidates[text], "named_entity": candidates[text],
                "category": "exact_name"}
    if task["variant"] == "training_declarative_prefix":
        hits = [v for k, v in candidates.items()
                if re.match(r"^" + re.escape(k) + r"(?!\w)", text)]
        if len(hits) == 1:
            return {**result, "entity": hits[0], "named_entity": hits[0],
                    "category": "target_name_prefix"}
    cleaned = re.sub(r"^(?:answer\s*:\s*|the answer is\s+|it is\s+)", "", text)
    cleaned = cleaned.strip("\"'“”*` ").rstrip(".")
    if cleaned in candidates:
        return {**result, "entity": candidates[cleaned], "named_entity": candidates[cleaned],
                "category": "explicit_name_wrapper"}
    code_only = re.fullmatch(r"([a-z])[:.)]?", cleaned)
    if shown and code_only and code_only[1] in options:
        code = code_only[1]
        return {**result, "entity": options[code], "code": code.upper(),
                "category": "code_only"}
    code_name = re.fullmatch(r"([a-z])\s*[:.)]\s*(.+)", cleaned)
    if code_name:
        code, name = code_name[1], code_name[2].strip("\"'“”*` ").rstrip(".")
        if name in candidates:
            named = candidates[name]
            if not shown:
                return {**result, "entity": named, "named_entity": named,
                        "category": "unrequested_code_before_name"}
            if code in options and options[code] == named:
                return {**result, "entity": named, "named_entity": named,
                        "code": code.upper(), "category": "consistent_code_and_name"}
            return {**result, "named_entity": named, "code": code.upper(),
                    "category": "conflicting_code_and_name"}
    if task["kind"] == "fact":
        relation = (BY_KEY if relation_registry is None else relation_registry)[task["relation"]]
        rendered_candidates = [(candidate, candidate) for candidate in task["candidates"]]
        rendered_candidates.extend((alias, canonical) for alias, canonical in (aliases or {}).items())
        for candidate, canonical in rendered_candidates:
            for template in (*relation.training, *relation.evaluation):
                rendered = normalize_answer(template.format(s=task["subject"], o=candidate))
                if text == rendered:
                    return {**result, "entity": canonical, "named_entity": canonical,
                            "category": "exact_relation_sentence"}
    return result


def score(row, task):
    if task["kind"] == "instruction":
        value = int(row["response"] == task["reference"])
        return {"strict": value, "content": value, "category": "instruction_exact"}
    first = interpret(row["response"], task)
    parsed = interpret(row["second_response"], task, second=True) if task["two_stage"] else first
    if task["score_codes"]:
        strict = row["code_correct"]
    elif task["two_stage"]:
        strict = row["second_code_correct"]
    else:
        strict = normalize_answer(row["response"]) == normalize_answer(task["reference"])
    return {
        "strict": int(strict),
        "content": int(parsed["entity"] == task["reference"]),
        "code": int(parsed["code"] == task["correct_code"]
                    and parsed["category"] != "conflicting_code_and_name"),
        "named": int(first["named_entity"] == task["reference"]
                     and first["category"] != "conflicting_code_and_name"),
        "argmax": int(row["argmax_correct"]) if "argmax_correct" in row else None,
        "category": parsed["category"], "first_category": first["category"],
    }


def exact_interval(k, n):
    from scipy.stats import beta
    return [float(beta.ppf(.025, k, n-k+1)) if k else 0.0,
            float(beta.ppf(.975, k+1, n-k)) if k < n else 1.0]


def load_model_rows(root, tasks):
    rows = {}
    for path in sorted(root.glob("shard-*/predictions.jsonl")):
        complete = read_json(path.parent / "complete.json")
        if file_digest(path) != complete["predictions_sha256"]:
            raise ValueError("Predictions differ from completed shard hash.")
        for row in read_jsonl(path):
            uid = row["task_id"]
            if uid in rows:
                raise ValueError("Duplicate task result.")
            rows[uid] = {**row, "scored": score(row, tasks[uid])}
    if set(rows) != set(tasks):
        raise ValueError("Model does not cover the exact frozen task set.")
    return rows


def analyze(results_root, tasks_path, design_path, output):
    import numpy as np
    from scipy.stats import binomtest
    if output.exists():
        raise ValueError("Reports are immutable; choose a new output directory.")
    tasks = {r["task_id"]: r for r in read_jsonl(tasks_path)}
    design = Design.from_dict(read_json(design_path)["design"])
    models = {}
    for phase in ("diagnostics-existing-a", "diagnostics-larger-b"):
        for folder in sorted((results_root / phase).iterdir()):
            if folder.is_dir() and list(folder.glob("shard-*")):
                models[folder.name] = load_model_rows(folder, tasks)
    if len(models) != 10:
        raise ValueError("Expected eight original-checkpoint models and two larger baselines.")
    summary, examples = [], []
    for name, rows in models.items():
        groups = defaultdict(list)
        for tid, row in rows.items():
            task = tasks[tid]
            groups[(task["kind"], task["cohort"], task["split"], task["variant"])].append(row)
            if (row["scored"]["category"] in ("unparsed", "conflicting_code_and_name")
                    and len(examples) < 200):
                examples.append({"model": name, "task_id": tid, "response": row["response"],
                                 "second_response": row.get("second_response"),
                                 "category": row["scored"]["category"]})
        for key, members in sorted(groups.items()):
            metrics = {}
            for metric in ("strict", "content", "code", "named", "argmax"):
                values = [r["scored"].get(metric) for r in members
                          if r["scored"].get(metric) is not None]
                if values:
                    metrics[metric] = {"correct": sum(values), "n": len(values),
                                       "accuracy": sum(values)/len(values)}
                    if key[:2] == ("counting", "new384"):
                        metrics[metric]["exact_95_interval"] = exact_interval(sum(values), len(values))
            summary.append({
                "model": name, **dict(zip(("kind", "cohort", "split", "variant"), key)),
                "metrics": metrics,
                "response_categories": dict(Counter(r["scored"]["category"] for r in members)),
            })
    curves, intervals, conditional = [], [], []
    fact_units = sorted({t["item_id"] for t in tasks.values()
                         if t["kind"] == "fact" and t["split"] == "test"})
    base_tasks = {t["item_id"]: t for t in tasks.values()
                  if t["kind"] == "fact" and t["variant"] == "free_name"}
    dose = np.zeros((6, len(fact_units)), dtype=int)
    for run in range(6):
        for j, uid in enumerate(fact_units):
            t = base_tasks[uid]
            unit = Unit(uid, t["relation"], t["subject"], tuple(t["candidates"]),
                        t["candidates"].index(t["reference"]), t["split"], t["base_cell"])
            dose[run, j] = assigned_cell(design, unit, run)[1]
    variants = (
        ("free_name", "content"), ("option_code", "strict"),
        ("option_name", "content"), ("name_then_code", "strict"),
        ("supplied_name_to_code", "strict"), ("training_declarative_prefix", "content"),
        ("training_qa_question", "content"))
    for variant, metric in variants:
        values = np.array([[models[f"run-{run:02d}"][uid+":"+variant]["scored"][metric]
                            for uid in fact_units] for run in range(6)], dtype=float)
        for run in range(6):
            for f in (0, 4, 16):
                mask = dose[run] == f
                curves.append({"run": run, "variant": variant, "metric": metric,
                               "fact_dose": f, "correct": int(values[run, mask].sum()),
                               "n": int(mask.sum()), "accuracy": float(values[run, mask].mean())})
        contrasts = np.array([values[i, dose[i] == 16].mean() -
                              values[i, dose[i] == 0].mean() for i in range(6)])
        rng, draws = np.random.default_rng(20261030), []
        for _ in range(2000):
            sampled_runs = rng.integers(0, 6, 6)
            sampled_units = rng.integers(0, len(fact_units), len(fact_units))
            per_run = []
            for i in sampled_runs:
                d, v = dose[i, sampled_units], values[i, sampled_units]
                per_run.append(v[d == 16].mean() - v[d == 0].mean())
            draws.append(np.mean(per_run))
        intervals.append({
            "variant": variant, "metric": metric, "high_minus_zero": float(contrasts.mean()),
            "crossed_run_unit_percentile_95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "runs": 6, "distinct_test_units": len(fact_units), "bootstrap_draws": 2000})
    for name, rows in models.items():
        selected = [uid for uid in fact_units if rows[uid+":free_name"]["scored"]["content"]]
        conditional.append({
            "model": name, "free_correct_n": len(selected),
            "code_correct_on_free_correct": sum(rows[u+":option_code"]["scored"]["strict"]
                                               for u in selected),
            "option_name_content_correct_on_free_correct": sum(
                rows[u+":option_name"]["scored"]["content"] for u in selected),
            "supplied_name_mapping_correct_on_free_correct": sum(
                rows[u+":supplied_name_to_code"]["scored"]["strict"] for u in selected),
            "interpretation": "Descriptive conditioning on free-answer success, not a causal estimate."})
    primary_pairs = []
    count_ids = sorted(tid for tid, t in tasks.items()
                       if t["cohort"] == "new384" and t["variant"] == "option_code")
    original = models["original-7b"]
    for run in range(6):
        other = models[f"run-{run:02d}"]
        lost = sum(original[u]["scored"]["strict"] and not other[u]["scored"]["strict"]
                   for u in count_ids)
        gained = sum(other[u]["scored"]["strict"] and not original[u]["scored"]["strict"]
                     for u in count_ids)
        p = binomtest(lost, lost+gained, .5).pvalue if lost+gained else 1.0
        primary_pairs.append({"run": run, "lost": lost, "gained": gained,
                              "difference": (gained-lost)/len(count_ids),
                              "paired_exact_two_sided_p": p})
    order = sorted(range(6), key=lambda i: primary_pairs[i]["paired_exact_two_sided_p"])
    adjusted = 0.0
    for rank, i in enumerate(order):
        adjusted = max(adjusted, min(1.0, (6-rank)*primary_pairs[i]["paired_exact_two_sided_p"]))
        primary_pairs[i]["holm_six_p"] = adjusted
    atomic_json(output / "report.json", {
        "status": "complete_exploratory_followup_analysis",
        "tasks_sha256": file_digest(tasks_path), "analysis_source_sha256": file_digest(Path(__file__)),
        "summary": summary, "dose_curves": curves, "dose_contrasts": intervals,
        "conditional_format_results": conditional, "paired_counting_changes": primary_pairs,
        "unparsed_examples": examples,
        "interpretation": [
            "Strict output correctness and answer content are separate metrics.",
            "Content can decode a valid option code when the options were shown.",
            "Conflicting labels and names are not credited as unambiguous content.",
            "Training-prefix content scores completion of the missing target name at the start.",
            "The six checkpoints share items; crossed intervals resample runs and items.",
            "New counting comparisons are paired over 384 items; Holm adjusts the six primary comparisons.",
            "All follow-up analyses are exploratory and preserve the original frozen results.",
        ],
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    analyze(a.results_root, a.tasks, a.design, a.output)


if __name__ == "__main__":
    main()
