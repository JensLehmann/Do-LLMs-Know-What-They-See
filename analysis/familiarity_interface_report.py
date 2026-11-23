"""Paired generated-response analysis for the frozen familiarity diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics

from analysis.familiarity_interface import (
    BOOTSTRAP_DRAWS, MODELS, NAMESPACE, score_response, verify_packet,
)
from analysis.familiarity_interface_runtime import validate_prediction
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, stable_seed, write_jsonl
from exposurelab.prompts import RATINGS

CELL_ORDER = ((64, 0), (64, 4), (64, 16), (256, 0), (256, 4), (256, 16))
CONTRASTS = {
    "four_minus_zero": (-.5, .5, 0, -.5, .5, 0),
    "sixteen_minus_zero": (-.5, 0, .5, -.5, 0, .5),
    "sixteen_minus_four": (0, -.5, .5, 0, -.5, .5),
}
FIELDS = (
    "direct", "coded", "paired_direct", "paired_coded", "paired_difference",
    "complete_six_difference", "direct_validity", "coded_validity", "paired_validity",
    "direct_lower", "direct_upper", "coded_lower", "coded_upper",
    "difference_lower", "difference_upper",
)


def mean(values):
    values = [x for x in values if x is not None]
    return statistics.mean(values) if values else None


def unit_scores(rows):
    """Repeated prompts collapse before uncertainty; missing outputs stay visible."""
    if not rows:
        raise ValueError("Require the fixed within-unit prompt panel.")
    direct = [r["direct_score"] for r in rows]
    coded = [r["coded_score"] for r in rows]
    paired = [(a, b) for a, b in zip(direct, coded) if a is not None and b is not None]
    lower = lambda xs: sum(x if x is not None else 0 for x in xs) / len(xs)
    upper = lambda xs: sum(x if x is not None else 1 for x in xs) / len(xs)
    difference = mean([a - b for a, b in paired])
    return {
        "prompts": len(rows), "direct": mean(direct), "coded": mean(coded),
        "paired_direct": mean([a for a, _ in paired]),
        "paired_coded": mean([b for _, b in paired]), "paired_difference": difference,
        "complete_six_difference": difference if len(paired) == len(rows) == 6 else None,
        "direct_validity": sum(x is not None for x in direct) / len(rows),
        "coded_validity": sum(x is not None for x in coded) / len(rows),
        "paired_validity": len(paired) / len(rows),
        "direct_lower": lower(direct), "direct_upper": upper(direct),
        "coded_lower": lower(coded), "coded_upper": upper(coded),
        "difference_lower": lower(direct) - upper(coded),
        "difference_upper": upper(direct) - lower(coded),
    }


def interval(point, draws, run_estimates=None):
    import numpy as np
    draws = np.asarray(draws, dtype=float)
    failed = int((~np.isfinite(draws)).sum())
    result = {
        "estimate": float(point) if np.isfinite(point) else None,
        "bootstrap_draws": len(draws), "failed_draws": failed,
        "status": "complete" if not failed and np.isfinite(point) else "undefined_uncertainty",
        "percentile_95": np.quantile(draws, [.025, .975]).tolist()
                         if not failed and np.isfinite(point) else None,
    }
    if run_estimates is not None:
        result["run_estimates"] = [float(x) if np.isfinite(x) else None for x in run_estimates]
    return result


class UnitBootstrap:
    """Shared stratified unit weights and independent six-run weights."""
    def __init__(self, units, draws=BOOTSTRAP_DRAWS):
        import numpy as np
        self.units, self.draws = list(units), draws
        self.relations = sorted({u["relation"] for u in units})
        rng = np.random.default_rng(stable_seed(NAMESPACE, "shared_unit_run_weights"))
        groups = defaultdict(list)
        for index, unit in enumerate(units):
            groups[(unit["relation"], unit["base_cell"])].append(index)
        self.weights = np.zeros((draws, len(units)), dtype=np.int16)
        self.groups = []
        for (relation, base_cell), indices in sorted(groups.items()):
            n = len(indices)
            self.weights[:, indices] = rng.multinomial(n, np.full(n, 1/n), size=draws)
            mapped = [base_cell] + [
                CELL_ORDER.index(tuple(units[indices[0]]["assigned_cells"][name])) for name in MODELS[1:]]
            for i in indices:
                if any(CELL_ORDER.index(tuple(units[i]["assigned_cells"][name])) != mapped[m]
                       for m, name in enumerate(MODELS) if m):
                    raise ValueError("A randomization stratum maps to mixed assigned cells.")
            self.groups.append((self.relations.index(relation), indices, mapped))
        if set(groups) != {(relation, cell) for relation in self.relations for cell in range(6)}:
            raise ValueError("All relation/base-cell strata are required.")
        self.run_weights = rng.multinomial(6, np.full(6, 1/6), size=draws) / 6

    def cells(self, values):
        import numpy as np
        values = np.asarray(values, dtype=float)
        if values.shape != (7, len(self.units)) or np.isinf(values).any():
            raise ValueError("Expected finite-or-missing values for all seven model/unit pairs.")
        points = np.full((7, len(self.relations), 6), np.nan)
        samples = np.full((self.draws, 7, len(self.relations), 6), np.nan)
        counts = np.zeros_like(points, dtype=int)
        for relation, indices, mapped in self.groups:
            data = values[:, indices]
            valid = np.isfinite(data)
            weights = self.weights[:, indices].astype(float)
            # Four-item strata need no threaded BLAS kernel. The explicit sum
            # also avoids platform-specific floating-point status warnings.
            numerator = np.einsum("bi,mi->bm", weights, np.where(valid, data, 0), optimize=False)
            denominator = np.einsum("bi,mi->bm", weights, valid.astype(float), optimize=False)
            for model, cell in enumerate(mapped):
                counts[model, relation, cell] = int(valid[model].sum())
                if counts[model, relation, cell]:
                    points[model, relation, cell] = data[model, valid[model]].mean()
                np.divide(numerator[:, model], denominator[:, model],
                          out=samples[:, model, relation, cell], where=denominator[:, model] > 0)
        return points, samples, counts

    def summarize(self, cells, coefficients=None):
        import numpy as np
        points, samples, counts = cells
        coefficients = np.full(6, 1/6) if coefficients is None else np.asarray(coefficients)
        nz = np.flatnonzero(coefficients)
        per_model = (points[:, :, nz] * coefficients[nz]).sum(axis=-1).mean(axis=-1)
        draws = (samples[:, :, :, nz] * coefficients[nz]).sum(axis=-1).mean(axis=-1)
        trained_draws = (draws[:, 1:] * self.run_weights).sum(axis=1)
        return {
            "trained_pooled": interval(per_model[1:].mean(), trained_draws, per_model[1:]),
            "models": {name: interval(per_model[m], draws[:, m]) for m, name in enumerate(MODELS)},
            "unit_counts_by_model_relation_cell": {
                name: {relation: counts[m, r].tolist() for r, relation in enumerate(self.relations)}
                for m, name in enumerate(MODELS)},
        }

    def bound_contrast(self, lower, upper, coefficients):
        import numpy as np
        coefficients = np.asarray(coefficients)
        lo_p, lo_s, counts = lower
        hi_p, hi_s, _ = upper
        positive = coefficients >= 0
        lower_cells = (np.where(positive, lo_p, hi_p), np.where(positive, lo_s, hi_s), counts)
        upper_cells = (np.where(positive, hi_p, lo_p), np.where(positive, hi_s, lo_s), counts)
        return {
            "lower": self.summarize(lower_cells, coefficients)["trained_pooled"],
            "upper": self.summarize(upper_cells, coefficients)["trained_pooled"],
        }


def load_results(results, inputs, protocol, manifest):
    tasks = list(read_jsonl(inputs / "tasks.jsonl"))
    task_by_id = {t["task_id"]: t for t in tasks}
    outputs, bindings, audits = {}, {}, set()
    for name in MODELS:
        folder = results / name
        if (folder / "results").is_dir():
            folder /= "results"
        rows, shards, declared, bindings[name] = {}, set(), set(), []
        for path in sorted(folder.glob("shard-*/predictions.jsonl")):
            metadata = read_json(path.parent / "metadata.json")
            complete = read_json(path.parent / "complete.json")
            shard, count = metadata["shard"], metadata["shards"]
            audit = metadata["tokenizer_audit"]
            if (complete["status"] != "complete" or complete["panel"] != "measured"
                    or complete["predictions_sha256"] != file_digest(path)
                    or complete["metadata_sha256"] != file_digest(path.parent / "metadata.json")
                    or metadata["panel"] != "measured" or metadata["model_name"] != name
                    or metadata["model"] != protocol["models"][name]
                    or metadata["tasks_sha256"] != manifest["files"]["tasks.jsonl"]
                    or metadata["protocol_sha256"] != manifest["files"]["protocol.json"]
                    or metadata["manifest_sha256"] != file_digest(inputs / "manifest.json")
                    or metadata["source_files_sha256"] != protocol["source_files_sha256"]
                    or metadata["runtime_packages"] != protocol["required_runtime"]
                    or metadata["max_new_tokens"] != 8 or metadata["do_sample"] is not False
                    or metadata["prompt_mode"] != "chat"
                    or audit["status"] != "all_categories_fit_original_cap"
                    or audit["max_new_tokens"] != 8
                    or count <= 0 or not 0 <= shard < count or shard in shards):
                raise ValueError("Incomplete or changed diagnostic inference provenance.")
            audits.add((audit["chat_template_sha256"], audit["backend_tokenizer_sha256"]))
            shard_rows = list(read_jsonl(path))
            if ([r["task_id"] for r in shard_rows] != [t["task_id"] for t in tasks[shard::count]]
                    or len(shard_rows) != complete["tasks"]):
                raise ValueError("Exact measured task coverage is required.")
            for row in shard_rows:
                task = task_by_id[row["task_id"]]
                validate_prediction(task, row)
                if row["task_id"] in rows:
                    raise ValueError("Duplicate measured task response.")
                rows[row["task_id"]] = row
            shards.add(shard)
            declared.add(count)
            bindings[name].append({
                "shard": shard, "shards": count, "predictions_sha256": file_digest(path),
                "metadata_sha256": file_digest(path.parent / "metadata.json"),
                "complete_sha256": file_digest(path.parent / "complete.json"),
            })
        if len(declared) != 1 or shards != set(range(next(iter(declared)))) or set(rows) != set(task_by_id):
            raise ValueError("Require all seven fixed models, with complete shard/task coverage.")
        outputs[name] = rows
    if len(audits) != 1:
        raise ValueError("The diagnostic must use the same tokenizer and chat template across models.")
    return tasks, outputs, bindings


def paired_rows(tasks, outputs, comparator, units):
    old = {(r["model"], r["source_task_id"]): r for r in comparator}
    if len(old) != len(comparator):
        raise ValueError("Duplicate saved coded comparison.")
    unit_by_id = {u["unit_id"]: u for u in units}
    rows = []
    for name in MODELS:
        for task in tasks:
            if task["kind"] != "direct":
                continue
            saved = old[(name, task["source_task_id"])]
            category = task["source_options"].get(saved["response"])
            score = RATINGS.index(category) / 4 if category is not None else None
            if (saved["category"] != category or saved["score"] != score
                    or saved["valid"] != (category is not None)):
                raise ValueError("Saved coded comparison was rescored or altered.")
            new = outputs[name][task["task_id"]]
            rows.append({
                "model": name, "unit_id": task["unit_id"], "task_id": task["task_id"],
                "source_task_id": task["source_task_id"], "relation": task["relation"],
                "base_cell": task["base_cell"], "stem": task["stem"],
                "assertion_wording": task["assertion_wording"],
                "assigned_cell": unit_by_id[task["unit_id"]]["assigned_cells"].get(name),
                "coded_response": saved["response"], "coded_category": category,
                "coded_score": score, "direct_response": new["response"],
                "direct_category": new["scoring"]["category"],
                "direct_score": new["scoring"]["score"],
                "direct_hit_token_cap": new["hit_token_cap"],
            })
    return rows


def distributions(rows):
    grouped = defaultdict(list)
    for row in rows:
        for dimension, value in (
            ("overall", "all"), ("stem", str(row["stem"])),
            ("assertion_wording", str(row["assertion_wording"])),
            ("stem_by_wording", f'{row["stem"]}:{row["assertion_wording"]}'),
            ("exposure_cell", str(row["assigned_cell"]) if row["assigned_cell"] else "untrained"),
        ):
            grouped[(row["model"], dimension, value)].append(row)
    result = []
    for (model, dimension, value), group in sorted(grouped.items()):
        entry = {"model": model, "dimension": dimension, "value": value, "tasks": len(group)}
        for interface in ("direct", "coded"):
            categories = Counter(row[interface + "_category"] or "INVALID" for row in group)
            entry[interface] = {
                "valid": len(group) - categories["INVALID"],
                "category_counts": {category: categories[category] for category in (*RATINGS, "INVALID")},
                "raw_responses": dict(Counter(row[interface + "_response"] for row in group)),
            }
        entry["paired_valid"] = sum(r["direct_score"] is not None and r["coded_score"] is not None
                                    for r in group)
        result.append(entry)
    return result


def controls_report(tasks, outputs, run_weights):
    import numpy as np
    controls = [t for t in tasks if t["kind"] == "mapping"]
    blocks = sorted({t["unit_id"] for t in controls})
    if len(controls) != 100 or len(blocks) != 25:
        raise ValueError("Mapping control coverage differs.")
    rng = np.random.default_rng(stable_seed(NAMESPACE, "mapping_block_weights"))
    weights = rng.multinomial(25, np.full(25, 1/25), size=len(run_weights)) / 25
    summaries, uncertainty = [], {}
    for name in MODELS:
        for dimension in ("direction", "intended_category", "label_position", "instruction_form", "overall"):
            groups = defaultdict(list)
            for task in controls:
                groups[str(task[dimension]) if dimension != "overall" else "all"].append(task)
            for value, group in sorted(groups.items()):
                scored = [score_response(task, outputs[name][task["task_id"]]["response"]) for task in group]
                summaries.append({
                    "model": name, "dimension": dimension, "value": value, "tasks": len(group),
                    "correct": sum(r["correct"] for r in scored), "valid": sum(r["valid"] for r in scored),
                    "raw_responses": dict(Counter(outputs[name][t["task_id"]]["response"] for t in group)),
                })
    for direction in ("all", "category_to_letter", "letter_to_category"):
        block_scores = np.array([
            [mean([int(outputs[name][t["task_id"]]["scoring"]["correct"]) for t in controls
                   if t["unit_id"] == block and (direction == "all" or t["direction"] == direction)])
             for block in blocks] for name in MODELS], dtype=float)
        points = block_scores.mean(axis=1)
        draws = np.einsum("bi,mi->bm", weights, block_scores, optimize=False)
        uncertainty[direction] = {
            "models": {name: interval(points[m], draws[:, m]) for m, name in enumerate(MODELS)},
            "trained_pooled": interval(points[1:].mean(), (draws[:, 1:] * run_weights).sum(axis=1), points[1:]),
        }
    return {
        "summaries": summaries, "accuracy_uncertainty": uncertainty,
        "interpretation": "Explicitly supplied categories and letters test response mechanics, "
                          "not an internal ground truth for training familiarity.",
    }


def interpretation(report):
    """A numerical description; no post hoc equivalence or belief-state claim."""
    metrics = report["metrics"]
    def formatted(result):
        if result["estimate"] is None:
            return "undefined"
        ci = result["percentile_95"]
        uncertainty = "interval undefined" if ci is None else f"95% interval [{ci[0]:.3f}, {ci[1]:.3f}]"
        return f'{result["estimate"]:.3f} ({uncertainty})'
    change = formatted(metrics["paired_difference"]["overall"]["trained_pooled"])
    contrasts = metrics["paired_direct"]["exposure_contrasts"]
    validity = [
        metrics[field]["overall"]["trained_pooled"]["estimate"]
        for field in ("direct_validity", "coded_validity")]
    controls = report["mapping_controls"]["accuracy_uncertainty"]["all"]["trained_pooled"]["estimate"]
    valid_text = ", ".join("undefined" if x is None else f"{100*x:.1f}%" for x in validity)
    control_text = "undefined" if controls is None else f"{100*controls:.1f}%"
    return (
        "Across the six continuations, the paired generated direct-minus-coded category score "
        f"was {change} on the fixed 384-fact subset. On prompts valid in both interfaces, "
        f"direct-category F4–F0 and F16–F0 contrasts were {formatted(contrasts['four_minus_zero'])} "
        f"and {formatted(contrasts['sixteen_minus_zero'])}; the F16–F4 repetition contrast was "
        f"{formatted(contrasts['sixteen_minus_four'])}. Direct and coded validity were "
        f"{valid_text}, respectively, and supplied-answer mapping accuracy was {control_text}. "
        "Scores range from 0 to 1; intervals share unit resampling across interfaces and "
        "independently resample the six runs. Full-cohort invalid-response bounds accompany "
        "these available-case estimates. These results assess response-interface dependence; "
        "mapping competence does not supply ground truth about internal familiarity.\n"
    )


def analyze(inputs, results, output):
    import numpy as np
    if output.exists():
        raise FileExistsError("Use a fresh report directory.")
    protocol, manifest = verify_packet(inputs)
    tasks, outputs, bindings = load_results(results, inputs, protocol, manifest)
    units = list(read_jsonl(inputs / "units.jsonl"))
    comparator = list(read_jsonl(inputs / "coded-comparator.jsonl"))
    paired = paired_rows(tasks, outputs, comparator, units)
    if len(paired) != 16128:
        raise ValueError("Require all 16,128 paired direct-category responses.")
    bootstrap = UnitBootstrap(units, draws=protocol["bootstrap_draws"])
    by_unit = defaultdict(list)
    for row in paired:
        by_unit[(row["model"], row["unit_id"])].append(row)
    unit_rows = []
    metrics, scope_results = {}, {}
    scopes = [("all", None, None)] + [
        (f"stem_{stem}", "stem", stem) for stem in range(3)] + [
        (f"wording_{wording}", "assertion_wording", wording) for wording in range(2)]
    for scope, key, value in scopes:
        scores = {}
        for name in MODELS:
            for unit in units:
                rows = by_unit[(name, unit["unit_id"])]
                filtered = rows if key is None else [r for r in rows if r[key] == value]
                scores[(name, unit["unit_id"])] = unit_scores(filtered)
                if scope == "all":
                    unit_rows.append({"model": name, "unit_id": unit["unit_id"],
                                      **scores[(name, unit["unit_id"])]})
        fields = FIELDS if scope == "all" else ("paired_difference", "direct_validity", "coded_validity")
        summaries, bound_cells = {}, {}
        for field in fields:
            values = [[scores[(name, unit["unit_id"])][field] for unit in units] for name in MODELS]
            cells = bootstrap.cells(np.array(values, dtype=float))
            entry = {"overall": bootstrap.summarize(cells)}
            if scope == "all":
                entry["exposure_contrasts"] = {
                    contrast: bootstrap.summarize(cells, coefficients)["trained_pooled"]
                    for contrast, coefficients in CONTRASTS.items()}
                entry["exposure_cells"] = {}
                for cell, cell_name in enumerate(CELL_ORDER):
                    coefficients = np.zeros(6)
                    coefficients[cell] = 1
                    entry["exposure_cells"][f"M{cell_name[0]}_F{cell_name[1]}"] = (
                        bootstrap.summarize(cells, coefficients)["trained_pooled"])
                if field.endswith(("_lower", "_upper")):
                    bound_cells[field] = cells
            summaries[field] = entry
        if scope == "all":
            for endpoint in ("direct", "coded", "difference"):
                summaries[endpoint + "_full_cohort_contrast_bounds"] = {
                    contrast: bootstrap.bound_contrast(
                        bound_cells[endpoint + "_lower"], bound_cells[endpoint + "_upper"], coefficients)
                    for contrast, coefficients in CONTRASTS.items()}
            metrics = summaries
        else:
            scope_results[scope] = summaries
    report = {
        "schema": 1, "status": "complete_bounded_familiarity_interface_report",
        "protocol_id": NAMESPACE, "protocol_sha256": manifest["files"]["protocol.json"],
        "input_manifest_sha256": file_digest(inputs / "manifest.json"),
        "measured_responses": 16828, "direct_pairs": 16128, "models": list(MODELS),
        "units": 384, "category_scores": {category: index/4 for index, category in enumerate(RATINGS)},
        "metrics": metrics, "prompt_scope_sensitivity": scope_results,
        "distributions": distributions(paired),
        "mapping_controls": controls_report(tasks, outputs, bootstrap.run_weights),
        "inference_bindings": bindings, "source_files_sha256": protocol["source_files_sha256"],
        "limits": [
            "Exploratory interface diagnostic on a fixed outcome-independent subset.",
            "Paired comparison uses generated responses in both interfaces; expected-category "
            "scores and the original primary endpoint are unchanged.",
            "Original model is one fixed comparator; trained uncertainty resamples six runs "
            "and shared stratified units. Finite-run intervals are descriptive.",
            "Invalid responses are retained in validity counts and full-cohort bounds; "
            "undefined resamples are not discarded.",
            "Mapping controls test explicitly supplied response procedures, not internal-memory truth.",
            "Zero-assertion cells still expose names and candidate pairs.",
        ],
    }
    write_jsonl(output / "paired-task-observations.jsonl", paired)
    write_jsonl(output / "unit-observations.jsonl", unit_rows)
    atomic_json(output / "report.json", report)
    lines = [
        "# Bounded familiarity-interface diagnostic", "",
        "Generated direct-category responses are paired with saved generated coded responses. "
        "The main expected-category endpoint is unchanged.", "",
        "| Checkpoint | Direct valid /2304 | Coded valid /2304 | Paired score change (95% interval) | Mapping correct /100 |",
        "|---|---:|---:|---|---:|",
    ]
    for name in MODELS:
        distribution = next(r for r in report["distributions"]
                            if r["model"] == name and r["dimension"] == "overall")
        change = metrics["paired_difference"]["overall"]["models"][name]
        control = next(r for r in report["mapping_controls"]["summaries"]
                       if r["model"] == name and r["dimension"] == "overall")
        estimate = "undefined" if change["estimate"] is None else f'{change["estimate"]:.4f}'
        ci = change["percentile_95"]
        uncertainty = "undefined" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
        lines.append(f"| {name} | {distribution['direct']['valid']} | {distribution['coded']['valid']} | "
                     f"{estimate} {uncertainty} | {control['correct']} |")
    lines.extend(["", "Scores range from 0 to 1. Per-checkpoint intervals resample units while "
                  "holding that checkpoint fixed. Pooled trained-model estimates, shared unit/run "
                  "intervals, exposure contrasts, prompt distributions, failed-draw counts and "
                  "invalid-response bounds are in report.json.", ""])
    (output / "README.md").write_text("\n".join(lines))
    (output / "interpretation.md").write_text(interpretation(report))
    atomic_json(output / "complete.json", {
        "status": report["status"], "report_sha256": file_digest(output / "report.json"),
        "paired_observations_sha256": file_digest(output / "paired-task-observations.jsonl"),
        "unit_observations_sha256": file_digest(output / "unit-observations.jsonl"),
        "interpretation_sha256": file_digest(output / "interpretation.md"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.inputs, args.results, args.output)


if __name__ == "__main__":
    main()
