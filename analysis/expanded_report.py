"""Complete expanded behavioral report; no inference on partial model families."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analysis.expanded_inputs import POLICY_SHA, PROTOCOL_SHA, TASKS_SHA, verified_observations
from analysis.expanded_statistics import COEFFICIENTS, NAMESPACE, ScalarBootstrap, holm_family, summarize
from analysis.followup_report import exact_interval
from exposurelab.io import atomic_json, file_digest, stable_seed, write_jsonl
from exposurelab.relation_expansion import EXTRA_RELATIONS, RELATION_FAMILIES
from exposurelab.provenance import environment_record


METRICS = (
    "familiarity", "familiarity_valid_fraction", "familiarity_option_mass",
    "familiarity_generated", "familiarity_generated_lower", "familiarity_generated_upper",
    "free_strict", "free_content", "free_alias", "plain_strict", "plain_content", "plain_alias",
    "choice_strict", "choice_content", "choice_valid",
    "numeric_confidence", "numeric_valid", "coded_confidence", "coded_valid", "coded_option_mass",
    "calibration_bias", "calibration_bias_lower", "calibration_bias_upper",
    "brier", "brier_lower", "brier_upper",
    "alias_calibration_bias", "alias_calibration_bias_lower", "alias_calibration_bias_upper",
    "coded_calibration_bias", "abstained", "truth_designated", "truth_alternative_mean",
    "truth_valid_fraction", "truth_option_mass",
)


def descriptive_interval(result):
    value = summarize(*result)
    value.pop("approximate_two_sided_p", None)
    return value


def control_statistics(bundle, draws):
    from scipy.stats import binomtest
    tasks, models = bundle["tasks"], bundle["models"]
    result = {}
    for kind in ("frequency_control", "new_option_code", "new_supplied_name_to_code",
                 "instruction_control"):
        ids = sorted(tid for tid, t in tasks.items() if t["task"] == kind)
        expected = 48 if kind == "frequency_control" else 96 if kind == "instruction_control" else 384
        if len(ids) != expected:
            raise ValueError("Control family coverage differs.")
        strata = defaultdict(list)
        for index, tid in enumerate(ids):
            task = tasks[tid]
            key = task["template"] if kind == "instruction_control" else (
                sum(task["control_counts"].values()), task["correct"])
            strata[key].append(index)
        rng = np.random.default_rng(stable_seed(NAMESPACE, kind, "paired_control"))
        weights = np.zeros((draws, len(ids)), dtype=np.int16)
        for _, group in sorted(strata.items()):
            weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=draws)
        base = np.array([int(models["original32B"][tid]["correct"]) for tid in ids])
        summary = {
            "original32B": {"correct": int(base.sum()), "n": len(ids), "accuracy": float(base.mean()),
                           "exact_item_95": exact_interval(int(base.sum()), len(ids))}
        }
        comparisons = []
        for run in range(6):
            name = f"run-{run:02d}"
            values = np.array([int(models[name][tid]["correct"]) for tid in ids])
            difference = values - base
            boot = weights @ difference / len(ids)
            lost, gained = int(((base == 1) & (values == 0)).sum()), int(((base == 0) & (values == 1)).sum())
            p = float(binomtest(lost, lost+gained, .5).pvalue) if lost+gained else 1.0
            summary[name] = {
                "correct": int(values.sum()), "n": len(ids), "accuracy": float(values.mean()),
                "exact_item_95": exact_interval(int(values.sum()), len(ids)),
            }
            comparisons.append({
                "run": run, "lost": lost, "gained": gained,
                "difference": float(difference.mean()),
                "paired_stratified_item_percentile_95": np.quantile(boot, [.025, .975]).tolist(),
                "paired_exact_two_sided_p": p,
            })
        adjusted = 0.0
        for index, item in enumerate(sorted(comparisons, key=lambda x: x["paired_exact_two_sided_p"])):
            adjusted = max(adjusted, min(1.0, (6-index)*item["paired_exact_two_sided_p"]))
            item["holm_six_diagnostic_p"] = adjusted
        result[kind] = {
            "summary": summary, "paired_changes": comparisons,
            "interpretation": "Same items before/after; per-model intervals condition on that checkpoint. "
                              "Exploratory exact tests adjusted across six runs within this control family.",
        }
    return result


def render_summary(report):
    lines = [
        "# Expanded controlled-study results", "",
        "Six completed 32B runs, 16 relations, 3,456 facts; primary analyses use "
        "the same 1,728 test units. All model, ledger, task, and output identities were verified.", "",
        "## Primary contrasts", "",
        "| Contrast | Estimate | Approximate t 95% interval | Holm p |",
        "|---|---:|---|---:|",
    ]
    for key, item in report["primary_family"]["tests"].items():
        if item["status"] != "complete":
            lines.append(f"| {key} | unavailable | incomplete available-case uncertainty | — |")
            continue
        lo, hi = item["centered_t_95"]
        p = item["holm_p"]
        lines.append(f"| {key} | {item['estimate']:.4f} | [{lo:.4f}, {hi:.4f}] | "
                     + (f"{p:.4g}" if p is not None else "—") + " |")
    lines.extend([
        "", "Familiarity is a self-report score, not an accuracy probability. Calibration bias "
        "is numeric confidence minus conservative answer-content correctness. "
        "A positive high-minus-low contrast does not by itself show overconfidence in one group "
        "and underconfidence in the other.", "",
        "The t calculation uses six runs (five degrees of freedom) and is approximate. "
        "Crossed percentile intervals, run-only sensitivity, invalid-output rates, and missing-data "
        "bounds are retained in the machine-readable report.", "",
        "## Acquisition and answer format", "",
        "| Route | F16 minus F0 | Approximate t 95% interval |",
        "|---|---:|---|",
    ])
    for metric in ("free_content", "plain_content", "choice_strict"):
        item = report["secondary_contrasts"][metric]["high_minus_zero"]
        if item["status"] == "complete":
            lo, hi = item["centered_t_95"]
            lines.append(f"| {metric} | {100*item['estimate']:.2f} pp | "
                         f"[{100*lo:.2f}, {100*hi:.2f}] pp |")
        else:
            lines.append(f"| {metric} | unavailable | incomplete |")
    lines.extend([
        "", "These are within-trained-model exposure contrasts. They are not before/after gains. "
        "The plain-question route is an interface sensitivity analysis.", "",
        "## Confidence and accuracy by exposure cell", "",
        "| Entity dose | Fact dose | Answer content accuracy | Numeric confidence | Calibration bias | Valid confidence |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for index, cell in enumerate(report["cell_means"]["free_content"]):
        def percentage(metric):
            value = report["cell_means"][metric][index]["estimate"]
            return "unavailable" if value is None else f"{100*value:.2f}%"
        lines.append(
            f"| {cell['entity_dose']} | {cell['fact_dose']} | {percentage('free_content')} | "
            f"{percentage('numeric_confidence')} | {percentage('calibration_bias')} | "
            f"{percentage('numeric_valid')} |")
    lines.extend([
        "", "Bias is computed from paired valid confidence/answer observations with equal relation "
        "weighting. If confidence is missing, it need not equal the difference between separately "
        "displayed confidence and full-cohort accuracy. Full-cohort bounds are in the report.", "",
        "## Visible controls", "",
        "| Checkpoint | Counting /384 | Supplied-word mapping /384 | Instructions /96 |",
        "|---|---:|---:|---:|",
    ])
    for name in ["original32B", *(f"run-{i:02d}" for i in range(6))]:
        counts = [report["controls"][kind]["summary"][name]["correct"]
                  for kind in ("new_option_code", "new_supplied_name_to_code", "instruction_control")]
        lines.append(f"| {name} | {counts[0]} | {counts[1]} | {counts[2]} |")
    lines.extend([
        "", "The older 48-item counting set is reported separately in the machine-readable results. "
        "Paired changes retain lost/gained items and uncertainty; repeated checkpoints do not "
        "increase the number of distinct questions.", "",
        "## Interpretation limits", "",
        "* Relation identity also varies with entity types, suffixes, wording and tokenization; "
        "moderation does not establish a causal relation-popularity effect.",
        "* Unique-stem scoring is a predeclared secondary analysis. Full-label results remain primary.",
        "* The new study covers unit-level behavior and controls; it does not replace the original "
        "7B pairwise, hidden-state and full instruction-benchmark analyses.",
        "* Control regression or invalid reporting is retained as an outcome, not used to remove runs.",
        "", "Detailed results and provenance: [report.json](report.json).",
    ])
    return "\n".join(lines) + "\n"


def assemble(bundle, output, *, draws=5000):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Reports are immutable; use a fresh directory.")
    units, panels = bundle["test_units"], bundle["panels"]
    engine = ScalarBootstrap(bundle["design"], units, draws=draws)
    arrays = {
        metric: np.array([[np.nan if row[metric] is None else row[metric]
                           for row in panels[f"run-{run:02d}"]] for run in range(6)])
        for metric in METRICS
    }
    arrays["plain_minus_name_content"] = arrays["plain_content"] - arrays["free_content"]
    arrays["numeric_minus_coded_confidence"] = arrays["numeric_confidence"] - arrays["coded_confidence"]
    arrays["free_alias_recovery"] = arrays["free_alias"] - arrays["free_content"]
    arrays["plain_alias_recovery"] = arrays["plain_alias"] - arrays["plain_content"]
    baseline = {}
    for metric in METRICS:
        values = [row[metric] for row in panels["original32B"] if row[metric] is not None]
        baseline[metric] = {"available": len(values), "total": len(units),
                            "mean": sum(values)/len(values) if values else None}
    main_tests, cell_reports, secondary, relation_results, moderation, leave_out = {}, {}, {}, {}, {}, {}
    family_results = {}
    bound_cells = {}
    new_keys = {r.key for r in EXTRA_RELATIONS}
    old_indices = [i for i, name in enumerate(engine.relations) if name not in new_keys]
    new_indices = [i for i, name in enumerate(engine.relations) if name in new_keys]
    primary = {"familiarity": ("entity", "fact"), "calibration_bias": ("entity",)}
    relation_metrics = {
        "familiarity": ("entity", "fact"),
        "calibration_bias": ("entity",),
        "free_content": ("high_minus_zero",),
        "plain_content": ("high_minus_zero",),
        "choice_strict": ("high_minus_zero",),
    }
    contrast_metrics = {
        "familiarity", "familiarity_generated", "free_strict", "free_content", "free_alias",
        "plain_strict", "plain_content", "plain_alias", "choice_strict", "choice_content",
        "numeric_confidence", "coded_confidence", "calibration_bias", "alias_calibration_bias",
        "coded_calibration_bias", "brier", "abstained", "truth_designated",
        "truth_alternative_mean", "plain_minus_name_content", "numeric_minus_coded_confidence",
        "free_alias_recovery", "plain_alias_recovery",
    }
    for metric, values in arrays.items():
        cells = engine.cells_for(values)
        cell_reports[metric] = []
        for c, label in enumerate(engine.cells):
            coef = np.zeros(6)
            coef[c] = 1
            summary = descriptive_interval(engine.contrast(cells, coef))
            summary.update(entity_dose=label[0], fact_dose=label[1],
                           available_observations=int(cells[2][:, :, c].sum()),
                           total_observations=6*len(units)//6)
            cell_reports[metric].append(summary)
        if metric in contrast_metrics:
            secondary[metric] = {
                name: descriptive_interval(engine.contrast(cells, coeff))
                for name, coeff in COEFFICIENTS.items()
            }
        for name in primary.get(metric, ()):
            key = metric + "_" + name
            main_tests[key] = summarize(*engine.contrast(cells, COEFFICIENTS[name]))
            leave_out[key] = {}
            for i, relation in enumerate(engine.relations):
                indices = [j for j in range(len(engine.relations)) if j != i]
                leave_out[key][relation] = descriptive_interval(
                    engine.contrast(cells, COEFFICIENTS[name], relation_indices=indices))
        for name in relation_metrics.get(metric, ()):
            key = metric + "_" + name
            relation_results[key] = {
                relation: descriptive_interval(engine.contrast(
                    cells, COEFFICIENTS[name], relation_indices=[i]))
                for i, relation in enumerate(engine.relations)
            }
            old = engine.contrast(cells, COEFFICIENTS[name], relation_indices=old_indices)
            new = engine.contrast(cells, COEFFICIENTS[name], relation_indices=new_indices)
            moderation[key] = {
                "old_eight": descriptive_interval(old), "added_eight": descriptive_interval(new),
                "added_minus_old": descriptive_interval(engine.difference(new, old)),
            }
            family_results[key] = {}
            for family in sorted(set(RELATION_FAMILIES.values())):
                indices = [i for i, r in enumerate(engine.relations) if RELATION_FAMILIES[r] == family]
                if indices:
                    point, _, runs = engine.contrast(cells, COEFFICIENTS[name], relation_indices=indices)
                    family_results[key][family] = {
                        "estimate": point if np.isfinite(point) else None,
                        "run_estimates": [float(x) if np.isfinite(x) else None for x in runs],
                        "relations": [engine.relations[i] for i in indices],
                        "scope": "Descriptive fixed-family summary, not inference over sampled relations.",
                    }
        if metric.endswith(("_lower", "_upper")):
            bound_cells[metric] = cells
    bounds = {}
    for metric in ("calibration_bias", "alias_calibration_bias", "brier", "familiarity_generated"):
        bounds[metric] = {
            name: engine.bounds(bound_cells[metric+"_lower"], bound_cells[metric+"_upper"], coeff)
            for name, coeff in COEFFICIENTS.items()
        }
    categories = {
        name: {kind: dict(Counter(r[kind] for r in panel)) for kind in ("free_category", "plain_category")}
        for name, panel in panels.items()
    }
    report = {
        "status": "complete_verified_expanded_behavioral_report",
        "models": 6, "baseline_checkpoints": 1, "test_units": len(units), "relations": engine.relations,
        "bootstrap_draws": draws, "bootstrap_seed_namespace": NAMESPACE,
        "primary_family": holm_family(main_tests), "cell_means": cell_reports,
        "secondary_contrasts": secondary, "relation_contrasts": relation_results,
        "original_vs_added_relations": moderation, "leave_one_relation_out": leave_out,
        "family_descriptive_contrasts": family_results,
        "missing_probability_bounds": bounds, "baseline": baseline,
        "response_categories": categories, "controls": control_statistics(bundle, draws),
        "checkpoint_proofs": bundle["checkpoint_proofs"], "inference_bindings": bundle["inference_bindings"],
        "training_policy_sha256": POLICY_SHA, "protocol_sha256": PROTOCOL_SHA, "tasks_sha256": TASKS_SHA,
        "analysis_source_sha256": {
            "analysis/" + name: file_digest(Path(__file__).with_name(name))
            for name in ("expanded_report.py", "expanded_inputs.py", "expanded_scoring.py",
                         "expanded_statistics.py", "followup_report.py", "development_followup.py")
        },
        "environment": environment_record(),
        "limits": [
            "Six-run inference is approximate; relation tasks are not a random sample of all relations.",
            "A bias contrast does not imply both overconfidence and underconfidence in absolute levels.",
            "Available-case numeric estimates are accompanied by full-cohort bounds and invalid rates.",
            "All completed runs retained; control failure limits interpretation rather than selecting runs.",
            "Original 7B studies remain under their original protocol.",
        ],
    }
    for name in ("design.py", "metrics.py", "relation_schema.py", "relations.py",
                 "relation_expansion.py", "ledger.py", "checkpoints.py", "io.py", "provenance.py"):
        report["analysis_source_sha256"]["exposurelab/" + name] = file_digest(
            Path(__file__).parent.parent / "exposurelab" / name)
    output.mkdir(parents=True)
    atomic_json(output / "report.json", report)
    write_jsonl(output / "unit-observations.jsonl",
                ({"model": name, **row} for name, panel in panels.items() for row in panel))
    (output / "README.md").write_text(render_summary(report))
    atomic_json(output / "complete.json", {
        "status": report["status"], "report_sha256": file_digest(output / "report.json"),
        "observations_sha256": file_digest(output / "unit-observations.jsonl"),
        "primary_family_status": report["primary_family"]["status"],
    })
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    bundle = verified_observations(a.study)
    assemble(bundle, a.output)


if __name__ == "__main__":
    main()
