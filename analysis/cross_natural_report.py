"""Render completed, hash-bound cross-family results without fitting models."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


MODELS = {
    "olmoe": ("OLMoE 0125 Instruct", "v4_olmoe-0125-1b-7b-instruct_llama"),
    "pythia": ("Pythia 6.9B", "v4_piletrain_llama"),
}
METHODS = {
    "assertion_probe": "Assertion probe",
    "entity_cue_probe": "Entity-name cue",
    "likelihood": "Likelihood",
    "counts_and_covariates": "Counts + retrieval",
}
ANALYSIS_FILES = {
    "predictive-results.json", "draws.jsonl", "input-binding.json", "coverage.json",
    "paired-control-gaps.json", "observed-context-diagnostic.json", "environment.json",
}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_or_none(value):
    require(value is None or (type(value) in (int, float) and math.isfinite(value)),
            "A reported metric must be finite or explicitly unavailable.")
    return value


def interval_fields(record, estimate):
    require(record["estimate"] == estimate, "Point and interval estimates differ.")
    require(record["draws"] == 1000, "Expected the complete 1,000-draw analysis.")
    defined, undefined = record["defined_draws"], record["undefined_draws"]
    require(type(defined) is int and type(undefined) is int
            and min(defined, undefined) >= 0 and defined + undefined == 1000,
            "Invalid interval draw counts.")
    ci = record["normal_95"]
    if ci is None:
        require(record["status"] == "interval_undefined_no_draws_discarded"
                and (estimate is None or undefined > 0),
                "A missing interval requires an explicit undefined outcome.")
        return {"ci_low": None, "ci_high": None, "undefined_draws": undefined}
    require(record["status"] == "complete" and undefined == 0 and estimate is not None,
            "Incomplete draws cannot supply an interval.")
    require(isinstance(ci, list) and len(ci) == 2, "Expected a two-endpoint interval.")
    require(all(type(x) in (int, float) and math.isfinite(x) for x in ci)
            and ci[0] <= ci[1], "Invalid interval endpoints.")
    return {"ci_low": ci[0], "ci_high": ci[1], "undefined_draws": 0}


def checked_inputs(analysis_dir, profile_dir, analysis_policy_sha, profile_policy_sha):
    """Reject incomplete runs and bind every input used by the report."""
    analysis_dir, profile_dir = Path(analysis_dir), Path(profile_dir)
    complete = read_json(analysis_dir / "complete.json")
    require(complete["status"] ==
            "cross_family_natural_analysis_complete_with_explicit_unavailable_metrics",
            "The own-index analysis has not completed.")
    require(complete["policy_sha256"] == analysis_policy_sha, "Analysis policy mismatch.")
    require(set(complete["files_sha256"]) == ANALYSIS_FILES, "Incomplete output manifest.")
    require(not complete["point_failures"] and not complete["failed_draws"],
            "Failed fits require inspection before preparing a final results table.")
    for name, expected in complete["files_sha256"].items():
        require(file_sha(analysis_dir / name) == expected, f"Changed analysis file: {name}")
    profiles_complete = read_json(profile_dir / "complete.json")
    require(profiles_complete["status"] == "cross_corpus_profiles_complete"
            and profiles_complete["policy_sha256"] == profile_policy_sha,
            "Corpus profiles are incomplete or have a different policy.")
    require(set(profiles_complete["reports_sha256"]) == set(MODELS),
            "Both own-index corpus profiles are required.")
    profiles = {}
    for model, expected in profiles_complete["reports_sha256"].items():
        path = profile_dir / (model + ".json")
        require(file_sha(path) == expected, f"Changed corpus profile: {model}")
        profiles[model] = read_json(path)
    report = read_json(analysis_dir / "predictive-results.json")
    require(report["status"] == "cross_family_full_refit_computation_complete"
            and report["draws"] == 1000 and not report["point_failures"]
            and not report["failed_draws"] and set(report["points"]) == set(MODELS),
            "The complete two-model refit report is required.")
    with (analysis_dir / "draws.jsonl").open() as f:
        draws = [json.loads(line) for line in f if line.strip()]
    require(len(draws) == 1000 and {d["draw"] for d in draws} == set(range(1000))
            and all(not d["failures"] for d in draws),
            "Draw identities are incomplete, duplicated or failed.")
    return {
        "report": report, "profiles": profiles,
        "bindings": read_json(analysis_dir / "input-binding.json"),
        "coverage": read_json(analysis_dir / "coverage.json"),
        "observed": read_json(analysis_dir / "observed-context-diagnostic.json"),
        "gaps": read_json(analysis_dir / "paired-control-gaps.json"),
        "provenance": {
            "analysis_complete_sha256": file_sha(analysis_dir / "complete.json"),
            "profile_complete_sha256": file_sha(profile_dir / "complete.json"),
            "analysis_policy_sha256": analysis_policy_sha,
            "profile_policy_sha256": profile_policy_sha,
            "analysis_files_sha256": complete["files_sha256"],
            "profiles_sha256": profiles_complete["reports_sha256"],
        },
    }


def summarize(inputs):
    report = inputs["report"]
    coverage_rows, readout_rows, gap_rows = [], [], []
    for model, (label, index) in MODELS.items():
        binding = inputs["bindings"]["models"][model]
        require(binding["corpus_index"] == index, "Wrong model/index association.")
        coverage, profile = inputs["coverage"][model], inputs["profiles"][model]
        require(coverage["units"] == 1577
                and profile["coverage"]["measurement_candidates"] == 1577,
                "The frozen 1,577-candidate frame is required.")
        for split, size in (("train", 395), ("validation", 395), ("test", 787)):
            counts = coverage["splits"][split]
            require(set(counts) <= {"affirmative", "not_detected"}
                    and all(type(n) is int and n >= 0 for n in counts.values())
                    and sum(counts.values()) == size, f"Changed {split} frame.")
        test_positive = coverage["splits"]["test"].get("affirmative", 0)
        observed = inputs["observed"][model]
        require(0 <= test_positive == observed["affirmative"]
                <= observed["test_candidates_with_context"] <= 787,
                "Inconsistent observed-context denominator.")
        coverage_rows.append({
            "model": model, "model_label": label, "corpus_index": index,
            "distinct_queries": profile["distinct_completed_queries"],
            "test_candidates": 787, "test_detected_positive": test_positive,
            "test_with_context": observed["test_candidates_with_context"],
            "accessible_document_records": profile["coverage"]["accessible_document_records"],
            "unique_identified_documents": profile["unique_identified_documents"],
        })
        point = report["points"][model]["metrics"]
        for method in METHODS:
            key = "readout/auc/" + method
            estimate = finite_or_none(point[key])
            row = {
                "model": model, "method": method, "auc": estimate,
                **interval_fields(report["results"][model + "/" + key], estimate),
                "observed_context_auc": finite_or_none(observed["auc"][method]["primary"]),
            }
            if method in ("assertion_probe", "likelihood"):
                transfer = "readout/transfer_auc/" + method
                row["transfer_auc"] = finite_or_none(point[transfer])
                row.update({"transfer_" + k: v for k, v in interval_fields(
                    report["results"][model + "/" + transfer], point[transfer]).items()})
            readout_rows.append(row)
        for baseline in ("entity_cue_probe", "counts_and_covariates", "likelihood"):
            record = inputs["gaps"][model + "/probe_minus_" + baseline]
            a, b = point["readout/auc/assertion_probe"], point["readout/auc/" + baseline]
            estimate = a - b if a is not None and b is not None else None
            gap_rows.append({
                "model": model, "comparison": "probe_minus_" + baseline,
                "difference": finite_or_none(estimate), **interval_fields(record, estimate),
            })
    return {
        "scope": "Secondary own-index prediction on the frozen candidate frame.",
        "coverage": coverage_rows, "readouts": readout_rows, "paired_gaps": gap_rows,
        "annotation_status": inputs["bindings"]["annotation_status"],
        "provenance": inputs["provenance"],
        "limitations": [
            "Verbal comparisons are unavailable after failed counting controls.",
            "Each model uses its own evidence labels; models and indexes are not pooled.",
            "The target is detected annotated evidence, not verified training consumption.",
            "Observed-context AUCs reuse full-frame fits without retuning or subset intervals.",
            "Undefined intervals remain unavailable; no successful-draw-only interval is used.",
            "Centered intervals are reported unchanged, including endpoints outside [0,1].",
        ],
    }


def format_auc(row):
    if row["auc"] is None:
        return "Unavailable"
    if row["ci_low"] is None:
        return f"{row['auc']:.3f} [CI unavailable]"
    return f"{row['auc']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


def latex_table(summary):
    rows = [r"\begin{table}[tb]", r"\centering", r"\small",
            r"\begin{tabularx}{\linewidth}{@{}lXXXX@{}}", r"\toprule",
            "Model & " + " & ".join(METHODS.values()) + r" \\", r"\midrule"]
    by_method = {(r["model"], r["method"]): r for r in summary["readouts"]}
    for model, (label, _) in MODELS.items():
        rows.append(label + " & " + " & ".join(
            format_auc(by_method[model, method]) for method in METHODS) + r" \\")
    rows.extend([
        r"\bottomrule", r"\end{tabularx}",
        r"\caption{Own-index detected-evidence AUC on the same 787 test candidates. "
        r"Unadjusted 95\% intervals use 1,000 complete entity/alias-block refits. "
        r"Each model uses its own corpus labels and counts. Counts + retrieval includes "
        r"evidence-availability covariates. Verbal comparisons remain unavailable after "
        r"the fixed counting controls fail; undefined intervals are retained explicitly.}",
        r"\label{tab:cross-natural-results}", r"\end{table}", "",
    ])
    return "\n".join(rows)


def write_report(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for name in ("coverage", "readouts", "paired_gaps"):
        rows = summary[name]
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (output / "table.tex").write_text(latex_table(summary))
    manifest = {
        "status": "cross_natural_report_rendered_no_new_fits",
        "source_sha256": file_sha(__file__),
        "files_sha256": {p.name: file_sha(p) for p in sorted(output.iterdir())},
        "inputs": summary["provenance"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--analysis-policy-sha", required=True)
    parser.add_argument("--profile-policy-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = checked_inputs(args.analysis_dir, args.profile_dir,
                            args.analysis_policy_sha, args.profile_policy_sha)
    write_report(summarize(inputs), args.output)


if __name__ == "__main__":
    main()
