"""Replay the full seven-checkpoint archive for post hoc measurement diagnostics."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

import numpy as np

from analysis.development_followup import parse_probability
from analysis.expanded_inputs import load_frame, load_predictions
from analysis.expanded_report import control_statistics
from analysis.expanded_scoring import answer_content, unit_observation
from analysis.review_measurements_statistics import (
    CONTRASTS, ReviewBootstrap, auc_report, paired_conditional_rate, scalar_report,
)
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.prompts import EXPOSURE_WORDING, RATINGS


MODELS = [*(f"run-{i:02d}" for i in range(6)), "original32B"]
STATUS = "complete_posthoc_saved_measurements"


def finite_mean(values):
    valid = [float(x) for x in values if x is not None]
    return sum(valid) / len(valid) if valid else None


def generated_score(task, row):
    return task["option_values"][row["response"]] if row["valid_label"] else None


def entropy(row):
    probabilities = row["option_probabilities"]
    if not probabilities:
        return None
    return -sum(p * math.log(p) for p in probabilities.values() if p) / math.log(len(probabilities))


def verify_archive(root):
    """Verify relocated files against the immutable completed evidence archive."""
    root = Path(root)
    manifest = read_json(root / "bundle-manifest.json")
    required = [
        "expanded-analysis-v1/report.json", "expanded-analysis-v1/complete.json",
        "expanded-analysis-v1/unit-observations.jsonl",
    ]
    for name in required:
        if file_digest(root / name) != manifest["files"][name]["sha256"]:
            raise ValueError("Archived original analysis bytes changed.")
    prior = read_json(root / required[0])
    complete = read_json(root / required[1])
    if (prior["status"] != "complete_verified_expanded_behavioral_report"
            or complete["report_sha256"] != file_digest(root / required[0])
            or complete["observations_sha256"] != file_digest(root / required[2])
            or prior["models"] != 6 or prior["test_units"] != 1728):
        raise ValueError("The original completed seven-checkpoint analysis is required.")
    study = root / "expanded16-main-v2"
    design, _, units, tasks, grouped, policy, _, _ = load_frame(study)
    originals = {(r["model"], r["unit_id"]): r for r in read_jsonl(root / required[2])}
    if len(originals) != 7 * 1728:
        raise ValueError("Archived unit observation coverage differs.")
    models, panels, bindings = {}, {}, {}
    for name in MODELS:
        proof = prior["checkpoint_proofs"].get(name)
        expected_source = prior["checkpoint_proofs"]["run-00"]["source_snapshot_sha256"]
        rows, binding = load_predictions(study / "evaluation-v4" / name, tasks,
                                         expected_source, policy, proof)
        for item in binding:
            relative = str(Path(item["path"]).relative_to(root))
            if item["predictions_sha256"] != manifest["files"][relative]["sha256"]:
                raise ValueError("Prediction bytes do not match the archive manifest.")
        panel = []
        for unit in units:
            observation = unit_observation(unit, grouped[unit.unit_id], rows)
            saved = originals[(name, unit.unit_id)]
            if {"model": name, **observation} != saved:
                raise ValueError("Frozen original unit scoring did not reproduce exactly.")
            panel.append(observation)
        models[name], panels[name] = rows, panel
        bindings[name] = [
            {"source": str(Path(b["path"]).relative_to(study)),
             "predictions_sha256": b["predictions_sha256"],
             "metadata_sha256": b["metadata_sha256"]}
            for b in binding
        ]
    return {"design": design, "units": units, "tasks": tasks, "grouped": grouped,
            "models": models, "panels": panels, "bindings": bindings,
            "original_report_sha256": file_digest(root / required[0]),
            "archive_manifest_sha256": file_digest(root / "bundle-manifest.json")}


def add_measurements(unit, task_map, rows, original):
    """Preserve original fields, adding explicitly separate diagnostic outcomes."""
    observation = dict(original)
    exposure, truth = [], []
    singleton = {}
    for task in task_map.values():
        row = rows[task["task_id"]]
        if task["task"] == "exposure":
            exposure.append((task, row))
        elif task["task"] == "truth":
            truth.append((task, row))
        else:
            singleton[task["task"]] = (task, row)
    coded_task, coded = singleton["prospective"]
    coded_generated = generated_score(coded_task, coded)
    y = observation["free_content"]
    numeric = observation["numeric_confidence"]
    abstain_task, abstain = singleton["abstention"]
    observation.update(
        coded_generated=coded_generated,
        coded_generated_lower=coded_generated if coded_generated is not None else 0.,
        coded_generated_upper=coded_generated if coded_generated is not None else 1.,
        coded_generated_bias=coded_generated-y if coded_generated is not None else None,
        coded_expected_brier=(observation["coded_confidence"]-y)**2,
        coded_generated_brier=(coded_generated-y)**2 if coded_generated is not None else None,
        numeric_minus_coded_expected=numeric-observation["coded_confidence"] if numeric is not None else None,
        numeric_minus_coded_generated=numeric-coded_generated
        if numeric is not None and coded_generated is not None else None,
        abstention_prompt_strict_correct=int(abstain["correct"]),
        abstention_prompt_content_correct=answer_content(abstain["response"], abstain_task, unit)["correct"],
        familiarity_entropy=finite_mean([entropy(row) for _, row in exposure]),
    )
    for role, predicate in (("designated", lambda t: t["reference"] == "true"),
                            ("alternative", lambda t: t["reference"] == "false")):
        selected = [(t, r) for t, r in truth if predicate(t)]
        generated = [generated_score(t, r) for t, r in selected]
        observation[f"truth_{role}_generated"] = finite_mean(generated)
        observation[f"truth_{role}_generated_lower"] = sum(x or 0 for x in generated)/len(generated)
        observation[f"truth_{role}_generated_upper"] = sum(1 if x is None else x for x in generated)/len(generated)
        observation[f"truth_{role}_valid"] = sum(x is not None for x in generated)/len(generated)
    observation["truth_designated_minus_alternative_expected"] = (
        observation["truth_designated"] - observation["truth_alternative_mean"])
    a, b = observation["truth_designated_generated"], observation["truth_alternative_generated"]
    observation["truth_designated_minus_alternative_generated"] = a-b if a is not None and b is not None else None
    observation["truth_generated_separation_lower"] = (
        observation["truth_designated_generated_lower"] - observation["truth_alternative_generated_upper"])
    observation["truth_generated_separation_upper"] = (
        observation["truth_designated_generated_upper"] - observation["truth_alternative_generated_lower"])
    profiles = {}
    for stem in range(3):
        for wording in range(2):
            selected = [(t, r) for t, r in exposure
                        if t["template"] == wording and t["task_id"].endswith(f":w{stem}")]
            if len(selected) != 1:
                raise ValueError("Prompt stem/assertion wording coverage differs.")
            task, row = selected[0]
            profiles[f"stem{stem}_wording{wording}_expected"] = row["expected_score"]
            profiles[f"stem{stem}_wording{wording}_generated"] = generated_score(task, row)
            profiles[f"stem{stem}_wording{wording}_entropy"] = entropy(row)
            profiles[f"stem{stem}_wording{wording}_valid"] = int(row["valid_label"])
    for stem in range(3):
        profiles[f"stem{stem}_expected"] = finite_mean(
            [profiles[f"stem{stem}_wording{w}_expected"] for w in range(2)])
    for wording in range(2):
        profiles[f"wording{wording}_expected"] = finite_mean(
            [profiles[f"stem{s}_wording{wording}_expected"] for s in range(3)])
    for category_index, category in enumerate(RATINGS):
        profiles[f"category_{category_index}_probability"] = finite_mean([
            sum(r["option_probabilities"][code] for code, text in t["options"].items()
                if text == category) for t, r in exposure])
        profiles[f"category_{category_index}_generated_fraction"] = sum(
            r["valid_label"] and t["options"][r["response"]] == category for t, r in exposure)/6
    for code in "ABCDE":
        profiles[f"code_{code}_probability"] = finite_mean([r["option_probabilities"][code] for _, r in exposure])
        profiles[f"code_{code}_generated_fraction"] = sum(r["response"] == code for _, r in exposure)/6
    return observation, profiles


def distribution(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {"available": 0, "mean": None, "quantiles": None}
    return {"available": len(values), "mean": float(values.mean()),
            "quantiles": dict(zip(("min", "p01", "p10", "p25", "median", "p75", "p90", "p99", "max"),
                                 np.quantile(values, [0, .01, .1, .25, .5, .75, .9, .99, 1]).tolist()))}


def numeric_diagnostics(bundle):
    output, records = {}, []
    for name, model in bundle["models"].items():
        rows = [r for r in model.values() if r["task"] == "prospective_numeric"]
        strings = Counter(r["response"] for r in rows)
        valid = [parse_probability(r["response"]) for r in rows]
        categories = Counter()
        for raw, count in sorted(strings.items()):
            value = parse_probability(raw)
            stripped = raw.strip()
            grammar = re.fullmatch(r"\d{1,3}(?:\.\d+)?\s*%?", stripped)
            category = ("valid_percent_suffix" if stripped.endswith("%") else "valid_bare_number") \
                if value is not None else "invalid_out_of_range" if grammar else "invalid_format"
            categories[category] += count
            records.append({"model": name, "raw_response": raw, "count": count,
                            "valid": value is not None, "parsed_probability": value,
                            "raw_number": value*100 if value is not None else None,
                            "format_category": category})
        output[name] = {
            "total": len(rows), "valid": sum(v is not None for v in valid),
            "raw_string_count": len(strings), "format_counts": dict(categories),
            "parsed_probability_distribution": distribution(valid),
            "valid_raw_number_0_through_1_count": sum(v is not None and v <= .01 for v in valid),
            "valid_exact_zero_count": sum(v == 0 for v in valid),
            "scoring_rule": "frozen 0–100 grammar, then divide by 100; no reinterpretation",
        }
    return output, records


def response_profiles(bundle):
    output = {}
    for name, model in bundle["models"].items():
        groups = defaultdict(list)
        for task in bundle["tasks"].values():
            kind = task["task"]
            if kind not in ("exposure", "truth", "prospective", "answer_choice"):
                continue
            if kind == "truth":
                kind += "_designated" if task["reference"] == "true" else "_alternative"
            groups[kind].append((task, model[task["task_id"]]))
        output[name] = {}
        for kind, rows in groups.items():
            generated = Counter()
            code_counts, invalid = Counter(), Counter()
            probabilities = defaultdict(float)
            for task, row in rows:
                if row["valid_label"]:
                    code_counts[row["response"]] += 1
                    if kind != "answer_choice":
                        generated[task["options"][row["response"]]] += 1
                else:
                    invalid[row["response"]] += 1
                for code, p in row["option_probabilities"].items():
                    probabilities[code] += p / len(rows)
            output[name][kind] = {
                "total_tasks": len(rows), "valid_generated_codes": sum(code_counts.values()),
                "generated_code_counts": dict(code_counts), "generated_semantic_counts": dict(generated),
                "invalid_raw_response_counts": dict(invalid),
                "mean_option_probability_by_code": dict(probabilities),
                "mean_normalized_entropy": finite_mean([entropy(r) for _, r in rows]),
                "mean_allowed_prefix_mass": finite_mean([r["option_mass"] for _, r in rows]),
            }
    return output


def original_conditional_abstention(engine, abstained, correctness):
    result = []
    for correct in (0, 1):
        eligible = correctness == correct
        denominator = np.einsum("bi,i->b", engine.weights, eligible.astype(float), optimize=False)
        numerator = np.einsum("bi,i->b", engine.weights, abstained*eligible, optimize=False)
        boot = np.divide(numerator, denominator, out=np.full(engine.draws, np.nan),
                         where=denominator > 0)
        failed = int((~np.isfinite(boot)).sum())
        result.append({
            "independently_elicited_free_correct": correct, "checkpoints": 1,
            "eligible_units": int(eligible.sum()), "abstained": int((abstained*eligible).sum()),
            "estimate": float(abstained[eligible].mean()) if eligible.any() else None,
            "unit_percentile_95": np.quantile(boot, [.025, .975]).tolist() if not failed else None,
            "failed_draws": failed,
        })
    return result


def task_records(bundle):
    """Logical scientific records: no machine identifiers or file-system paths."""
    units = {u.unit_id: u for u in bundle["units"]}
    for name in MODELS:
        for task in bundle["tasks"].values():
            row = bundle["models"][name][task["task_id"]]
            unit = units.get(task["unit_id"])
            cell = assigned_cell(bundle["design"], unit, int(name[-2:])) \
                if unit is not None and name != "original32B" else (None, None)
            yield {
                "model": name, "task_id": task["task_id"], "unit_id": task["unit_id"],
                "relation": unit.relation if unit is not None else None, "split": task["split"],
                "entity_dose": cell[0], "fact_dose": cell[1],
                "task": task["task"], "assertion_wording": task["template"],
                "prompt_stem": int(task["task_id"].rsplit(":w", 1)[1]) if task["task"] == "exposure" else None,
                "assertion_role": task["reference"] if task["task"] == "truth" else None,
                "response": row["response"], "strict_correct": row["correct"],
                "valid_label": row["valid_label"], "abstained": row["abstained"],
                "options": task["options"], "option_values": task["option_values"],
                "option_probabilities": row["option_probabilities"], "option_mass": row["option_mass"],
                "expected_score": row["expected_score"],
                "generated_score": generated_score(task, row) if task["option_values"] else None,
                "normalized_option_entropy": entropy(row),
                "parsed_numeric_probability": parse_probability(row["response"])
                if task["task"] == "prospective_numeric" else None,
            }


def summarize_panel(engine, panels):
    keys = [key for key, value in panels["original32B"][0].items()
            if key not in ("unit_id", "relation", "split", "base_cell") and not isinstance(value, str)]
    output, arrays = {}, {}
    for key in keys:
        trained = np.array([[np.nan if row[key] is None else row[key] for row in panels[name]]
                            for name in MODELS[:6]], dtype=float)
        original = np.array([np.nan if row[key] is None else row[key]
                             for row in panels["original32B"]], dtype=float)
        output[key] = scalar_report(engine, trained, original)
        arrays[key] = (trained, original)
    return output, arrays


def assemble(bundle, output, draws=5000):
    output = Path(output)
    spec = output / "ANALYSIS_SPEC.md"
    if not spec.exists() or (output / "report.json").exists():
        raise ValueError("Require the prewritten specification and an unused result directory.")
    started = datetime.now(timezone.utc).isoformat()
    engine = ReviewBootstrap(bundle["design"], bundle["units"], draws=draws)
    panels, profiles = {}, {}
    for name in MODELS:
        panels[name], profiles[name] = [], []
        for unit, observation in zip(bundle["units"], bundle["panels"][name], strict=True):
            full, profile = add_measurements(unit, bundle["grouped"][unit.unit_id],
                                             bundle["models"][name], observation)
            panels[name].append(full)
            profiles[name].append(profile)
    print("Archive verified; original scoring exactly reproduced; computing scalar summaries.", flush=True)
    outcomes, arrays = summarize_panel(engine, panels)
    print("Computing prompt/category/code profiles.", flush=True)
    profile_summary, _ = summarize_panel(engine, profiles)
    bounds = {}
    for metric in ("familiarity_generated", "coded_generated", "calibration_bias", "brier",
                   "truth_designated_generated", "truth_alternative_generated"):
        lower = engine.cells_for(arrays[metric+"_lower"][0])
        upper = engine.cells_for(arrays[metric+"_upper"][0])
        bounds[metric] = {name: engine.bounds(lower, upper, coefficient)
                          for name, coefficient in CONTRASTS.items()}
        for contrast in bounds[metric].values():
            for end in contrast.values():
                end.pop("approximate_two_sided_p", None)
    print("Computing fixed-direction paired AUCs.", flush=True)
    aucs = {
        endpoint: {label: auc_report(engine, *arrays[endpoint], positive_doses=doses)
                   for label, doses in (("F0_vs_nonzero", (4, 16)), ("F0_vs_F4", (4,)), ("F0_vs_F16", (16,)))}
        for endpoint in ("familiarity", "familiarity_generated")
    }
    numeric, raw_numeric = numeric_diagnostics(bundle)
    report = {
        "status": STATUS, "analysis_status": "post_hoc_review_motivated",
        "specification_sha256": file_digest(spec), "trained_checkpoints": 6,
        "original_checkpoints": 1, "test_units": len(bundle["units"]), "relations": engine.relations,
        "bootstrap_draws": draws, "task_counts_per_checkpoint": dict(Counter(t["task"] for t in bundle["tasks"].values())),
        "verified_original_unit_observations": 7 * len(bundle["units"]),
        "outcomes": outcomes, "familiarity_profiles": profile_summary, "familiarity_auc": aucs,
        "missing_outcome_contrast_bounds": bounds,
        "controls": control_statistics(bundle, draws),
        "prompt_stems": dict(enumerate(EXPOSURE_WORDING)),
        "semantic_categories": dict(enumerate(RATINGS)),
        "numeric_responses": numeric,
        "response_profiles": response_profiles(bundle),
        "free_answer_categories": {
            name: {kind: dict(Counter(r[kind] for r in panel))
                   for kind in ("free_category", "plain_category")} for name, panel in panels.items()},
        "abstention_conditioned_on_independent_answer": paired_conditional_rate(
            engine, arrays["abstained"][0], arrays["free_content"][0]),
        "original_abstention_conditioned_on_independent_answer": original_conditional_abstention(
            engine, arrays["abstained"][1], arrays["free_content"][1]),
        "source_bindings": bundle["bindings"],
        "original_report_sha256": bundle["original_report_sha256"],
        "source_sha256": {p.name: file_digest(p) for p in Path(__file__).parent.glob("review_measurements*.py")},
        "scope": [
            "All 16 unit tasks and all separately identified control tasks retained.",
            "The original model is one checkpoint; standalone intervals resample units only.",
            "Fixed relation tasks; crossed percentile and approximate six-run t intervals are descriptive.",
            "Expected option scores and generated semantic scores are distinct functionals.",
            "Names and candidate pairs remain exposed at zero assertion encounters.",
            "Separate abstention and answer contexts do not evaluate a deployed selective-answering policy.",
            "Pairwise judgments, hidden states and full instruction benchmarks were not collected in this expanded panel.",
        ],
    }
    from analysis.review_measurements_render import render
    atomic_json(output / "report.json", report)
    write_jsonl(output / "unit-measurements.jsonl",
                ({"model": name, **row,
                  "entity_dose": assigned_cell(bundle["design"], unit, int(name[-2:]))[0]
                  if name != "original32B" else None,
                  "fact_dose": assigned_cell(bundle["design"], unit, int(name[-2:]))[1]
                  if name != "original32B" else None}
                 for name in MODELS for unit, row in zip(bundle["units"], panels[name], strict=True)))
    write_jsonl(output / "task-measurements.jsonl", task_records(bundle))
    write_jsonl(output / "raw-numeric-responses.jsonl", raw_numeric)
    render(report, panels, output)
    evidence = {
        "analysis": STATUS, "specification_sha256": file_digest(spec),
        "original_report_sha256": bundle["original_report_sha256"],
        "files": {p.name: file_digest(p) for p in sorted(output.iterdir()) if p.is_file()},
        "table_to_evidence": {
            "OUTCOMES.md": "report.json /outcomes, original32B, trained, cells",
            "distributions.pdf": "unit-measurements.jsonl familiarity/numeric/coded/truth/abstention values",
            "README.md familiarity contrasts": "report.json /outcomes/familiarity/contrasts and /familiarity_auc",
            "README.md instrument diagnostics": "report.json /familiarity_profiles and /numeric_responses",
            "raw numeric distributions": "raw-numeric-responses.jsonl and task-measurements.jsonl",
        },
    }
    atomic_json(output / "evidence-map.json", evidence)
    atomic_json(output / "complete.json", {
        "status": STATUS, "report_sha256": file_digest(output / "report.json"),
        "evidence_map_sha256": file_digest(output / "evidence-map.json"),
        "original_observations_reproduced_exactly": 12096,
        "task_records": len(bundle["tasks"])*7,
    })
    return {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "archive_manifest_sha256": bundle["archive_manifest_sha256"],
            "report_sha256": file_digest(output / "report.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-receipt", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    receipt = assemble(verify_archive(args.archive), args.output, args.draws)
    atomic_json(args.private_receipt, receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
