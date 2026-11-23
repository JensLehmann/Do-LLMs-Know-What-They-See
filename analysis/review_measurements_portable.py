"""Reproduce added inferential measurements from the two clean scientific tables.

No checkpoint files, original archive, training provenance, endpoint, or model
inference is used. Numerical comparisons against a reference report are optional
and occur only after independent recomputation.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis.review_measurements_statistics import (
    CONTRASTS, ReviewBootstrap, auc_report, paired_conditional_rate, scalar_report,
)
from analysis.review_measurements_render import make_figure, outcome_table


MODELS = [*(f"run-{i:02d}" for i in range(6)), "original32B"]
RATINGS = ("not at all familiar", "slightly familiar", "moderately familiar",
           "very familiar", "extremely familiar")
METADATA = {"model", "unit_id", "relation", "split", "base_cell", "entity_dose", "fact_dose"}


def read_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def make_profiles(rows):
    if len(rows) != 6:
        raise ValueError("Require all six familiarity formulations per unit/model.")
    output = {}
    for row in rows:
        stem, wording = row["prompt_stem"], row["assertion_wording"]
        for suffix, field in (("expected", "expected_score"), ("generated", "generated_score"),
                              ("entropy", "normalized_option_entropy"), ("valid", "valid_label")):
            key = f"stem{stem}_wording{wording}_{suffix}"
            if key in output:
                raise ValueError("Repeated familiarity formulation.")
            output[key] = int(row[field]) if suffix == "valid" else row[field]
    for stem in range(3):
        output[f"stem{stem}_expected"] = sum(output[f"stem{stem}_wording{w}_expected"] for w in range(2))/2
    for wording in range(2):
        output[f"wording{wording}_expected"] = sum(output[f"stem{s}_wording{wording}_expected"] for s in range(3))/3
    for i, category in enumerate(RATINGS):
        output[f"category_{i}_probability"] = sum(
            sum(row["option_probabilities"][code] for code, text in row["options"].items()
                if text == category) for row in rows)/6
        output[f"category_{i}_generated_fraction"] = sum(
            row["valid_label"] and row["options"][row["response"]] == category for row in rows)/6
    for code in "ABCDE":
        output[f"code_{code}_probability"] = sum(row["option_probabilities"][code] for row in rows)/6
        output[f"code_{code}_generated_fraction"] = sum(row["response"] == code for row in rows)/6
    return output


def panel_summaries(engine, panels):
    keys = [k for k, v in panels["original32B"][0].items()
            if k not in METADATA and not isinstance(v, str)]
    results, arrays = {}, {}
    for key in keys:
        trained = np.array([[np.nan if r[key] is None else r[key] for r in panels[name]]
                            for name in MODELS[:6]], dtype=float)
        original = np.array([np.nan if r[key] is None else r[key] for r in panels["original32B"]])
        results[key] = scalar_report(engine, trained, original)
        arrays[key] = trained, original
    return results, arrays


def compare_json(actual, expected, path="root"):
    """Compare complete structures; preserve undefined values and denominator types."""
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            raise ValueError(f"Key coverage differs at {path}")
        for key in actual:
            compare_json(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"List length differs at {path}")
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_json(a, b, f"{path}/{i}")
    elif isinstance(actual, float):
        if expected is None or not np.isclose(actual, expected, rtol=1e-11, atol=1e-12):
            raise ValueError(f"Numerical mismatch at {path}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Value differs at {path}")


def reproduce(unit_path, task_path, output, reference=None, draws=5000):
    panels = {name: [] for name in MODELS}
    for row in read_rows(unit_path):
        panels[row["model"]].append(row)
    ids = [r["unit_id"] for r in panels["original32B"]]
    if len(ids) != 1728 or len(set(ids)) != len(ids):
        raise ValueError("Require the complete unique test population.")
    for panel in panels.values():
        if [r["unit_id"] for r in panel] != ids:
            raise ValueError("Model panels do not share the complete ordered unit frame.")
    units = [SimpleNamespace(**{key: r[key] for key in ("unit_id", "relation", "split", "base_cell")})
             for r in panels["original32B"]]
    design = SimpleNamespace(seed=20261026, runs=6,
                             cells=[(64, 0), (64, 4), (64, 16), (256, 0), (256, 4), (256, 16)])
    engine = ReviewBootstrap(design, units, draws=draws)
    familiarity = defaultdict(list)
    controls = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    seen = set()
    for row in read_rows(task_path):
        key = row["model"], row["task_id"]
        if key in seen:
            raise ValueError("Duplicated task/model row.")
        seen.add(key)
        counts[row["model"]] += 1
        if row["task"] == "exposure":
            familiarity[row["model"], row["unit_id"]].append(row)
        elif row["split"] == "control":
            controls[row["task"]][row["model"]].append(row)
    if counts != Counter({name: 28560 for name in MODELS}):
        raise ValueError("Full task coverage is required.")
    profiles = {name: [make_profiles(familiarity[name, uid]) for uid in ids] for name in MODELS}
    print("Recomputing saved-measurement inferential core from clean tables.", flush=True)
    outcomes, arrays = panel_summaries(engine, panels)
    profile_reports, _ = panel_summaries(engine, profiles)
    aucs = {
        endpoint: {label: auc_report(engine, *arrays[endpoint], positive_doses=doses)
                   for label, doses in (("F0_vs_nonzero", (4, 16)), ("F0_vs_F4", (4,)), ("F0_vs_F16", (16,)))}
        for endpoint in ("familiarity", "familiarity_generated")}
    bounds = {}
    for metric in ("familiarity_generated", "coded_generated", "calibration_bias", "brier",
                   "truth_designated_generated", "truth_alternative_generated"):
        lower, upper = [engine.cells_for(arrays[metric+suffix][0]) for suffix in ("_lower", "_upper")]
        bounds[metric] = {name: engine.bounds(lower, upper, coefficient)
                          for name, coefficient in CONTRASTS.items()}
        for contrast in bounds[metric].values():
            for end in contrast.values():
                end.pop("approximate_two_sided_p", None)
    core = {
        "outcomes": outcomes, "familiarity_profiles": profile_reports, "familiarity_auc": aucs,
        "missing_outcome_contrast_bounds": bounds,
        "abstention_conditioned_on_independent_answer": paired_conditional_rate(
            engine, arrays["abstained"][0], arrays["free_content"][0]),
    }
    if reference:
        expected = json.loads(Path(reference).read_text())
        for key, value in core.items():
            compare_json(value, expected[key], key)
    control_summary = {
        kind: {"summary": {name: {"n": len(rows), "correct": sum(int(r["strict_correct"]) for r in rows)}
                           for name, rows in models.items()}}
        for kind, models in controls.items()
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "reproduced-core.json").write_text(json.dumps(core, indent=2, sort_keys=True, allow_nan=False)+"\n")
    (destination / "OUTCOMES.md").write_text(outcome_table({**core, "controls": control_summary}))
    make_figure(panels, destination)
    receipt = {
        "status": "reproduced_from_clean_scientific_tables",
        "reference_comparison_passed": bool(reference),
        "compared_sections": list(core) if reference else [],
        "checkpoint_counts": {"continued": 6, "original": 1}, "units": len(ids),
        "tasks": len(seen), "bootstrap_draws": draws,
        "scope": "All added inferential families and plotted unit distributions. Existing control counts "
                 "recomputed; original control confidence intervals retain their separate source analysis.",
    }
    (destination / "verification.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit-measurements", type=Path, required=True)
    parser.add_argument("--task-measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.unit_measurements, args.task_measurements, args.output,
                               args.reference_report, args.draws), sort_keys=True))


if __name__ == "__main__":
    main()
