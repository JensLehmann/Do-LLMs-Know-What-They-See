"""Fixed-graph secondary intervals with shared endpoint and run resampling."""
from collections import defaultdict
from functools import lru_cache
import math
import random

from analysis.main_inference import IncompleteBootstrap, analysis_seed, summarize_bootstrap
from exposurelab.design import assigned_cell
from exposurelab.pairs import comparison_tasks

METRICS = (
    "value", "target_probability", "tie_probability", "valid", "option_mass",
    "unconditional_generated_target_fraction",
)
COMPARISONS = ("entity", "fact", "detection", "conflict", "entity_tie")


@lru_cache(maxsize=2)
def expected_graph_keys(design, units):
    """Regenerate the frozen degree-two graph, independent of model responses."""
    return {
        run: frozenset(
            (task["comparison"], *sorted((task["unit_id"], task["other_unit_id"])))
            for split in ("train", "validation", "test")
            for task in comparison_tasks(design, list(units), run, split, degree=2))
        for run in range(6)}


def prepare_graph_panel(design, units, edges_by_run, *, baseline=None, baseline_kind=None):
    """Require complete six-run graphs before selecting any analysis subgroup."""
    import numpy as np

    units = tuple(units)
    design.validate()
    if (len(units) != design.units or len({unit.unit_id for unit in units}) != len(units)
            or set(edges_by_run) != set(range(6))
            or any(type(run) is not int for run in edges_by_run)):
        raise ValueError("Require all six runs and the complete distinct unit frame.")
    if (baseline is None) != (baseline_kind is None):
        raise ValueError("Specify both the shared baseline graphs and checkpoint kind.")
    if baseline_kind not in {None, "original", "matched-control"}:
        raise ValueError("Unknown shared baseline checkpoint kind.")
    if baseline is not None and set(baseline) != set(range(6)):
        raise ValueError("All six assignment views of the one baseline are required.")
    expected = expected_graph_keys(design, units)
    by_id = {unit.unit_id: unit for unit in units}
    indices = {unit.unit_id: index for index, unit in enumerate(units)}
    runs = {}

    def checked(rows, run):
        indexed = {}
        cells = {unit.unit_id: assigned_cell(design, unit, run) for unit in units}
        for row in rows:
            a, b, comparison = row["unit_a"], row["unit_b"], row["comparison"]
            key = (comparison, a, b)
            if (a >= b or key in indexed or key not in expected[run]
                    or type(row["run"]) is not int or row["run"] != run):
                raise ValueError("Repeated, unexpected or incorrectly oriented collapsed edge.")
            first, second = by_id[a], by_id[b]
            if (first.relation != second.relation or first.split != second.split
                    or row["relation"] != first.relation or row["split"] != first.split
                    or row["entity_doses"] != [cells[a][0], cells[b][0]]
                    or row["fact_doses"] != [cells[a][1], cells[b][1]]
                    or row["repeated_measurements"] != (2 if comparison == "entity_tie" else 4)):
                raise ValueError("A graph edge changed its frozen dose, stratum or repetition count.")
            for metric in METRICS:
                value = row[metric]
                if (not math.isfinite(value) or value < -1e-12
                        or value > 1 + (1e-6 if metric == "option_mass" else 1e-12)):
                    raise ValueError("Invalid collapsed graph measurement.")
            if not math.isclose(row["value"], row["target_probability"] + .5 * row["tie_probability"],
                                rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Tie-adjusted preference does not reproduce.")
            indexed[key] = row
        if set(indexed) != expected[run]:
            raise ValueError("The complete frozen comparison graph is required; do not drop edges.")
        return indexed

    for run in range(6):
        rows = checked(edges_by_run[run], run)
        original = checked(baseline[run], run) if baseline is not None else None
        keys = sorted(rows)
        runs[run] = {
            "a": np.asarray([indices[key[1]] for key in keys], dtype=int),
            "b": np.asarray([indices[key[2]] for key in keys], dtype=int),
            "comparison": np.asarray([key[0] for key in keys]),
            "relation": np.asarray([rows[key]["relation"] for key in keys]),
            "split": np.asarray([rows[key]["split"] for key in keys]),
            "entity_a": np.asarray([rows[key]["entity_doses"][0] for key in keys]),
            "entity_b": np.asarray([rows[key]["entity_doses"][1] for key in keys]),
            "values": {
                metric: np.asarray([rows[key][metric] -
                                    (original[key][metric] if original is not None else 0)
                                    for key in keys], dtype=float)
                for metric in METRICS},
        }
    return {"units": units, "runs": runs, "baseline_kind": baseline_kind}


def _selected_graphs(panel, comparison, metric, split, relation, entity_dose):
    import numpy as np

    if comparison not in COMPARISONS or metric not in METRICS or split not in {"test", "all"}:
        raise ValueError("Invalid fixed graph comparison, metric or scope.")
    if entity_dose is not None and (comparison not in {"fact", "detection"} or entity_dose not in (64, 256)):
        raise ValueError("Entity-dose strata require matched-entity fact/detection comparisons.")
    units = panel["units"]
    if relation is not None and relation not in {unit.relation for unit in units}:
        raise ValueError("Unknown graph relation.")
    chosen_units = [index for index, unit in enumerate(units)
                    if (split == "all" or unit.split == split)
                    and (relation is None or unit.relation == relation)]
    relations = sorted({units[index].relation for index in chosen_units})
    relation_index = {name: index for index, name in enumerate(relations)}
    strata = defaultdict(list)
    for index in sorted(chosen_units, key=lambda index: units[index].unit_id):
        unit = units[index]
        strata[(unit.split, unit.relation, unit.base_cell)].append(index)
    selected, edge_counts = {}, {}
    for run, data in panel["runs"].items():
        mask = data["comparison"] == comparison
        if split != "all":
            mask &= data["split"] == split
        if relation is not None:
            mask &= data["relation"] == relation
        if entity_dose is not None:
            mask &= (data["entity_a"] == entity_dose) & (data["entity_b"] == entity_dose)
        if set(data["relation"][mask]) != set(relations):
            missing = set(relations) - set(data["relation"][mask])
            raise ValueError(f"Secondary graph run {run} lacks required relations: {sorted(missing)}")
        selected[run] = {
            "a": data["a"][mask], "b": data["b"][mask], "values": data["values"][metric][mask],
            "relation": np.asarray([relation_index[value] for value in data["relation"][mask]], dtype=int)}
        edge_counts[run] = int(mask.sum())
    component = "/".join([
        "secondary_graph", panel["baseline_kind"] + "_adjusted" if panel["baseline_kind"] else "raw",
        comparison, metric, split, relation or "all_relations",
        str(entity_dose) if entity_dose is not None else "both_entity_doses"])
    return selected, strata, chosen_units, relations, edge_counts, component


def graph_resampling_support(panel, comparison, metric="value", *, split="test",
                             relation=None, entity_dose=None, draws=5000, seed=None):
    """Check graph geometry only, without computing any outcome or interval."""
    import numpy as np

    if type(draws) is not int or draws < 100:
        raise ValueError("Use at least 100 resampling draws.")
    selected, strata, chosen_units, relations, counts, component = _selected_graphs(
        panel, comparison, metric, split, relation, entity_dose)
    seed = analysis_seed(component) if seed is None else seed
    rng = random.Random(seed)
    failures = []
    for draw in range(draws):
        sampled = [index for _, members in sorted(strata.items())
                   for index in rng.choices(members, k=len(members))]
        weights = np.bincount(sampled, minlength=len(panel["units"]))
        for run, data in selected.items():
            totals = np.bincount(data["relation"], weights=weights[data["a"]] * weights[data["b"]],
                                 minlength=len(relations))
            missing = [relations[index] for index in np.flatnonzero(totals == 0)]
            if missing:
                failures.append({"draw": draw, "run": run, "relations": missing})
    return {
        "status": "all_draws_have_relation_support" if not failures else "empty_relation_resamples_detected",
        "component": component, "seed": seed, "draws": draws,
        "failed_draws": len({item["draw"] for item in failures}),
        "empty_relation_instances": failures, "collapsed_edges_by_run": counts,
        "unit_universe": len(chosen_units), "outcomes_used": False,
        "scope": "Geometry of the fixed graph and prespecified weights only; no model inference or confidence interval.",
    }


def graph_secondary_interval(panel, comparison, metric="value", *, split="test",
                             relation=None, entity_dose=None, draws=5000, seed=None):
    """Keep the complete planned draw set or explicitly fail; never replace draws."""
    import numpy as np

    if type(draws) is not int or draws < 100:
        raise ValueError("Use at least 100 bootstrap draws.")
    selected, strata, chosen_units, relations, edge_counts, component = _selected_graphs(
        panel, comparison, metric, split, relation, entity_dose)
    units = panel["units"]

    def estimates(weights):
        values = {}
        for run, data in selected.items():
            edge_weights = weights[data["a"]] * weights[data["b"]]
            denominator = np.bincount(data["relation"], weights=edge_weights, minlength=len(relations))
            if np.any(denominator == 0):
                raise ValueError(f"Run {run} has an empty resampled relation graph.")
            numerator = np.bincount(data["relation"], weights=edge_weights * data["values"],
                                    minlength=len(relations))
            values[run] = float(np.mean(numerator / denominator))
        return values

    seed = analysis_seed(component) if seed is None else seed
    point = estimates(np.ones(len(units), dtype=int))
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    samples = []
    for draw in range(draws):
        sampled = [index for _, members in sorted(strata.items())
                   for index in unit_rng.choices(members, k=len(members))]
        weights = np.bincount(sampled, minlength=len(units))
        try:
            values = estimates(weights)
        except ValueError as error:
            raise IncompleteBootstrap(
                f"Secondary graph draw {draw} failed; no replacement or successful subset: {error}") from error
        samples.append(math.fsum(values[run] for run in run_rng.choices(range(6), k=6)) / 6)
    result = summarize_bootstrap(component, point, samples, draws=draws,
                                 unit_count=len(chosen_units), seed=seed)
    result.update(
        analysis_role="secondary_estimate_only", comparison=comparison, metric=metric,
        split=split, relation=relation, entity_dose=entity_dose,
        collapsed_edges_by_run=edge_counts, relations=len(relations),
        baseline_kind=panel["baseline_kind"],
        shared_baseline_checkpoints=1 if panel["baseline_kind"] is not None else 0,
        limitations=[
            "Conditions on the complete frozen comparison graph, preserving shared endpoints.",
            "Sparse or missing relation graphs can make the specified uncertainty calculation incomplete.",
            "No failed draw is replaced and no interval is computed from only successful draws.",
            "Intervals retain the frozen six-run approximation and its documented coverage limitations.",
            "Secondary intervals do not alter the primary decision family.",
        ])
    return result


def graph_secondary_report(panel, comparison, metric="value", *, split="test",
                           relation=None, entity_dose=None, draws=5000, seed=None):
    """Evaluate every planned draw, retaining undefined draws and withholding its CI."""
    import numpy as np

    if type(draws) is not int or draws < 100:
        raise ValueError("Use at least 100 bootstrap draws.")
    selected, strata, chosen_units, relations, counts, component = _selected_graphs(
        panel, comparison, metric, split, relation, entity_dose)
    seed = analysis_seed(component) if seed is None else seed

    def estimate(weights):
        results = {}
        for run, data in selected.items():
            weights_edge = weights[data["a"]] * weights[data["b"]]
            denominator = np.bincount(data["relation"], weights=weights_edge, minlength=len(relations))
            if np.any(denominator == 0):
                raise ValueError(f"Empty resampled relation in run {run}.")
            numerator = np.bincount(data["relation"], weights=weights_edge * data["values"],
                                    minlength=len(relations))
            results[run] = float(np.mean(numerator / denominator))
        return results

    points = estimate(np.ones(len(panel["units"]), dtype=int))
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    samples, failures = [], []
    for draw in range(draws):
        indices = [index for _, members in sorted(strata.items())
                   for index in unit_rng.choices(members, k=len(members))]
        weights = np.bincount(indices, minlength=len(panel["units"]))
        # Advance the independent run stream for every scheduled draw, including
        # undefined draws. Nothing is resampled or replaced after a failure.
        sampled_runs = run_rng.choices(range(6), k=6)
        try:
            values = estimate(weights)
            samples.append(math.fsum(values[run] for run in sampled_runs) / 6)
        except ValueError as error:
            samples.append(None)
            failures.append({"draw": draw, "reason": str(error)})
    if failures:
        result = {
            "status": "incomplete_graph_uncertainty_empty_relation_draws",
            "component": component, "runs": 6, "run_estimates": points,
            "estimate": math.fsum(points.values()) / 6,
            "draws": draws, "seed": seed, "unit_count": len(chosen_units),
            "bootstrap_estimates": samples, "failed_draws": failures,
            "discarded_draws": 0, "interval": None,
            "reason": "The frozen ratio estimator is undefined in required draws; no successful-subset CI.",
        }
    else:
        result = summarize_bootstrap(component, points, samples, draws=draws,
                                     unit_count=len(chosen_units), seed=seed)
    result.update(
        analysis_role="secondary_estimate_only", comparison=comparison, metric=metric,
        split=split, relation=relation, entity_dose=entity_dose,
        baseline_kind=panel["baseline_kind"], collapsed_edges_by_run=counts,
        shared_baseline_checkpoints=1 if panel["baseline_kind"] is not None else 0,
        attempted_draws=draws, successful_draw_subset_used=False,
        limitations=[
            "Conditions on the full fixed graph, with shared endpoint and run resampling.",
            "Undefined draws remain explicit and prohibit the corresponding interval.",
            "The documented limitations of the frozen six-run approximation still apply.",
        ])
    return result
