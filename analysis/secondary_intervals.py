"""Crossed uncertainty for scalar secondary outcomes, with one shared baseline.

This module produces estimates and intervals, never additional primary decisions.
Predictive/readout uncertainty still requires complete classifier refits elsewhere.
"""

from collections import defaultdict
import math
import random

from analysis.crossed_intervals import factorial_coefficients
from analysis.main_inference import analysis_seed, summarize_bootstrap
from exposurelab.design import assigned_cell


def _index(rows, units, metric, *, run=None):
    rows = list(rows)
    indexed = {row["unit_id"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != {unit.unit_id for unit in units}:
        raise ValueError("Every checkpoint must contain the complete, unique unit frame.")
    for unit in units:
        row = indexed[unit.unit_id]
        if (row["split"], row["relation"], row["base_cell"]) != (
                unit.split, unit.relation, unit.base_cell):
            raise ValueError("A checkpoint observation changed its unit identity.")
        if run is not None and (type(row["run"]) is not int or row["run"] != run):
            raise ValueError("A treatment observation changed its assignment identity.")
        value = row[metric]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("The entire scalar outcome panel must be finite.")
    return indexed


def scalar_secondary_interval(design, units, treatment_rows, metric, contrast, *,
                              split="test", relation=None, entity_dose=None, fact_dose=None,
                              baseline_rows=None, baseline_kind=None, draws=5000):
    """Use the fixed six assignments and shared stratified unit weights.

    Input panels must include every design unit even for a subgroup analysis.
    A baseline is one checkpoint's unit vector. It is subtracted before either
    run or unit resampling, so it never receives six independent noise draws.
    The caller must bind these observations to verified checkpoint provenance.
    """
    import numpy as np

    design.validate()
    units = list(units)
    if (len(units) != design.units or len({unit.unit_id for unit in units}) != design.units
            or set(treatment_rows) != set(range(6))
            or any(type(run) is not int for run in treatment_rows)):
        raise ValueError("All six treatments and the complete distinct design frame are required.")
    if (type(draws) is not int or draws < 100 or split not in {"test", "all"}
            or not isinstance(metric, str) or not metric):
        raise ValueError("Use a named scalar outcome, test/all scope and at least 100 draws.")
    if entity_dose is not None and entity_dose not in design.entity_doses:
        raise ValueError("Unknown entity-dose stratum.")
    if fact_dose is not None and fact_dose not in design.fact_doses:
        raise ValueError("Unknown fact-dose stratum.")
    if fact_dose is not None and contrast != "mean":
        raise ValueError("A fixed fact-dose cell supports a mean, not a between-dose contrast.")
    if relation is not None and relation not in {unit.relation for unit in units}:
        raise ValueError("Unknown relation.")
    if (baseline_rows is None) != (baseline_kind is None):
        raise ValueError("Specify both the shared baseline rows and checkpoint kind.")
    if baseline_kind not in {None, "original", "matched-control"}:
        raise ValueError("A shared baseline is the original or single matched-control checkpoint.")
    panels = {run: _index(rows, units, metric, run=run)
              for run, rows in treatment_rows.items()}
    original = _index(baseline_rows, units, metric) if baseline_rows is not None else None
    for run, indexed in panels.items():
        for unit in units:
            if tuple(indexed[unit.unit_id]["cell"]) != assigned_cell(design, unit, run):
                raise ValueError("An exposure cell differs from the fixed assignment.")
    selected = sorted(
        (unit for unit in units if (split == "all" or unit.split == "test")
         and (relation is None or unit.relation == relation)), key=lambda unit: unit.unit_id)
    if not selected:
        raise ValueError("The requested secondary subgroup is empty.")
    cells = [cell for cell in design.cells if (entity_dose is None or cell[0] == entity_dose)
             and (fact_dose is None or cell[1] == fact_dose)]
    if contrast == "mean":
        coefficients = {cell: 1 / len(cells) for cell in cells}
    elif contrast in factorial_coefficients(design.entity_doses, design.fact_doses):
        coefficients = factorial_coefficients(design.entity_doses, design.fact_doses)[contrast]
        if entity_dose is not None:
            if contrast not in {"fact", "acquisition_high_vs_zero"}:
                raise ValueError("Entity and interaction contrasts need both entity doses.")
            coefficients = {cell: 2 * value for cell, value in coefficients.items()
                            if cell[0] == entity_dose}
    else:
        raise ValueError("Unknown prespecified scalar secondary contrast.")

    # Cell membership is a function of base cell and run. Stratification fixes
    # every cell denominator in every draw, allowing this exact linear form.
    contribution = np.zeros((6, len(selected)), dtype=np.float64)
    contributing_units = {}
    strata = defaultdict(list)
    for index, unit in enumerate(selected):
        strata[(unit.split, unit.relation, unit.base_cell)].append(index)
    for run in range(6):
        by_cell = defaultdict(list)
        for index, unit in enumerate(selected):
            by_cell[tuple(panels[run][unit.unit_id]["cell"])].append(index)
        contributing_units[run] = sum(len(by_cell[cell]) for cell in coefficients)
        for cell, coefficient in coefficients.items():
            indices = by_cell[cell]
            if not indices:
                raise ValueError("The requested subgroup lacks an exposure cell.")
            for index in indices:
                uid = selected[index].unit_id
                value = panels[run][uid][metric] - (original[uid][metric] if original else 0)
                contribution[run, index] = coefficient * value / len(indices)
    component = "/".join([
        "secondary", baseline_kind + "_adjusted" if baseline_kind else "raw",
        metric, contrast, split, relation or "all_relations",
        str(entity_dose) if entity_dose is not None else "both_entity_doses"])
    if fact_dose is not None:
        component += "/fact_" + str(fact_dose)
    seed = analysis_seed(component)
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    per_run = {run: float(np.sum(contribution[run])) for run in range(6)}
    samples = []
    for _ in range(draws):
        indices = [index for _, members in sorted(strata.items())
                   for index in unit_rng.choices(members, k=len(members))]
        weights = np.bincount(indices, minlength=len(selected))
        estimates = np.sum(contribution * weights[None, :], axis=1)
        samples.append(math.fsum(float(estimates[run])
                                 for run in run_rng.choices(range(6), k=6)) / 6)
    result = summarize_bootstrap(component, per_run, samples, draws=draws,
                                 unit_count=len(selected), seed=seed)
    result.update(
        analysis_role="secondary_estimate_only", metric=metric, contrast=contrast,
        split=split, relation=relation, entity_dose=entity_dose, fact_dose=fact_dose,
        contributing_units_per_run=contributing_units,
        independent_treatment_checkpoints=6,
        shared_baseline_checkpoints=1 if original is not None else 0,
        baseline_kind=baseline_kind,
        contrast_coefficients=[{"cell": list(cell), "coefficient": value}
                               for cell, value in coefficients.items()],
        limitations=[
            "Intervals retain the frozen six-run approximation and its documented coverage limits.",
            "One shared original or matched-control checkpoint is not independent replication.",
            "Subgroup and secondary intervals do not add tests to the primary decision family.",
            "Predictive uncertainty requires separate full-pipeline refits."])
    return result
