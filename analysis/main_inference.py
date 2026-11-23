"""The frozen six-run decision family and strict main-study bootstrap rules.

These are conditional finite-run approximations. The protocol's demonstrated
rare/skewed run-effect undercoverage remains a limitation of any decision here.
"""

from collections import Counter, defaultdict
import math
import random
import statistics

from analysis.crossed_intervals import estimate_contrast, factorial_coefficients, quantile
from analysis.pair_intervals import relation_balanced_mean
from exposurelab.io import stable_seed


NAMESPACE = "main-study-v1-20261027"
TESTS = (
    ("scalar_entity", "superiority", .05, None, 5000, 1536),
    ("scalar_fact", "equivalence", -.05, .05, 5000, 1536),
    ("pair_entity", "superiority", .55, None, 5000, 1536),
    ("pair_fact", "equivalence", .45, .55, 5000, 1536),
    ("readout_minus_verbal", "superiority", .05, None, 1000, 3072),
    ("readout_minus_likelihood", "superiority", .05, None, 1000, 3072),
)


class IncompleteBootstrap(ValueError):
    """A required draw failed; successful draws must not replace it."""


def analysis_seed(name):
    if not isinstance(name, str) or not name:
        raise ValueError("A named analysis is required.")
    return stable_seed(NAMESPACE, name) % (2**32)


def _runs(values):
    normalized = {}
    for key, value in values.items():
        if type(key) is int and key in range(6):
            run = key
        elif isinstance(key, str) and key in {str(i) for i in range(6)}:
            run = int(key)
        else:
            raise ValueError("Run IDs must be the six frozen assignments.")
        if run in normalized or not math.isfinite(value):
            raise ValueError("Repeated run identity or nonfinite estimate.")
        normalized[run] = float(value)
    if set(normalized) != set(range(6)):
        raise ValueError("All six frozen treatment runs are required.")
    return normalized


def _strata(unit_strata):
    if not unit_strata:
        raise ValueError("The complete unit universe is required.")
    groups = defaultdict(list)
    for uid, raw in sorted(unit_strata.items()):
        stratum = tuple(raw)
        if len(stratum) != 3 or stratum[0] != "test":
            raise ValueError("Primary scalar/graph strata must be test/split, relation and base cell.")
        groups[stratum].append(uid)
    return groups


def _weights(groups, rng):
    weights = Counter()
    for _, ids in sorted(groups.items()):
        weights.update(rng.choices(ids, k=len(ids)))
    return weights


def summarize_bootstrap(component, run_estimates, values, *, draws, unit_count, seed):
    """Retain all draws and both uncertainty summaries, without clipping."""
    from scipy.stats import t

    run_estimates = _runs(run_estimates)
    values = list(values)
    if len(values) != draws or draws < 2 or not all(math.isfinite(v) for v in values):
        raise IncompleteBootstrap("The required finite bootstrap draws are incomplete.")
    point = statistics.mean(run_estimates.values())
    se = statistics.stdev(values) * math.sqrt(6 / 5)
    critical = float(t.ppf(.975, 5))
    run_width = critical * statistics.stdev(run_estimates.values()) / math.sqrt(6)
    return {
        "status": "bootstrap_complete", "component": component, "runs": 6,
        "unit_count": unit_count, "draws": draws, "seed": seed,
        "estimate": point, "run_estimates": run_estimates,
        "bootstrap_estimates": values, "corrected_standard_error": se,
        "centered_t_95": [point - critical * se, point + critical * se],
        "crossed_percentile_95": [quantile(values, .025), quantile(values, .975)],
        "run_level_t_95": [point - run_width, point + run_width],
        "reference_df": 5, "standard_error_factor": math.sqrt(6 / 5),
        "discarded_draws": 0,
    }


def scalar_component(rows, unit_strata, which, *, draws=5000, seed=None):
    if which not in ("entity", "fact") or type(draws) is not int or draws < 100:
        raise ValueError("Use a primary entity/fact contrast and at least 100 draws.")
    groups = _strata(unit_strata)
    by_run, seen = defaultdict(list), set()
    for row in rows:
        uid, run = row["unit_id"], row["run"]
        if type(run) is not int or run not in range(6) or uid not in unit_strata:
            raise ValueError("Unknown unit or treatment assignment.")
        if row["split"] != "test" or row["relation"] != tuple(unit_strata[uid])[1]:
            raise ValueError("Primary scalar observations must match their test-unit strata.")
        if ((run, uid) in seen or not math.isfinite(row["value"]) or not 0 <= row["value"] <= 1
                or tuple(row["cell"]) not in {(m, f) for m in (64, 256) for f in (0, 4, 16)}):
            raise ValueError("Repeated or invalid unit/run observation; collapse prompts first.")
        seen.add((run, uid))
        by_run[run].append(row)
    if set(by_run) != set(range(6)) or any(
            {r["unit_id"] for r in values} != set(unit_strata) for values in by_run.values()):
        raise ValueError("Every run must contain the complete common test-unit universe.")
    coefficients = factorial_coefficients()[which]
    point = {run: estimate_contrast(by_run[run], coefficients) for run in range(6)}
    name = "scalar_" + which
    seed = analysis_seed(name) if seed is None else seed
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    samples = []
    for draw in range(draws):
        weights = _weights(groups, unit_rng)
        try:
            estimates = {run: estimate_contrast(by_run[run], coefficients, weights) for run in range(6)}
        except (ValueError, ZeroDivisionError) as error:
            raise IncompleteBootstrap(f"Scalar bootstrap draw {draw} failed: {error}") from error
        samples.append(statistics.mean(estimates[run] for run in run_rng.choices(range(6), k=6)))
    result = summarize_bootstrap(name, point, samples, draws=draws,
                                 unit_count=len(unit_strata), seed=seed)
    result["relations"] = len({tuple(stratum)[1] for stratum in unit_strata.values()})
    result["contrast_coefficients"] = [
        {"cell": list(cell), "coefficient": value} for cell, value in coefficients.items()]
    return result


def graph_component(edges, unit_strata, which, *, draws=5000, seed=None):
    if which not in ("entity", "fact") or type(draws) is not int or draws < 100:
        raise ValueError("Use a primary entity/fact graph and at least 100 draws.")
    groups = _strata(unit_strata)
    by_run, seen = defaultdict(list), set()
    for row in edges:
        a, b, run = row["unit_a"], row["unit_b"], row["run"]
        if (a == b or a not in unit_strata or b not in unit_strata
                or type(run) is not int or run not in range(6) or row["comparison"] != which):
            raise ValueError("Invalid primary graph edge or assignment.")
        if (row["split"] != "test" or tuple(unit_strata[a])[1] != row["relation"]
                or tuple(unit_strata[b])[1] != row["relation"]):
            raise ValueError("Primary graph edges must stay within test-unit relation strata.")
        entity, fact = row["entity_doses"], row["fact_doses"]
        if len(entity) != 2 or len(fact) != 2:
            raise ValueError("A comparison must have exactly two endpoint dose assignments.")
        if which == "entity":
            valid = set(entity) == {64, 256} and len(fact) == 2 and fact[0] == fact[1] and fact[0] in (4, 16)
        else:
            valid = set(fact) == {4, 16} and len(entity) == 2 and entity[0] == entity[1] and entity[0] in (64, 256)
        if not valid:
            raise ValueError("Primary graph includes a zero-dose or unmatched-dose comparison.")
        key = (run, *sorted((a, b)))
        if key in seen or not math.isfinite(row["value"]) or not 0 <= row["value"] <= 1:
            raise ValueError("Duplicate collapsed edge or invalid preference probability.")
        seen.add(key)
        by_run[run].append(row)
    relations = {tuple(stratum)[1] for stratum in unit_strata.values()}
    if set(by_run) != set(range(6)) or any(
            {r["relation"] for r in values} != relations for values in by_run.values()):
        raise ValueError("All six runs must cover all test-unit relation strata.")
    point = {run: relation_balanced_mean(by_run[run]) for run in range(6)}
    name = "pair_" + which
    seed = analysis_seed(name) if seed is None else seed
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    samples = []
    for draw in range(draws):
        weights = _weights(groups, unit_rng)
        try:
            estimates = {run: relation_balanced_mean(by_run[run], weights) for run in range(6)}
        except (ValueError, ZeroDivisionError) as error:
            raise IncompleteBootstrap(f"Graph bootstrap draw {draw} failed; no replacement draw: {error}") from error
        samples.append(statistics.mean(estimates[run] for run in run_rng.choices(range(6), k=6)))
    result = summarize_bootstrap(name, point, samples, draws=draws,
                                 unit_count=len(unit_strata), seed=seed)
    result.update(relations=len(relations), collapsed_edges=len(edges))
    return result


def refit_components(report):
    """Adapt a completed call to the unchanged full-pipeline refit helper."""
    if (report["status"] != "candidate_full_pipeline_refit_diagnostic"
            or report["runs"] != 6 or report["draws"] != 1000 or report["unit_bundles"] != 3072
            or report["seed"] != analysis_seed("h2_primary_refit")):
        raise IncompleteBootstrap("The predictive refit does not match the frozen main frame.")
    expected = {
        ("assertion_probe", "calibrated_verbal"): "readout_minus_verbal",
        ("assertion_probe", "likelihood"): "readout_minus_likelihood",
    }
    if len(report["results"]) != 2 or {(r["left"], r["right"]) for r in report["results"]} != set(expected):
        raise IncompleteBootstrap("Both fixed predictive comparisons are required.")
    _runs({key: 0.0 for key in report["original_fits"]})
    for methods in report["original_fits"].values():
        for method in ("assertion_probe", "calibrated_verbal", "likelihood"):
            if methods[method]["split_weight"] != {"train": 512.0, "validation": 512.0, "test": 1024.0}:
                raise IncompleteBootstrap("Predictive fitting used a different supervision split.")
            expected_candidates = 24 if method == "assertion_probe" else 6
            if len(methods[method]["selection_candidates"]) != expected_candidates:
                raise IncompleteBootstrap("The fixed readout search grid is incomplete.")
    result = {}
    for row in report["results"]:
        name = expected[row["left"], row["right"]]
        summary = summarize_bootstrap(
            name, row["run_estimates"], row["bootstrap_estimates"],
            draws=1000, unit_count=3072, seed=report["seed"])
        if (not math.isclose(summary["estimate"], row["estimate"], abs_tol=1e-12)
                or not math.isclose(summary["corrected_standard_error"],
                                    row["candidate_corrected_standard_error"], rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("Predictive point estimate or uncertainty summary does not reproduce.")
        summary["full_pipeline_refit"] = True
        result[name] = summary
    return result


def primary_decisions(components):
    """Apply all six approximate t tests together, including both TOST tests."""
    from scipy.stats import t

    if set(components) != {spec[0] for spec in TESTS}:
        raise IncompleteBootstrap("The complete six-test family is required; no partial Holm family.")
    decisions = []
    for name, kind, lower, upper, draws, units in TESTS:
        row = components[name]
        if (row["component"] != name or row["runs"] != 6 or row["draws"] != draws
                or row["unit_count"] != units or row.get("discarded_draws") != 0
                or len(row["bootstrap_estimates"]) != draws):
            raise IncompleteBootstrap("A component has incomplete or mismatched draws, runs, or units.")
        expected_seed = analysis_seed("h2_primary_refit" if name.startswith("readout_") else name)
        if row["seed"] != expected_seed:
            raise ValueError("A component seed differs from the frozen named-analysis namespace.")
        if name.startswith(("scalar_", "pair_")) and row.get("relations") != 8:
            raise IncompleteBootstrap("Primary scalar/graph inference requires all eight relations.")
        if name.startswith("readout_") and row.get("full_pipeline_refit") is not True:
            raise IncompleteBootstrap("Predictive uncertainty must refit and reselect in every draw.")
        checked = summarize_bootstrap(name, row["run_estimates"], row["bootstrap_estimates"],
                                     draws=draws, unit_count=units, seed=row["seed"])
        if not math.isclose(checked["estimate"], row["estimate"], abs_tol=1e-12):
            raise ValueError("Component point estimate differs from the equal-run mean.")
        point, se = checked["estimate"], checked["corrected_standard_error"]
        if not math.isfinite(se) or se <= 0:
            raise IncompleteBootstrap("A degenerate standard error cannot produce a finite-run t decision.")
        p_lower = float(t.sf((point - lower) / se, 5))
        p_upper = float(t.sf((upper - point) / se, 5)) if kind == "equivalence" else None
        p_value = max(p_lower, p_upper) if p_upper is not None else p_lower
        decisions.append({
            "name": name, "test": kind, "estimate": point, "corrected_standard_error": se,
            "null_boundary": lower if upper is None else [lower, upper],
            "component_p_values": [p_lower] if p_upper is None else [p_lower, p_upper],
            "raw_p": p_value, "centered_t_95": checked["centered_t_95"],
            "crossed_percentile_95": checked["crossed_percentile_95"],
            "run_level_t_95": checked["run_level_t_95"], "reference_df": 5,
        })
    previous = 0.0
    for rank, index in enumerate(sorted(range(6), key=lambda i: decisions[i]["raw_p"])):
        previous = min(1.0, max(previous, (6 - rank) * decisions[index]["raw_p"]))
        decisions[index]["holm_p"] = previous
        decisions[index]["passes_adjusted_rule"] = previous <= .05
    passed = {row["name"]: row["passes_adjusted_rule"] for row in decisions}
    return {
        "status": "complete_frozen_primary_decision_family_under_six_run_approximation",
        "family_alpha": .05, "decisions": decisions,
        "h1_joint_rule": all(passed[name] for name in ("scalar_entity", "scalar_fact", "pair_entity", "pair_fact")),
        "h2_readout_over_reports_rule": passed["readout_minus_verbal"],
        "h2_readout_over_reports_and_likelihood_rule": (
            passed["readout_minus_verbal"] and passed["readout_minus_likelihood"]),
        "limitations": [
            "Decisions are conditional on the frozen six-run t approximation.",
            "The documented rare/skewed run-effect simulation exhibited serious undercoverage.",
            "Neither distribution-free 95% coverage nor 80% power for the actual geometry is established.",
            "Failed acquisition or reporting competence limits interpretation even when a numerical rule passes.",
        ],
    }
