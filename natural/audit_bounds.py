"""Conservative design-based bounds for a two-phase, finite-record audit.

Phase one must sample records uniformly without replacement within fixed strata.
Phase two partitions each selected stratum using metadata/model judgments, then
samples uniformly without replacement within each partition. Its allocations
must be fixed before human outcomes. A census is allowed at either phase.

Bounds concern the specified binary label in that finite retrieval frame.
They do not establish corpus recall, population-level entity accuracy, reference
truth, human correctness, or validity of a nonuniform candidate/window sample.
Unreturned and unresolved human labels remain unknown, never negative.
"""

from fractions import Fraction
from math import comb


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return value


def _tail_numerator(population, positives, sample, observed, *, upper):
    """Exact integer numerator of a hypergeometric tail probability."""
    lo = max(0, sample - (population - positives))
    hi = min(sample, positives)
    if upper:
        lo = max(lo, observed)
    else:
        hi = min(hi, observed)
    if lo > hi:
        return 0
    term = comb(positives, lo) * comb(population - positives, sample - lo)
    total = term
    for k in range(lo, hi):
        term = (term * (positives - k) * (sample - k)
                // ((k + 1) * (population - positives - sample + k + 1)))
        total += term
    return total


def finite_count_interval(population, sample, positives, *, tail_error):
    """Invert exact hypergeometric tails; each endpoint has its stated error.

    Integer arithmetic and a rational tail level avoid underflow and rounding
    around a tail-probability threshold. Equal-to-threshold cases are included.
    """
    for name, value in (("population", population), ("sample", sample),
                        ("positives", positives)):
        _integer(value, name)
    if not positives <= sample <= population:
        raise ValueError("Require positives <= sample <= population.")
    error = Fraction(str(tail_error))
    if not 0 < error < Fraction(1, 2):
        raise ValueError("tail_error must be strictly between zero and one half.")
    if sample == 0:
        return (0, population)
    if sample == population:
        return (positives, positives)
    denominator = comb(population, sample)

    def included(candidate, *, upper):
        numerator = _tail_numerator(
            population, candidate, sample, positives, upper=upper)
        return numerator * error.denominator >= denominator * error.numerator

    # P(X >= observed) increases with the population positive count.
    lo, hi = positives, population - sample + positives
    while lo < hi:
        mid = (lo + hi) // 2
        if included(mid, upper=True):
            hi = mid
        else:
            lo = mid + 1
    lower = lo
    # P(X <= observed) decreases with the population positive count.
    lo, hi = positives, population - sample + positives
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if included(mid, upper=False):
            lo = mid
        else:
            hi = mid - 1
    return (lower, lo)


def nested_srs_bounds(population, phase_one_selected, sampled, positive, negative, *, alpha=0.05):
    """Collapse two unstratified, unconditional SRS stages into one exact bound.

    Draw n records uniformly without replacement from a fixed N-record frame,
    then m uniformly from those n, with n and m fixed in advance. The final
    m-record subset is uniform over the original frame. Model judgments must
    not affect either selection or the final sample size. Supplementary
    disagreement/category reviews must remain outside this estimator.

    The frame itself defines the denominator. For precision it must consist
    of predictions classified positive by an already frozen rule; this is not
    a precision interval from arbitrary records or a recall estimate.
    """
    for name, value in (("population", population), ("phase_one_selected", phase_one_selected),
                        ("sampled", sampled), ("positive", positive), ("negative", negative)):
        _integer(value, name)
    if not 0 < population or not positive + negative <= sampled <= phase_one_selected <= population:
        raise ValueError("Require positives + negatives <= m <= n <= N and N > 0.")
    error = Fraction(str(alpha))
    if not 0 < error < 1:
        raise ValueError("alpha must be strictly between zero and one.")
    lower, _ = finite_count_interval(population, sampled, positive, tail_error=error / 2)
    _, upper = finite_count_interval(population, sampled, sampled - negative, tail_error=error / 2)
    return {
        "status": "finite_frame_bounds_not_an_automatic_validity_decision",
        "method": "collapsed_unconditional_nested_srs_hypergeometric_v1",
        "alpha": float(error), "population": population,
        "phase_one_selected": phase_one_selected, "sampled": sampled,
        "unresolved_or_missing_sampled_labels": sampled - positive - negative,
        "positive_count_bounds": [lower, upper],
        "positive_rate_bounds": [lower / population, upper / population],
        "limitations": [
            "Both stages must use unstratified uniform sampling without replacement, with fixed sizes.",
            "Human sampling must not depend on model labels, disagreement, category, or returned outcomes.",
            "Targeted extra reviews are diagnostic and must not be pooled into this random subset.",
            "The binary label and complete finite-frame denominator must be fixed before sampling.",
            "Resolved human labels are assumed correct; reviewer accuracy requires separate assessment.",
            "No extension to unqueried corpus evidence, unequal-probability windows, or corpus recall.",
        ],
    }


def two_phase_bounds(strata, *, alpha=0.05):
    """Bound an aggregate positive rate in ONE fixed, finite retrieval frame.

    Each stratum has ``id``, ``population`` and ``selected``. Its ``groups``
    partition all selected records. A group has ``id``, ``population``,
    ``sampled``, ``positive`` and ``negative``. Unresolved/missing labels are
    ``sampled - positive - negative``; unselected records are not imputed.

    Two-sided Bonferroni allocation covers both sampling phases and all groups.
    First-phase bounds are evaluated at the extremes permitted by phase two.
    This can be wide; it is not a substitute for adequate human validation.
    """
    error = Fraction(str(alpha))
    if not 0 < error < 1:
        raise ValueError("alpha must be strictly between zero and one.")
    if not strata:
        raise ValueError("A nonempty sampling frame is required.")
    ids = [row["id"] for row in strata]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate phase-one stratum.")
    # Census/empty samples give deterministic bounds and need no error budget.
    intervals = sum(0 < row["selected"] < row["population"] for row in strata)
    intervals += sum(
        0 < group["sampled"] < group["population"]
        for row in strata for group in row["groups"])
    tail = error / (2 * max(1, intervals))
    results, total, lower_total, upper_total = [], 0, 0, 0
    for row in strata:
        population = _integer(row["population"], "stratum population")
        selected = _integer(row["selected"], "stratum selected")
        if not 0 < population or selected > population:
            raise ValueError("Require 0 < population and selected <= population.")
        groups = row["groups"]
        if len({g["id"] for g in groups}) != len(groups):
            raise ValueError("Duplicate phase-two group within a stratum.")
        if sum(_integer(g["population"], "group population") for g in groups) != selected:
            raise ValueError("Phase-two groups must partition ALL selected records.")
        sample_lower, sample_upper, group_results = 0, 0, []
        for group in groups:
            n, m, pos, neg = (
                _integer(group[key], key)
                for key in ("population", "sampled", "positive", "negative"))
            if n == 0 or not pos + neg <= m <= n:
                raise ValueError("Invalid phase-two population or label counts.")
            lower, _ = finite_count_interval(n, m, pos, tail_error=tail)
            _, upper = finite_count_interval(n, m, m - neg, tail_error=tail)
            sample_lower += lower
            sample_upper += upper
            group_results.append({
                "id": group["id"], "positive_count_bounds": [lower, upper],
                "unresolved_or_missing_sampled_labels": m - pos - neg,
            })
        lower, _ = finite_count_interval(
            population, selected, sample_lower, tail_error=tail)
        _, upper = finite_count_interval(
            population, selected, sample_upper, tail_error=tail)
        total += population
        lower_total += lower
        upper_total += upper
        results.append({
            "id": row["id"], "population": population, "selected": selected,
            "phase_two": group_results,
            "selected_positive_count_bounds": [sample_lower, sample_upper],
            "population_positive_count_bounds": [lower, upper],
        })
    return {
        "status": "finite_frame_bounds_not_an_automatic_validity_decision",
        "method": "two_phase_hypergeometric_bonferroni_v1",
        "alpha": float(error), "tail_error": str(tail),
        "noncensus_sampling_intervals": intervals,
        "population": total, "positive_count_bounds": [lower_total, upper_total],
        "positive_rate_bounds": [lower_total / total, upper_total / total],
        "strata": results,
        "limitations": [
            "Requires uniform record sampling without replacement within each stated stratum.",
            "Phase-two categories/allocations must precede human labels; no outcome-dependent stopping.",
            "Resolved human labels are assumed correct; uncertainty about reviewer accuracy is separate.",
            "Each retrieval frame and binary estimand must be analyzed separately.",
            "Bounds do not generalize to unqueried candidates, unseen corpus passages, or corpus recall.",
            "Record multiplicity and unequal-probability occurrence samples need their own design.",
        ],
    }
