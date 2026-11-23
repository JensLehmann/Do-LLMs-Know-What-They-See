"""Prospective precision calculations; no model outcomes or eligibility decisions.

The paired accuracy difference is final-stage correctness minus base correctness.
Its variance is discordance minus squared mean difference. The working correlation
model assumes a common difference variance and exchangeable correlation within each
known entity/alias block, with independent blocks. These are sensitivity assumptions,
not estimates from the study.
"""

from collections import Counter
import math
from statistics import NormalDist


def block_geometry(candidate_ids, candidate_blocks):
    ids = list(candidate_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("A nonempty set of distinct candidate identities is required.")
    if any(cid not in candidate_blocks for cid in ids):
        raise ValueError("Every candidate requires a recorded leakage block.")
    counts = Counter(candidate_blocks[cid] for cid in ids)
    if any(not isinstance(key, str) or not key for key in counts):
        raise ValueError("Block identities must be nonempty strings.")
    sizes = sorted(counts.values())
    return {
        "candidates": len(ids),
        "blocks": len(sizes),
        "block_sizes": sizes,
        "largest_block": sizes[-1],
        "squared_size_sum": sum(size * size for size in sizes),
        "size_distribution": dict(sorted(Counter(sizes).items())),
    }


def equivalence_precision(block_sizes, discordance, within_block_correlation,
                          margin, alpha, mean_difference=0.0):
    """Normal working-model TOST power for a candidate-weighted accuracy contrast.

    A zero mean difference is the most favorable case for symmetric equivalence.
    ``alpha`` is the one-sided test level, not the confidence-interval tail sum.
    No margin or level is selected by this function. Zero working variance is
    rejected rather than misreported as evidence that the population is constant.
    """
    sizes = list(block_sizes)
    if (not sizes or any(isinstance(s, bool) or not isinstance(s, int) or s < 1
                         for s in sizes)):
        raise ValueError("Block sizes must be positive integers.")
    values = (discordance, within_block_correlation, margin, alpha, mean_difference)
    if any(isinstance(v, bool) or not isinstance(v, (float, int))
           or not math.isfinite(v) for v in values):
        raise ValueError("All planning parameters must be finite numbers.")
    if not 0 < discordance <= 1 or abs(mean_difference) > discordance:
        raise ValueError("Infeasible paired-binary discordance and mean difference.")
    if not 0 <= within_block_correlation <= 1:
        raise ValueError("The working within-block correlation must be in [0, 1].")
    if not 0 < margin < 1 or not 0 < alpha < .5:
        raise ValueError("Require a margin in (0, 1) and test level in (0, .5).")
    variance = discordance - mean_difference ** 2
    if variance <= 0:
        raise ValueError("Degenerate working variance cannot establish precision.")
    n = sum(sizes)
    weighted_pairs = sum(size * (size - 1) for size in sizes)
    design_effect = 1 + within_block_correlation * weighted_pairs / n
    effective_n = n / design_effect
    se = math.sqrt(variance / effective_n)
    normal = NormalDist()
    critical = normal.inv_cdf(1 - alpha)
    half_width = critical * se
    lower, upper = -margin + half_width, margin - half_width
    power = (max(0.0, normal.cdf((upper - mean_difference) / se)
                 - normal.cdf((lower - mean_difference) / se))
             if upper > lower else 0.0)
    # At a true mean difference of zero, 80% power requires a central 80%
    # sampling interval to fit inside the TOST acceptance region.
    null_effective_n_for_80_percent = (
        discordance * (critical + normal.inv_cdf(.9)) ** 2 / margin ** 2
    )
    return {
        "discordance": discordance,
        "within_block_correlation": within_block_correlation,
        "margin": margin,
        "one_sided_alpha": alpha,
        "true_mean_difference": mean_difference,
        "working_design_effect": design_effect,
        "working_effective_n": effective_n,
        "working_standard_error": se,
        "central_interval_level": 1 - 2 * alpha,
        "working_interval_half_width": half_width,
        "normal_approximation_equivalence_power": power,
        "effective_n_for_80_percent_power_at_zero_difference":
            null_effective_n_for_80_percent,
        "scope": "Illustrative known-variance normal approximation, not observed "
                 "power, an uncertainty interval for study results, or a final test.",
    }
