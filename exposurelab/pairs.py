"""A bounded, reproducible comparison graph within relation and entity splits."""

from collections import defaultdict
import random

from .design import Design, Unit, assigned_cell
from .io import stable_seed
from .prompts import pairwise_task


def comparison_tasks(design: Design, units: list[Unit], run: int, split: str, degree: int = 2):
    if degree < 1:
        raise ValueError("Comparison degree must be positive.")
    buckets = defaultdict(list)
    for unit in units:
        if unit.split == split:
            buckets[unit.relation, assigned_cell(design, unit, run)].append(unit)
    low_m, high_m = design.entity_doses
    zero, low_f, high_f = design.fact_doses
    comparisons = (
        ("fact", (low_m, low_f), (low_m, high_f)),
        ("fact", (high_m, low_f), (high_m, high_f)),
        ("entity", (low_m, low_f), (high_m, low_f)),
        ("entity", (low_m, high_f), (high_m, high_f)),
        ("conflict", (low_m, high_f), (high_m, low_f)),
        ("detection", (low_m, zero), (low_m, high_f)),
        ("detection", (high_m, zero), (high_m, high_f)),
    )
    for relation in sorted({key[0] for key in buckets}):
        for kind, a_cell, b_cell in comparisons:
            left = list(buckets[relation, a_cell])
            right = list(buckets[relation, b_cell])
            if len(left) != len(right) or not left:
                raise ValueError("Matching requires nonempty equal-size cells.")
            rng = random.Random(stable_seed(design.seed, run, relation, kind, a_cell, b_cell))
            rng.shuffle(left)
            rng.shuffle(right)
            for i, a in enumerate(left):
                for offset in range(min(degree, len(right))):
                    b = right[(i + offset) % len(right)]
                    for reverse in (False, True):
                        first, second = (b, a) if reverse else (a, b)
                        for template in range(2):
                            task = pairwise_task(first, second, template)
                            task.update({
                                "comparison": kind, "run": run,
                                "entity_doses": [assigned_cell(design, u, run)[0] for u in (first, second)],
                                "fact_doses": [assigned_cell(design, u, run)[1] for u in (first, second)],
                            })
                            yield task
                    if kind == "entity" and stable_seed(a.unit_id, b.unit_id) % 10 == 0:
                        for first, second in ((a, b), (b, a)):
                            task = pairwise_task(first, second, tie=True)
                            task.update({"comparison": "entity_tie", "run": run,
                                         "entity_doses": [assigned_cell(design, u, run)[0] for u in (first, second)],
                                         "fact_doses": [assigned_cell(design, u, run)[1] for u in (first, second)]})
                            yield task
