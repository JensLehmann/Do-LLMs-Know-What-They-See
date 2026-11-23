"""Six-run, shared-stratum bootstrap for the frozen expanded scalar analyses."""
from collections import defaultdict
import math

import numpy as np

from exposurelab.design import assigned_cell
from exposurelab.io import stable_seed


NAMESPACE = "expanded16-followup-20261030"
COEFFICIENTS = {
    "entity": np.array([0, -.5, -.5, 0, .5, .5]),
    "fact": np.array([0, -.5, .5, 0, -.5, .5]),
    "high_minus_zero": np.array([-.5, 0, .5, -.5, 0, .5]),
    "interaction": np.array([0, 1, -1, 0, -1, 1]),
}


def summarize(point, draws, run_points):
    """Report incomplete uncertainty explicitly; never remove failed draws."""
    from scipy.stats import t
    point = float(point)
    draws = np.asarray(draws, dtype=float)
    runs = np.asarray(run_points, dtype=float)
    failed = int((~np.isfinite(draws)).sum())
    base = {
        "estimate": point if math.isfinite(point) else None,
        "run_estimates": [float(x) if math.isfinite(x) else None for x in runs],
        "bootstrap_draws": len(draws), "failed_draws": failed,
        "runs": len(runs), "reference_df": len(runs) - 1,
    }
    if failed or not math.isfinite(point) or not np.isfinite(runs).all():
        return {**base, "status": "incomplete_available_case_uncertainty",
                "reason": "At least one required relation/exposure cell has no weighted valid output."}
    se = float(draws.std(ddof=1) * math.sqrt(len(runs) / (len(runs) - 1)))
    critical = float(t.ppf(.975, len(runs) - 1))
    run_se = float(runs.std(ddof=1) / math.sqrt(len(runs)))
    p = float(2 * t.sf(abs(point / se), len(runs) - 1)) if se else (1.0 if point == 0 else 0.0)
    return {
        **base, "status": "complete",
        "bootstrap_standard_error_corrected": se,
        "crossed_percentile_95": np.quantile(draws, [.025, .975]).tolist(),
        "centered_t_95": [point - critical * se, point + critical * se],
        "approximate_two_sided_p": p,
        "run_only_t_95": [point - critical * run_se, point + critical * run_se],
        "zero_bootstrap_variance": se == 0,
    }


class ScalarBootstrap:
    def __init__(self, design, units, *, draws=5000):
        if design.runs != 6 or draws < 100:
            raise ValueError("Require six runs and a nontrivial bootstrap.")
        self.design, self.units, self.draws = design, list(units), draws
        self.relations = sorted({u.relation for u in units})
        self.cells = list(design.cells)
        if self.cells != [(64, 0), (64, 4), (64, 16), (256, 0), (256, 4), (256, 16)]:
            raise ValueError("Unexpected frozen exposure cells.")
        if len({u.unit_id for u in units}) != len(units):
            raise ValueError("Duplicate unit.")
        rng = np.random.default_rng(stable_seed(NAMESPACE, "shared_scalar_weights"))
        groups = defaultdict(list)
        for index, unit in enumerate(units):
            groups[(unit.relation, unit.split, unit.base_cell)].append(index)
            assigned = [assigned_cell(design, unit, run) for run in range(6)]
            if set(assigned) != set(self.cells):
                raise ValueError("Unit is not counterbalanced across all six cells.")
        self.weights = np.zeros((draws, len(units)), dtype=np.int16)
        self.groups = []
        for key, indices in sorted(groups.items()):
            n = len(indices)
            self.weights[:, indices] = rng.multinomial(n, np.full(n, 1/n), size=draws)
            representative = units[indices[0]]
            mapped = [self.cells.index(assigned_cell(design, representative, run)) for run in range(6)]
            if any(assigned_cell(design, units[i], run) != self.cells[mapped[run]]
                   for i in indices for run in range(6)):
                raise ValueError("A randomization stratum maps to inconsistent exposure cells.")
            self.groups.append((self.relations.index(key[0]), np.asarray(indices), mapped))
        expected = {(r, c) for r in range(len(self.relations)) for c in range(6)}
        for run in range(6):
            actual = [(r, mapped[run]) for r, _, mapped in self.groups]
            if set(actual) != expected or len(actual) != len(expected):
                raise ValueError("Use one complete split with every relation/base-cell stratum.")
        self.run_weights = rng.multinomial(6, np.full(6, 1/6), size=draws) / 6

    def cells_for(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (6, len(self.units)) or np.isinf(values).any():
            raise ValueError("Require one finite-or-missing measurement per unit/run.")
        points = np.full((6, len(self.relations), 6), np.nan)
        samples = np.full((self.draws, 6, len(self.relations), 6), np.nan)
        valid_counts = np.zeros_like(points, dtype=np.int32)
        for relation, indices, mapped in self.groups:
            data = values[:, indices]
            valid = np.isfinite(data)
            w = self.weights[:, indices].astype(float)
            numerators = w @ np.where(valid, data, 0.0).T
            denominators = w @ valid.astype(float).T
            for run, cell in enumerate(mapped):
                count = int(valid[run].sum())
                valid_counts[run, relation, cell] = count
                if count:
                    points[run, relation, cell] = float(data[run, valid[run]].mean())
                np.divide(numerators[:, run], denominators[:, run],
                          out=samples[:, run, relation, cell],
                          where=denominators[:, run] > 0)
        return points, samples, valid_counts

    def contrast(self, cells, coefficients, *, relation_indices=None):
        points, samples, _ = cells
        chosen = np.arange(len(self.relations)) if relation_indices is None else np.asarray(relation_indices)
        coef = np.asarray(coefficients)
        nonzero = np.flatnonzero(coef)
        if not len(chosen) or not len(nonzero):
            raise ValueError("Contrast must use relations and nonzero coefficients.")
        run_points = (points[:, chosen][:, :, nonzero] * coef[nonzero]).sum(axis=-1).mean(axis=-1)
        per_run = (samples[:, :, chosen][:, :, :, nonzero] * coef[nonzero]).sum(axis=-1).mean(axis=-1)
        draws = (per_run * self.run_weights).sum(axis=1)
        return float(run_points.mean()), draws, run_points

    def difference(self, left, right):
        point = left[0] - right[0]
        return point, left[1] - right[1], left[2] - right[2]

    def bounds(self, lower_cells, upper_cells, coefficients, *, relation_indices=None):
        """Sharp missing-response contrast bounds with sign-correct endpoints."""
        coefficients = np.asarray(coefficients)
        positive = np.maximum(coefficients, 0)
        negative = np.minimum(coefficients, 0)
        def piece(cells, coef):
            if not np.any(coef):
                return 0.0, np.zeros(self.draws), np.zeros(6)
            return self.contrast(cells, coef, relation_indices=relation_indices)
        def add(a, b):
            return a[0] + b[0], a[1] + b[1], a[2] + b[2]
        lower = add(piece(lower_cells, positive), piece(upper_cells, negative))
        upper = add(piece(upper_cells, positive), piece(lower_cells, negative))
        return {"lower": summarize(*lower), "upper": summarize(*upper)}


def holm_family(results):
    """Adjust the entire prespecified family, or declare it incomplete."""
    if any(r.get("status") != "complete" for r in results.values()):
        return {"status": "incomplete", "reason": "A prespecified primary test lacks complete uncertainty.",
                "tests": {k: {**v, "holm_p": None} for k, v in results.items()}}
    order = sorted(results, key=lambda k: results[k]["approximate_two_sided_p"])
    adjusted, output = 0.0, {}
    for index, key in enumerate(order):
        adjusted = max(adjusted, min(1.0, (len(order) - index) * results[key]["approximate_two_sided_p"]))
        output[key] = {**results[key], "holm_p": adjusted}
    return {"status": "complete", "alpha": .05, "method": "Holm across all three primary tests",
            "tests": output}
