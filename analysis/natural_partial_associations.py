"""Held-out residual associations after training-only nuisance fits."""
from analysis.natural_models import RIDGE_GRID, covariates, impute_from_training


def partial_associations(units, behaviors, *, weights=None):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    weights = np.ones(len(units)) if weights is None else np.asarray(weights, dtype=float)
    splits = np.asarray([u["split"] for u in units])
    masks = {s: (splits == s) & (weights > 0) for s in ("train", "validation", "test")}
    x, evidence, names = covariates(units)
    x, medians = impute_from_training(x, splits, weights)
    scaler = StandardScaler().fit(x[masks["train"]], sample_weight=weights[masks["train"]])
    x = scaler.transform(x)

    def residual(y):
        y = np.asarray(y, dtype=float)
        if y.shape != weights.shape or not np.isfinite(y).all():
            raise ValueError("Aligned finite responses are required.")
        best = None
        for alpha in RIDGE_GRID:
            model = Ridge(alpha=alpha, solver="cholesky").fit(
                x[masks["train"]], y[masks["train"]], sample_weight=weights[masks["train"]])
            predicted = model.predict(x)
            score = float(np.average((predicted[masks["validation"]] - y[masks["validation"]])**2,
                                     weights=weights[masks["validation"]]))
            if best is None or score < best[0]:
                best = score, alpha, y - predicted
        return best[2], best[1]

    evidence_residual, evidence_alpha = residual(evidence)
    test = masks["test"]
    w = weights[test]
    er = evidence_residual[test]
    er = er - np.average(er, weights=w)
    evar = float(np.average(er**2, weights=w))
    metrics, selection, spread = {}, {"evidence": evidence_alpha}, {}
    for stage, behavior in behaviors.items():
        for target in ("familiarity", "truth", "prospective"):
            yr, alpha = residual(behavior[target])
            yr = yr[test] - np.average(yr[test], weights=w)
            yvar = float(np.average(yr**2, weights=w))
            key = stage + "/" + target
            corr = (float(np.clip(np.average(er * yr, weights=w) / np.sqrt(evar * yvar), -1, 1))
                    if evar > 0 and yvar > 0 else None)
            metrics[key] = corr
            selection[key] = alpha
            spread[key] = float(np.sqrt(yvar))
    return {
        "metrics": metrics, "selected_alphas": selection,
        "test_evidence_residual_sd": float(np.sqrt(evar)), "test_response_residual_sd": spread,
        "covariate_names": names, "training_imputation_medians": medians,
        "interpretation": "Descriptive test-set Pearson correlation between response and log-affirmative-input residuals. Each nuisance ridge is trained on training rows and selected by validation MSE; correlation is not a causal effect or an absolute response effect size.",
    }
