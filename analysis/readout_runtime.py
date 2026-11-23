"""Bounded synthetic runtime checks at planned readout dimensions.

These measurements are implementation diagnostics, not power estimates or model
findings. Real hidden-state conditioning and layer-selection cost may differ.
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import resource
import sys
import time

from analysis.refit_auc import fit_selected_readout, resample_weights
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.io import atomic_json, file_digest, read_json, stable_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    if (file_digest(Path(__file__)) != policy["processor_sha256"]
            or file_digest(Path(__file__).with_name("refit_auc.py")) != policy["refit_source_sha256"]):
        raise ValueError("Recorded runtime-check source differs.")
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    from threadpoolctl import threadpool_info

    design = Design.from_dict(policy["design"])
    units = generate_units(design)
    splits = np.asarray([unit.split for unit in units])
    doses = np.asarray([assigned_cell(design, unit, 0)[1] for unit in units])
    labels, usable = (doses == design.fact_doses[-1]).astype(int), doses != 0
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    state = {"status": "running", "pid": os.getpid(), "completed": 0,
             "started_at": datetime.now(timezone.utc).isoformat(),
             "policy_sha256": file_digest(args.policy)}
    atomic_json(args.output / "state.json", state)
    started, results = time.monotonic(), []
    try:
        for case in policy["cases"]:
            if time.monotonic() - started >= policy["maximum_wall_seconds"]:
                raise TimeoutError("Readout runtime check exceeded its wall-time bound.")
            case_started = time.monotonic()
            seed = stable_seed(
                policy["seed_namespace"], case["features"], case["geometry"]) % (2 ** 32)
            rng = np.random.default_rng(seed)
            features = rng.normal(size=(len(units), case["features"])).astype(np.float32)
            if case["geometry"] == "correlated":
                latent = rng.normal(size=(len(units), 4)).astype(np.float32)
                loadings = rng.normal(size=(4, case["features"])).astype(np.float32)
                features += (latent @ loadings) / 2
            elif case["geometry"] != "independent":
                raise ValueError("Unknown synthetic feature geometry.")
            features[:, 0] += labels - .5
            weights = np.ones(len(units), dtype=int)
            if case["weights"] == "bootstrap":
                weights, _ = resample_weights(
                    [unit.unit_id for unit in units], splits, strata,
                    random.Random(seed), list(range(design.runs)), random.Random(seed + 1))
            elif case["weights"] != "uniform":
                raise ValueError("Unknown weighting mode.")
            row = {"case": case, "seed": seed, "matrix_bytes": int(features.nbytes),
                   "eligible_by_split": {split: int(((splits == split) & usable).sum())
                                         for split in ("train", "validation", "test")}}
            fit_started = time.monotonic()
            try:
                report, scores = fit_selected_readout(
                    [("synthetic_features", features)], labels, splits, usable, weights,
                    regularization=tuple(policy["regularization"]), seed=seed)
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite fitted predictions.")
                row.update(status="completed", fits=len(report["selection_candidates"]),
                           dual_flags=sorted({r["dual"] for r in report["selection_candidates"]}))
            except Exception as error:
                row.update(status="failed_requires_review", error=f"{type(error).__name__}: {error}")
            row.update(fit_seconds=time.monotonic() - fit_started,
                       case_seconds=time.monotonic() - case_started,
                       process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                       * (1 if sys.platform == "darwin" else 1024))
            results.append(row)
            atomic_json(args.output / (case["name"] + ".json"), row)
            state.update(completed=len(results), elapsed_seconds=time.monotonic() - started)
            atomic_json(args.output / "state.json", state)
        atomic_json(args.output / "report.json", {
            "status": "synthetic_runtime_diagnostic_complete",
            "policy_sha256": file_digest(args.policy), "results": results,
            "threadpools": threadpool_info(), "limitations": policy["limitations"]})
        state.update(status="complete", report_sha256=file_digest(args.output / "report.json"),
                     finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
    except BaseException as error:
        state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}")
        atomic_json(args.output / "state.json", state)
        raise


if __name__ == "__main__":
    main()
