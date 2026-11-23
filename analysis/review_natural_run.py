"""Run and collect the frozen natural-baseline analysis using portable inputs."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

from analysis.natural_models import block_weights
from analysis.review_natural_baselines import (
    DRAWS, FAMILY_SIZE, INCREMENTS, METHODS, MODELS, SCOPES, SEED,
    evaluation_masks, fit_panel, summarize_metric,
)
from analysis.review_natural_prepare import load_inputs
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, stable_seed

_UNITS = _FEATURES = _MODELS = _THREAD_LIMIT = None


def _initialize(inputs, models):
    global _UNITS, _FEATURES, _MODELS, _THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    _THREAD_LIMIT = threadpool_limits(limits=1)
    _UNITS, _FEATURES, _ = load_inputs(inputs, verify=False)
    _MODELS = models


def _draw(index):
    import numpy as np
    started = time.monotonic()
    weights = block_weights(
        _UNITS[MODELS[0]],
        np.random.default_rng(stable_seed(SEED, "natural_refit", index)))
    panels = {}
    for model in _MODELS:
        try:
            panels[model] = fit_panel(_UNITS[model], _FEATURES[model], weights=weights)
        except Exception as error:
            panels[model] = {"status": "panel_failure_preserved", "error": repr(error),
                             "metrics": {}, "selection": {}}
    return {
        "draw": index, "panels": panels,
        "weights_sha256": hashlib.sha256(weights.astype("<i8").tobytes()).hexdigest(),
        "seconds": time.monotonic() - started,
    }


def source_hashes():
    """Only scientific code identities, not runtime filesystem locations."""
    root = Path(__file__).resolve().parents[1]
    names = (
        "analysis/review_natural_baselines.py", "analysis/review_natural_prepare.py",
        "analysis/review_natural_run.py", "analysis/natural_models.py",
        "analysis/natural_inference.py", "analysis/refit_auc.py",
        "analysis/auc_intervals.py", "analysis/crossed_intervals.py",
        "exposurelab/io.py",
    )
    return {name: file_digest(root / name) for name in names}


def verify_freeze(inputs_manifest, freeze_dir):
    freeze_dir = Path(freeze_dir)
    freeze = read_json(freeze_dir / "freeze.json")
    if (file_digest(freeze_dir / "freeze.json") != inputs_manifest["freeze_sha256"]
            or file_digest(freeze_dir / "PROTOCOL.md") != inputs_manifest["protocol_sha256"]
            or freeze["protocol_sha256"] != inputs_manifest["protocol_sha256"]
            or freeze["draws"] != DRAWS or freeze["seed"] != SEED
            or freeze["panels"] != list(MODELS)
            or freeze["primary_contrasts"] != [
                [m, s, c] for m in MODELS for s in SCOPES for c in INCREMENTS]):
        raise ValueError("Input binding or frozen comparison family differs.")


def run(args):
    from threadpoolctl import threadpool_limits
    started = time.monotonic()
    units, features, manifest = load_inputs(args.inputs, verify=True)
    verify_freeze(manifest, args.freeze_dir)
    if (not args.models or not set(args.models) <= set(MODELS)
            or len(set(args.models)) != len(args.models) or args.workers < 1):
        raise ValueError("Invalid fixed model panel or worker count.")
    if not 0 <= args.draw_start < DRAWS or not 1 <= args.draw_count <= DRAWS - args.draw_start:
        raise ValueError("Draw indices must remain within the frozen 1,000 draws.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    binding = {
        "status": "frozen_post_hoc_natural_refit_phase",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "phase": args.phase, "models": args.models, "seed": SEED,
        "draw_start": args.draw_start, "draw_count": args.draw_count,
        "workers": args.workers, "threads_per_worker": 1,
        "inputs_manifest_sha256": file_digest(Path(args.inputs) / "manifest.json"),
        "freeze_sha256": manifest["freeze_sha256"],
        "protocol_sha256": manifest["protocol_sha256"],
        "source_files_sha256": source_hashes(),
        "runtime": {"python": platform.python_version(), **{
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")}},
    }
    atomic_json(output / "binding.json", binding)
    complete = {"point_models": [], "draws_completed": 0}
    if args.phase in ("point", "both"):
        with threadpool_limits(limits=1):
            for model in args.models:
                try:
                    result = fit_panel(units[model], features[model], include_scores=True)
                except Exception as error:
                    result = {"status": "panel_failure_preserved", "error": repr(error),
                              "metrics": {}, "selection": {}}
                atomic_json(output / "points" / (model + ".json"), result)
                complete["point_models"].append(model)
                print(json.dumps({"phase": "point", "model": model,
                                  "status": result["status"], "seconds": result.get("seconds")}),
                      flush=True)
    if args.phase in ("draws", "both"):
        draw_ids = range(args.draw_start, args.draw_start + args.draw_count)
        with (output / "draws.jsonl").open("x") as handle:
            with mp.get_context("spawn").Pool(
                    args.workers, initializer=_initialize,
                    initargs=(str(args.inputs), args.models)) as pool:
                iterator = pool.imap_unordered(_draw, draw_ids, chunksize=1)
                while complete["draws_completed"] < args.draw_count:
                    if time.monotonic() - started > args.maximum_seconds:
                        atomic_json(output / "stopped.json", {
                            **complete, "status": "time_bound_reached_outputs_preserved"})
                        raise TimeoutError("Refit phase time bound reached.")
                    try:
                        result = iterator.next(timeout=30)
                    except mp.TimeoutError:
                        print(json.dumps({"phase": "waiting", **complete}), flush=True)
                        continue
                    handle.write(json.dumps(result, allow_nan=False) + "\n")
                    handle.flush()
                    complete["draws_completed"] += 1
                    print(json.dumps({"phase": "draw", "draw": result["draw"],
                                      "seconds": result["seconds"],
                                      "completed": complete["draws_completed"]}), flush=True)
    complete.update(
        status="phase_complete", elapsed_seconds=time.monotonic() - started,
        files_sha256={str(p.relative_to(output)): file_digest(p)
                      for p in sorted(output.rglob("*")) if p.is_file()})
    atomic_json(output / "complete.json", complete)
    return complete


def collect(args):
    units, _, manifest = load_inputs(args.inputs, verify=True)
    verify_freeze(manifest, args.freeze_dir)
    points, draws, bindings, source, weights_digests = {}, {}, [], None, {}
    for run_dir in args.runs:
        run_dir = Path(run_dir)
        binding = read_json(run_dir / "binding.json")
        if (binding["inputs_manifest_sha256"] != file_digest(Path(args.inputs) / "manifest.json")
                or binding["freeze_sha256"] != manifest["freeze_sha256"]):
            raise ValueError("Phases use different input or protocol bindings.")
        if source is not None and source != binding["source_files_sha256"]:
            raise ValueError("Phases use different scientific source snapshots.")
        source = binding["source_files_sha256"]
        completion = read_json(run_dir / "complete.json")
        for name, expected in completion["files_sha256"].items():
            if file_digest(run_dir / name) != expected:
                raise ValueError("Completed phase output changed.")
        bindings.append({"binding_sha256": file_digest(run_dir / "binding.json"),
                         "complete_sha256": file_digest(run_dir / "complete.json")})
        for file in sorted((run_dir / "points").glob("*.json")):
            if file.stem in points:
                raise ValueError("Repeated model point estimate.")
            points[file.stem] = read_json(file)
        if (run_dir / "draws.jsonl").exists():
            for row in read_jsonl(run_dir / "draws.jsonl"):
                index = row["draw"]
                if not 0 <= index < DRAWS:
                    raise ValueError("Unexpected bootstrap draw index.")
                if index in weights_digests and weights_digests[index] != row["weights_sha256"]:
                    raise ValueError("Unpaired block weights across model phases.")
                weights_digests[index] = row["weights_sha256"]
                for model, report in row["panels"].items():
                    if model not in MODELS or (model, index) in draws:
                        raise ValueError("Unexpected or repeated model/draw result.")
                    draws[model, index] = report
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    results, missing, failures = {}, {}, {}
    for model in MODELS:
        missing[model] = [index for index in range(DRAWS) if (model, index) not in draws]
        failures[model] = [index for index in range(DRAWS)
                           if (model, index) in draws and draws[model, index]["status"] != "complete"]
        for scope in evaluation_masks(units[model]):
            keys = [f"{scope}/auc/{method}" for method in METHODS]
            keys += [f"{scope}/increment/{name}" for name in INCREMENTS]
            for key in keys:
                point = points.get(model, {}).get("metrics", {}).get(key)
                samples = [draws.get((model, index), {}).get("metrics", {}).get(key)
                           for index in range(DRAWS)]
                primary = any(key.startswith(scope + "/increment/") for scope in SCOPES)
                results[model + "/" + key] = summarize_metric(point, samples, primary=primary)
    report = {
        "status": ("complete_with_explicit_unavailable_metrics"
                   if set(points) == set(MODELS) and not any(missing.values())
                   else "incomplete_required_points_or_draws_preserved"),
        "analysis_class": "post_hoc",
        "inputs_manifest_sha256": file_digest(Path(args.inputs) / "manifest.json"),
        "protocol_sha256": manifest["protocol_sha256"], "phase_bindings": bindings,
        "source_files_sha256": source, "draws": DRAWS, "seed": SEED,
        "comparison_family_size": FAMILY_SIZE, "results": results,
        "missing_draws": missing, "failed_draws": failures,
        "point_status": {m: points.get(m, {}).get("status", "missing") for m in MODELS},
        "estimability": {m: points.get(m, {}).get("estimability", {}) for m in MODELS},
        "interpretation": (
            "Conditional on the captured candidate frame, labels, features and fixed checkpoints. "
            "Observation-process availability is not an independent knowledge measure. "
            "Undefined draws prevent intervals; none are dropped or redrawn."),
    }
    atomic_json(output / "report.json", report)
    render_tables(output, report)
    atomic_json(output / "complete.json", {
        "status": report["status"],
        "files_sha256": {p.name: file_digest(p) for p in sorted(output.iterdir()) if p.is_file()},
    })
    return report


def render_tables(output, report):
    import csv
    rows = []
    for model in MODELS:
        for scope in SCOPES:
            for kind, names in (("auc", METHODS), ("increment", INCREMENTS)):
                for name in names:
                    result = report["results"][f"{model}/{scope}/{kind}/{name}"]
                    rows.append({"model": model, "scope": scope, "kind": kind, "method": name,
                                 "estimate": result["estimate"], "status": result["status"],
                                 "defined_draws": result["defined_draws"],
                                 "normal_95": result["normal_95"],
                                 "percentile_95": result["percentile_95"],
                                 "bonferroni_normal_95": result.get("bonferroni_normal_95")})
    with (Path(output) / "baseline-increments.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = ["# Post hoc natural baseline and incremental results", "",
            "Pointwise intervals require all 1,000 paired refits. The 16 primary",
            "incremental comparisons additionally receive Bonferroni normal intervals.",
            "Availability-adjusted predictors partly predict the observation process.", "",
            "| Model | Evaluation | Method | AUC or increment | Pointwise 95% normal interval | Defined draws |",
            "|---|---|---|---:|---|---:|"]
    for row in rows:
        estimate = "unavailable" if row["estimate"] is None else f"{row['estimate']:.5f}"
        ci = row["normal_95"]
        interval = "unavailable" if ci is None else f"[{ci[0]:.5f}, {ci[1]:.5f}]"
        text.append(f"| {row['model']} | {row['scope']} | {row['method']} | "
                    f"{estimate} | {interval} | {row['defined_draws']}/1000 |")
    (Path(output) / "RESULTS.md").write_text("\n".join(text) + "\n")
    conditional_rows = []
    conditional_text = [
        "# Conditional evaluation and estimability", "",
        "All subsets use the full-frame fitted predictors and validation choices.",
        "One-class or empty subsets have undefined AUC. Block counts are supplied",
        "to expose sparse support; no relation is silently removed.", "",
        "| Model | Evaluation subset | Candidates | Affirmative | Nonaffirmative | Blocks | Support |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for model in MODELS:
        for scope, support in report["estimability"].get(model, {}).items():
            conditional_text.append(
                f"| {model} | {scope} | {support['candidates']} | "
                f"{support['positive_candidates']} | {support['negative_candidates']} | "
                f"{support['blocks']} | {support['status']} |")
            for name in INCREMENTS:
                result = report["results"][f"{model}/{scope}/increment/{name}"]
                conditional_rows.append({
                    "model": model, "scope": scope, "increment": name, **support,
                    "estimate": result["estimate"], "interval_status": result["status"],
                    "defined_draws": result["defined_draws"],
                    "normal_95": result["normal_95"], "percentile_95": result["percentile_95"],
                })
    if conditional_rows:
        with (Path(output) / "conditional-increments.csv").open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(conditional_rows[0]))
            writer.writeheader()
            writer.writerows(conditional_rows)
    (Path(output) / "CONDITIONAL.md").write_text("\n".join(conditional_text) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("run", "collect"):
        p = sub.add_parser(command)
        p.add_argument("--inputs", type=Path, required=True)
        p.add_argument("--freeze-dir", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if command == "run":
            p.add_argument("--models", nargs="+", default=list(MODELS))
            p.add_argument("--phase", choices=("point", "draws", "both"), default="both")
            p.add_argument("--draw-start", type=int, default=0)
            p.add_argument("--draw-count", type=int, default=DRAWS)
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--maximum-seconds", type=float, default=43200)
        else:
            p.add_argument("--runs", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    result = run(args) if args.action == "run" else collect(args)
    print(json.dumps({"status": result["status"]}), flush=True)


if __name__ == "__main__":
    main()
