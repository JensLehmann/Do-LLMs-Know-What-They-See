"""Full cross-family refits with index-specific labels and shared block weights."""
import multiprocessing as mp
from pathlib import Path
import time

from analysis.natural_inference import stage_fit, summarize
from analysis.natural_models import block_weights
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, stable_seed, write_jsonl

_UNITS = _PANELS = _SEED = _LIMIT = None


def write_cache(folder, units, features):
    import numpy as np
    if not units or set(units) != set(features):
        raise ValueError("Require matching nonempty model panels.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    frame = None
    manifest = {"models": {}, "files_sha256": {}}
    for model in sorted(units):
        current = [(u["unit_id"], u["split"], u["block_id"]) for u in units[model]]
        if frame is not None and current != frame:
            raise ValueError("Cross-family panels must preserve identical unit order and blocks.")
        frame = current
        filename = model + "-units.jsonl"
        write_jsonl(folder / filename, units[model])
        spec = {"units": filename, "layers": features[model]["layers"],
                "matrices": {}, "likelihood": {},
                "feature_complete_sha256": features[model]["complete_sha256"]}
        for (family, wording), array in features[model]["matrices"].items():
            filename = f"{model}-{family}-{wording}.npy"
            np.save(folder / filename, array, allow_pickle=False)
            spec["matrices"][family + "/" + str(wording)] = filename
        for wording, array in features[model]["likelihood"].items():
            filename = f"{model}-likelihood-{wording}.npy"
            np.save(folder / filename, array, allow_pickle=False)
            spec["likelihood"][str(wording)] = filename
        manifest["models"][model] = spec
    manifest["files_sha256"] = {
        f.name: file_digest(f) for f in folder.iterdir() if f.is_file()}
    atomic_json(folder / "manifest.json", manifest)
    return manifest


def load_cache(folder, *, verify):
    import numpy as np
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    if verify:
        for name, expected in manifest["files_sha256"].items():
            if file_digest(folder / name) != expected:
                raise ValueError("Aligned analysis cache changed.")
    units, panels, frame = {}, {}, None
    for model, spec in manifest["models"].items():
        units[model] = list(read_jsonl(folder / spec["units"]))
        current = [(u["unit_id"], u["split"], u["block_id"]) for u in units[model]]
        if frame is not None and current != frame:
            raise ValueError("Cached cross-family block frames differ.")
        frame = current
        feature = {"layers": spec["layers"], "matrices": {}, "likelihood": {}}
        for key, filename in spec["matrices"].items():
            family, wording = key.split("/")
            feature["matrices"][family, int(wording)] = np.load(
                folder / filename, mmap_mode="r", allow_pickle=False)
        feature["likelihood"] = {
            int(w): np.load(folder / name, mmap_mode="r", allow_pickle=False)
            for w, name in spec["likelihood"].items()}
        panels[model] = {"feature": feature}
    return units, panels


def _initialize(folder, seed):
    global _UNITS, _PANELS, _SEED, _LIMIT
    from threadpoolctl import threadpool_limits
    _LIMIT = threadpool_limits(limits=1)
    _UNITS, _PANELS = load_cache(folder, verify=False)
    _SEED = seed


def _draw(index):
    import numpy as np
    started = time.monotonic()
    weights = block_weights(
        next(iter(_UNITS.values())),
        np.random.default_rng(stable_seed(_SEED, "natural_refit", index)))
    metrics, selected, failures, fits = {}, {}, {}, 0
    for model, panel in _PANELS.items():
        try:
            report, _ = stage_fit(_UNITS[model], panel, weights, _SEED)
            metrics.update({model + "/" + k: v for k, v in report["metrics"].items()})
            selected[model] = report["selection"]
            fits += report["model_fits"]
        except Exception as error:
            failures[model] = repr(error)
    return {
        "draw": index, "status": "complete" if not failures else "failed_preserved",
        "metrics": metrics, "selection": selected, "failures": failures,
        "model_fits": fits, "seconds": time.monotonic() - started,
    }


def cross_refits(folder, *, draws=1000, workers=12, seed=2026102817,
                 maximum_seconds=21600, progress=None):
    import numpy as np
    from threadpoolctl import threadpool_limits
    if draws < 2 or workers < 1:
        raise ValueError("Require at least two refits and a positive worker count.")
    units, panels = load_cache(folder, verify=True)
    points, failures, started = {}, {}, time.monotonic()
    with threadpool_limits(limits=1):
        for model, panel in panels.items():
            try:
                result, scores = stage_fit(units[model], panel, np.ones(len(units[model])), seed)
                points[model] = result
                if progress:
                    progress({"phase": "point", "model": model, "result": result,
                              "scores": {k: {n: v.tolist() for n, v in x.items()} for k, x in scores.items()}})
            except Exception as error:
                failures[model] = repr(error)
                if progress:
                    progress({"phase": "point_failure", "model": model, "error": repr(error)})
    point_metrics = {m + "/" + k: v for m, row in points.items() for k, v in row["metrics"].items()}
    complete = {}
    with mp.get_context("spawn").Pool(workers, initializer=_initialize, initargs=(str(folder), seed)) as pool:
        iterator = pool.imap_unordered(_draw, range(draws), chunksize=1)
        while len(complete) < draws:
            if time.monotonic() - started > maximum_seconds:
                raise TimeoutError("Cross-family refit bound reached; preserve completed draws.")
            try:
                row = iterator.next(timeout=30)
            except mp.TimeoutError:
                if progress:
                    progress({"phase": "waiting", "completed_draws": len(complete)})
                continue
            if row["draw"] in complete:
                raise ValueError("Repeated cross-family draw.")
            complete[row["draw"]] = row
            if progress:
                progress({"phase": "draw", "result": row})
    ordered = [complete[i] for i in range(draws)]
    return {
        "status": "cross_family_full_refit_computation_complete",
        "points": points, "point_failures": failures, "draws": draws, "workers": workers, "seed": seed,
        "results": {k: summarize(v, [r["metrics"].get(k) for r in ordered]) for k, v in point_metrics.items()},
        "failed_draws": [{"draw": r["draw"], "failures": r["failures"]} for r in ordered if r["failures"]],
        "elapsed_seconds": time.monotonic() - started,
        "interpretation": "Each model uses its own index-specific labels and counts. Identical entity/alias-block multiplicities are shared; models are not pooled or treated as training replications. Undefined or failed required draws prevent that interval.",
    }
