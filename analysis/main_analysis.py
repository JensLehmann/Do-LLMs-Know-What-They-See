"""Execute the complete frozen primary family on preverified main observations."""

from datetime import datetime, timezone
import os
from pathlib import Path
import time

from analysis.main_inference import (
    analysis_seed, graph_component, primary_decisions, refit_components, scalar_component,
)
from analysis.main_observations import require_main_frame
from analysis.parallel_refit import paired_refit_intervals_parallel
from exposurelab.io import atomic_json, file_digest, read_json


def run_primary(design, units, collapsed, panels, output, *, input_binding,
                workers=8, maximum_seconds=12 * 3600):
    """All six tests or an explicitly incomplete analysis; never a smaller family.

    The caller supplies verified model/output provenance as input_binding and
    preserves the secondary analyses separately. This entrypoint performs no
    model inference and never treats original/control assignment views as runs.
    """
    names = {f"run-{run:02d}" for run in range(6)}
    if (set(input_binding["treatment_models"]) != names
            or len({identity["experiment_provenance_sha256"]
                    for identity in input_binding["treatment_models"].values()}) != 6
            or not input_binding["protocol_sha256"]
            or set(input_binding["verified_measurements"]) != names
            or maximum_seconds <= 0):
        raise ValueError("Six distinct completed treatment identities and verified inputs are required.")
    for name in sorted(names):
        proof = input_binding["verified_measurements"][name]
        path = Path(proof["verification_file"])
        if file_digest(path) != proof["verification_sha256"]:
            raise ValueError("Independent measurement verification changed.")
        verified = read_json(path)
        if (verified["status"] != "main_checkpoint_all_measurements_verified"
                or verified["checkpoint"] != name
                or verified["model"] != input_binding["treatment_models"][name]
                or verified["protocol_sha256"] != input_binding["protocol_sha256"]
                or verified["likelihood_inputs"] != 89088
                or verified["retention_prompts"] != {"ifeval": 541, "ifbench": 300}
                or verified["behavioral_blocks"] != ["unit", "pairs", "counterfactual"]):
            raise ValueError("A treatment's complete independent measurement audit is missing.")
    strata = require_main_frame(design, units, collapsed, panels)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "input-binding.json", input_binding)
    started = time.monotonic()
    state = {
        "status": "assembling_primary_family", "pid": os.getpid(), "completed_components": [],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    components = {}

    def remaining():
        value = maximum_seconds - (time.monotonic() - started)
        if value <= 0:
            raise TimeoutError("Primary-analysis CPU bound reached; preserve incomplete work.")
        return value

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["elapsed_seconds"] = time.monotonic() - started
        atomic_json(output / "state.json", state)

    def progress(value):
        state["predictive_progress"] = value
        save()

    save()
    try:
        test_strata = {unit.unit_id: (unit.split, unit.relation, unit.base_cell)
                       for unit in units if unit.split == "test"}
        scalar = [row for run in range(6) for row in collapsed[run]["scalar_primary"]]
        for which in ("entity", "fact"):
            remaining()
            name = "scalar_" + which
            state["status"] = "bootstrapping_" + name
            save()
            components[name] = scalar_component(scalar, test_strata, which, draws=5000)
            atomic_json(output / (name + ".json"), components[name])
            state["completed_components"].append(name)
            remaining()
            name = "pair_" + which
            state["status"] = "bootstrapping_" + name
            save()
            edges = [row for run in range(6) for row in collapsed[run]["comparison_edges_primary"][which]]
            components[name] = graph_component(edges, test_strata, which, draws=5000)
            atomic_json(output / (name + ".json"), components[name])
            state["completed_components"].append(name)
        state["status"] = "refitting_primary_predictive_comparisons"
        save()
        refits = paired_refit_intervals_parallel(
            panels, strata, [("assertion_probe", "calibrated_verbal"),
                            ("assertion_probe", "likelihood")],
            draws=1000, seed=analysis_seed("h2_primary_refit"), workers=workers,
            maximum_seconds=remaining(), progress=progress)
        atomic_json(output / "predictive-refits.json", refits)
        for name, component in refit_components(refits).items():
            components[name] = component
            atomic_json(output / (name + ".json"), component)
            state["completed_components"].append(name)
        remaining()
        decisions = primary_decisions(components)
        atomic_json(output / "primary-decisions.json", decisions)
        atomic_json(output / "complete.json", {
            "status": "six_component_primary_analysis_complete_secondaries_separate",
            "input_binding_sha256": file_digest(output / "input-binding.json"),
            "components": {name: file_digest(output / (name + ".json")) for name in components},
            "predictive_refits_sha256": file_digest(output / "predictive-refits.json"),
            "decisions_sha256": file_digest(output / "primary-decisions.json"),
            "worker_sha256": file_digest(Path(__file__)),
        })
        state["status"] = "primary_family_complete_secondaries_separate"
        return decisions
    except BaseException as error:
        state.update(status="incomplete_primary_analysis", error=repr(error))
        raise
    finally:
        save()
