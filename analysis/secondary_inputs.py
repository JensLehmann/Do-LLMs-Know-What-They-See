"""Bind complete secondary point files to their independent checkpoint audits."""
from pathlib import Path
import math

from analysis.main_inputs import checkpoint_proof
from exposurelab.design import assigned_cell
from exposurelab.io import file_digest, read_json, read_jsonl

POINT_STATUS = "checkpoint_secondary_points_complete_six_run_uncertainty_separate"
ORIGINAL_STATUS = "six_original_assignment_views_complete_one_original_checkpoint"


def required_views():
    return {**{f"run-{run:02d}/view-{run:02d}": (f"run-{run:02d}", run) for run in range(6)},
            **{f"matched-control/view-{run:02d}": ("matched-control", run) for run in range(6)}}


def _unit_frame(rows, design, units, run):
    if [row["unit_id"] for row in rows] != [unit.unit_id for unit in units]:
        raise ValueError("Secondary observations must preserve the complete ordered unit frame.")
    for row, unit in zip(rows, units, strict=True):
        if (row["run"] != run or row["split"] != unit.split or row["relation"] != unit.relation
                or row["base_cell"] != unit.base_cell
                or tuple(row["cell"]) != assigned_cell(design, unit, run)):
            raise ValueError("Secondary unit metadata differs from the fixed assignment.")


def read_point(record, checkpoint, run, design, units, *, protocol_sha256, point_source_sha256):
    """Recheck every saved point-output hash and its complete independent audit."""
    path = Path(record["completion_file"])
    if file_digest(path) != record["completion_sha256"]:
        raise ValueError("The secondary point completion changed.")
    complete = read_json(path)
    if (complete["status"] != POINT_STATUS or complete["checkpoint"] != checkpoint
            or complete["assignment_view"] != run or complete["units"] != len(units)
            or complete["protocol_sha256"] != protocol_sha256
            or complete["source_manifest_sha256"] != point_source_sha256):
        raise ValueError("The secondary point completion belongs to a different frame.")
    required = {
        "input-binding.json", "unit-observations.jsonl", "behavioral-summary.json",
        "collapsed-observations.json", "readout-controls.json", "readout-scores.npz",
        "original-control-parity.json",
    }
    if set(complete["output_sha256"]) != required:
        raise ValueError("The full checkpoint point inventory is required.")
    for name, expected in complete["output_sha256"].items():
        if file_digest(path.parent / name) != expected:
            raise ValueError(f"A saved point-analysis file changed: {name}")
    binding = read_json(path.parent / "input-binding.json")
    if (binding["checkpoint"] != checkpoint or binding["assignment_view"] != run
            or binding["protocol_sha256"] != protocol_sha256
            or binding["verification_sha256"] != complete["verification_sha256"]):
        raise ValueError("Point completion and input provenance disagree.")
    audit = checkpoint_proof(
        binding["verification_file"], binding["verification_sha256"], checkpoint, protocol_sha256)
    if (audit["model"] != binding["model"]
            or audit["feature_audit"]["complete_sha256"] != binding["feature_completion_sha256"]):
        raise ValueError("The point files no longer match their audited model/features.")
    rows = list(read_jsonl(path.parent / "unit-observations.jsonl"))
    _unit_frame(rows, design, units, run)
    collapsed = read_json(path.parent / "collapsed-observations.json")
    alternatives = collapsed["alternative_object_all_splits"]
    if [row["unit_id"] for row in alternatives] != [unit.unit_id for unit in units]:
        raise ValueError("Alternative-object observations lack complete ordered coverage.")
    for row, alternative in zip(rows, alternatives, strict=True):
        if (alternative["run"] != run or alternative["split"] != row["split"]
                or alternative["relation"] != row["relation"]
                or tuple(alternative["cell"]) != tuple(row["cell"])
                or not math.isclose(alternative["designated_score"], row["familiarity"], abs_tol=1e-12)
                or not math.isclose(alternative["value"],
                                    row["familiarity"] - alternative["alternative_score"], abs_tol=1e-12)):
            raise ValueError("Alternative-object observations changed their assignment.")
        row["alternative_familiarity"] = alternative["alternative_score"]
        row["designated_minus_alternative"] = alternative["value"]
        row["confidence_minus_free_accuracy"] = row["prospective_confidence"] - row["free_correct"]
    return {
        "completion": complete, "binding": binding, "audit": audit, "rows": rows,
        "collapsed": collapsed, "readout": read_json(path.parent / "readout-controls.json"),
    }


def read_original(record, design, units, *, protocol_sha256, point_source_sha256):
    path = Path(record["completion_file"])
    if file_digest(path) != record["completion_sha256"]:
        raise ValueError("The original-checkpoint point completion changed.")
    complete = read_json(path)
    if (complete["status"] != ORIGINAL_STATUS or complete["independent_original_checkpoints"] != 1
            or complete["assignment_views"] != 6 or complete["protocol_sha256"] != protocol_sha256
            or complete["source_manifest_sha256"] != point_source_sha256):
        raise ValueError("Original baseline provenance differs from one shared checkpoint.")
    required = {f"view-{run:02d}/{name}" for run in range(6)
                for name in ("unit-observations.jsonl", "collapsed-observations.json")}
    if not required <= set(complete["files_sha256"]):
        raise ValueError("The original baseline manifest omits required unit/alternative views.")
    for name, expected in complete["files_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("An original baseline file leaves its verified directory.")
        if file_digest(path.parent / relative) != expected:
            raise ValueError("A verified original baseline file changed.")
    reference = None
    for run in range(6):
        rows = list(read_jsonl(path.parent / f"view-{run:02d}/unit-observations.jsonl"))
        _unit_frame(rows, design, units, run)
        collapsed = read_json(path.parent / f"view-{run:02d}/collapsed-observations.json")
        alternatives = collapsed["alternative_object_all_splits"]
        if [row["unit_id"] for row in alternatives] != [unit.unit_id for unit in units]:
            raise ValueError("Original alternative-object coverage differs.")
        for row, alternative in zip(rows, alternatives, strict=True):
            if (alternative["run"] != run or alternative["split"] != row["split"]
                    or alternative["relation"] != row["relation"]
                    or tuple(alternative["cell"]) != tuple(row["cell"])
                    or not math.isclose(alternative["designated_score"], row["familiarity"], abs_tol=1e-12)
                    or not math.isclose(alternative["value"],
                                        row["familiarity"] - alternative["alternative_score"], abs_tol=1e-12)):
                raise ValueError("Original alternative-object metadata or contrast differs.")
            row["alternative_familiarity"] = alternative["alternative_score"]
            row["designated_minus_alternative"] = alternative["value"]
            row["confidence_minus_free_accuracy"] = row["prospective_confidence"] - row["free_correct"]
        common = [{key: value for key, value in row.items() if key not in {"run", "cell"}}
                  for row in rows]
        if reference is None:
            reference, original = common, rows
        elif common != reference:
            raise ValueError("The original model's assignment views do not share identical observations.")
    return original


def load_secondary_family(design, units, points, original_record, *,
                          protocol_sha256, point_source_sha256):
    """Require six distinct treatments and all six views of one matched control."""
    units = list(units)
    if (design.name != "confirmatory" or design.units != 3072 or design.runs != 6
            or len(units) != 3072 or len({unit.unit_id for unit in units}) != 3072
            or set(points) != set(required_views())):
        raise ValueError("The entire main family and all twelve point views are required.")
    loaded, models, views = {}, {}, required_views()
    for key, (checkpoint, run) in views.items():
        item = read_point(points[key], checkpoint, run, design, units,
                          protocol_sha256=protocol_sha256, point_source_sha256=point_source_sha256)
        loaded[key] = item
        if checkpoint in models and models[checkpoint] != item["binding"]["model"]:
            raise ValueError("Views of one checkpoint refer to different model identities.")
        models[checkpoint] = item["binding"]["model"]
    identities = [model["experiment_provenance_sha256"] for model in models.values()]
    if len(models) != 7 or len(set(identities)) != 7:
        raise ValueError("Require seven distinct trained checkpoint identities, including the control.")
    reference = None
    for run in range(6):
        rows = loaded[f"matched-control/view-{run:02d}"]["rows"]
        common = [{key: value for key, value in row.items() if key not in {"run", "cell"}}
                  for row in rows]
        if reference is None:
            reference = common
        elif common != reference:
            raise ValueError("Matched-control views do not share the same unit observations.")
    original = read_original(original_record, design, units,
                             protocol_sha256=protocol_sha256, point_source_sha256=point_source_sha256)
    return {
        "treatments": {run: loaded[f"run-{run:02d}/view-{run:02d}"]["rows"] for run in range(6)},
        "original": original, "matched_control": loaded["matched-control/view-00"]["rows"],
        "views": loaded, "models": models,
        "binding": {"protocol_sha256": protocol_sha256, "point_source_sha256": point_source_sha256,
                    "points": points, "original": original_record,
                    "independent_treatment_checkpoints": 6, "independent_matched_control_checkpoints": 1,
                    "independent_original_checkpoints": 1},
    }
