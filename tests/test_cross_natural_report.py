from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from analysis.cross_natural_report import (
    ANALYSIS_FILES, METHODS, MODELS, checked_inputs, file_sha, format_auc,
    interval_fields, summarize, write_report,
)


def interval(estimate, undefined=0):
    available = estimate is not None and not undefined
    return {
        "estimate": estimate, "draws": 1000,
        "defined_draws": 1000 - undefined, "undefined_draws": undefined,
        "status": "complete" if available else "interval_undefined_no_draws_discarded",
        "normal_95": [estimate - .1, estimate + .1] if available else None,
    }


def fixture():
    data = {
        "report": {
            "status": "cross_family_full_refit_computation_complete",
            "draws": 1000, "point_failures": {}, "failed_draws": [],
            "points": {}, "results": {},
        },
        "profiles": {}, "coverage": {}, "observed": {}, "gaps": {},
        "bindings": {"models": {}, "annotation_status": "cross_passage_annotation_complete"},
        "provenance": {},
    }
    for offset, (model, (_, index)) in enumerate(MODELS.items()):
        metrics = {}
        for method in METHODS:
            for prefix in ("auc", "transfer_auc"):
                key = f"readout/{prefix}/{method}"
                metrics[key] = .72 + offset * .1
                data["report"]["results"][model + "/" + key] = interval(metrics[key])
        data["report"]["points"][model] = {"metrics": metrics}
        for baseline in ("entity_cue_probe", "counts_and_covariates", "likelihood"):
            data["gaps"][model + "/probe_minus_" + baseline] = interval(0.0)
        positive = 13 + offset * 16
        data["coverage"][model] = {
            "units": 1577,
            "splits": {s: {"affirmative": positive, "not_detected": n - positive}
                       for s, n in (("train", 395), ("validation", 395), ("test", 787))},
        }
        data["observed"][model] = {
            "test_candidates_with_context": 37 + offset, "affirmative": positive,
            "auc": {method: {"primary": .61 + .03 * offset} for method in METHODS},
        }
        data["bindings"]["models"][model] = {"corpus_index": index}
        data["profiles"][model] = {
            "coverage": {"measurement_candidates": 1577, "accessible_document_records": 99},
            "distinct_completed_queries": 6172, "unique_identified_documents": 91,
        }
    return data


def write_fixture(root, data):
    analysis, profile = root / "analysis", root / "profiles"
    analysis.mkdir()
    profile.mkdir()
    for filename, key in (
        ("predictive-results.json", "report"), ("input-binding.json", "bindings"),
        ("coverage.json", "coverage"), ("paired-control-gaps.json", "gaps"),
        ("observed-context-diagnostic.json", "observed"),
    ):
        (analysis / filename).write_text(json.dumps(data[key]))
    (analysis / "environment.json").write_text("{}")
    (analysis / "draws.jsonl").write_text(
        "".join(json.dumps({"draw": i, "failures": {}}) + "\n" for i in range(1000)))
    complete = {
        "status": "cross_family_natural_analysis_complete_with_explicit_unavailable_metrics",
        "policy_sha256": "analysis-policy", "point_failures": {}, "failed_draws": [],
        "files_sha256": {name: file_sha(analysis / name) for name in ANALYSIS_FILES},
    }
    (analysis / "complete.json").write_text(json.dumps(complete))
    for model, value in data["profiles"].items():
        (profile / (model + ".json")).write_text(json.dumps(value))
    (profile / "complete.json").write_text(json.dumps({
        "status": "cross_corpus_profiles_complete", "policy_sha256": "profile-policy",
        "reports_sha256": {model: file_sha(profile / (model + ".json")) for model in MODELS},
    }))
    return analysis, profile


class CrossNaturalReportTest(unittest.TestCase):
    def test_keeps_own_index_denominators_and_has_no_verbal_row(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis, profiles = write_fixture(root, data)
            result = summarize(checked_inputs(analysis, profiles, "analysis-policy", "profile-policy"))
            self.assertEqual([r["test_detected_positive"] for r in result["coverage"]], [13, 29])
            self.assertEqual([r["test_with_context"] for r in result["coverage"]], [37, 38])
            self.assertEqual({r["method"] for r in result["readouts"]}, set(METHODS))
            write_report(result, root / "rendered")
            table = (root / "rendered/table.tex").read_text()
            self.assertIn("OLMoE 0125 Instruct", table)
            self.assertIn("0.720 [0.620, 0.820]", table)
            self.assertIn("0.820 [0.720, 0.920]", table)
            self.assertIn("787", table)

    def test_changed_inputs_are_rejected_even_with_complete_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            analysis, profiles = write_fixture(Path(tmp), fixture())
            with (analysis / "coverage.json").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "Changed analysis file"):
                checked_inputs(analysis, profiles, "analysis-policy", "profile-policy")

    def test_complete_marker_cannot_hide_missing_draw(self):
        with tempfile.TemporaryDirectory() as tmp:
            analysis, profiles = write_fixture(Path(tmp), fixture())
            path = analysis / "draws.jsonl"
            path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
            marker = analysis / "complete.json"
            complete = json.loads(marker.read_text())
            complete["files_sha256"]["draws.jsonl"] = file_sha(path)
            marker.write_text(json.dumps(complete))
            with self.assertRaisesRegex(ValueError, "Draw identities"):
                checked_inputs(analysis, profiles, "analysis-policy", "profile-policy")

    def test_wrong_index_and_changed_test_frame_are_rejected(self):
        data = fixture()
        data["bindings"]["models"]["pythia"]["corpus_index"] = MODELS["olmoe"][1]
        with self.assertRaisesRegex(ValueError, "Wrong model/index"):
            summarize(data)
        data = fixture()
        data["coverage"]["olmoe"]["splits"]["test"]["not_detected"] -= 1
        with self.assertRaisesRegex(ValueError, "Changed test frame"):
            summarize(data)

    def test_undefined_interval_is_not_replaced_by_zero_or_selected_draws(self):
        data = fixture()
        key = "olmoe/readout/auc/assertion_probe"
        estimate = data["report"]["results"][key]["estimate"]
        data["report"]["results"][key] = interval(estimate, undefined=1)
        row = summarize(data)["readouts"][0]
        self.assertEqual(row["undefined_draws"], 1)
        self.assertEqual(format_auc(row), "0.720 [CI unavailable]")
        bad = deepcopy(data)
        bad["report"]["results"][key]["normal_95"] = [.5, .9]
        with self.assertRaisesRegex(ValueError, "Incomplete draws"):
            summarize(bad)
        self.assertEqual(format_auc({"auc": None, "ci_low": None}), "Unavailable")

    def test_interval_estimate_mismatch_and_clipping_are_not_hidden(self):
        with self.assertRaisesRegex(ValueError, "Point and interval"):
            interval_fields(interval(.7), .8)
        fields = interval_fields(interval(.99), .99)
        self.assertGreater(fields["ci_high"], 1)
        self.assertEqual(format_auc({"auc": .99, **fields}), "0.990 [0.890, 1.090]")

    def test_wrong_policy_and_failed_fit_require_inspection(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            analysis, profiles = write_fixture(Path(tmp), data)
            with self.assertRaisesRegex(ValueError, "Analysis policy mismatch"):
                checked_inputs(analysis, profiles, "other-policy", "profile-policy")
            marker = analysis / "complete.json"
            complete = json.loads(marker.read_text())
            complete["failed_draws"] = [{"draw": 19}]
            marker.write_text(json.dumps(complete))
            with self.assertRaisesRegex(ValueError, "Failed fits require inspection"):
                checked_inputs(analysis, profiles, "analysis-policy", "profile-policy")


if __name__ == "__main__":
    unittest.main()
