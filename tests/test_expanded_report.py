from pathlib import Path
import tempfile
import unittest

from analysis.acquisition_followup import counting_items, format_tasks
from analysis.expanded_report import METRICS, assemble
from exposurelab.controls import frequency_controls, instruction_controls
from exposurelab.design import Design, Unit, assigned_cell


def synthetic_bundle():
    design = Design("fixture", 192, 20261026)
    units = [
        Unit(f"{r}:{cell}:{i}", r, "Subject Name",
             ("Target Name", "Second Name", "Third Name", "Fourth Name"), 0, "test", cell)
        for r in ("author", "material") for cell in range(6) for i in range(3)
    ]
    panels = {}
    for run in range(7):
        name = f"run-{run:02d}" if run < 6 else "original32B"
        panel = []
        for unit in units:
            m, f = assigned_cell(design, unit, run % 6)
            y, p = float(f == 16), .4 + .2 * (m == 256)
            familiar = .1 + .2 * (m == 256) + {0: 0, 4: .1, 16: .4}[f]
            row = {metric: 1.0 for metric in METRICS}
            row.update(
                unit_id=unit.unit_id, relation=unit.relation, split="test", base_cell=unit.base_cell,
                familiarity=familiar, familiarity_generated=familiar,
                familiarity_generated_lower=familiar, familiarity_generated_upper=familiar,
                free_strict=y, free_content=y, free_alias=y, plain_strict=y, plain_content=y,
                plain_alias=y, choice_strict=y, choice_content=y,
                numeric_confidence=p, coded_confidence=.5,
                calibration_bias=p-y, calibration_bias_lower=p-y, calibration_bias_upper=p-y,
                alias_calibration_bias=p-y, alias_calibration_bias_lower=p-y,
                alias_calibration_bias_upper=p-y, coded_calibration_bias=.5-y,
                brier=(p-y)**2, brier_lower=(p-y)**2, brier_upper=(p-y)**2,
                abstained=0, free_category="exact_name", plain_category="exact_name",
            )
            panel.append(row)
        panels[name] = panel
    controls = frequency_controls(20261025) + instruction_controls(20261025)
    for item in counting_items(20261029):
        for task in format_tasks(item):
            if task["variant"] in ("option_code", "supplied_name_to_code"):
                controls.append({
                    "task_id": task["task_id"], "task": "new_" + task["variant"],
                    "correct": task["correct_code"], "control_counts": item["counts"], "template": 0,
                })
    tasks = {t["task_id"]: t for t in controls}
    models = {name: {tid: {"correct": True} for tid in tasks} for name in panels}
    return {
        "design": design, "test_units": units, "panels": panels, "tasks": tasks,
        "models": models, "checkpoint_proofs": {}, "inference_bindings": {},
    }


class ExpandedReportTest(unittest.TestCase):
    def test_report_preserves_known_effects_and_writes_finite_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            report = assemble(synthetic_bundle(), Path(temp) / "report", draws=100)
            self.assertEqual(report["primary_family"]["status"], "complete")
            tests = report["primary_family"]["tests"]
            self.assertAlmostEqual(tests["familiarity_entity"]["estimate"], .2)
            self.assertAlmostEqual(tests["familiarity_fact"]["estimate"], .3)
            self.assertAlmostEqual(tests["calibration_bias_entity"]["estimate"], .2)
            self.assertAlmostEqual(
                report["original_vs_added_relations"]["familiarity_entity"]["added_minus_old"]["estimate"], 0)
            self.assertEqual(report["controls"]["new_option_code"]["summary"]["run-00"]["correct"], 384)
            self.assertTrue((Path(temp) / "report/complete.json").exists())
            self.assertIn("Primary contrasts", (Path(temp) / "report/README.md").read_text())


if __name__ == "__main__":
    unittest.main()
