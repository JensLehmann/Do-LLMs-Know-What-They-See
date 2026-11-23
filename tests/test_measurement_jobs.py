import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from analysis.measurement_jobs import materialize_job
from exposurelab.io import atomic_json, file_digest


class MeasurementJobsTests(unittest.TestCase):
    def fixture(self, root):
        dispatch = root / "dispatch"
        dispatch.mkdir()
        raw = [b'{"task_id":"a","options":{"B":"right","A":"left"}}\n',
               b'{"task_id":"b","options":{}}\n',
               b'{"task_id":"c","options":{"A":"yes","B":"no"}}\n']
        (dispatch / "canonical-tasks.jsonl").write_bytes(b"".join(raw))
        atomic_json(dispatch / "selection.json", {"canonical_task_ids": ["a", "c"]})
        atomic_json(dispatch / "complete.json", {
            "protocol_sha256": "protocol", "canonical_calls_across_all_blocks": 3,
            "canonical_tasks_sha256": hashlib.sha256(b"".join(raw)).hexdigest(),
            "analysis_task_map_sha256": "mapping",
            "jobs": {"run-00": {"selection": "selection.json",
                                "selection_sha256": file_digest(dispatch / "selection.json"),
                                "distinct_model_calls": 2}},
        })
        return dispatch, raw

    def test_exact_bytes_option_order_and_subset_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dispatch, raw = self.fixture(root)
            result = materialize_job(dispatch, "run-00", root / "out", "protocol")
            self.assertEqual((root / "out/tasks.jsonl").read_bytes(), raw[0] + raw[2])
            self.assertEqual(result["tasks"], 2)
            self.assertEqual(result["tasks_sha256"], file_digest(root / "out/tasks.jsonl"))
            with self.assertRaises(ValueError):
                materialize_job(dispatch, "run-00", root / "out", "protocol")

    def test_changed_source_or_missing_selected_id_cannot_complete(self):
        for change in ("source", "selection"):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                dispatch, _ = self.fixture(root)
                if change == "source":
                    with (dispatch / "canonical-tasks.jsonl").open("ab") as f:
                        f.write(b'{"task_id":"extra"}\n')
                else:
                    atomic_json(dispatch / "selection.json", {"canonical_task_ids": ["a", "missing"]})
                    manifest = json.loads((dispatch / "complete.json").read_text())
                    manifest["jobs"]["run-00"]["selection_sha256"] = file_digest(dispatch / "selection.json")
                    atomic_json(dispatch / "complete.json", manifest)
                with self.assertRaises(ValueError):
                    materialize_job(dispatch, "run-00", root / "out", "protocol")
                self.assertFalse((root / "out/manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
