from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from exposurelab.io import file_digest
from exposurelab.qa_rendering import serialize_pair_qa_templates, serialize_qa_templates
from exposurelab.relations import RELATIONS
from exposurelab.source_variant import materialize


def frozen_templates():
    def formatter(messages):
        return "<bos>" + "".join(
            f"<{message['role']}>\n{message['content']}\n" for message in messages) + "<eos>"
    return {
        "schema": 1, "model": "test/tokenizer", "revision": "a" * 40,
        "chat_template_sha256": "b" * 64,
        "qa_templates": serialize_qa_templates(formatter),
        "pair_templates": serialize_pair_qa_templates(formatter),
    }


PROBE = r"""
from collections import Counter
from exposurelab.audit import audit_passages
from exposurelab.design import Design, assigned_cell, generate_units, passages
from exposurelab.relations import RELATIONS
import json
design=Design("variant-test",192,20261025)
all_units=generate_units(design)
units=[next(u for u in all_units if u.relation==r.key) for r in RELATIONS]
records=[]
for run in range(6):
 rows=list(passages(design,units,run))
 audit=audit_passages(design,units,run,rows)
 chat=[r for r in rows if "<user>" in r["text"]]
 records.append({
  "status":audit["status"],
  "fact_presentations":sum(r["fact"] is not None for r in rows),
  "expected_facts":sum(assigned_cell(design,u,run)[1] for u in units),
  "pair_chat_counts":dict(Counter(r["pair"] for r in chat)),
  "chat_count":len(chat),
 })
print(json.dumps({"runs":records,"units":len(units)}))
"""


class SourceVariantTest(unittest.TestCase):
    def test_all_variants_preserve_counts_and_defaults_in_separate_imports(self):
        root = Path(__file__).resolve().parents[1]
        initial_files = {name: file_digest(root / "exposurelab" / name)
                         for name in ("design.py", "relations.py", "qa_rendering.py")}
        initial_registry = [asdict(relation) for relation in RELATIONS]
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("mixed_qa", "native_chat", "balanced_chat"):
                output = Path(folder) / kind
                record = materialize(output, kind, None if kind == "mixed_qa" else frozen_templates())
                self.assertEqual(record["status"], "materialized_not_trained")
                for name, expected in record["files"].items():
                    self.assertEqual(file_digest(output / name), expected)
                result = subprocess.run(
                    [sys.executable, "-c", PROBE], cwd=output,
                    text=True, capture_output=True, check=True, timeout=60,
                )
                result = json.loads(result.stdout)
                self.assertEqual(result["units"], 8)
                for run in result["runs"]:
                    self.assertEqual(run["status"], "passed")
                    self.assertEqual(run["fact_presentations"], run["expected_facts"])
                    if kind == "mixed_qa":
                        self.assertEqual(run["chat_count"], 0)
                    elif kind == "native_chat":
                        self.assertEqual(run["chat_count"], run["expected_facts"] // 2)
                    else:
                        self.assertEqual(run["chat_count"], 8 * 4 * 8)
                        self.assertEqual(set(run["pair_chat_counts"].values()), {8})
        self.assertEqual(initial_registry, [asdict(relation) for relation in RELATIONS])
        self.assertEqual(initial_files, {
            name: file_digest(root / "exposurelab" / name) for name in initial_files
        })

    def test_invalid_templates_fail_without_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, change in enumerate(("revision", "content", "placeholder", "duplicates")):
                record = deepcopy(frozen_templates())
                if change == "revision":
                    record["revision"] = "main"
                elif change == "content":
                    record["pair_templates"] = ["Changed {s} to {o}.", "Other {s} {o}."]
                elif change == "placeholder":
                    record["pair_templates"] = [
                        record["pair_templates"][0] + "{unknown}", record["pair_templates"][1]]
                else:
                    record["pair_templates"] = [record["pair_templates"][0]] * 2
                output = Path(folder) / str(index)
                with self.assertRaises((ValueError, KeyError)):
                    materialize(output, "balanced_chat", record)
                self.assertFalse(output.exists())

    def test_existing_destination_and_nested_variant_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "variant"
            materialize(output, "balanced_chat", frozen_templates())
            manifest_hash = file_digest(output / "source-variant.json")
            with self.assertRaises(FileExistsError):
                materialize(output, "mixed_qa")
            self.assertEqual(file_digest(output / "source-variant.json"), manifest_hash)
            command = (
                "from exposurelab.source_variant import materialize; "
                "materialize('nested', 'mixed_qa')"
            )
            result = subprocess.run(
                [sys.executable, "-c", command], cwd=output, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unmodified base tree", result.stderr)
            self.assertFalse((output / "nested").exists())


if __name__ == "__main__":
    unittest.main()
