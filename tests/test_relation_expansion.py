from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from exposurelab.qa_rendering import QA_TEMPLATES, serialize_qa_templates, serialize_pair_qa_templates
from exposurelab.relation_expansion import EXTRA_QA_TEMPLATES, extend_catalogue
from exposurelab.relations import RELATIONS
from exposurelab.source_variant import materialize
from exposurelab.design import Design, design_manifest, generate_units
from exposurelab.io import atomic_json, write_jsonl


class ExpansionTest(unittest.TestCase):
    def test_expanded_variant_preserves_balance_and_original_catalogue(self):
        before = [asdict(r) for r in RELATIONS]
        qa = {**QA_TEMPLATES, **EXTRA_QA_TEMPLATES}
        def fmt(messages):
            return "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        templates = {
            "schema": 1, "model": "test/model", "revision": "a" * 40,
            "chat_template_sha256": "b" * 64,
            "qa_templates": serialize_qa_templates(fmt, qa),
            "pair_templates": serialize_pair_qa_templates(fmt),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source"
            record = materialize(path, "balanced_chat", templates, catalogue="expanded16")
            self.assertEqual(len(record["relation_keys"]), 16)
            # Import QA first to exercise an alternative module initialization order.
            script = """
from exposurelab.qa_rendering import QA_TEMPLATES
from exposurelab.relations import RELATIONS
from exposurelab.design import Design, generate_units, passages, assigned_cell
from exposurelab.audit import audit_passages
from collections import Counter
import json
d=Design('expanded-test',384,20261026)
units=generate_units(d)
chosen=[next(u for u in units if u.relation==r.key) for r in RELATIONS]
for run in range(6):
 rows=list(passages(d,chosen,run))
 assert audit_passages(d,chosen,run,rows)['status']=='passed'
 assert set(Counter(x['pair'] for x in rows if '<user>' in x['text']).values())=={8}
 assert sum(x['fact'] is not None for x in rows)==sum(assigned_cell(d,u,run)[1] for u in chosen)
print(json.dumps({'relations':len(RELATIONS),'qa':len(QA_TEMPLATES)}))
"""
            result = subprocess.run([sys.executable, "-c", script], cwd=path,
                                    text=True, capture_output=True, check=True, timeout=60)
            self.assertEqual(json.loads(result.stdout), {"relations": 16, "qa": 16})
            original = Path(folder) / "original"
            original_design = Design("confirmatory", 3072, 20261026)
            original_units = generate_units(original_design)
            write_jsonl(original / "units.jsonl", (asdict(u) for u in original_units))
            atomic_json(original / "manifest.json", design_manifest(original_design, original_units))
            excluded = Path(folder) / "development"
            dev_design = Design("followup32-development", 384, 20261029)
            dev_units = generate_units(dev_design)
            write_jsonl(excluded / "units.jsonl", (asdict(u) for u in dev_units))
            atomic_json(excluded / "manifest.json", design_manifest(dev_design, dev_units))
            command = [sys.executable, "-m", "analysis.expanded_design",
                       "--original", str(original), "--output", str(Path(folder) / "expanded"),
                       "--exclude-design", str(excluded)]
            subprocess.run(command, cwd=path, text=True, capture_output=True, check=True, timeout=60)
            rows = [json.loads(line) for line in
                    (Path(folder) / "expanded/units.jsonl").read_text().splitlines()]
            old = {u.unit_id: asdict(u) for u in original_units}
            for row in rows:
                if row["unit_id"] in old:
                    old_row = json.loads(json.dumps(old[row["unit_id"]]))
                    self.assertEqual(row, old_row)
            self.assertEqual(len(rows), 3456)
            stems = [tuple(name.split()[:2]) for row in rows
                     for name in [row["subject"], *row["objects"]]]
            self.assertEqual(len(stems), len(set(stems)))
        self.assertEqual([asdict(r) for r in RELATIONS], before)
        self.assertEqual(len(QA_TEMPLATES), 8)

    def test_expansion_rejects_partial_or_repeated_catalogue(self):
        with self.assertRaises(ValueError):
            extend_catalogue(RELATIONS[:-1])
        with self.assertRaises(ValueError):
            extend_catalogue(extend_catalogue(RELATIONS))


if __name__ == "__main__":
    unittest.main()
