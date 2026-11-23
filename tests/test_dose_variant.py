from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from exposurelab.dose_variant import derive
from exposurelab.qa_rendering import QA_TEMPLATES, serialize_qa_templates
from exposurelab.relation_expansion import EXTRA_QA_TEMPLATES
from exposurelab.source_variant import materialize
from tests.test_source_variant import frozen_templates


def expanded_templates():
    def formatter(messages):
        return "<bos>" + "".join(
            f"<{message['role']}>\n{message['content']}\n" for message in messages) + "<eos>"
    return {**frozen_templates(),
            "qa_templates": serialize_qa_templates(formatter, {**QA_TEMPLATES, **EXTRA_QA_TEMPLATES})}


PROBE = r"""
from collections import Counter
from dataclasses import replace
import json
from exposurelab.audit import audit_passages
from exposurelab.design import Design, assigned_cell, expected_counts, generate_units, passages, unit_passages
from exposurelab.relations import RELATIONS
main = Design("variant-test", len(RELATIONS) * 24, 20261025)
generated = generate_units(main)
originals = [next(u for u in generated if u.relation == r.key and u.base_cell == i)
             for r in RELATIONS for i in range(3)]
units = [replace(u, base_cell=i % 3) for i, u in enumerate(originals)]
dose = Design("variant-test-dose16", len(units), 20261025)
dose.validate()
runs = []
for run in range(3):
    rows = list(passages(dose, units, run))
    audit = audit_passages(dose, units, run, rows)
    expected = expected_counts(dose, units, run)
    first = units[0]
    blocks = [Counter(r["text"] for r in rows if r["unit_id"] == first.unit_id and r["block"] == b)
              for b in range(16)]
    cell = assigned_cell(dose, first, run)
    main_run = next(r for r in range(6) if assigned_cell(main, originals[0], r) == cell)
    reference = Counter(r["text"] for band in range(16)
                        for r in unit_passages(main, originals[0], main_run, band))
    chat = Counter(r["pair"] for r in rows if r["pair"] and "<user>" in r["text"])
    runs.append({
        "status": audit["status"], "passages": len(rows), "ids": len({r["passage_id"] for r in rows}),
        "entities": sorted(set(expected["entities"].values())),
        "pairs": sorted(set(expected["pairs"].values())),
        "facts": dict(Counter(expected["facts"].values())),
        "blocks_identical": all(b == blocks[0] for b in blocks),
        "block_equals_main_cell": blocks[0] == reference,
        "pair_chat_counts": sorted(set(chat.values())),
    })
levels = [sorted(assigned_cell(dose, u, r)[1] for r in range(3)) for u in units]
try:
    assigned_cell(dose, units[0], 3)
    fourth = "accepted"
except ValueError:
    fourth = "rejected"
print(json.dumps({"runs": runs, "units": len(units), "levels": levels, "fourth_run": fourth,
                  "main_cells": sorted({assigned_cell(main, originals[0], r) for r in range(6)})}))
"""


class DoseVariantTest(unittest.TestCase):
    def test_sixteen_blocks_repeat_the_validated_schedule(self):
        with tempfile.TemporaryDirectory() as folder:
            base, output = Path(folder) / "base", Path(folder) / "dose"
            materialize(base, "balanced_chat", expanded_templates(), catalogue="expanded16")
            record = derive(base, output)
            self.assertEqual(record["dose_arm"]["changed_files"], ["exposurelab/design.py"])
            with self.assertRaises(ValueError):
                derive(output, Path(folder) / "nested")
            result = json.loads(subprocess.run(
                [sys.executable, "-c", PROBE], cwd=output, text=True, capture_output=True,
                check=True, timeout=300).stdout)
        self.assertEqual(result["units"], 48)
        self.assertEqual(result["fourth_run"], "rejected")
        self.assertEqual(len(result["main_cells"]), 6)
        for levels in result["levels"]:
            self.assertEqual(levels, [0, 4, 16])
        for run in result["runs"]:
            self.assertEqual(run["status"], "passed")
            self.assertEqual(run["passages"], 48 * 4096)
            self.assertEqual(run["ids"], run["passages"])
            self.assertEqual(run["entities"], [1024])
            self.assertEqual(run["pairs"], [256])
            self.assertEqual(run["facts"], {"0": 16, "64": 16, "256": 16})
            self.assertTrue(run["blocks_identical"])
            self.assertTrue(run["block_equals_main_cell"])
            self.assertEqual(run["pair_chat_counts"], [128])


if __name__ == "__main__":
    unittest.main()
