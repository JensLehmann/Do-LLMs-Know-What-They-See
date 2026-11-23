import json
import re
import shutil
import subprocess
import unittest

from natural.annotation_ui import CSV_JS, render
from natural.annotation_ingest import join_annotations
from natural.evidence_audit import public_row


class AnnotationUITest(unittest.TestCase):
    def test_passage_is_inert_json_and_labels_remain_blank(self):
        row = {"audit_id": "A0001", "passage": '</script><script>alert("x")</script> __CSV_JS__',
               "identity_match": "", "evidence": ""}
        html = render([row], list(row), "fixed-hash", "Guide")
        self.assertNotIn(row["passage"], html)
        data = re.search(r'<script id="packet" type="application/json">(.*?)</script>', html, re.S)
        self.assertEqual(json.loads(data.group(1))["rows"], [row])
        self.assertIn("connect-src 'none'", html)

    @unittest.skipUnless(shutil.which("node"), "Requires Node for CSV browser-code validation.")
    def test_csv_roundtrip_and_import_preserve_evidence(self):
        key = {
            "audit_id": "A0001", "frame": "pair_retrieval", "rule_status": "unflagged_rule_match",
            "relation": "author", "subject": "A Work", "object": "A Writer",
            "subject_iri": "http://example.test/work", "object_iri": "http://example.test/writer",
            "text": 'A Writer wrote A Work, titled "α".\nSecond line.\r\nThird line.',
            "multiplicity": 1, "audit_inclusion_probability": 1,
            "stratum_selected": 1, "stratum_population": 1,
        }
        original = public_row(key, 0)
        filled = {**original, "identity_match": "yes", "evidence": "affirmative",
                  "notes": 'Comma, quote " and\nnewline', "reviewer": "test-reviewer"}
        data = {"original": original, "filled": filled, "fields": list(original)}
        script = CSV_JS + r"""
const data = JSON.parse(require("fs").readFileSync(0, "utf8"));
const original = [data.original], fields = data.fields;
const editable = ["identity_match","evidence","notes","reviewer"];
const validate = rows => validateImport(rows,original,fields,editable,["yes","no","uncertain"],["affirmative"]);
const parsed = csvParse("\uFEFF" + csvEncode([fields, fields.map(key => data.filled[key])]));
const accepted = validate(parsed);
function reject(call) { try { call(); } catch(error) { return; } throw Error("Invalid input accepted"); }
reject(() => csvParse('"unclosed'));
reject(() => validate([fields, ...parsed.slice(1), ...parsed.slice(1)]));
const edited = parsed.map(row => [...row]); edited[1][fields.indexOf("passage")] = "Changed text";
reject(() => validate(edited));
const wrongLabel = parsed.map(row => [...row]); wrongLabel[1][fields.indexOf("evidence")] = "probably";
reject(() => validate(wrongLabel));
console.log(JSON.stringify(accepted));
"""
        result = subprocess.run(["node", "-e", script], input=json.dumps(data),
                                capture_output=True, text=True, check=True, timeout=15)
        accepted = json.loads(result.stdout)
        self.assertEqual(accepted, [filled])
        self.assertEqual(join_annotations([key], accepted)[0]["annotation"]["outcome"], "affirmative")


if __name__ == "__main__":
    unittest.main()
