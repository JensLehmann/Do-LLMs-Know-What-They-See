from copy import deepcopy
import unittest

from exposurelab.io import digest
from natural.passage_audit import PROTOCOL, schema
from natural.passage_review_plan import review_plan
from tests.test_passage_audit import context, judgment


class PassageReviewPlanTests(unittest.TestCase):
    def frame(self):
        items, records = [], {"judge-a": {}, "judge-b": {}}
        for i in range(8):
            item = context()
            item["audit_id"] = str(i)
            items.append(item)
            for model in records:
                j = judgment()
                j["audit_id"] = str(i)
                if i >= 4:
                    j["passage_evidence"].update(label="no_assertion", quotes=[])
                records[model][str(i)] = {
                    "status": "valid_judgment", "judgment": j,
                    "identity": {"audit_id": str(i), "model": model,
                                 "context_sha256": digest(item),
                                 "protocol_sha256": digest(PROTOCOL),
                                 "schema_sha256": digest(schema())}}
        return items, records

    def test_agreements_include_assertions_and_rejections_with_known_probabilities(self):
        items, records = self.frame()
        plan = review_plan(items, records, per_agreement_stratum=2, seed=7)
        self.assertEqual(len(plan["selected_ids"]), 4)
        self.assertTrue(all(row["inclusion_probability"] == .5 for row in plan["rows"]))
        repeat = review_plan(list(reversed(items)), records, per_agreement_stratum=2, seed=7)
        self.assertEqual(plan["selected_ids"], repeat["selected_ids"])

    def test_flags_are_always_selected_including_agreed_other_and_candidate_problem(self):
        items, records = self.frame()
        for model in records:
            records[model]["0"]["judgment"]["passage_evidence"]["label"] = "other"
        records["judge-a"]["1"]["judgment"]["candidate_problem"] = "Possible scope issue."
        records["judge-a"]["2"]["judgment"]["passage_evidence"]["label"] = "denied"
        del records["judge-b"]["3"]
        plan = review_plan(items, records, per_agreement_stratum=1, seed=8)
        rows = {row["audit_id"]: row for row in plan["rows"]}
        for key, reason in zip(["0", "1", "2", "3"],
                               ["other", "candidate_problem", "judge_disagreement", "missing_judgment"]):
            self.assertTrue(rows[key]["selected"])
            self.assertEqual(rows[key]["inclusion_probability"], 1)
            self.assertIn(reason, rows[key]["reasons"])

    def test_foreign_context_cannot_be_used_to_select_human_review(self):
        items, records = self.frame()
        records["judge-a"]["0"]["identity"]["context_sha256"] = digest(deepcopy(items[1]))
        with self.assertRaisesRegex(ValueError, "exact item"):
            review_plan(items, records, per_agreement_stratum=1, seed=7)


if __name__ == "__main__":
    unittest.main()
