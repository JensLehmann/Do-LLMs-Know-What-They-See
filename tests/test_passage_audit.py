from copy import deepcopy
import unittest

from natural.passage_audit import packet_item, prompt, validate
from natural.passage_review_ui import preview_items
from tests.test_passage_review_ui import item


def context():
    return packet_item(preview_items([item()])[0])


def judgment():
    def row(label, quotes):
        return {"label": label, "rationale": "The passage supplies this reference.", "quotes": quotes}
    return {
        "audit_id": "example", "subject_identity": row("mentioned", ["She"]),
        "object_identity": row("mentioned", ["the institute"]),
        "passage_evidence": row("asserted", ["She studied at the institute."]),
        "candidate_problem": "",
    }


class PassageAuditTests(unittest.TestCase):
    def test_packet_excludes_old_references_verdicts_and_unknown_metadata(self):
        text = prompt(context())
        for hidden in ("SECRET_REFERENCE_TEXT", "SECRET_MODEL_VERDICT", "SECRET_CARD_FIELD"):
            self.assertNotIn(hidden, text)
        self.assertIn("attended or studied", text)

    def test_exact_passage_quotes_and_intended_referents_are_required(self):
        self.assertEqual(validate(judgment(), context())["status"], "valid_passage_judgment")
        for change in (
            lambda j: j["passage_evidence"].update(quotes=["She graduated from the institute."]),
            lambda j: j["subject_identity"].update(label="not_mentioned"),
            lambda j: j["object_identity"].update(quotes=[]),
            lambda j: j.update(audit_id="another-item"),
            lambda j: j.update(external_truth="true"),
        ):
            altered = judgment()
            change(altered)
            with self.assertRaises(ValueError):
                validate(altered, context())

    def test_absence_and_candidate_errors_remain_distinct(self):
        result = judgment()
        result["subject_identity"].update(label="not_mentioned", quotes=[])
        result["object_identity"].update(label="not_mentioned", quotes=[])
        result["passage_evidence"].update(label="no_assertion", quotes=[])
        result["candidate_problem"] = "The wording appears to reverse the predicate."
        before = deepcopy(result)
        validate(result, context())
        self.assertEqual(result, before)


if __name__ == "__main__":
    unittest.main()
