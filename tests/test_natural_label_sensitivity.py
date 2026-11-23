import unittest

from analysis.natural_label_sensitivity import evaluation_targets, fixed_score_sensitivity


def judgment(label):
    return {"passage_evidence": {"label": label}, "subject_identity": {"label": "mentioned"},
            "object_identity": {"label": "mentioned"}}


class LabelSensitivityTest(unittest.TestCase):
    def test_uncertainty_stays_missing_and_positive_context_can_establish_detection(self):
        units = [{"unit_id": "u", "candidate_id": "c", "detected_affirmative_evidence": 0}]
        annotations = [{"audit_id": "a", "candidate_id": "c", "judgment": judgment("uncertain"),
                        "initial_judgments": {
                            "A": {"status": "valid_judgment", "judgment": judgment("no_claim")},
                            "B": {"status": "invalid", "judgment": None}}}]
        row = evaluation_targets(units, annotations)[0]
        self.assertEqual(row["central"], 0)
        self.assertIsNone(row["resolved_final"])
        self.assertIsNone(row["judge_B"])
        self.assertEqual(row["uncertain_contexts_as_assertions"], 1)
        units[0]["detected_affirmative_evidence"] = 1
        with self.assertRaises(ValueError):
            evaluation_targets(units, annotations)

    def test_judges_use_identical_resolved_case_mask(self):
        units = [{"unit_id": str(i), "split": "test"} for i in range(3)]
        targets = [
            {"unit_id": str(i), "central": int(i == 0), "resolved_final": int(i == 0),
             "judge_A": int(i == 0), "judge_B": None if i == 2 else int(i == 0),
             "uncertain_contexts_as_assertions": int(i != 1)} for i in range(3)]
        result = fixed_score_sensitivity(units, targets, {"probe": {"primary": [.9, .1, .5]}})
        for name in ("central_common_resolved", "judge_A_common_resolved", "judge_B_common_resolved"):
            self.assertEqual(result["scenarios"][name]["test_units"], 2)
            self.assertEqual(result["scenarios"][name]["auc"]["probe"]["primary"], 1.)


if __name__ == "__main__":
    unittest.main()
