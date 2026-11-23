import unittest

from analysis.temporal_sensitivity import support_classification, temporal_flags


def record(statement, property_id=None, date=None, precision=11):
    qualifiers = {}
    if property_id:
        qualifiers[property_id] = [{
            "snaktype": "value", "datavalue": {"value": {
                "time": date, "precision": precision, "timezone": 0, "before": 0, "after": 0,
                "calendarmodel": "http://www.wikidata.org/entity/Q1985727"}},
        }]
    return {"statement_id": statement, "item_id": "Q1",
            "accepted_for_wikidata_reference": True, "qualifiers": qualifiers}


class TemporalSensitivityTest(unittest.TestCase):
    def test_former_answer_before_artifact_is_not_rejected_for_having_ended(self):
        result = support_classification([record("a", "P582", "+2020-02-01T00:00:00Z")],
                                        "2025-01-06T00:00:00Z")
        self.assertEqual(result["category"], "some_dated_support_by_artifact")

    def test_later_only_requires_every_available_answer_to_have_later_support(self):
        later = record("later", "P580", "+2026-01-01T00:00:00Z")
        self.assertEqual(support_classification([later], "2025-01-06T00:00:00Z")["category"],
                         "only_later_dated_support")
        self.assertEqual(support_classification([later, record("undated")],
                                                "2025-01-06T00:00:00Z")["category"],
                         "undated_support_present")
        end_only = record("end", "P582", "+2026-01-01T00:00:00Z")
        self.assertEqual(support_classification([end_only], "2025-01-06T00:00:00Z")["category"],
                         "temporal_scope_uncertain")

    def test_precision_crossing_and_kg_edit_dates_do_not_invent_event_dates(self):
        year = record("year", "P585", "+2025-00-00T00:00:00Z", 9)
        self.assertEqual(support_classification([year], "2025-01-06T00:00:00Z")["category"],
                         "temporal_scope_uncertain")
        undated = record("undated")
        undated["modified"] = "2026-10-01T00:00:00Z"
        self.assertEqual(support_classification([undated], "2025-01-06T00:00:00Z")["category"],
                         "undated_support_present")
        with self.assertRaises(ValueError):
            temporal_flags({"candidate_id": "x", "reference_time": "2024-01-01T00:00:00Z"},
                           {"candidate_id": "x"},
                           {"commit_time": "2025-01-06T00:00:00Z",
                            "status": "exact_revision_commit_time_verified"})


if __name__ == "__main__":
    unittest.main()
