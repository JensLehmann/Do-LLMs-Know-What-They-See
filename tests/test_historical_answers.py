import unittest

from natural.historical_answers import historical_timing, reference_inventory, reference_match
from natural.questions import historical_assertion_spec, historical_question_spec


WHEN = "2024-11-01T00:00:00Z"


def time_snak(year, month=0, day=0, precision=9):
    return {"snaktype": "value", "datavalue": {"value": {
        "time": f"+{year:04d}-{month:02d}-{day:02d}T00:00:00Z",
        "precision": precision, "timezone": 0, "before": 0, "after": 0,
        "calendarmodel": "http://www.wikidata.org/entity/Q1985727"}}}


def statement(item, name, *, rank="normal", qualifiers=None, suffix=""):
    return {"item_id": item, "statement_id": item + suffix, "rank": rank,
            "names_for_review": [name], "qualifiers": qualifiers or {}}


def question(statements):
    return {"candidate_id": "P159:Q1:Q2", "reference_time": WHEN,
            "temporal_scope": "event_by_reference_time",
            "answer_candidates_for_review": statements}


class HistoricalAnswersTest(unittest.TestCase):
    def test_former_normal_answer_survives_current_preferred_answer(self):
        old = statement("Q2", "Former City", qualifiers={
            "P580": [time_snak(1990)], "P582": [time_snak(2010)]})
        current = statement("Q3", "Current City", rank="preferred",
                            qualifiers={"P580": [time_snak(2011)]})
        inventory = reference_inventory(question([old, current]))
        self.assertEqual(inventory["accepted_entity_ids"], ["Q2", "Q3"])
        self.assertEqual(reference_match('  "FORMER City". ', inventory)["reference_match_score"], 1)
        self.assertEqual(reference_match("Current City", inventory)["reference_match_score"], 1)
        self.assertFalse(inventory["external_source_support_required"])

    def test_future_value_and_boundary_precision_remain_unscored(self):
        rows = [statement("Q2", "Future", qualifiers={"P580": [time_snak(2025)]}),
                statement("Q3", "Boundary", qualifiers={"P585": [time_snak(2024)]})]
        inventory = reference_inventory(question(rows))
        self.assertEqual(inventory["accepted_entity_ids"], [])
        for name in ("Future", "Boundary"):
            self.assertIsNone(reference_match(name, inventory)["reference_match_score"])
        self.assertEqual(inventory["statement_records"][0]["reference_status"],
                         "dated_support_after_reference")
        self.assertEqual(inventory["statement_records"][1]["reference_status"], "temporal_uncertain")

    def test_end_date_and_missing_dates_do_not_imply_current_validity(self):
        ended = historical_timing({"P582": [time_snak(2000)]}, WHEN)
        self.assertEqual(ended["status"], "by_reference_date")
        self.assertEqual(historical_timing({}, WHEN)["status"], "undated_reference_value")
        self.assertEqual(historical_timing({"P582": [time_snak(2025)]}, WHEN)["status"],
                         "temporal_uncertain")
        inventory = reference_inventory(question([statement("Q2", "Undated")]))
        self.assertEqual(inventory["accepted_entity_ids"], ["Q2"])
        self.assertEqual(inventory["statement_records"][0]["temporal_assessment"]["status"],
                         "undated_reference_value")

    def test_conflicting_unsupported_and_unknown_dates_are_preserved(self):
        qualifiers = {"P580": [time_snak(2025)], "P582": [time_snak(2000)]}
        self.assertEqual(historical_timing(qualifiers, WHEN)["status"], "temporal_uncertain")
        unknown = {"snaktype": "somevalue"}
        self.assertEqual(historical_timing({"P585": [unknown]}, WHEN)["status"], "temporal_uncertain")
        julian = time_snak(1800)
        julian["datavalue"]["value"]["calendarmodel"] = "http://www.wikidata.org/entity/Q1985786"
        self.assertEqual(historical_timing({"P585": [julian]}, WHEN)["status"], "temporal_uncertain")

    def test_multiple_occurrences_keep_an_earlier_valid_statement(self):
        earlier = statement("Q2", "Award A", suffix="old",
                            qualifiers={"P585": [time_snak(2001)]})
        later = statement("Q2", "Award A", suffix="new",
                          qualifiers={"P585": [time_snak(2025)]})
        inventory = reference_inventory(question([earlier, later]))
        self.assertEqual(reference_match("Award A", inventory)["reference_match_score"], 1)
        self.assertEqual(len(inventory["statement_records"]), 2)

    def test_name_collision_and_unmatched_answer_are_not_world_truth_labels(self):
        inventory = reference_inventory(question([
            statement("Q2", "Shared"), statement("Q3", "Shared",
                                                qualifiers={"P580": [time_snak(2025)]})]))
        self.assertIsNone(reference_match("Shared", inventory)["reference_match_score"])
        unmatched = reference_match("Possibly Another Valid City", inventory)
        self.assertEqual(unmatched["reference_match_score"], 0)
        self.assertIsNone(unmatched["factual_correctness"])

    def test_deprecated_values_retained_without_becoming_answers(self):
        inventory = reference_inventory(question([statement("Q2", "Deprecated", rank="deprecated")]))
        self.assertEqual(inventory["accepted_entity_ids"], [])
        self.assertEqual(len(inventory["statement_records"]), 1)
        self.assertEqual(inventory["statement_records"][0]["reference_status"], "deprecated_reference_value")

    def test_separate_training_boundary_does_not_change_question_reference(self):
        inventory = reference_inventory(question([
            statement("Q2", "Later Award", qualifiers={"P585": [time_snak(2023)]})]),
            training_reference_time="2022-01-01T00:00:00Z")
        self.assertEqual(inventory["accepted_entity_ids"], ["Q2"])
        self.assertEqual(inventory["statement_records"][0]["training_date_assessment"]["status"],
                         "dated_support_after_reference")

    def test_questions_and_assertions_share_historical_scope_without_answer_leak(self):
        for prop, relation in (("P159", "headquarters"), ("P123", "publisher"),
                               ("P69", "education"), ("P166", "award")):
            candidate = {"candidate_id": f"{prop}:Q1:Q2", "property_id": prop,
                         "relation": relation, "subject_id": "Q1", "object_id": "Q2",
                         "subject_label": {"language": "en", "value": "Example Subject"},
                         "object_label": {"language": "en", "value": "TARGET ANSWER"}}
            q = historical_question_spec(candidate, WHEN)
            a = historical_assertion_spec(candidate, WHEN)
            self.assertNotIn("TARGET ANSWER", q["prompt"])
            self.assertIn("TARGET ANSWER", a["scoped_assertion"])
            self.assertEqual(q["reference_time"], a["reference_time"])
            self.assertEqual(q["temporal_scope"], a["temporal_scope"])
            self.assertIn("at least once", a["scoped_assertion"])
            self.assertFalse(a["external_source_support_required"])
            self.assertNotIn("reference-supported", " ".join(q["required_before_evaluation"]))


if __name__ == "__main__":
    unittest.main()
