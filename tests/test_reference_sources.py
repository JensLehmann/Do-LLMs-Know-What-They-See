import copy
import unittest

from natural.reference_sources import api_source_plan, reference_inventory


def candidate():
    return {
        "candidate_id": "P69:Q1:Q2", "subject_id": "Q1", "object_id": "Q2",
        "property_id": "P69", "relation": "education", "subject_revision": 123,
        "statements": [{
            "id": "Q1$statement", "rank": "normal",
            "mainsnak": {"property": "P69", "snaktype": "value", "datatype": "wikibase-item",
                        "datavalue": {"type": "wikibase-entityid",
                                      "value": {"id": "Q2", "entity-type": "item", "numeric-id": 2}}},
            "references": [{"snaks": {"P854": [
                {"snaktype": "value", "datavalue": {"value": "https://pub.orcid.org/v3.0/0000-0001-0002-0003"}},
                {"snaktype": "value", "datavalue": {"value": "https://www.wikidata.org/wiki/Q1"}},
            ]}}],
        }],
    }


class ReferenceSourcesTests(unittest.TestCase):
    def test_source_locations_preserve_claim_context_and_do_not_validate_truth(self):
        row = candidate()
        before = copy.deepcopy(row)
        inventory = reference_inventory([row], [row["candidate_id"]])
        self.assertEqual(row, before)
        self.assertEqual(len(inventory[0]["references"][0]["urls"]), 2)
        self.assertTrue(inventory[0]["references"][0]["urls"][1]["wikidata_self_reference"])
        plan = api_source_plan(inventory)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["memberships"][0]["statement_id"], "Q1$statement")
        self.assertEqual(plan[0]["status"], "public_source_fetch_pending_no_fact_validation")

    def test_shared_url_keeps_all_candidate_and_statement_memberships(self):
        first, second = candidate(), candidate()
        second.update(candidate_id="P69:Q3:Q2", subject_id="Q3")
        second["statements"][0]["id"] = "Q3$statement"
        plan = api_source_plan(reference_inventory(
            [first, second], [first["candidate_id"], second["candidate_id"]]))
        self.assertEqual(len(plan), 1)
        self.assertEqual(len(plan[0]["memberships"]), 2)

    def test_missing_duplicate_or_mismatched_statements_are_rejected(self):
        row = candidate()
        with self.assertRaises(ValueError):
            reference_inventory([], [row["candidate_id"]])
        with self.assertRaises(ValueError):
            reference_inventory([row, row], [row["candidate_id"]])
        row["statements"][0]["mainsnak"]["property"] = "P19"
        with self.assertRaises(ValueError):
            reference_inventory([row], [row["candidate_id"]])

    def test_malformed_url_is_preserved_but_not_selected_for_fetch(self):
        row = candidate()
        row["statements"][0]["references"][0]["snaks"]["P854"][0]["datavalue"]["value"] = "https://[broken"
        inventory = reference_inventory([row], [row["candidate_id"]])
        source = inventory[0]["references"][0]["urls"][0]
        self.assertEqual(source["url"], "https://[broken")
        self.assertFalse(source["retrievable_http"])
        self.assertEqual(api_source_plan(inventory), [])


if __name__ == "__main__":
    unittest.main()
