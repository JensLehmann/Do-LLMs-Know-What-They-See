import importlib.util
import unittest

from natural.reference_review import evidence_fields, link_matches, render_review, title_key


@unittest.skipUnless(importlib.util.find_spec("mwparserfromhell"), "Needs pinned natural-data parser")
class ReferenceReviewTest(unittest.TestCase):
    def test_nested_lists_and_citation_links_are_distinguished(self):
        text = """{{Infobox person
| alma_mater = {{ubl|[[School_A|A]]|[[School B#History|B]]}}
<ref>Published by [[Unrelated Publisher]].</ref>
| awards = [[Some Prize]]
}}
'''Person''' attended university.<ref>A citation.</ref>
== Later life ==
"""
        result = evidence_fields(text, "education")
        self.assertEqual(result["candidate_fields"][0]["linked_article_titles"],
                         ["School A", "School B"])
        self.assertNotIn("Some Prize", result["lead_excerpt"])
        self.assertNotIn("citation", result["lead_excerpt"])
        entities = {"http://dbpedia.org/resource/School_A": {"alias_iris": []},
                    "http://dbpedia.org/resource/Renamed_school": {
                        "alias_iris": ["http://dbpedia.org/resource/School_B"]}}
        matched = link_matches(result["candidate_fields"], list(entities), entities)
        self.assertEqual(len(matched[0]["source_object_link_matches"]), 2)

    def test_artist_and_generic_location_are_not_silently_relabelled(self):
        text = "{{Infobox artwork|artist=[[A Person]]|city=[[A City]]}}"
        self.assertEqual(evidence_fields(text, "author")["candidate_fields"], [])
        self.assertEqual(evidence_fields(text, "headquarters")["candidate_fields"], [])

    def test_citations_comments_and_nonarticle_namespaces_are_excluded(self):
        text = """{{Infobox book|author=[[Author]]
<!-- [[Hidden Author]] --> <ref>{{cite book|author=[[Citation Author]]}}</ref>
[[Category:Books]] [[File:Portrait.jpg]]}}"""
        fields = evidence_fields(text, "author")["candidate_fields"]
        self.assertEqual(fields[0]["linked_article_titles"], ["Author"])
        self.assertNotEqual(title_key("Some Title"), title_key("some title"))

    def test_review_does_not_hide_answers_inside_unexpanded_templates(self):
        evidence = evidence_fields(
            "{{Infobox company|founder={{ubl|[[First Founder]]|[[Second Founder]]}}}}",
            "founder")
        row = {"candidate_id": "example", "subject_iri": "s", "target_iri": "o",
               "relation": "founder", "status": "pending", "reference_revid": 1,
               "reference_timestamp": "2024-01-01T00:00:00Z", "evidence": evidence}
        entities = {"s": {"english_labels": ["Company"]},
                    "o": {"english_labels": ["First Founder"]}}
        rendered = render_review([row], entities)
        self.assertIn("{{ubl|[[First Founder]]|[[Second Founder]]}}", rendered)
        self.assertIn("First Founder, Second Founder", rendered)


if __name__ == "__main__":
    unittest.main()
