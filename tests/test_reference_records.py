import unittest

from natural.reference_records import source_record, subject_identifier_check


class ReferenceRecordsTests(unittest.TestCase):
    def test_orcid_submitter_is_not_substituted_for_record_holder(self):
        url = "https://pub.orcid.org/v3.0/0000-0001-7073-637X/education/1036894"
        payload = {
            "path": "/0000-0001-7073-637X/education/1036894", "put-code": 1036894,
            "visibility": "public", "source": {"source-name": {"value": "A library"}},
            "organization": {"name": "Example College"},
        }
        row = source_record(url, payload)
        self.assertEqual(row["record_holder_orcid"], "0000-0001-7073-637X")
        self.assertEqual(row["assertion_source"], payload["source"])
        self.assertEqual(row["fields"]["organization"], {"name": "Example College"})
        with self.assertRaises(ValueError):
            source_record(url, dict(payload, path="/another/education/1036894"))

    def test_doi_scope_keeps_chapter_container_authors_and_editors_separate(self):
        url = "https://api.crossref.org/v1/works/10.1234%2FabC"
        payload = {"status": "ok", "message-type": "work", "message": {
            "DOI": "10.1234/abc", "title": ["A chapter"], "container-title": ["A book"],
            "type": "book-chapter", "author": [{"family": "Author"}],
            "editor": [{"family": "Editor"}]}}
        row = source_record(url, payload)
        self.assertEqual(row["fields"]["title"], ["A chapter"])
        self.assertEqual(row["fields"]["container-title"], ["A book"])
        self.assertNotEqual(row["fields"]["author"], row["fields"]["editor"])
        payload["message"]["DOI"] = "10.1234/other"
        with self.assertRaises(ValueError):
            source_record(url, payload)

    def test_missing_or_deprecated_identifiers_do_not_confirm_identity(self):
        record = {"source_kind": "crossref_work", "doi": "10.1234/example"}
        self.assertEqual(subject_identifier_check(record, {})["status"], "identifier_missing")
        entity = {"claims": {"P356": [{
            "id": "Q1$id", "rank": "deprecated", "mainsnak": {
                "snaktype": "value", "datatype": "external-id",
                "datavalue": {"value": "10.1234/EXAMPLE"},
            }}]}}
        self.assertEqual(subject_identifier_check(record, entity)["status"],
                         "deprecated_identifier_only")
        entity["claims"]["P356"][0]["rank"] = "normal"
        self.assertEqual(subject_identifier_check(record, entity)["status"],
                         "nondeprecated_identifier_match")


if __name__ == "__main__":
    unittest.main()
