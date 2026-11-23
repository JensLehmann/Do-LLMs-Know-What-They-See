import bz2
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from natural.dbpedia_metadata import main, redirect_map


class DBpediaMetadataTest(unittest.TestCase):
    def test_redirect_ambiguity_and_nontransitive_chains_rejected(self):
        def edge(source, target):
            return {"subject": source, "value": target, "kind": "iri"}
        with self.assertRaises(ValueError):
            redirect_map([edge("a", "b"), edge("a", "c")], {"a"})
        with self.assertRaises(ValueError):
            redirect_map([edge("a", "b"), edge("b", "c")], {"a", "b"})
        self.assertEqual(redirect_map([edge("a", "b")], {"a"}), {"a": "b"})

    def test_saved_metadata_keeps_source_identity_and_reference_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "frame"
            write_jsonl(candidates / "candidates.jsonl", [{
                "candidate_id": "fixture", "subject_iri": "urn:s", "object_iri": "urn:o",
                "source_objects": ["urn:o"], "relation": "birthplace",
            }])
            atomic_json(candidates / "manifest.json", {
                "candidates_sha256": file_digest(candidates / "candidates.jsonl")})
            dbo = "http://dbpedia.org/ontology/"
            rdf = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
            files = {
                ("redirects", "redirects_transitive.ttl.bz2"):
                    f"<urn:s> <{dbo}wikiPageRedirects> <urn:c> .\n"
                    f"<urn:alias> <{dbo}wikiPageRedirects> <urn:c> .\n",
                ("labels", "labels.ttl.bz2"):
                    '<urn:c> <http://www.w3.org/2000/01/rdf-schema#label> "Élodie"@en .\n'
                    '<urn:o> <http://www.w3.org/2000/01/rdf-schema#label> "Paris"@en .\n'
                    '<urn:alias> <http://www.w3.org/2000/01/rdf-schema#label> "Alias"@en .\n',
                ("disambiguations", "disambiguations.ttl.bz2"): "",
                ("revisions", "revisions.ttl.bz2"):
                    f'<urn:c> <{dbo}wikiPageRevisionID> "123"^^'
                    '<http://www.w3.org/2001/XMLSchema#integer> .\n',
                ("instance-types", "types_specific.ttl.bz2"):
                    f"<urn:c> <{rdf}> <{dbo}Person> .\n",
                ("instance-types", "types_transitive.ttl.bz2"):
                    f"<urn:c> <{rdf}> <{dbo}Agent> .\n",
            }
            inputs = []
            for (artifact, name), content in files.items():
                path = root / name
                path.write_bytes(bz2.compress(content.encode()))
                inputs.append({
                    "artifact": artifact, "url": f"https://example.invalid/{name}",
                    "bytes": path.stat().st_size, "sha256": file_digest(path)})
            atomic_json(root / "inputs.json", inputs)
            output = root / "output"
            with patch("sys.argv", ["metadata", "--candidates", str(candidates),
                                   "--inputs", str(root / "inputs.json"), "--output", str(output)]):
                main()
            rows = list(read_jsonl(output / "candidates.jsonl"))
            self.assertEqual(rows[0]["subject_iri"], "urn:s")
            self.assertEqual(rows[0]["canonical_subject_iri"], "urn:c")
            entities = {r["iri"]: r for r in read_jsonl(output / "entities.jsonl")}
            self.assertEqual(entities["urn:c"]["english_labels"], ["Élodie"])
            self.assertEqual(entities["urn:c"]["english_alias_labels"], ["Alias"])
            self.assertEqual(entities["urn:c"]["source_wikipedia_revision_ids"], [123])
            self.assertIn("unverified", entities["urn:c"]["status"])
            self.assertEqual(read_json(output / "manifest.json")["status"],
                             "metadata_only_not_validated_facts")
