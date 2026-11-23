import unittest

from natural.audit_retrieval import select


def entity(iri, label, aliases=()):
    return {"iri": iri, "english_labels": [label], "english_alias_labels": list(aliases)}


def candidate(cid, subject, obj, answers=None):
    return {"candidate_id": cid, "canonical_subject_iri": subject, "canonical_object_iri": obj,
            "canonical_source_objects": answers or [obj], "relation": "author"}


class AuditFrameTest(unittest.TestCase):
    def test_indirect_answers_aliases_and_title_surfaces_are_excluded(self):
        entities = {
            "s0": entity("s0", "Old Book"), "s1": entity("s1", "Connected Book"),
            "o0": entity("o0", "Writer A"), "o1": entity("o1", "Writer B"),
            "s2": entity("s2", "Another Book"), "o2": entity("o2", "Writer C", ["writer b"]),
            "s3": entity("s3", "Old Book (film)"), "o3": entity("o3", "Writer D"),
            "s4": entity("s4", "Fresh Book"), "o4": entity("o4", "Writer E"),
        }
        candidates = [
            candidate("dev", "s0", "o0", ["o0", "o1"]),
            candidate("shared_alternative", "s1", "o1"),
            candidate("alias_chain", "s2", "o2"),
            candidate("stripped_surface", "s3", "o3"),
            candidate("fresh", "s4", "o4"),
        ]
        selected, report = select(candidates, entities, {"dev"}, 1, "test", ["author"])
        self.assertEqual([r["candidate_id"] for r in selected], ["fresh"])
        self.assertEqual(report["excluded_connected_candidates"], 4)
        self.assertEqual(select(list(reversed(candidates)), entities, {"dev"}, 1, "test",
                                ["author"]), (selected, report))

    def test_no_silent_replacement_or_relaxed_exclusion(self):
        entities = {"s": entity("s", "Book"), "o": entity("o", "Writer")}
        rows = [candidate("dev", "s", "o")]
        with self.assertRaises(ValueError):
            select(rows, entities, {"dev"}, 1, "test", ["author"])
        with self.assertRaises(ValueError):
            select(rows, entities, {"missing"}, 1, "test", ["author"])


if __name__ == "__main__":
    unittest.main()
