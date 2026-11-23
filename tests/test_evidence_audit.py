import unittest

from natural.evidence_audit import balanced_quotas, public_row, sample_pool


class EvidenceAuditTest(unittest.TestCase):
    def test_small_strata_are_exhausted_without_over_sampling(self):
        groups = {"small": [1], "large": list(range(20)), "middle": list(range(4))}
        quotas = balanced_quotas(groups, 12, "test")
        self.assertEqual(sum(quotas.values()), 12)
        self.assertEqual(quotas["small"], 1)
        self.assertEqual(quotas["middle"], 4)
        self.assertEqual(quotas["large"], 7)
        with self.assertRaises(ValueError):
            balanced_quotas(groups, 26, "test")

    def test_inclusion_probabilities_and_positive_cap(self):
        pool = [
            {"pool_id": str(i), "frame": "rank", "relation": "author",
             "frequency_band": "lower" if i % 2 else "upper",
             "rule_status": "unflagged_rule_match" if i < 15 else "no_rule_match",
             "multiplicity": 1}
            for i in range(50)
        ]
        selected, strata = sample_pool(pool, 30, "test", positive_cap=10)
        self.assertEqual(len(selected), 30)
        self.assertEqual(sum(r["rule_status"] == "unflagged_rule_match" for r in selected), 10)
        self.assertEqual(len({r["pool_id"] for r in selected}), 30)
        for row in selected:
            self.assertEqual(row["audit_inclusion_probability"],
                             row["stratum_selected"] / row["stratum_population"])
        self.assertEqual(sum(row["selected"] for row in strata), 30)
        self.assertEqual(sample_pool(list(reversed(pool)), 30, "test", positive_cap=10),
                         (selected, strata))

    def test_public_packet_is_blank_and_blinded(self):
        row = {
            "frame": "rank", "relation": "author", "subject": "=danger",
            "object": "Writer", "subject_iri": "http://dbpedia.org/resource/Book",
            "object_iri": "http://dbpedia.org/resource/Writer", "text": "=some formula",
            "rule_status": "unflagged_rule_match", "anchor_occurrence_count": 100,
            "matches": ["secret"], "candidate_id": "secret",
        }
        shown = public_row(row, 0)
        self.assertEqual(shown["audit_id"], "A0001")
        for hidden in ("frame", "rule_status", "anchor_occurrence_count", "matches", "candidate_id"):
            self.assertNotIn(hidden, shown)
        for blank in ("identity_match", "evidence", "notes", "reviewer"):
            self.assertEqual(shown[blank], "")
        self.assertFalse(shown["subject"].startswith("="))
        self.assertFalse(shown["passage"].startswith("="))


if __name__ == "__main__":
    unittest.main()
