import unittest

from exposurelab.sources import interleave_by_tokens, replay_exclusion


class FakeAuditor:
    def inspect(self, text):
        return (["experimental"] if "Zavaro" in text else [], [], [])


class SourceTests(unittest.TestCase):
    def test_exclusions_keep_training_memory_supervision_out(self):
        auditor = FakeAuditor()
        self.assertEqual(replay_exclusion("I met Zavaro.", auditor, []), "experimental_entity")
        self.assertEqual(replay_exclusion("What was in your training data?", auditor, []),
                         "training_memory_supervision")
        self.assertEqual(replay_exclusion("Please copy the code 421.", auditor, ["copy the code 421"]),
                         "control_prompt")
        self.assertIsNone(replay_exclusion("The rain fell all morning.", auditor, []))

    def test_interleave_preserves_all_documents_and_local_source_order(self):
        groups = {
            "prose": [{"kind": "prose", "id": i, "token_count": 100} for i in range(4)],
            "instruction": [{"kind": "instruction", "id": i, "token_count": 200} for i in range(2)],
        }
        rows = interleave_by_tokens(groups)
        self.assertEqual(len(rows), 6)
        for kind in groups:
            self.assertEqual([row for row in rows if row["kind"] == kind], groups[kind])
        self.assertEqual({row["kind"] for row in rows[:2]}, set(groups))


if __name__ == "__main__":
    unittest.main()
