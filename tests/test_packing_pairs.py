from collections import Counter
import unittest

from exposurelab.design import Design, generate_units
from exposurelab.packing import attention_allowed, pack_documents
from exposurelab.pairs import comparison_tasks


class PackingTests(unittest.TestCase):
    def test_document_boundaries_do_not_allow_cross_example_attention_or_loss(self):
        packs = list(pack_documents([
            {"token_ids": [10, 11, 2], "record": {"passage_id": "first"}},
            {"token_ids": [20, 21, 2], "record": {"passage_id": "second"}},
        ], 8, 0))
        self.assertEqual(len(packs), 1)
        pack = packs[0]
        self.assertEqual(pack["labels"], [-100, 11, 2, -100, 21, 2, -100, -100])
        mask = attention_allowed(pack["document_ids"])
        self.assertTrue(mask[2][0])
        self.assertFalse(mask[3][2])
        self.assertTrue(mask[4][3])
        self.assertFalse(mask[3][4])
        self.assertTrue(mask[7][7])
        self.assertFalse(mask[0][7])
        self.assertEqual(pack["position_ids"], [0, 1, 2, 0, 1, 2, 0, 0])

    def test_experimental_passages_are_never_split_or_silently_dropped(self):
        rows = [{"token_ids": [i, i, 2], "record": {"passage_id": str(i)}} for i in range(5)]
        packed = list(pack_documents(rows, 5, 0))
        self.assertEqual([r["passage_id"] for p in packed for r in p["records"]], list(map(str, range(5))))
        with self.assertRaises(ValueError):
            list(pack_documents([{"token_ids": [1] * 6}], 5, 0))


class PairTests(unittest.TestCase):
    def test_graph_constraints_and_order_balance(self):
        design = Design("pilot", 192, 20261025)
        units = generate_units(design)
        tasks = list(comparison_tasks(design, units, 0, "test"))
        self.assertEqual(len({task["task_id"] for task in tasks}), len(tasks))
        edges = Counter()
        for task in tasks:
            self.assertEqual(task["split"], "test")
            a, b = task["entity_doses"]
            f, g = task["fact_doses"]
            if task["comparison"] == "fact":
                self.assertEqual(a, b)
                self.assertEqual({f, g}, {4, 16})
            elif task["comparison"].startswith("entity"):
                self.assertEqual(f, g)
                self.assertEqual({a, b}, {64, 256})
            elif task["comparison"] == "conflict":
                self.assertLess((a - b) * (f - g), 0)
            elif task["comparison"] == "detection":
                self.assertEqual(a, b)
                self.assertEqual({f, g}, {0, 16})
            edges[task["unit_id"], task["other_unit_id"], task["template"], task["comparison"]] += 1
        for (a, b, t, kind), count in edges.items():
            self.assertEqual(count, edges[b, a, t, kind])


if __name__ == "__main__":
    unittest.main()
