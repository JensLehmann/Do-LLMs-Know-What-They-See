import copy
import unittest

from exposurelab.packing import pack_documents
from exposurelab.qwen_native_batching import plan_update, summarize_plan

EOS, PAD = 1, 0


def fixture(lengths, world=2, pack_index=64):
    docs = [
        {"token_ids": [10 + i] * (length - 1) + [EOS],
         "record": {"passage_id": str(i)} if i % 2 == 0 else None}
        for i, length in enumerate(lengths)
    ]
    packs = list(pack_documents(docs, 2048, PAD))
    while len(packs) < world or len(packs) % world:
        packs.append({"input_ids": [PAD] * 2048, "labels": [-100] * 2048,
                      "document_ids": [-1] * 2048, "position_ids": [0] * 2048,
                      "nonpadding_tokens": 0, "records": []})
    references = []
    for offset, pack in enumerate(packs):
        spans, cursor = [], 0
        while cursor < 2048 and pack["document_ids"][cursor] >= 0:
            end = cursor + 1
            while end < 2048 and pack["document_ids"][end] == pack["document_ids"][cursor]:
                end += 1
            if pack["input_ids"][cursor] % 2:
                spans.append([cursor, end])
            cursor = end
        references.append({
            "pack_index": pack_index + offset, "replay_spans": spans,
            "nll_tokens": sum(label != -100 for label in pack["labels"][1:]),
            "reference_tokens": sum(end - start - 1 for start, end in spans),
        })
    return packs, references


class NativeBatchingTests(unittest.TestCase):
    def test_exact_whole_document_coverage_and_rank_assignment(self):
        packs, refs = fixture([9, 120, 65, 5, 1600, 19, 2000, 37, 76, 1900])
        original = copy.deepcopy((packs, refs))
        plan = plan_update(packs, refs, 2, eos_id=EOS, pad_id=PAD)
        self.assertEqual((packs, refs), original)
        self.assertEqual(plan, plan_update(packs, refs, 2, eos_id=EOS, pad_id=PAD))
        seen = set()
        for rank, calls in enumerate(plan):
            for batch in calls:
                self.assertLessEqual(len(batch["input_ids"]) * batch["bucket_length"], 2048)
                for row, origin in enumerate(batch["provenance"]):
                    if origin is None:
                        continue
                    pack = packs[origin["pack_offset"]]
                    start, end = origin["start"], origin["end"]
                    self.assertEqual(origin["pack_offset"] % 2, rank)
                    self.assertEqual(batch["input_ids"][row][:end-start], pack["input_ids"][start:end])
                    self.assertEqual(batch["labels"][row][:end-start], pack["labels"][start:end])
                    self.assertEqual(batch["position_ids"][row][:end-start], pack["position_ids"][start:end])
                    stable = batch["real_document_ids"][row]
                    self.assertNotIn(stable, seen)
                    seen.add(stable)
        summary = summarize_plan(plan)
        self.assertEqual(summary["documents"], 10)
        self.assertEqual(summary["nll_tokens"], sum(row["nll_tokens"] for row in refs))
        self.assertEqual(summary["reference_tokens"], sum(row["reference_tokens"] for row in refs))
        self.assertEqual(summary["nonpadding_tokens"], sum(pack["nonpadding_tokens"] for pack in packs))

    def test_empty_rank_executes_connected_zero_loss_dummy(self):
        packs, refs = fixture([4, 72])
        plan = plan_update(packs, refs, 2, eos_id=EOS, pad_id=PAD)
        self.assertEqual(len(plan[0]), len(plan[1]))
        self.assertGreater(len(plan[1]), 0)
        for batch in plan[1]:
            self.assertTrue(batch["dummy_batch"])
            self.assertEqual(batch["input_ids"][0][0], EOS)
            self.assertEqual(batch["attention_mask"][0], [1] + [0] * (batch["bucket_length"] - 1))
            self.assertEqual(set(batch["labels"][0]), {-100})
            self.assertFalse(any(batch["reference_mask"][0]))
            self.assertEqual(batch["nll_tokens"], 0)
            self.assertEqual(batch["reference_tokens"], 0)

    def test_unequal_bucket_counts_and_row_cap_preserve_collective_schedule(self):
        packs, refs = fixture([10] * 210 + [600, 700, 800, 1200, 1700])
        plan = plan_update(packs, refs, 2, token_budget=2048, max_rows=3)
        self.assertEqual(len(plan[0]), len(plan[1]))
        self.assertEqual([b["bucket_length"] for b in plan[0]],
                         [b["bucket_length"] for b in plan[1]])
        self.assertTrue(all(len(b["input_ids"]) <= 3 for calls in plan for b in calls))
        self.assertEqual(summarize_plan(plan)["documents"], 215)

    def test_denominators_make_reordering_objectively_equivalent(self):
        packs, refs = fixture([20, 55, 130, 1800, 1100, 700])
        plan = plan_update(packs, refs, 2)
        summary = summarize_plan(plan)
        # Arbitrary per-target NLL and KL contributions tied to immutable token IDs.
        original_nll = sum(token / 100 for pack in packs for token in pack["labels"] if token != -100)
        planned_nll = sum(token / 100 for calls in plan for batch in calls
                          for row in batch["labels"] for token in row if token != -100)
        original_kl = sum(pack["input_ids"][position] / 200
                          for pack, ref in zip(packs, refs)
                          for start, end in ref["replay_spans"] for position in range(start + 1, end))
        planned_kl = sum(token / 200 for calls in plan for batch in calls
                         for ids, mask in zip(batch["input_ids"], batch["reference_mask"])
                         for token, selected in zip(ids, mask) if selected)
        self.assertAlmostEqual(original_nll / summary["nll_tokens"],
                               planned_nll / summary["nll_tokens"], places=12)
        self.assertAlmostEqual(original_kl / summary["reference_tokens"],
                               planned_kl / summary["reference_tokens"], places=12)

    def test_rejects_cross_document_targets_and_stale_reference_counts(self):
        for corruption in ("first_label", "position", "reference", "eos", "padding"):
            packs, refs = fixture([8, 90])
            if corruption == "first_label":
                packs[0]["labels"][0] = packs[0]["input_ids"][0]
            elif corruption == "position":
                packs[0]["position_ids"][1] = 0
            elif corruption == "reference":
                refs[0]["reference_tokens"] += 1
            elif corruption == "eos":
                packs[0]["input_ids"][7] = 999
                packs[0]["labels"][7] = 999
            else:
                packs[0]["document_ids"][-1] = 3
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                plan_update(packs, refs, 2)

    def test_rejects_truncation_repeated_reference_order_and_invalid_capacity(self):
        packs, refs = fixture([2048, 2048])
        with self.assertRaises(ValueError):
            plan_update(packs, refs, 2, token_budget=1024)
        bad = copy.deepcopy(refs)
        bad[1]["pack_index"] = bad[0]["pack_index"]
        with self.assertRaises(ValueError):
            plan_update(packs, bad, 2)
        with self.assertRaises(ValueError):
            plan_update(packs, refs, 2, max_rows=0)
        with self.assertRaises(ValueError):
            plan_update(packs, refs, 2, eos_id=999)


if __name__ == "__main__":
    unittest.main()
