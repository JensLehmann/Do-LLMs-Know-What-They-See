import json
import tempfile
import unittest

from natural.cnf_corpus import (CnfCache, compare_windows, find_cnf_request, normalize_cnf,
                                find_cnf_requests, normalize_pointer, pointer_request,
                                sample_pointers, union_pointer_frames)
from natural.corpus import INDEXES


class CnfCorpusTest(unittest.TestCase):
    def frame(self, approximate=False):
        return normalize_cnf({
            "cnt": 100 if approximate else 4, "approx": approximate,
            "ptrs_by_shard": [[10], [], [30, 40, 50]], "token_ids": [[[1]], [[2], [3]]],
        })

    def test_alias_union_is_two_clauses_and_reserved_operators_are_rejected(self):
        request = find_cnf_request(INDEXES[0], ["Jane Smith", "J. Smith", "Jane Smith"],
                                   ["Oxford", "University of Oxford"])
        self.assertEqual(request["query"],
                         "J. Smith OR Jane Smith AND Oxford OR University of Oxford")
        with self.assertRaises(ValueError):
            find_cnf_request(INDEXES[0], ["A AND B"], ["C"])

    def test_sampling_uses_all_shards_without_replacement(self):
        frame = self.frame()
        samples = sample_pointers(frame, 10, 4)
        self.assertEqual({(s["shard"], s["pointer"]) for s in samples},
                         {(0, 10), (2, 30), (2, 40), (2, 50)})
        self.assertEqual({s["corpus_inclusion_probability"] for s in samples}, {1})
        self.assertEqual(sample_pointers(frame, 2, 4), sample_pointers(frame, 2, 4))
        selected = sample_pointers(frame, 1, 4)[0]
        smaller = {**frame, "pointers": [pair for pair in frame["pointers"]
                   if pair == (selected["shard"], selected["pointer"]) or pair == (0, 10)]}
        self.assertEqual(sample_pointers(smaller, 1, 4)[0]["pointer"], selected["pointer"])

    def test_large_alias_sets_are_covered_without_truncation(self):
        subjects = [f"Person {i}" for i in range(9)]
        objects = [f"Place {i}" for i in range(6)]
        requests = find_cnf_requests(INDEXES[0], subjects, objects)
        self.assertEqual(len(requests), 6)
        covered = set()
        for request in requests:
            left, right = request["query"].split(" AND ")
            self.assertLessEqual(len(left.split(" OR ")), 4)
            self.assertLessEqual(len(right.split(" OR ")), 4)
            covered.update((s, o) for s in left.split(" OR ") for o in right.split(" OR "))
        self.assertEqual(covered, {(s, o) for s in subjects for o in objects})

    def test_overlapping_clause_counts_are_not_summed(self):
        frame = self.frame()
        union = union_pointer_frames([frame, frame])
        self.assertEqual(union["exact_union_pointer_count"], 4)
        self.assertEqual(union["between_query_duplicate_pointers"], 4)
        mixed = union_pointer_frames([frame, self.frame(approximate=True)])
        self.assertIsNone(mixed["exact_union_pointer_count"])
        self.assertFalse(mixed["complete_frame_by_api"])

    def test_approximate_frame_does_not_acquire_corpus_probabilities(self):
        frame = self.frame(approximate=True)
        self.assertFalse(frame["complete_frame_by_api"])
        for sample in sample_pointers(frame, 2, 4):
            self.assertIsNone(sample["corpus_inclusion_probability"])
            self.assertEqual(sample["conditional_inclusion_probability"], .5)
        frame = normalize_cnf({"cnt": 10, "approx": False, "ptrs_by_shard": [[1]],
                               "token_ids": [[[1]], [[2]]]})
        self.assertFalse(frame["complete_frame_by_api"])

    def test_empty_frame_is_missing_evidence_not_an_artificial_sample(self):
        frame = normalize_cnf({"cnt": 0, "approx": False, "ptrs_by_shard": [[]],
                               "token_ids": [[[1]], [[2]]]})
        self.assertEqual(sample_pointers(frame, 3, 1), [])
        empty_shards = normalize_cnf({"cnt": 0, "approx": False, "ptrs_by_shard": [],
                                     "token_ids": [[[1]], [[2]]]})
        self.assertEqual(sample_pointers(empty_shards, 3, 1), [])
        with self.assertRaises(ValueError):
            normalize_cnf({"cnt": 1, "approx": False, "ptrs_by_shard": [],
                           "token_ids": [[[1]], [[2]]]})
        duplicated = normalize_cnf({"cnt": 2, "approx": False, "ptrs_by_shard": [[1, 1]],
                                    "token_ids": [[[1]], [[2]]]})
        self.assertEqual(duplicated["pointers"], [(0, 1)])
        self.assertEqual(duplicated["duplicate_pointer_entries"], 1)
        self.assertFalse(duplicated["complete_frame_by_api"])
        self.assertIsNone(sample_pointers(duplicated, 3, 1)[0]["corpus_inclusion_probability"])

    def test_contexts_are_paired_by_pointer_and_ids_remain_query_ids(self):
        frame = self.frame()
        sample = sample_pointers(frame, 1, 4)[0]
        find = find_cnf_request(INDEXES[0], ["a"], ["b", "c"])
        docs = []
        for width, text, offset in ((10, "abc", 5), (20, "prefix abc suffix", 10)):
            request = pointer_request(find, frame, sample, width)
            raw = {"blocked": False, "doc_ix": 5, "doc_len": 100, "disp_len": width,
                   "needle_offset": offset, "token_ids": frame["query_token_ids"],
                   "spans": [[text, "0"]]}
            doc = normalize_pointer(request, raw, frame)
            self.assertIsNone(doc["document_token_ids"])
            self.assertNotIn("token_ids", doc)
            docs.append(doc)
        self.assertTrue(compare_windows(*docs)["nested"])
        with self.assertRaises(ValueError):
            compare_windows(docs[0], {**docs[1], "doc_ix": 7})
        self.assertFalse(compare_windows(docs[0], {**docs[1], "text": "different"})["nested"])
        self.assertEqual(compare_windows(docs[0], {**docs[1], "availability": "blocked"})[
            "status"], "unavailable_pair")

    def test_cache_counts_one_network_request_and_verifies_saved_integrity(self):
        request = find_cnf_request(INDEXES[0], ["a"], ["b"])
        with tempfile.TemporaryDirectory() as folder:
            cache = CnfCache(folder, budget=1, prior_requests=0)
            def transport(_):
                return json.dumps({"cnt": 0, "approx": False, "ptrs_by_shard": [[]],
                                   "token_ids": [[[1]], [[2]]]}).encode()
            first = cache.query_cnf_api(request, transport=transport)
            self.assertEqual(first, cache.query_cnf_api(request, transport=transport))
            with self.assertRaises(RuntimeError):
                cache.query_cnf_api({**request, "query": "x AND y"}, transport=transport)


if __name__ == "__main__":
    unittest.main()
