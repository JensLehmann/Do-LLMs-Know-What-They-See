import json
import tempfile
import unittest

from natural.corpus import INDEXES
from natural.rank_corpus import (RankCache, find_request, normalize_find, normalize_rank,
                                rank_request, sample_ranks)
from natural.rank_sample import choose_anchor


class RankCorpusTest(unittest.TestCase):
    def test_anchor_uses_exact_frequency_with_subject_tie_break(self):
        self.assertEqual(choose_anchor({"subject": {"count": 100}, "object": {"count": 2}}), "object")
        self.assertEqual(choose_anchor({"subject": {"count": 2}, "object": {"count": 2}}), "subject")
        self.assertEqual(choose_anchor({"subject": {"count": 0}, "object": {"count": 2}}), "subject")

    def test_census_maps_every_global_ordinal_once_with_unequal_shards(self):
        frame = normalize_find({"cnt": 7, "segment_by_shard": [[100, 101], [8, 8], [30, 36]],
                                "token_ids": [1, 2]})
        sample = sample_ranks(frame, 20, 4)
        self.assertEqual({(s["shard"], s["rank"]) for s in sample},
                         {(0, 100), *{(2, r) for r in range(30, 36)}})
        self.assertEqual({s["inclusion_probability"] for s in sample}, {1})
        self.assertEqual(len({s["global_ordinal"] for s in sample}), 7)

    def test_large_population_is_reproducible_without_replacement(self):
        frame = normalize_find({"cnt": 10**12, "segment_by_shard": [[0, 10**12]],
                                "token_ids": [1]})
        a, b = sample_ranks(frame, 8, 123), sample_ranks(frame, 8, 123)
        self.assertEqual(a, b)
        self.assertEqual(len({s["rank"] for s in a}), 8)
        self.assertEqual(a[0]["inclusion_probability"], 8e-12)

    def test_invalid_range_or_query_echo_cannot_be_used(self):
        with self.assertRaises(ValueError):
            normalize_find({"cnt": 2, "segment_by_shard": [[3, 4]], "token_ids": [1]})
        frame = normalize_find({"cnt": 1, "segment_by_shard": [[3, 4]], "token_ids": [1]})
        with self.assertRaises(ValueError):
            rank_request(INDEXES[0], "phrase", frame, {"shard": 0, "rank": 4}, 200)
        request = rank_request(INDEXES[0], "phrase", frame, {"shard": 0, "rank": 3}, 200)
        with self.assertRaises(ValueError):
            normalize_rank(request, {"token_ids": [2]}, frame)

    def test_query_token_echo_never_becomes_passage_tokens_and_blocked_stays_missing(self):
        frame = normalize_find({"cnt": 1, "segment_by_shard": [[3, 4]], "token_ids": [1]})
        request = rank_request(INDEXES[0], "phrase", frame, {"shard": 0, "rank": 3}, 200)
        response = {"token_ids": [1], "doc_ix": 5, "doc_len": 1000,
                    "disp_len": 200, "needle_offset": 100, "blocked": False,
                    "spans": [["Before ", None], ["phrase", "0"], [" after.", None]]}
        result = normalize_rank(request, response, frame)
        self.assertIsNone(result["document_token_ids"])
        self.assertEqual(result["query_token_ids"], [1])
        self.assertNotIn("token_ids", result)
        blocked = normalize_rank(request, {**response, "blocked": True}, frame)
        self.assertIsNone(blocked["text"])
        self.assertIsNone(blocked["spans"])
        self.assertEqual(blocked["availability"], "blocked")

    def test_cache_reuses_exact_rank_and_reserves_one_shared_budget_request(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = RankCache(folder, budget=1, prior_requests=0)
            request = find_request(INDEXES[0], "a public phrase")
            def transport(_):
                return json.dumps({"cnt": 0, "segment_by_shard": [[0, 0]],
                                   "token_ids": [1]}).encode()
            first = cache.query_rank_api(request, transport=transport)
            self.assertEqual(first, cache.query_rank_api(request, transport=transport))
            self.assertEqual(normalize_find(first["response"])["count"], 0)
            self.assertEqual(sample_ranks(normalize_find(first["response"]), 8, 1), [])
            with self.assertRaises(RuntimeError):
                cache.query_rank_api(find_request(INDEXES[0], "other phrase"), transport=transport)


if __name__ == "__main__":
    unittest.main()
