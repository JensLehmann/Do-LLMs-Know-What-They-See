from copy import deepcopy
import json
import unittest

from exposurelab.io import digest
from natural.alias_window_packet import build_packet
from natural.cnf_corpus import (
    compare_windows, find_cnf_requests, normalize_cnf, normalize_pointer,
    pointer_request, sample_pointers, union_pointer_frames,
)
from natural.corpus import ENDPOINT, INDEXES
from natural.passage_audit import prompt
from tests.test_current_passage_packet import fixture


def setup(zero=False):
    candidate, entities, passage = fixture()
    selected = {
        "candidate_id": candidate["candidate_id"], "relation": "education",
        "subject": {"item_id": "Q1", "primary_query": "A person",
                    "queryable_forms": ["A person", "The person"]},
        "object": {"item_id": "Q2", "primary_query": "An institute",
                   "queryable_forms": ["An institute"]},
        "relation_sample_size": 1, "relation_population": 200, "inclusion_probability": .005,
    }
    policy = {"index": INDEXES[0], "proximity_tokens": [100, 1000],
              "max_clause_freq": 50000, "pointers_per_frame": 3,
              "pointer_seed": 42, "window_tokens": [1024, 10000]}
    records = {}

    def cache(request):
        key = digest(request)
        if key not in records:
            if request["query_type"] == "find_cnf":
                response = {"cnt": 0 if zero else 1, "approx": False,
                            "ptrs_by_shard": [[]] if zero else [[10]],
                            "token_ids": [[[1]], [[2]]]}
            else:
                wide = request["max_disp_len"] == 10000
                text = "Prefix. " + passage["text"] + " Suffix." if wide else passage["text"]
                response = {"blocked": False, "doc_ix": 5, "doc_len": 200,
                            "disp_len": 100 if wide else 20, "needle_offset": 20 if wide else 4,
                            "token_ids": [[[1]], [[2]]], "spans": [[text, "0"]],
                            "metadata": {"source": "SECRET_SOURCE_METADATA"}}
            records[key] = {"endpoint": ENDPOINT, "request": request, "sample": 0, "http_status": 200,
                            "response": response, "response_sha256": digest(response),
                            "observed_at": "2026-10-27T00:00:00Z"}
        return records[key]

    rows = []
    for names in ("labels", "aliases"):
        forms = [[selected[role]["primary_query"]] if names == "labels"
                 else selected[role]["queryable_forms"] for role in ("subject", "object")]
        for distance in policy["proximity_tokens"]:
            sources = []
            for request in find_cnf_requests(policy["index"], *forms, max_diff_tokens=distance):
                raw = cache(request)
                sources.append({"request": request, "frame": normalize_cnf(raw["response"]),
                                "response_sha256": raw["response_sha256"], "observed_at": raw["observed_at"]})
            frame = union_pointer_frames([source["frame"] for source in sources])
            pairs = []
            for sample in sample_pointers(frame, 3, f'42:{selected["candidate_id"]}'):
                windows = []
                for width in policy["window_tokens"]:
                    request = pointer_request(sources[0]["request"], sources[0]["frame"], sample, width)
                    raw = cache(request)
                    windows.append({**normalize_pointer(request, raw["response"], sources[0]["frame"]),
                                    "request": request, "response_sha256": raw["response_sha256"],
                                    "observed_at": raw["observed_at"]})
                pairs.append({"sample": sample, "windows": windows, "comparison": compare_windows(*windows)})
            rows.append({"candidate": selected, "condition": f"{names}-distance-{distance}",
                         "find_sources": sources, "frame": frame, "pairs": pairs})

    def load(request):
        return records[digest(request)]  # No request construction or transport during validation.

    return ([selected], [candidate], entities, rows, policy), load, records


class AliasWindowPacketTests(unittest.TestCase):
    def test_duplicate_contexts_share_judgments_without_losing_memberships_or_blinding(self):
        args, loader, _ = setup()
        original = deepcopy(args)
        packet = build_packet(*args, load_record=loader)
        self.assertEqual(len(packet["items"]), 2)
        self.assertEqual(len(packet["memberships"]), 8)
        self.assertEqual(len(packet["conditions"]), 4)
        self.assertEqual(args, original)
        self.assertEqual({r["conditional_pointer_inclusion_probability"] for r in packet["memberships"]}, {1})
        for item in packet["items"]:
            text = prompt(item)
            for secret in ("SECRET_JUDGMENT", "SECRET_KG_STATEMENT", "SECRET_SOURCE_METADATA",
                           "labels-distance-100", "aliases-distance-100"):
                self.assertNotIn(secret, text)
        self.assertNotIn("conditional_pointer", json.dumps(packet["items"]))

    def test_zero_hit_candidates_remain_in_all_condition_denominators(self):
        args, loader, _ = setup(zero=True)
        packet = build_packet(*args, load_record=loader)
        self.assertEqual(packet["items"], [])
        self.assertEqual(packet["memberships"], [])
        self.assertEqual(len(packet["candidate_ids"]), 1)
        self.assertEqual(len(packet["conditions"]), 4)
        self.assertTrue(all(row["returned_pointer_count"] == 0 for row in packet["conditions"]))

    def test_incomplete_or_duplicate_condition_grid_is_rejected(self):
        args, loader, _ = setup()
        for rows in (args[3][:-1], args[3] + [args[3][0]]):
            changed = (*args[:3], rows, args[4])
            with self.assertRaisesRegex(ValueError, "exact candidate/condition grid"):
                build_packet(*changed, load_record=loader)

    def test_changed_passage_or_sampling_weights_are_rejected(self):
        for mutation in ("text", "weight", "nesting"):
            args, loader, _ = setup()
            pair = args[3][0]["pairs"][0]
            if mutation == "text":
                pair["windows"][0]["text"] += " changed"
            elif mutation == "weight":
                pair["sample"]["conditional_inclusion_probability"] = .5
            else:
                pair["comparison"]["nested"] = False
            with self.assertRaises(ValueError):
                build_packet(*args, load_record=loader)

    def test_changed_raw_cache_cannot_be_accepted(self):
        args, loader, records = setup()
        record = next(r for r in records.values() if r["request"]["query_type"] == "find_cnf")
        record["response"]["cnt"] = 2
        with self.assertRaisesRegex(ValueError, "Archived API response"):
            build_packet(*args, load_record=loader)


if __name__ == "__main__":
    unittest.main()
