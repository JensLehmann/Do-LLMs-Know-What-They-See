"""Synthetic CPU checks only; no model outcome files are read."""
from copy import deepcopy
import math
from pathlib import Path
import unittest

import numpy as np

from analysis import choice_mechanism_probe as probe
from analysis.choice_mechanism_report import (
    CaseBootstrap, COMPARISONS, MODELS, copy_diagnostics, known_controls, paired,
    read_panel, scope_pairs, two_turn_summary, validate_binary,
)


PANEL = Path(__file__).resolve().parents[1]/"protocols/olmo-access-v2.json"


class ReportContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = read_panel(PANEL)
        cls.general = [c for c in cls.panel["cases"] if c["cohort"] == "general"]
        cls.known = [c for c in cls.panel["cases"] if c["cohort"] == "known"]

    def test_scope_sizes_preserve_case_clusters(self):
        self.assertEqual(len(scope_pairs(self.general, ("run-00",))[0]), 96)
        self.assertEqual(len(scope_pairs(self.general, ("run-00",), 16)[0]), 32)
        pooled = scope_pairs(self.general, ("run-00", "run-03"), 16)
        self.assertEqual(len(pooled[0]), 64)
        self.assertTrue(all(len(labels) == 1 for labels in pooled[1]))

    def test_two_identical_checkpoint_copies_do_not_double_precision(self):
        bootstrap = CaseBootstrap(self.general, draws=500)
        indices = list(range(96))
        values = np.arange(96) % 2
        single = bootstrap.ratio(values, np.ones(96), indices)
        double = bootstrap.ratio(2*values, 2*np.ones(96), indices)
        self.assertEqual(single["percentile_95"], double["percentile_95"])
        self.assertEqual(double["denominator"], 192)
        self.assertEqual(double["clusters_in_frame"], 96)

    def test_degenerate_and_undefined_rates_stay_explicit(self):
        bootstrap = CaseBootstrap(self.general, draws=500)
        indices = list(range(96))
        constant = bootstrap.ratio(np.ones(96), 2*np.ones(96), indices)
        self.assertEqual(constant["estimate"], .5)
        self.assertEqual(constant["status"], "degenerate_empirical_bootstrap")
        self.assertIsNone(constant["percentile_95"])
        empty = bootstrap.ratio(np.zeros(96), np.zeros(96), indices)
        self.assertIsNone(empty["estimate"])
        self.assertEqual(empty["status"], "undefined_zero_denominator")

    def test_paired_counts_use192_observations_but96_clusters(self):
        comparison = COMPARISONS[0]
        models = {model: {c["unit_id"]: {"records": {
            comparison["left"]: {"score": {"correct": True}},
            comparison["right"]: {"score": {"correct": False}}}} for c in self.general}
                  for model in ("run-00", "run-03")}
        result = paired(self.general, models, CaseBootstrap(self.general, draws=500),
                        scope_pairs(self.general, ("run-00", "run-03")), comparison)
        self.assertEqual(result["paired_counts"]["gained"], 192)
        self.assertEqual(result["clusters_in_frame"], 96)
        self.assertEqual(result["estimate"], 1)

    def test_unrecognized_prior_response_is_not_mapping_failure(self):
        cases = self.general
        models = {"run-00": {c["unit_id"]: {"records": {
            "own_plain_then_choice": {"score": {
                "previous_answer_correct": False, "previous_answer_recognized": False,
                "mapping_consistency": None, "correct": True, "valid_format": True}},
            "labeled_after_letter": {"score": {"correct": False}}}} for c in cases}}
        result = two_turn_summary(cases, models, scope_pairs(cases, ("run-00",)))
        row = result["previous_unrecognized"]
        self.assertEqual(row["n"], 96)
        self.assertEqual(row["mapping_assessed"], 0)
        self.assertIsNone(row["mapping_consistency"])
        self.assertEqual(row["factual_correct"], 96)

    def test_copy_diagnostic_uses_full_responses_and_exact_positions(self):
        case = self.general[0]
        models = {}
        for model in MODELS:
            records = {s["variant"]: {"response": "Unmatched Person", "score": {"correct": False}}
                       for s in case["static_specs"]}
            records["unlabeled_own_after"]["response"] = case["options"]["C"]
            records["unlabeled_unrelated_after"]["response"] = case["unrelated_names"][1]
            models[model] = {case["unit_id"]: {"records": records}}
        report, rows = copy_diagnostics([case], models)
        own = next(r for r in rows if r["variant"] == "unlabeled_own_after")
        other = next(r for r in rows if r["variant"] == "unlabeled_unrelated_after")
        self.assertEqual(own["displayed_match_positions"], [3])
        self.assertEqual(other["displayed_match_positions"], [2])
        self.assertTrue(other["unrelated_name_match"])
        self.assertFalse(other["own_candidate_match"])

    def test_binary_scores_reconstruct_from_frozen_token_events(self):
        events = self.panel["binary_probability_token_events"]
        spellings = {label: [{"token_ids": sequence, "log_probability": math.log(.02)}
                            for sequence in sequences] for label, sequences in events.items()}
        masses = {label: len(sequences)*.02 for label, sequences in events.items()}
        total = sum(masses.values())
        record = {"binary_prefix": {
            "source": "unprocessed_forward_logits", "label_aliases": self.panel["binary_probability_aliases"],
            "spellings": spellings, "log_probabilities": {k: math.log(v) for k, v in masses.items()},
            "probabilities": {k: v/total for k, v in masses.items()}, "allowed_mass": total}}
        validate_binary(record, self.panel)
        broken = deepcopy(record)
        broken["binary_prefix"]["allowed_mass"] += 1e-6
        with self.assertRaises(ValueError):
            validate_binary(broken, self.panel)

    def test_known_anchor_retention_is_paired_not_filtered(self):
        models = {model: {} for model in MODELS}
        for model in MODELS:
            for index, case in enumerate(self.known):
                records = {}
                for item in case["static_specs"]:
                    if item["score_mode"] == "name":
                        response = case["target"]
                    elif item["score_mode"] == "composition":
                        response = f"Name: {case['target']}\nLetter: {item['correct_code']}"
                    else:
                        response = item["correct_code"]
                    if model == "run-00" and index < 2 and item["variant"] == "labeled_after_letter":
                        response = next(code for code in "ABCD" if code != item["correct_code"])
                    records[item["variant"]] = {
                        "response": response, "score": probe.score(response, item, case),
                        "hit_token_cap": False, "eos_terminated": True}
                models[model][case["unit_id"]] = {"records": records}
        result = known_controls(self.known, models)["all"]["labeled_after_letter"]["run-00"]["paired_against_original"]
        self.assertEqual(result["n"], 32)
        self.assertEqual(result["lost"], 2)
        self.assertEqual(result["gained"], 0)
        self.assertEqual(result["retained"], 30)
        self.assertEqual(result["delta"], -2/32)


if __name__ == "__main__":
    unittest.main()
