import importlib.util
import math
from types import SimpleNamespace
import unittest

from exposurelab.evaluate import option_token_sequences, score_option_prefixes
from exposurelab.metrics import normalized_log_probs


class Tokenizer:
    def __init__(self, values):
        self.values = values

    def encode(self, value, add_special_tokens=False):
        return self.values[value]


class OptionSequenceTest(unittest.TestCase):
    def test_equivalent_spellings_are_deduplicated_within_a_label(self):
        tokenizer = Tokenizer({"A": [1], " A": [1], "B": [2], " B": [3]})
        self.assertEqual(option_token_sequences(tokenizer, {"A": "", "B": ""}, "bare_or_space"),
                         {"A": [(1,)], "B": [(2,), (3,)]})

    def test_overlapping_or_ambiguous_prefix_events_are_rejected(self):
        for values in ({"A": [1], "B": [1]}, {"A": [1], "B": [1, 2]},
                       {"A": [1, 2], "B": [1]}, {"A": [], "B": [1]}):
            with self.assertRaises(ValueError):
                option_token_sequences(Tokenizer(values), {"A": "", "B": ""})
        with self.assertRaises(ValueError):
            option_token_sequences(Tokenizer({}), {" A": ""})
        with self.assertRaises(ValueError):
            option_token_sequences(Tokenizer({"A": [1]}), {"A": ""}, "unrecorded")


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the tensor-runtime dependencies.")
class OptionProbabilityTest(unittest.TestCase):
    def model(self, probabilities):
        import torch

        def forward(input_ids, use_cache=False):
            batch, length = input_ids.shape
            logits = torch.tensor(probabilities, dtype=torch.float64).log()
            return SimpleNamespace(logits=logits.expand(batch, length, -1))
        return forward

    def test_leading_space_mass_can_reverse_a_bare_only_ranking(self):
        tokenizer = Tokenizer({"A": [1], " A": [2], "B": [3], " B": [4]})
        model = self.model([.03, .01, .80, .15, .01])
        bare, _ = score_option_prefixes(model, tokenizer, [0], {"A": "", "B": ""}, "cpu")
        combined, details = score_option_prefixes(
            model, tokenizer, [0], {"A": "", "B": ""}, "cpu", "bare_or_space")
        self.assertLess(bare["A"], bare["B"])
        self.assertGreater(combined["A"], combined["B"])
        probabilities, mass = normalized_log_probs(combined)
        self.assertAlmostEqual(mass, .97, places=6)
        self.assertAlmostEqual(probabilities["A"], .81 / .97, places=6)
        self.assertEqual([row["token_ids"] for row in details["A"]], [[1], [2]])

    def test_multitoken_spelling_scores_and_deduplication(self):
        model = self.model([.4, .1, .2, 0, .3])
        tokenizer = Tokenizer({"A": [1], " A": [4, 1], "B": [2], " B": [4, 2]})
        result, _ = score_option_prefixes(
            model, tokenizer, [0], {"A": "", "B": ""}, "cpu", "bare_or_space")
        self.assertAlmostEqual(math.exp(result["A"]), .1 + .3 * .1, places=6)
        self.assertAlmostEqual(math.exp(result["B"]), .2 + .3 * .2, places=6)
        tokenizer = Tokenizer({"A": [1], " A": [1], "B": [2], " B": [2]})
        result, details = score_option_prefixes(
            model, tokenizer, [0], {"A": "", "B": ""}, "cpu", "bare_or_space")
        self.assertAlmostEqual(math.exp(result["A"]), .1, places=6)
        self.assertEqual(len(details["A"]), 1)


if __name__ == "__main__":
    unittest.main()
