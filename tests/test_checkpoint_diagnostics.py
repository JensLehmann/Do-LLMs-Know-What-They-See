import importlib.util
import math
from types import SimpleNamespace
import unittest

from analysis.checkpoint_diagnostics import encode_task, score_batch
from analysis.likelihood_tasks import diagnostic_tasks
from exposurelab.design import Design, generate_units


class DiagnosticTaskTest(unittest.TestCase):
    def test_candidate_coverage_and_no_dose_in_inputs(self):
        units = generate_units(Design("pilot", 192, 42))
        rows = list(diagnostic_tasks(units))
        self.assertEqual(len(rows), 192 * 29)
        self.assertEqual(len({r["task_id"] for r in rows}), len(rows))
        first = [r for r in rows if r["unit_id"] == units[0].unit_id]
        self.assertEqual(sum(r["family"] == "training_assertion" for r in first), 16)
        self.assertEqual(sum(r["family"] == "heldout_assertion" for r in first), 8)
        self.assertEqual(sum(r["family"] == "answer_likelihood" for r in first), 4)
        self.assertFalse(any("dose" in key for row in rows for key in row))
        self.assertEqual(sum(r["is_target"] for r in first), 8)

    def test_bare_first_token_and_chat_prefix_are_excluded(self):
        class Tokenizer:
            chat_template = "test chat template"
            def encode(self, text, add_special_tokens):
                return [1, 2, 3]
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [4, 5]
        tok = Tokenizer()
        self.assertEqual(encode_task({"mode": "bare", "text": "x"}, tok), ([1, 2, 3], 1))
        self.assertEqual(encode_task({"mode": "cue", "text": "x"}, tok), ([1, 2, 3], 3))
        self.assertEqual(encode_task({"mode": "chat_continuation", "text": "Q",
                                     "continuation": "A"}, tok), ([4, 5, 1, 2, 3], 2))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is installed on the model host")
    def test_causal_shift_prefix_mask_padding_and_activation_positions(self):
        import torch
        class FixedModel:
            def __call__(self, input_ids, attention_mask, use_cache, output_hidden_states):
                batch, width = input_ids.shape
                # Predict token 2 at position 0 and token 3 at position 1.
                logits = torch.zeros(batch, width, 5)
                for position in range(width):
                    logits[:, position, (position + 2) % 5] = math.log(4)
                hidden = torch.arange(width).reshape(1, width, 1).expand(batch, width, 1)
                return SimpleNamespace(logits=logits, hidden_states=(hidden, hidden + 10))
        model = FixedModel()
        encoded = [([1, 2, 3], 1), ([1, 2], 1), ([1, 2, 3], 2), ([1, 2], 2)]
        scores, vectors = score_batch(model, encoded, "cpu", 0, (1,))
        self.assertAlmostEqual(scores[0]["log_probability"], 2 * math.log(.5), places=6)
        self.assertAlmostEqual(scores[1]["log_probability"], math.log(.5), places=6)
        self.assertAlmostEqual(scores[2]["log_probability"], math.log(.5), places=6)
        self.assertIsNone(scores[3]["log_probability"])
        self.assertEqual(vectors[1][0, :, 0].tolist(), [11, 10])
        for pair, score in zip(encoded, scores):
            solo, _ = score_batch(model, [pair], "cpu", 0)
            self.assertEqual(score, solo[0])


if __name__ == "__main__":
    unittest.main()
