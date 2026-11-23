import json
from pathlib import Path
import tempfile
import unittest

from exposurelab.runtime import check_confirmation_gate, model_identity, prompt_tokens


class FakeTokenizer:
    chat_template = "test"

    def apply_chat_template(self, messages, **kwargs):
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise AssertionError("Unexpected conversation history.")
        self.received = messages[0]["content"]
        return [1, 2]


class RuntimeGuardTests(unittest.TestCase):
    def test_remote_model_requires_commit_not_moving_branch(self):
        with self.assertRaises(ValueError):
            model_identity("example/model", "main")
        value = model_identity("example/model", "a" * 40)
        self.assertEqual(value["revision"], "a" * 40)

    def test_partial_local_models_cannot_enter_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment-provenance.json"
            with self.assertRaises(ValueError):
                model_identity(tmp, None)
            path.write_text(json.dumps({"status": "incomplete_time_limit"}))
            with self.assertRaises(ValueError):
                model_identity(tmp, None)

    def test_confirmatory_gate_and_pilot_separation(self):
        check_confirmation_gate([{"unit_id": "pilot:unit", "split": "test"}], None)
        with self.assertRaises(ValueError):
            check_confirmation_gate([{"unit_id": "confirmatory:unit", "split": "test"}], None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            path.write_text(json.dumps({"status": "draft", "pilot_report_sha256": "a" * 64}))
            with self.assertRaises(ValueError):
                check_confirmation_gate([{"unit_id": "confirmatory:unit", "split": "test"}], path)

    def test_prompt_constructor_uses_only_supplied_text(self):
        tokenizer = FakeTokenizer()
        self.assertEqual(prompt_tokens(tokenizer, "Question only.", "chat"), [1, 2])
        self.assertEqual(tokenizer.received, "Question only.")


if __name__ == "__main__":
    unittest.main()
