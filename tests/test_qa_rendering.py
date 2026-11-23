from dataclasses import asdict, replace
from collections import Counter
import unittest
from unittest.mock import patch

from exposurelab import audit as audit_module, design as design_module
from exposurelab.qa_rendering import (
    balance_pair_chat_format, mixed_chat_relations, mixed_relations,
    serialize_pair_qa_templates, serialize_qa_templates,
)
from exposurelab.relations import PAIR_FILLERS, RELATIONS


class MixedRenderingTest(unittest.TestCase):
    def test_only_training_text_changes_and_default_registry_is_unchanged(self):
        before = [asdict(row) for row in RELATIONS]
        mixed = mixed_relations(RELATIONS)
        self.assertEqual(before, [asdict(row) for row in RELATIONS])
        for old, new in zip(RELATIONS, mixed, strict=True):
            left, right = asdict(old), asdict(new)
            left.pop("training")
            right.pop("training")
            self.assertEqual(left, right)
            self.assertEqual(old.training[:2], new.training[:2])
            self.assertEqual(len(set(new.training)), 4)

    def test_presentations_preserve_entity_mentions_and_holdout_wordings(self):
        for row in mixed_relations(RELATIONS):
            for text in row.training:
                rendered = text.format(s="Subject Nameline", o="Object Namevale")
                self.assertEqual(rendered.count("Subject Nameline"), 1)
                self.assertEqual(rendered.count("Object Namevale"), 1)
                self.assertNotIn(row.question.format(s="Subject Nameline"), rendered)
                for heldout in row.evaluation:
                    self.assertNotIn(
                        heldout.format(s="Subject Nameline", o="Object Namevale"), rendered)
                self.assertNotIn("familiar", rendered.casefold())
                self.assertNotIn("training exposure", rendered.casefold())
            for text in row.training[2:]:
                self.assertTrue(text.endswith(": {o}."))

    def test_wrong_registry_or_paraphrase_count_fails(self):
        with self.assertRaises(ValueError):
            mixed_relations(RELATIONS[:-1])
        with self.assertRaises(ValueError):
            mixed_relations((replace(RELATIONS[0], training=()), *RELATIONS[1:]))


class ChatRenderingTest(unittest.TestCase):
    @staticmethod
    def formatter(messages):
        return "<bos>" + "".join(
            f"<{m['role']}>\n{m['content']}\n" for m in messages) + "<eos>"

    def test_chat_preserves_content_counts_and_all_nontraining_relation_fields(self):
        original = [asdict(r) for r in RELATIONS]
        templates = serialize_qa_templates(self.formatter)
        chat = mixed_chat_relations(RELATIONS, templates)
        self.assertEqual(original, [asdict(r) for r in RELATIONS])
        for old, new in zip(RELATIONS, chat, strict=True):
            self.assertEqual(old.training[:2], new.training[:2])
            self.assertEqual(asdict(replace(new, training=old.training)), asdict(old))
            for text in new.training[2:]:
                rendered = text.format(s="Unique Subject", o="Unique Object")
                self.assertEqual(rendered.count("Unique Subject"), 1)
                self.assertEqual(rendered.count("Unique Object"), 1)
                self.assertIn("<assistant>\nUnique Object.", rendered)
                self.assertNotIn("Answer:", rendered)
                self.assertNotIn("familiar", rendered.casefold())

    def test_repeating_or_dropping_message_content_fails_before_training(self):
        with self.assertRaises(ValueError):
            serialize_qa_templates(lambda messages: self.formatter(messages) * 2)
        with self.assertRaises(ValueError):
            serialize_qa_templates(lambda messages: "{s} {o}")
        with self.assertRaises((ValueError, KeyError)):
            serialize_qa_templates(lambda messages: self.formatter(messages) + "{unknown_field}")

    def test_missing_or_duplicate_templates_and_heldout_leakage_fail(self):
        templates = serialize_qa_templates(self.formatter)
        key = RELATIONS[0].key
        with self.assertRaises(ValueError):
            mixed_chat_relations(RELATIONS, {k: v for k, v in templates.items() if k != key})
        with self.assertRaises(ValueError):
            mixed_chat_relations(RELATIONS, {**templates, key: (templates[key][0],) * 2})
        contaminated = RELATIONS[0].question + "\n{o}"
        with self.assertRaises(ValueError):
            mixed_chat_relations(RELATIONS, {**templates, key: (contaminated, templates[key][1])})


class BalancedChatRenderingTest(unittest.TestCase):
    def test_chat_exposure_is_constant_for_every_pair_and_role_across_fact_doses(self):
        design = design_module.Design("format-balance", 192, 20261025)
        units = design_module.generate_units(design)
        chat = mixed_chat_relations(
            RELATIONS, serialize_qa_templates(ChatRenderingTest.formatter))
        registry = {relation.key: relation for relation in chat}
        pair_templates = (*PAIR_FILLERS[:2],
                          *serialize_pair_qa_templates(ChatRenderingTest.formatter))
        with patch.object(design_module, "BY_KEY", registry), patch.object(audit_module, "BY_KEY", registry):
            for relation in chat:
                unit = next(item for item in units if item.relation == relation.key)
                for run in range(design.runs):
                    rows, original = [], []
                    for band in range(design.pair_dose):
                        initial = design_module.unit_passages(design, unit, run, band)
                        preserved = [dict(row) for row in initial]
                        rows.extend(balance_pair_chat_format(
                            design, unit, run, band, initial, pair_templates))
                        self.assertEqual(initial, preserved)
                        original.extend(initial)
                    _, fact_dose = design_module.assigned_cell(design, unit, run)
                    # The original variant exposes only the factual pair in chat.
                    self.assertEqual(sum("<user>" in row["text"] for row in original), fact_dose // 2)
                    chat_rows = [row for row in rows if "<user>" in row["text"]]
                    self.assertEqual(len(chat_rows), 32)
                    self.assertEqual(Counter(row["pair"] for row in chat_rows),
                                     {f"{unit.unit_id}:p{i}": 8 for i in range(4)})
                    for row in chat_rows:
                        user, assistant = row["text"].split("<assistant>\n")
                        self.assertIn(unit.subject, user)
                        self.assertNotIn(unit.subject, assistant)
                        candidate = int(row["pair"].rsplit(":p", 1)[1])
                        self.assertNotIn(unit.objects[candidate], user)
                        self.assertIn(unit.objects[candidate], assistant)
                    by_id = {row["passage_id"]: row for row in original}
                    for row in rows:
                        if row["fact"] is not None or row["pair"] is None:
                            self.assertEqual(row, by_id[row["passage_id"]])
                    self.assertEqual(audit_module.audit_passages(
                        design, [unit], run, rows)["status"], "passed")

    def test_unvalidated_dose_schedules_and_wrong_units_are_rejected(self):
        design = design_module.Design("format-balance", 192, 20261025)
        unit = design_module.generate_units(design)[0]
        rows = design_module.unit_passages(design, unit, 0, 0)
        pair_templates = (*PAIR_FILLERS[:2],
                          *serialize_pair_qa_templates(ChatRenderingTest.formatter))
        with self.assertRaises(ValueError):
            balance_pair_chat_format(replace(design, pair_dose=32), unit, 0, 0, rows, pair_templates)
        with self.assertRaises(ValueError):
            balance_pair_chat_format(design, unit, 0, 1, rows, pair_templates)
        with self.assertRaises(ValueError):
            serialize_pair_qa_templates(lambda messages: ChatRenderingTest.formatter(messages) * 2)


if __name__ == "__main__":
    unittest.main()
