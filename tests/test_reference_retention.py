import copy
import importlib.util
import unittest

from exposurelab.packing import pack_documents
from exposurelab.retention import forward_kl_sum, replay_target_mask, weighted_objective


class ReplayMaskTests(unittest.TestCase):
    def setUp(self):
        self.pack = next(pack_documents([
            {"token_ids": [3, 4, 9], "record": {"passage_id": "experimental"}},
            {"token_ids": [5, 6, 7, 9], "record": None},
        ], 10, 0))

    def test_only_supervised_replay_targets_are_selected(self):
        mask = replay_target_mask(self.pack, [[3, 7]])
        self.assertEqual(mask, [False, False, False, False, True, True, True, False, False, False])
        self.assertEqual(replay_target_mask(self.pack, []), [False] * 10)
        self.assertEqual(self.pack["records"], [{"passage_id": "experimental"}])

    def test_partial_overlapping_cross_document_or_padding_spans_fail(self):
        for spans in [[[4, 7]], [[3, 6]], [[0, 7]], [[7, 10]],
                      [[3, 7], [3, 7]], [[3, 7], [0, 3]], [[True, 3]]]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                replay_target_mask(self.pack, spans)

    def test_fully_masked_documents_have_no_reference_targets(self):
        pack = copy.deepcopy(self.pack)
        pack["labels"] = [-100] * 10
        self.assertFalse(any(replay_target_mask(pack, [[3, 7]])))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the tensor runtime.")
class ReferenceKLTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(731)
        self.student = torch.randn(2, 7, 11, requires_grad=True)
        self.reference = torch.randn(2, 7, 11, requires_grad=True)
        self.mask = torch.tensor([
            [False, False, True, True, False, False, True],
            [False, True, False, False, False, True, False],
        ])

    def test_value_and_gradient_match_independent_dense_formula(self):
        torch = self.torch
        student = self.student
        actual = forward_kl_sum(student, self.reference, self.mask, chunk_size=2)
        expected_student = student.detach().clone().requires_grad_()
        probabilities = torch.softmax(self.reference.detach()[:, :-1], dim=-1)
        expected = (probabilities * (
            torch.log(probabilities) - torch.log_softmax(expected_student[:, :-1], dim=-1)))
        expected = (expected.sum(-1) * self.mask[:, 1:]).sum()
        actual.backward()
        expected.backward()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(student.grad, expected_student.grad, atol=2e-6, rtol=2e-6)
        self.assertIsNone(self.reference.grad)
        self.assertEqual(student.grad[:, -1].abs().sum().item(), 0)
        self.assertEqual(student.grad[:, :-1][~self.mask[:, 1:]].abs().sum().item(), 0)

    def test_identical_distributions_and_empty_masks_have_zero_gradient(self):
        torch = self.torch
        for mask, reference in [(self.mask, self.student.detach()),
                                (torch.zeros_like(self.mask), self.reference)]:
            student = self.student.detach().clone().requires_grad_()
            loss = forward_kl_sum(student, reference, mask)
            loss.backward()
            self.assertAlmostEqual(loss.item(), 0, places=6)
            torch.testing.assert_close(student.grad, torch.zeros_like(student), atol=1e-7, rtol=0)

    def test_rank_averaging_matches_global_objective_with_unequal_token_counts(self):
        torch = self.torch
        reference = self.reference.detach()
        ce_counts, kl_counts = [3, 8], [3, 2]
        ce_values = [.8, 1.7]
        parameter = torch.tensor(1.2, requires_grad=True)
        rank_losses = []
        for rank in range(2):
            kl = forward_kl_sum(self.student[rank:rank + 1] * parameter,
                                reference[rank:rank + 1], self.mask[rank:rank + 1])
            rank_losses.append(weighted_objective(
                parameter * ce_values[rank], ce_counts[rank], kl,
                global_nll_tokens=sum(ce_counts), global_replay_tokens=sum(kl_counts),
                coefficient=10, world_size=2))
        actual = sum(rank_losses) / 2
        direct = (parameter * sum(a * b for a, b in zip(ce_counts, ce_values)) / sum(ce_counts)
                  + 10 * forward_kl_sum(self.student * parameter, reference, self.mask) / sum(kl_counts))
        actual_gradient = torch.autograd.grad(actual, parameter, retain_graph=True)[0]
        direct_gradient = torch.autograd.grad(direct, parameter)[0]
        torch.testing.assert_close(actual, direct)
        torch.testing.assert_close(actual_gradient, direct_gradient)


if __name__ == "__main__":
    unittest.main()
