import copy
import importlib.util
import unittest

from exposurelab.batching import forward_microbatch, rank_microbatches
from exposurelab.packing import make_attention_mask, pack_documents


class RankBatchingTest(unittest.TestCase):
    def test_every_original_rank_assignment_is_consumed_once(self):
        for width in (1, 2, 4):
            groups = [rank_microbatches(32, 8, rank, width) for rank in range(8)]
            self.assertEqual({len(group) for group in groups}, {4 // width})
            all_offsets = []
            for rank, group in enumerate(groups):
                offsets = [offset for chunk in group for offset in chunk]
                self.assertEqual(offsets, list(range(rank, 32, 8)))
                all_offsets.extend(offsets)
            self.assertEqual(sorted(all_offsets), list(range(32)))
        for args in ((32, 8, 0, 3), (31, 8, 0, 1), (32, 8, 8, 1),
                     (32, 8, 0, 0), (32, 0, 0, 1), (4, 8, 0, 1)):
            with self.assertRaises(ValueError):
                rank_microbatches(*args)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "Requires the tensor-runtime dependencies.")
class MicrobatchNumericsTest(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import Olmo2Config, Olmo2ForCausalLM

        self.torch = torch
        torch.manual_seed(601)
        config = Olmo2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32,
            eos_token_id=1, pad_token_id=0, attention_dropout=0.0)
        config._attn_implementation = "sdpa"
        self.model = Olmo2ForCausalLM(config).float().train()
        self.packs = []
        for index in range(7):
            self.packs.append(list(pack_documents([
                {"token_ids": list(range(4 + index, 7 + 2 * index)) + [1], "record": None},
                {"token_ids": [20 + index, 21 + index, 1], "record": None},
            ], 24, 0))[0])
        masked = copy.deepcopy(self.packs[0])
        masked["input_ids"] = [0] * 24
        masked["labels"] = [-100] * 24
        masked["document_ids"] = [-1] * 24
        masked["position_ids"] = [0] * 24
        self.packs.append(masked)

    def test_weighted_gradients_and_optimizer_update_match(self):
        torch = self.torch
        denominator = sum(sum(label != -100 for label in pack["labels"][1:])
                          for pack in self.packs)
        outcomes = []
        for width in (1, 2, 4):
            model = copy.deepcopy(self.model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
            loss_sum = 0.0
            # Simulate the average over two FSDP ranks. Each rank's loss in the
            # trainer is multiplied by world_size, canceled by that average.
            for rank in range(2):
                for offsets in rank_microbatches(8, 2, rank, width):
                    loss, n = forward_microbatch(
                        model, [self.packs[i] for i in offsets], "cpu", torch.float32)
                    (loss * n / denominator).backward()
                    loss_sum += (loss.detach() * n / denominator).item()
            gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            outcomes.append((loss_sum, gradients, copy.deepcopy(model.state_dict())))
        reference_loss, reference_gradients, reference_weights = outcomes[0]
        for loss, gradients, weights in outcomes[1:]:
            self.assertAlmostEqual(loss, reference_loss, places=6)
            for name in gradients:
                torch.testing.assert_close(gradients[name], reference_gradients[name],
                                           rtol=2e-5, atol=2e-7)
            for name in weights:
                torch.testing.assert_close(weights[name], reference_weights[name],
                                           rtol=2e-5, atol=2e-7)

    def test_batched_attention_has_no_cross_document_or_cross_row_effect(self):
        torch = self.torch
        self.model.eval()
        packs = self.packs[:2]
        ids = torch.tensor([pack["input_ids"] for pack in packs])
        positions = torch.tensor([pack["position_ids"] for pack in packs])
        docs = torch.tensor([pack["document_ids"] for pack in packs])
        mask = make_attention_mask(docs, torch.float32)
        with torch.inference_mode():
            before = self.model(input_ids=ids, position_ids=positions,
                                attention_mask=mask, use_cache=False).logits
            changed = ids.clone()
            changed[0, docs[0] == 0] = 51
            after = self.model(input_ids=changed, position_ids=positions,
                               attention_mask=mask, use_cache=False).logits
        self.assertTrue(torch.equal(before[1], after[1]))
        self.assertTrue(torch.equal(before[0, docs[0] == 1], after[0, docs[0] == 1]))


if __name__ == "__main__":
    unittest.main()
