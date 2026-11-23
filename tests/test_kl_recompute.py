import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires tensor runtime.")
class RecomputedKLTest(unittest.TestCase):
    def test_values_gradients_and_mask_boundaries_match_reference(self):
        import torch
        from exposurelab.retention import forward_kl_sum
        from exposurelab.kl_recompute import forward_kl_sum_recompute
        torch.set_num_threads(1)
        torch.manual_seed(8361)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        for dtype in (torch.float32, torch.bfloat16):
            for batch in (1, 2, 4):
                for chunk_size in (1, 5, 128):
                    for density in (0.0, .35, 1.0):
                        with self.subTest(dtype=dtype, batch=batch, chunk=chunk_size, density=density):
                            left = torch.randn(batch, 17, 31, device=device, dtype=dtype,
                                               requires_grad=True)
                            right = left.detach().clone().requires_grad_()
                            reference = torch.randn_like(left, requires_grad=True)
                            mask = torch.rand(batch, 17, device=device) < density
                            old = forward_kl_sum(left, reference, mask, chunk_size=chunk_size)
                            new = forward_kl_sum_recompute(right, reference, mask,
                                                           chunk_size=chunk_size)
                            (old * .137).backward()
                            (new * .137).backward()
                            torch.testing.assert_close(old, new, atol=2e-6, rtol=2e-6)
                            torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
                            self.assertIsNone(reference.grad)
                            self.assertEqual(right.grad[:, -1].abs().sum().item(), 0)
                            self.assertEqual(right.grad[:, :-1][~mask[:, 1:]].abs().sum().item(), 0)

    def test_parameter_chain_preserves_global_weighted_gradient(self):
        import torch
        from exposurelab.retention import forward_kl_sum
        from exposurelab.kl_recompute import forward_kl_sum_recompute
        torch.manual_seed(326)
        x = torch.randn(2, 7, 13)
        reference = torch.randn_like(x)
        mask = torch.rand(2, 7) > .3
        old_p = torch.tensor(1.2, requires_grad=True)
        new_p = torch.tensor(1.2, requires_grad=True)
        old = forward_kl_sum(x * old_p, reference, mask, chunk_size=4)
        new = forward_kl_sum_recompute(x * new_p, reference, mask, chunk_size=4)
        old.backward()
        new.backward()
        torch.testing.assert_close(old_p.grad, new_p.grad, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
