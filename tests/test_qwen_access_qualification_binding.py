import json
from pathlib import Path
import tempfile
import unittest

from analysis.qwen_access_analysis import verify_long_qualification
from analysis.qwen_access_extension import sha
from analysis.qwen_access_runtime import sources


class QualificationBindingTests(unittest.TestCase):
    def fixture(self, root, version):
        path = Path(root)/f'qualification-long-{version}/complete.json'
        path.parent.mkdir()
        value = dict(status='passed', source_files=sources(),
                     checks={'long_output_cache_verified': True},
                     kernel_policy_sha256='fixed-policy', kernel_helper_sha256='fixed-helper')
        path.write_text(json.dumps(value))
        binding = dict(long_qualification_sha256=sha(path),
                       kernel_policy={'sha256': 'fixed-policy'},
                       kernel_helper={'sha256': 'fixed-helper'})
        if version != 'v1':
            binding['long_qualification_path'] = f'qualification-long-{version}/complete.json'
        return path, value, binding

    def test_original_and_extended_receipts_are_bound_explicitly(self):
        for version in ('v1', 'v2'):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as root:
                _, _, binding = self.fixture(root, version)
                verify_long_qualification(root, binding)

    def test_failure_is_not_qualification_even_with_a_matching_hash(self):
        with tempfile.TemporaryDirectory() as root:
            path, value, binding = self.fixture(root, 'v2')
            value['status'] = 'failed'
            path.write_text(json.dumps(value))
            binding['long_qualification_sha256'] = sha(path)
            with self.assertRaises(ValueError):
                verify_long_qualification(root, binding)

    def test_other_kernel_policy_cannot_reuse_a_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, binding = self.fixture(root, 'v2')
            binding['kernel_policy']['sha256'] = 'different-policy'
            with self.assertRaises(ValueError):
                verify_long_qualification(root, binding)

    def test_changed_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path, value, binding = self.fixture(root, 'v2')
            value['extra'] = 'changed'
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                verify_long_qualification(root, binding)

    def test_unlisted_or_traversing_receipt_paths_are_rejected(self):
        for path in ('../complete.json', '/tmp/complete.json', 'unreviewed/complete.json'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_long_qualification('/tmp', {'long_qualification_path': path})

    def test_generated_answer_admission_preserves_failed_numerical_properties(self):
        with tempfile.TemporaryDirectory() as root:
            path, value, binding = self.fixture(root, 'v3')
            value.update(
                qualification_method='mathematical_reference_and_exact_greedy_membership_v1',
                greedy_membership=dict(tested_tokens=4096, maximal_tokens=4096,
                                       teacher_forced_diagnostic=True,
                                       different_argmax_indices=[dict(step=389, logit_margin=0)]),
                measured_generation_modified=False, contract_sha256='contract',
                evidence_sha256={'reference.json': 'evidence'},
                preserved_failed_properties=dict(bf16_cross_path_raw_logit_bound=False,
                                                bf16_identical_history_raw_logit_bound=False,
                                                unique_bitwise_free_transcript=False))
            def check():
                path.write_text(json.dumps(value))
                binding['long_qualification_sha256'] = sha(path)
                verify_long_qualification(root, binding)
            check()
            value['greedy_membership']['different_argmax_indices'][0]['logit_margin'] = .01
            with self.assertRaises(ValueError):
                check()
            value['greedy_membership']['different_argmax_indices'][0]['logit_margin'] = 0
            value['preserved_failed_properties']['bf16_cross_path_raw_logit_bound'] = True
            with self.assertRaises(ValueError):
                check()


if __name__ == '__main__':
    unittest.main()
