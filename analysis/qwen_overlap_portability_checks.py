"""Synthetic 912-control proof relocation tests; no measured outputs accessed."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import ast
import json
import shutil
import tempfile
import unittest
from analysis import qwen_fixed_inference as f

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / '.private/qwen-replay-20261103-v1/native-kernel-policy-v2/policy-validation-v1.json'


def fixture(source):
    """Synthetic outputs, real admission-key schema; runtime identity has its own tests."""
    source.mkdir()
    runtime = source / 'runtime'; runtime.mkdir()
    for name in ('wrapper.py', 'helper.py'):
        (runtime / name).write_text('# Synthetic portability fixture, never executed.\n')
    shutil.copyfile(POLICY, runtime / 'policy.json')
    qualification = runtime / 'qualification'; qualification.mkdir()
    f.write_new(qualification / 'qualification.json', {'fixture': 'not a GPU qualification'})
    (source / 'controller.py').write_text('# Synthetic controller source, never executed.\n')
    tasks = [{'task_id': f'{kind}:{i}', 'task': kind, 'prompt': f'Synthetic {kind} {i}'}
             for kind, count in f.OVERLAP_COUNTS.items() for i in range(count)]
    policy = f.read(POLICY)
    fixed = {'measurement_wrapper': str(runtime / 'wrapper.py'), 'kernel_helper': str(runtime / 'helper.py'),
             'kernel_policy': str(runtime / 'policy.json'), 'qualification': str(qualification / 'qualification.json')}
    manifests = {}
    for phase, slot in (('pilot', 'a'), ('main', 'b')):
        inputs = source / ('inputs-' + phase); inputs.mkdir()
        f.write_new(inputs / 'protocol.json', {'source_files': {'synthetic_native': 'unchanged'}})
        (inputs / 'tasks.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in tasks))
        f.write_new(inputs / 'manifest.json', {'files': {'tasks.jsonl': f.sha(inputs / 'tasks.jsonl')}})
        fixed[phase + '_inputs'] = str(inputs)
        manifests[phase] = f.sha(inputs / 'manifest.json')
        root = source / ('original-' + phase); root.mkdir()
        shard = root / 'shard-00'; shard.mkdir()
        meta = {'study_phase': phase, 'model_label': 'original', 'manifest_sha256': manifests[phase],
                'tasks_sha256': f.sha(inputs / 'tasks.jsonl'), 'source_files': {'synthetic_native': 'unchanged'},
                'panel': 'measured', 'shard': 0, 'shards': 1,
                'model_identity': {'model': f.MODEL_ID, 'revision': f.REVISION},
                'task_ids_sha256': f.digest([t['task_id'] for t in tasks])}
        f.write_new(shard / 'metadata.json', meta)
        rows = []
        for task in tasks:
            row = {key: None for key in f.COMPARE_FIELDS}
            row.update(task_id=task['task_id'], response='synthetic', input_token_ids=[1, 2],
                       generated_token_ids=[3], scoring={'synthetic': True})
            rows.append(row)
        (shard / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        complete = {'status': 'complete', 'panel': 'measured', 'tasks': 912,
                    'metadata_sha256': f.sha(shard / 'metadata.json'),
                    'predictions_sha256': f.sha(shard / 'predictions.jsonl')}
        f.write_new(shard / 'complete.json', complete)
        binding = {'cross_node_overlap_pending': True}
        hardware = {'device': policy['device'], 'runtime': policy['runtime'], 'device_argument': 'cuda:0',
                    'threads': 1, 'matmul_allow_tf32': False, 'allow_bf16_reduced_precision_reduction': True}
        start = {'schema': 1, 'status': 'started_fixed_native_kernel_measurement', 'wrapper_sha256': f.WRAPPER_SHA,
                 'helper_sha256': f.HELPER_SHA, 'policy_sha256': f.KERNEL_POLICY_SHA,
                 'qualification_sha256': f.QUALIFICATION_SHA, 'native_sources': meta['source_files'],
                 'input_manifest_sha256': manifests[phase], 'overlay_binding': binding, 'model_label': 'original',
                 'panel': 'measured', 'shard': 0, 'shards': 1, 'expected_tasks': 912,
                 'cross_node_overlap_pending': True, 'hardware_runtime': hardware}
        f.write_new(shard / 'native-kernel-policy-start.json', start)
        guard = {'schema': 1, 'unseen_keys_allowed': False, 'online_autotuning_allowed': False,
                 'policy_content_sha256': f.digest(policy), 'calls': [
                     {'kernel_id': k['identity']['kernel_id'], 'key': e['key'], 'count': 1}
                     for k in policy['kernels'] for e in k['entries']]}
        sidecar = {**start, 'status': 'complete_fixed_native_kernel_measurement',
                   'start_sidecar_sha256': f.sha(shard / 'native-kernel-policy-start.json'),
                   'guard_context_restored': True, 'guard_receipt': guard,
                   'metadata_sha256': complete['metadata_sha256'], 'predictions_sha256': complete['predictions_sha256'],
                   'native_completion_sha256': f.sha(shard / 'complete.json')}
        f.write_new(shard / 'native-kernel-policy-complete.json', sidecar)
        f.write_new(root / 'controller.json', {'status': 'complete_fixed_native_measurement',
            'phase': phase + '-original', 'slot': slot, 'model_label': 'original',
            'controller_sha256': f.sha(source / 'controller.py'), 'packet_manifest_sha256': manifests[phase],
            'wrapper_sha256': f.WRAPPER_SHA, 'qualification_sha256': f.QUALIFICATION_SHA,
            'receipts': [{'shard': 0, 'native_completion_sha256': f.sha(shard / 'complete.json'),
                          'kernel_policy_completion_sha256': f.sha(shard / 'native-kernel-policy-complete.json')}]})
    index = {'fixed_runtime': fixed, 'controller_source': str(source / 'controller.py'),
             'pilot_original': str(source / 'original-pilot'), 'main_original': str(source / 'original-main')}
    def synthetic_runtime(current):
        # Only model/runtime admission is stubbed. The actual manifest, sidecar,
        # all 912 control comparisons, bundle hashes and relocation checks run.
        return ({'overlays': {phase: {'manifest_sha256': f.sha(Path(current[phase + '_inputs']) / 'manifest.json'),
                                      'binding': {'cross_node_overlap_pending': True}}
                             for phase in ('pilot', 'main')}}, f.read(current['kernel_policy']), {})
    return index, manifests, synthetic_runtime


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.index, manifests, runtime = fixture(self.root / 'source')
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(f, 'MAIN_MANIFEST_SHA', manifests['main']))
        self.stack.enter_context(patch.object(f, 'PILOT_MANIFEST_SHA', manifests['pilot']))
        self.stack.enter_context(patch.object(f, 'load_runtime', side_effect=runtime))
        self.proof = f.build_overlap_bundle(self.index, self.root / 'bundle')
        self.proof_hash = f.sha(self.proof)
    def tearDown(self):
        self.stack.close(); self.temp.cleanup()
    def test_exact_proof_bytes_survive_relocation_without_source(self):
        expected = self.proof.read_bytes()
        copied = self.root / 'moved' / 'different-root'; copied.parent.mkdir()
        shutil.copytree(self.proof.parent, copied)
        shutil.rmtree(self.root / 'source'); shutil.rmtree(self.proof.parent)
        checked = f.validate_original_overlap(copied / 'proof.json', self.proof_hash)
        self.assertEqual(checked['shared_controls'], 912)
        self.assertEqual((copied / 'proof.json').read_bytes(), expected)
        self.assertEqual(f.sha(copied / 'proof.json'), self.proof_hash)
        proof = f.read(copied / 'proof.json')
        self.assertTrue(all(not Path(e['path']).is_absolute() and '..' not in Path(e['path']).parts
                            for e in proof['evidence_files']))
    def test_corrupted_payload_rejected(self):
        target = self.proof.parent / 'originals/main/shard-00/predictions.jsonl'
        target.write_text(target.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'changed'): f.validate_original_overlap(self.proof, self.proof_hash)
    def test_missing_payload_has_no_original_path_fallback(self):
        (self.proof.parent / 'runtime/fixed_native_measurement.py').unlink()
        self.assertTrue(Path(self.index['fixed_runtime']['measurement_wrapper']).is_file())
        with self.assertRaises(ValueError): f.validate_original_overlap(self.proof, self.proof_hash)
    def test_absolute_traversal_windows_and_noncanonical_paths_rejected(self):
        for value in ('/tmp/elsewhere', '../outside', 'a/../../outside', 'C:/outside', 'a\\outside', './a', 'a//b'):
            with self.subTest(value=value), self.assertRaises(ValueError): f.relative_path(self.proof.parent, value)
    def test_symlink_escape_rejected_even_with_identical_bytes(self):
        target = self.proof.parent / 'runtime/fixed_native_measurement.py'
        outside = self.root / 'identical.py'; outside.write_bytes(target.read_bytes())
        target.unlink(); target.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'symlink'): f.validate_original_overlap(self.proof, self.proof_hash)
    def test_absolute_index_rejected(self):
        index = f.read(self.proof.parent / 'input-index.json')
        index['pilot_original'] = str(self.root / 'source/original-pilot')
        with self.assertRaises(ValueError): f.resolve_bundle_index(index, self.proof.parent)
    def test_absolute_evidence_rejected(self):
        proof = f.read(self.proof)
        proof['evidence_files'][0]['path'] = str(self.proof.parent / 'controller-source.py')
        self.proof.write_text(json.dumps(proof))
        with self.assertRaises(ValueError): f.validate_original_overlap(self.proof, f.sha(self.proof))
    def test_comparison_fields_and_actual_hash_loop_unchanged_from_v4(self):
        old = ast.parse((ROOT / 'artifacts/qwen-replay-20261103-v1/qwen-analysis-source-v4/qwen_fixed_inference.py').read_text())
        new = ast.parse(Path(f.__file__).read_text())
        def control_comparison(tree):
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prove_original_overlap')
            start = next(i for i,n in enumerate(fn.body) if isinstance(n, ast.Assign)
                         and any(isinstance(t,ast.Name) and t.id == 'row_hashes' for t in n.targets))
            return [ast.dump(n, include_attributes=False) for n in fn.body[start:] if not isinstance(n,ast.Return)]
        self.assertEqual(control_comparison(old), control_comparison(new))
        for name in ('COMPARE_FIELDS', 'OVERLAP_COUNTS', 'MODEL_ID', 'REVISION'):
            node = next(n.value for n in old.body if isinstance(n, ast.Assign)
                        and any(isinstance(t,ast.Name) and t.id == name for t in n.targets))
            self.assertEqual(ast.literal_eval(node), getattr(f,name))

if __name__ == '__main__': unittest.main()
