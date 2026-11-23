"""CPU contracts for fixed-inference provenance; no measured responses read."""
from pathlib import Path
from copy import deepcopy
import tempfile
import unittest
from analysis import qwen_fixed_inference as f

ROOT=Path(__file__).resolve().parents[2]
INDEX=ROOT/'.private/qwen-replay-20261103-v1/analysis-binding-v5/index.json'


def fixture(folder):
    bound,policy,_=f.load_runtime(f.read(INDEX)['fixed_native_measurement'])
    binding=bound['overlays']['main']['binding']
    protocol=f.read(Path(f.read(INDEX)['fixed_native_measurement']['main_inputs'])/'protocol.json')
    meta={'source_files':protocol['source_files'],'model_label':'original','shard':0,'shards':1}
    f.write_new(folder/'metadata.json',meta)
    (folder/'predictions.jsonl').write_text('{"fixture":"no measured response"}\n')
    native={'status':'complete','panel':'measured','tasks':5,
            'metadata_sha256':f.sha(folder/'metadata.json'),'predictions_sha256':f.sha(folder/'predictions.jsonl')}
    f.write_new(folder/'complete.json',native)
    hardware={'device':policy['device'],'runtime':policy['runtime'],'device_argument':'cuda:0',
              'threads':1,'matmul_allow_tf32':False,'allow_bf16_reduced_precision_reduction':True}
    start={'schema':1,'status':'started_fixed_native_kernel_measurement','wrapper_sha256':f.WRAPPER_SHA,
           'helper_sha256':f.HELPER_SHA,'policy_sha256':f.KERNEL_POLICY_SHA,'qualification_sha256':f.QUALIFICATION_SHA,
           'native_sources':meta['source_files'],'input_manifest_sha256':f.MAIN_MANIFEST_SHA,'overlay_binding':binding,
           'model_label':'original','panel':'measured','shard':0,'shards':1,'expected_tasks':5,
           'cross_node_overlap_pending':binding['cross_node_overlap_pending'],'hardware_runtime':hardware}
    f.write_new(folder/'native-kernel-policy-start.json',start)
    guard={'schema':1,'unseen_keys_allowed':False,'online_autotuning_allowed':False,
           'policy_content_sha256':f.digest(policy),'calls':[{'kernel_id':k['identity']['kernel_id'],'key':e['key'],'count':1}
              for k in policy['kernels'] for e in k['entries']]}
    side={**start,'status':'complete_fixed_native_kernel_measurement','start_sidecar_sha256':f.sha(folder/'native-kernel-policy-start.json'),
          'guard_context_restored':True,'guard_receipt':guard,'metadata_sha256':native['metadata_sha256'],
          'predictions_sha256':native['predictions_sha256'],'native_completion_sha256':f.sha(folder/'complete.json')}
    f.write_new(folder/'native-kernel-policy-complete.json',side)
    return meta,binding,policy,side


class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)
        self.meta,self.binding,self.policy,self.side=fixture(self.path)
    def tearDown(self):self.tmp.cleanup()
    def checked(self):
        return f.validate_sidecar(self.path,self.meta,packet_sha=f.MAIN_MANIFEST_SHA,
            binding=self.binding,policy=self.policy,expected_tasks=5)
    def rewrite(self):
        (self.path/'native-kernel-policy-complete.json').write_text(__import__('json').dumps(self.side))
    def test_complete_synthetic_sidecar(self):self.assertEqual(self.checked()['shard'],0)
    def test_missing_sidecar(self):
        (self.path/'native-kernel-policy-complete.json').unlink()
        with self.assertRaises(ValueError):self.checked()
    def test_failed_attempt_cannot_be_accepted(self):
        (self.path/'native-kernel-policy-failed.json').write_text('{}')
        with self.assertRaises(ValueError):self.checked()
    def test_every_technical_identity_is_required(self):
        for field in ('wrapper_sha256','helper_sha256','policy_sha256','qualification_sha256'):
            old=self.side[field];self.side[field]='0'*64;self.rewrite()
            with self.subTest(field=field),self.assertRaises(ValueError):self.checked()
            self.side[field]=old
    def test_no_fallback_and_restoration_required(self):
        self.side['guard_receipt']['online_autotuning_allowed']=True;self.rewrite()
        with self.assertRaises(ValueError):self.checked()
        self.side['guard_receipt']['online_autotuning_allowed']=False
        self.side['guard_context_restored']=False;self.rewrite()
        with self.assertRaises(ValueError):self.checked()
    def test_missing_duplicate_or_unknown_key(self):
        original=deepcopy(self.side['guard_receipt']['calls'])
        for calls in (original[:-1],original+[original[0]],[{**x,'key':['wrong']} for x in original]):
            self.side['guard_receipt']['calls']=calls;self.rewrite()
            with self.assertRaises(ValueError):self.checked()
    def test_bool_or_zero_counts_rejected(self):
        for count in (True,0,-1):
            self.side['guard_receipt']['calls'][0]['count']=count;self.rewrite()
            with self.assertRaises(ValueError):self.checked()
    def test_changed_native_outputs_rejected(self):
        (self.path/'predictions.jsonl').write_text('changed')
        with self.assertRaises(ValueError):self.checked()
    def test_hardware_mismatch(self):
        self.side['hardware_runtime']['threads']=2;self.rewrite()
        with self.assertRaises(ValueError):self.checked()
    def test_old_unfixed_overlap_rejected(self):
        path=self.path/'proof.json';f.write_new(path,{'schema':1,'status':'passed','shared_controls':912})
        with self.assertRaisesRegex(ValueError,'new proof'):f.validate_original_overlap(path)
    def test_overlap_wrong_hash_rejected(self):
        path=self.path/'proof.json';f.write_new(path,{'schema':1})
        with self.assertRaisesRegex(ValueError,'hash'):f.validate_original_overlap(path,'0'*64)
    def test_fixed_bindings_and_semantic_preservation(self):
        bound,_,_=f.load_runtime(f.read(INDEX)['fixed_native_measurement'])
        self.assertEqual(bound['overlays']['main']['manifest_sha256'],f.MAIN_MANIFEST_SHA)
        self.assertEqual(bound['overlays']['pilot']['manifest_sha256'],f.PILOT_MANIFEST_SHA)
        self.assertTrue(bound['cross_node_overlap_required'])

if __name__=='__main__':unittest.main()
