import unittest
import numpy as np
from analysis.qwen_access_statistics import CONTINUED, PanelBootstrap, add_cell, interval, report
from analysis.qwen_access_analysis import compact, modes


class AccessStatisticsTests(unittest.TestCase):
    def units(self):
        return [dict(unit_id=f'u{i}',relation=f'r{i//2}',assignments={
            label:dict(fact_dose=(0,4,16)[(i+j)%3],entity_dose=64 if (i+j)%2 else 256)
            for j,label in enumerate(CONTINUED)}) for i in range(4)]

    def engine(self, labels=('original',), crossed=False):
        return PanelBootstrap(self.units(),labels,crossed=crossed,draws=100,seed=123)

    def test_paired_identical_values_have_zero_difference(self):
        e=self.engine(CONTINUED,True)
        a=np.zeros((6,4,4)); a[...,2]=1; a[...,1]=1
        a[...,0]=np.arange(24).reshape(6,4)%2
        r=e.contrast([(1,a,e.mask()),(-1,a,e.mask())])['conditional']
        self.assertEqual(r['estimate'],0)
        self.assertEqual(r['percentile_95'],[0,0])
        self.assertTrue(r['degenerate_empirical_interval'])

    def test_strata_and_shared_run_weights(self):
        e=self.engine(CONTINUED,True)
        np.testing.assert_array_equal(e.unit_weights[:,:2].sum(axis=1),2)
        np.testing.assert_array_equal(e.unit_weights[:,2:].sum(axis=1),2)
        np.testing.assert_array_equal(e.run_weights.sum(axis=1),6)
        self.assertGreater(np.ptp(e.unit_weights[:,0]),0)
        self.assertGreater(np.ptp(e.run_weights[:,0]),0)

    def test_subset_does_not_resample_runs(self):
        e=self.engine(('run-00','run-02','run-05'))
        np.testing.assert_array_equal(e.run_weights,1)
        with self.assertRaises(ValueError): self.engine(('run-00','run-02','run-05'),True)
        with self.assertRaises(ValueError): self.engine().mask(fact=(16,))

    def test_ratio_uses_prompt_denominator(self):
        p,_=self.engine().ratio(np.array([[1.,0,0,0]]),np.array([[1.,9,0,0]]))
        self.assertAlmostEqual(p,.1)

    def test_censoring_changes_bounds_not_completed_accuracy(self):
        a=np.array([[[1,1,1,0],[0,0,1,1],[0,1,1,0],[0,0,0,0]]],float)
        r=self.engine().summary(a)
        self.assertEqual(r['conditional']['estimate'],.5)
        self.assertEqual(r['confirmed_fraction']['estimate'],1/3)
        self.assertEqual(r['upper_bound']['estimate'],2/3)
        self.assertEqual(r['unknown'],1)

    def test_signed_bounds_reverse_negative_component(self):
        e=self.engine();a=np.zeros((1,4,4));a[...,2]=1;a[...,3]=1
        b=np.zeros_like(a);b[...,2]=b[...,1]=1;b[...,0]=.25
        r=e.contrast([(1,a,e.mask()),(-1,b,e.mask())])
        self.assertEqual(r['lower']['estimate'],-.25)
        self.assertEqual(r['upper']['estimate'],.75)
        self.assertIsNone(r['conditional']['estimate'])

    def test_undefined_draws_are_not_dropped(self):
        r=interval(.5,np.array([.1,np.nan,.9]))
        self.assertEqual(r['undefined_draws'],1)
        self.assertIsNone(r['percentile_95'])

    def test_missing_familiarity_is_bounded(self):
        c={}
        for v in (0,.25,.5,.75,1,None):add_cell(c,'k',v,unknown=v is None)
        self.assertEqual(c['k'],dict(value_sum=2.5,available=5.,scheduled=6.,unknown=1.))
        with self.assertRaises(ValueError):add_cell(c,'bad',None,unknown=False)
        with self.assertRaises(ValueError):add_cell(c,'bad',2)

    def test_all_no_verification_has_zero_discrimination(self):
        t=dict(score_mode='binary',variant='verify_A',candidate='X',target='X')
        s=dict(generated_yes=False,generated_no=True,correct=False)
        a=modes(t,s,'No',None);b=modes({**t,'candidate':'Y'},{**s,'correct':True},'No',None)
        self.assertEqual(a['verification_target_yes']-b['verification_distractor_yes'],0)
        self.assertEqual(a['verification_target_correct'],0)
        self.assertEqual(b['verification_distractor_correct'],1)

    def test_historical_cap_is_separate_from_censoring(self):
        t=dict(score_mode='name',variant='baseline_plain',arm='legacy',task_id='legacy:u:p',
               unit_id='u',cohort='general',relation='r',options={'A':'X','B':'Y'})
        r=dict(scoring=dict(status='truncated',final_text=None,correct=None),
               legacy_score=dict(correct=True,alias_correct=True),legacy_response='X',
               label='run-00',generated_token_ids=[1],input_token_ids=[2],seconds=1)
        g=dict(candidates=['X','Y'],target='X',aliases={},sentences={})
        o=compact(t,r,g)
        self.assertIsNone(o['views']['completed']['baseline_plain'])
        self.assertEqual(o['views']['historical']['baseline_plain'],1)
        self.assertEqual(o['views']['historical_content']['baseline_plain'],1)

    def test_only_final_text_enters_content_score(self):
        t=dict(score_mode='name',variant='baseline_plain',options={'A':'X','B':'Y'})
        g=dict(candidates=['X','Y'],target='X',aliases={},sentences={})
        self.assertEqual(modes(t,dict(correct=False),'Y',g,sensitivity=True)['baseline_plain'],0)
        self.assertEqual(modes(t,dict(correct=False),None,g,sensitivity=True)['baseline_plain'],0)

    def test_alias_and_content_preserve_primary_score(self):
        t=dict(score_mode='name',variant='baseline_plain',options={'A':'William Shakespeare','B':'Jane Austen'})
        s=dict(correct=False,alias_correct=True)
        g=dict(candidates=list(t['options'].values()),target='William Shakespeare',
               aliases={'William Shakespeare':['Shakespeare']},sentences={})
        self.assertEqual(modes(t,s,'Shakespeare',g)['baseline_plain'],0)
        self.assertEqual(modes(t,s,'Shakespeare',g,aliases=True)['baseline_plain'],1)
        self.assertEqual(modes(t,s,'Shakespeare',g,sensitivity=True)['baseline_plain'],1)

    def test_complete_synthetic_report_recovers_known_effects_and_controls(self):
        cells=((64,0),(64,4),(64,16),(256,0),(256,4),(256,16))
        rotations=(1,2,5,0,4,3)
        cases=[]
        for relation in range(16):
            for base in range(6):
                assignments={label:dict(entity_dose=cells[(base+rotation)%6][0],
                                        fact_dose=cells[(base+rotation)%6][1])
                             for label,rotation in zip(CONTINUED,rotations)}
                cases.append(dict(unit_id=f'u{relation}-{base}',cohort='general',
                                  relation=f'r{relation}',assignments=assignments))
        cases += [dict(unit_id=f'known{i}',cohort='known',relation='known',assignments={})
                  for i in range(4)]
        observations=[]
        for arm in ('legacy','nonthinking_long','thinking'):
            for label in ('original',*CONTINUED):
                for case in cases:
                    assignment=case['assignments'].get(label,{})
                    for variant in ('baseline_plain','labeled_after_letter'):
                        learned=assignment.get('fact_dose',0)>0
                        value=float(case['cohort']=='known' or
                                    (learned and (variant=='baseline_plain' or arm=='thinking')))
                        views={view:{variant:value} for view in
                               (('completed','closed_content','alias','historical','historical_content')
                                if arm=='legacy' else ('completed','closed_content','alias'))}
                        observations.append(dict(arm=arm,label=label,unit_id=case['unit_id'],
                                                 cohort=case['cohort'],relation=case['relation'],
                                                 variant=variant,status='completed',views=views,
                                                 fact_dose=assignment.get('fact_dose'),
                                                 entity_dose=assignment.get('entity_dose')))
        result=report(cases,observations,draws=20)
        primary=result['populations']['legacy/primary']['views']['completed']
        self.assertEqual(primary['rates']['F16']['baseline_plain']['conditional']['estimate'],1)
        self.assertEqual(primary['contrasts']['baseline_plain:F16_minus_F0']['conditional']['estimate'],1)
        paired=result['paired_conditions']['thinking_minus_nonthinking_long/continued/completed']
        self.assertEqual(paired['contrasts']['labeled_after_letter/F16']['conditional']['estimate'],1)
        control=result['controls']['known/legacy/completed']['paired_with_original']['baseline_plain']
        self.assertEqual(control['trained_minus_original']['conditional']['estimate'],0)
        self.assertEqual(control['trained_on_original_correct']['conditional']['estimate'],1)


if __name__=='__main__':unittest.main()
