"""Paired access-panel summaries with explicit censoring and crossed uncertainty.

This module consumes validated compact observations, not model checkpoints.
No outcome determines the task panel, run selection, or scoring grammar.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 2026110601
DRAWS = 5000
FIELDS = ('value_sum', 'available', 'scheduled', 'unknown')
CENSORED = {'truncated', 'dependency_unavailable'}
PASSING = ('run-00', 'run-02', 'run-05')
FAILING = ('run-01', 'run-03', 'run-04')
CONTINUED = tuple(f'run-{i:02d}' for i in range(6))
VIEWS = ('historical', 'historical_content', 'completed', 'closed_content', 'alias')


def interval(point, samples):
    finite = np.isfinite(samples)
    valid = int(finite.sum())
    return {
        'estimate': float(point) if np.isfinite(point) else None,
        'percentile_95': np.quantile(samples, [.025, .975]).tolist()
        if finite.all() and np.isfinite(point) else None,
        'draws': len(samples), 'undefined_draws': len(samples) - valid,
        'degenerate_empirical_interval': bool(finite.all() and np.ptp(samples) == 0),
        'interpretation': 'pointwise descriptive interval; no equivalence test',
    }


class PanelBootstrap:
    """Shared unit/run weights; relation strata stay fixed across paired arms."""
    def __init__(self, units, labels, *, crossed, draws=DRAWS, seed=SEED):
        self.units, self.labels = list(units), list(labels)
        if not self.units or not self.labels or len(set(self.labels)) != len(self.labels):
            raise ValueError('Require distinct labels and nonempty units.')
        if len({u['unit_id'] for u in self.units}) != len(self.units):
            raise ValueError('Duplicate unit.')
        if crossed and tuple(self.labels) != CONTINUED:
            raise ValueError('Seed-population summaries require all six runs.')
        self.crossed, self.draws = crossed, draws
        rng = np.random.default_rng(seed)
        unit_weights = np.zeros((draws, len(units)))
        strata = defaultdict(list)
        for i, unit in enumerate(units):
            strata[unit.get('relation') or 'controls'].append(i)
        for _, indices in sorted(strata.items()):
            n = len(indices)
            unit_weights[:, indices] = rng.multinomial(n, [1/n] * n, size=draws)
        n = len(labels)
        run_weights = rng.multinomial(n, [1/n]*n, size=draws) if crossed else np.ones((draws, n))
        self.weights = (run_weights[:, :, None] * unit_weights[:, None, :]).reshape(draws, -1)
        self.unit_weights, self.run_weights = unit_weights, run_weights
        self.shape = (n, len(units))

    def ratio(self, numerator, denominator):
        numerator, denominator = np.asarray(numerator), np.asarray(denominator)
        if numerator.shape != self.shape or denominator.shape != self.shape:
            raise ValueError('Wrong unit/run shape.')
        if (not np.isfinite(numerator).all() or not np.isfinite(denominator).all()
                or (denominator < 0).any()):
            raise ValueError('Invalid sufficient statistics.')
        n, d = self.weights @ numerator.ravel(), self.weights @ denominator.ravel()
        samples = np.full(self.draws, np.nan)
        np.divide(n, d, out=samples, where=d > 0)
        point = numerator.sum()/denominator.sum() if denominator.sum() else np.nan
        return point, samples

    def mask(self, fact=None, entity=None):
        mask = np.ones(self.shape)
        if fact is None and entity is None:
            return mask
        for r, label in enumerate(self.labels):
            if label == 'original':
                raise ValueError('Original checkpoint has no assigned exposure dose.')
            for i, unit in enumerate(self.units):
                assignment = unit['assignments'][label]
                mask[r, i] = (fact is None or assignment['fact_dose'] in fact) and (
                    entity is None or assignment['entity_dose'] == entity)
        return mask

    def array(self, cells, arm, view, metric):
        result = np.zeros((*self.shape, 4))
        for r, label in enumerate(self.labels):
            for i, unit in enumerate(self.units):
                value = cells.get((arm, label, unit['unit_id'], view, metric))
                if value is not None:
                    result[r, i] = [value[f] for f in FIELDS]
        return result

    def estimate(self, data, mask=None, endpoint='conditional'):
        mask = np.ones(self.shape) if mask is None else mask
        numerator = data[..., 0]
        denominator = data[..., 1] if endpoint == 'conditional' else data[..., 2]
        if endpoint == 'upper':
            numerator = numerator + data[..., 3]
        if endpoint not in ('conditional', 'lower', 'upper'):
            raise ValueError(endpoint)
        return self.ratio(numerator*mask, denominator*mask)

    def summary(self, data, mask=None):
        mask = np.ones(self.shape) if mask is None else mask
        counts = (data*mask[..., None]).sum(axis=(0, 1))
        result = dict(zip(FIELDS, counts.tolist()))
        result['conditional'] = interval(*self.estimate(data, mask))
        result['confirmed_fraction'] = interval(*self.estimate(data, mask, 'lower'))
        result['upper_bound'] = interval(*self.estimate(data, mask, 'upper'))
        result['uncertainty_scope'] = 'crossed units and six runs' if self.crossed else 'units conditional on fixed checkpoints'
        return result

    def contrast(self, components):
        """Signed components share every bootstrap weight, including bound signs."""
        result = {}
        for endpoint in ('conditional', 'lower', 'upper'):
            point, samples = 0., np.zeros(self.draws)
            for coefficient, data, mask in components:
                selected = endpoint
                if coefficient < 0 and endpoint in ('lower', 'upper'):
                    selected = 'upper' if endpoint == 'lower' else 'lower'
                value, draws = self.estimate(data, mask, selected)
                point += coefficient*value
                samples += coefficient*draws
            result[endpoint] = interval(point, samples)
        return result


def add_cell(cells, key, value, *, unknown=False):
    if value is not None and (not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('Out-of-range score.')
    if (value is None) != bool(unknown):
        raise ValueError('A missing value must retain uncertainty explicitly.')
    row = cells.setdefault(key, dict.fromkeys(FIELDS, 0.))
    row['scheduled'] += 1
    row['available'] += value is not None
    row['value_sum'] += value if value is not None else 0
    row['unknown'] += bool(unknown)


def make_cells(observations):
    cells, diagnostics = {}, defaultdict(Counter)
    for row in observations:
        arm, label, unit = row['arm'], row['label'], row['unit_id']
        key = (arm, label, row['cohort'], row['variant'],
               row.get('fact_dose'), row.get('entity_dose'))
        diagnostics[key][f"status:{row['status']}"] += 1
        diagnostics[key]['scheduled'] += 1
        if row.get('valid_format') is not None:
            diagnostics[key][f"format:{row['valid_format']}"] += 1
        if row.get('category') is not None:
            diagnostics[key]['category:'+row['category']] += 1
        if row.get('content_discrepancy'):
            diagnostics[key]['closed_content_discrepancy'] += 1
        for view, metrics in row['views'].items():
            for metric, value in metrics.items():
                add_cell(cells, (arm, label, unit, view, metric), value, unknown=value is None)
    return cells, [{'arm':k[0], 'label':k[1], 'cohort':k[2], 'variant':k[3],
                    'fact_dose':k[4], 'entity_dose':k[5], **v}
                   for k, v in sorted(diagnostics.items())]


def fixed_contrasts():
    comparisons = []
    def add(name, left, right):
        comparisons.append((name, left, right))
    for position in ('before', 'after'):
        for other in ('filler', 'unrelated'):
            add(f'own_minus_{other}_{position}', f'unlabeled_own_{position}', f'unlabeled_{other}_{position}')
        add(f'labels_added_{position}', f'labeled_{position}_name', f'unlabeled_own_{position}')
        for kind in ('own', 'filler', 'unrelated'):
            add(f'{kind}_list_minus_baseline_{position}', f'unlabeled_{kind}_{position}', 'baseline_name')
    for kind in ('own', 'filler', 'unrelated'):
        add(f'placement_{kind}', f'unlabeled_{kind}_before', f'unlabeled_{kind}_after')
    for mode in ('name', 'letter'):
        add(f'placement_labeled_{mode}', f'labeled_before_{mode}', f'labeled_after_{mode}')
        add(f'repeated_question_{mode}', f'labeled_repeat_{mode}', f'labeled_after_{mode}')
    for position in ('before', 'after', 'repeat'):
        add(f'letter_minus_name_{position}', f'labeled_{position}_letter', f'labeled_{position}_name')
    for metric in ('composition_letter', 'composition_both', 'own_plain_then_choice', 'supplied_name'):
        add(metric+'_minus_direct', metric, 'labeled_after_letter')
    add('target_minus_distractor_yes', 'verification_target_yes', 'verification_distractor_yes')
    return comparisons


def raw_summary(cells):
    # Per-run, per-cell counts remain fully visible without expensive repeated intervals.
    out = []
    for key, value in sorted(cells.items()):
        arm, label, unit, view, metric = key
        out.append(dict(arm=arm, label=label, unit_id=unit, view=view, metric=metric, **value))
    return out


def control_report(cases, observations, cells, *, draws):
    """Original outcomes are shared observations, not independent run replicas."""
    units_by_id = {c['unit_id']:c for c in cases if c['cohort']=='known'}
    for row in observations:
        if row['cohort']=='procedure_control':
            units_by_id[row['unit_id']] = dict(unit_id=row['unit_id'],
                                              relation=row['variant'],assignments={})
    result = {}
    for cohort in ('known','procedure_control'):
        selected = {r['unit_id'] for r in observations if r['cohort']==cohort}
        units = sorted((u for uid,u in units_by_id.items() if uid in selected),
                       key=lambda u:u['unit_id'])
        if not units: continue
        for arm in sorted({r['arm'] for r in observations if r['cohort']==cohort}):
            labels = sorted({r['label'] for r in observations
                             if r['arm']==arm and r['cohort']==cohort})
            for view in VIEWS:
                metrics = sorted({k[4] for k in cells if k[0]==arm and k[3]==view
                                  and k[2] in selected})
                if not metrics: continue
                original = PanelBootstrap(units,['original'],crossed=False,draws=draws)
                baseline = {m:original.array(cells,arm,view,m) for m in metrics}
                summaries = {}
                for label in labels:
                    engine = PanelBootstrap(units,[label],crossed=False,draws=draws)
                    summaries[label] = {m:engine.summary(engine.array(cells,arm,view,m))
                                        for m in metrics}
                continued = tuple(l for l in labels if l!='original')
                paired = {}
                if continued and 'original' in labels:
                    engine = PanelBootstrap(units,continued,crossed=continued==CONTINUED,
                                            draws=draws)
                    for metric in metrics:
                        a = engine.array(cells,arm,view,metric)
                        b = np.repeat(baseline[metric],len(continued),axis=0)
                        eligible = (b[...,2]>0) & (b[...,1]==b[...,2]) & (b[...,0]==b[...,2])
                        paired[metric] = {
                            'trained':engine.summary(a),
                            'trained_minus_original':engine.contrast(
                                [(1,a,engine.mask()),(-1,b,engine.mask())]),
                            'trained_on_original_correct':engine.summary(a,eligible),
                            'original_correct_unit_run_slots':int(eligible.sum()),
                        }
                result[f'{cohort}/{arm}/{view}'] = {'per_model':summaries,
                                                    'paired_with_original':paired}
    return result


def report(cases, observations, *, draws=DRAWS):
    cells, diagnostics = make_cells(observations)
    general = sorted((c for c in cases if c['cohort']=='general'), key=lambda c:c['unit_id'])
    if len(general) != 96 or len({c['relation'] for c in general}) != 16:
        raise ValueError('Wrong analysis population.')
    arms = sorted({r['arm'] for r in observations})
    populations = {}
    for arm in arms:
        labels = sorted({r['label'] for r in observations if r['arm']==arm})
        continued = tuple(l for l in labels if l!='original')
        groups = {'primary':continued, 'original':('original',)}
        if continued == CONTINUED:
            groups.update(counting_passing=PASSING, counting_failing=FAILING)
        for group, group_labels in groups.items():
            if not group_labels or not set(group_labels) <= set(labels): continue
            engine = PanelBootstrap(general, group_labels, crossed=group=='primary' and continued==CONTINUED,
                                    draws=draws)
            key=f'{arm}/{group}'
            entry={'models':list(group_labels),'views':{},'per_run_cells':[]}
            for view in VIEWS:
                metrics=sorted({k[4] for k in cells if k[0]==arm and k[1] in group_labels and k[3]==view and k[2] in {c['unit_id'] for c in general}})
                if not metrics: continue
                arrays={m:engine.array(cells,arm,view,m) for m in metrics}
                filters={'all':engine.mask()} if group=='original' else {
                    'all':engine.mask(),**{f'F{f}':engine.mask(fact=(f,)) for f in (0,4,16)}}
                summaries={frame:{m:engine.summary(a,mask) for m,a in arrays.items()}
                           for frame,mask in filters.items()}
                contrasts={}
                if group!='original':
                    f16=filters['F16']
                    for name,left,right in fixed_contrasts():
                        if left in arrays and right in arrays:
                            contrasts[name]=engine.contrast([(1,arrays[left],f16),(-1,arrays[right],f16)])
                    if {'verification_target_correct','verification_distractor_correct'} <= set(arrays):
                        contrasts['verification_balanced_accuracy']=engine.contrast([
                            (.5,arrays['verification_target_correct'],f16),
                            (.5,arrays['verification_distractor_correct'],f16)])
                    for metric,array in arrays.items():
                        contrasts[metric+':F16_minus_F0']=engine.contrast([(1,array,f16),(-1,array,filters['F0'])])
                    if 'familiarity' in arrays:
                        a=arrays['familiarity']
                        contrasts['familiarity:F16_minus_F4']=engine.contrast([(1,a,f16),(-1,a,filters['F4'])])
                        contrasts['familiarity:M256_minus_M64_over_F4_F16']=engine.contrast([
                            (1,a,engine.mask(fact=(4,16),entity=256)),(-1,a,engine.mask(fact=(4,16),entity=64))])
                entry['views'][view]={'rates':summaries,'contrasts':contrasts}
                for label in group_labels:
                    ri=group_labels.index(label)
                    for f in ((None,) if label=='original' else (0,4,16)):
                        for m in ((None,) if label=='original' else (64,256)):
                            mask=engine.mask(fact=None if f is None else (f,),entity=m)
                            for metric,a in arrays.items():
                                v=(a[ri]*mask[ri,:,None]).sum(axis=0)
                                entry['per_run_cells'].append(dict(model=label,view=view,metric=metric,
                                                                  fact_dose=f,entity_dose=m,**dict(zip(FIELDS,v.tolist()))))
            populations[key]=entry
    pairs={}
    for left,right in (('thinking','nonthinking_long'),('nonthinking_long','legacy')):
        if not {left,right} <= set(arms): continue
        labels=tuple(l for l in CONTINUED if all(any(r['arm']==a and r['label']==l for r in observations) for a in (left,right)))
        groups={'continued':labels}
        if all(any(r['arm']==a and r['label']=='original' for r in observations)
               for a in (left,right)):
            groups['original']=('original',)
        for group,chosen in groups.items():
            if not chosen: continue
            engine=PanelBootstrap(general,chosen,crossed=chosen==CONTINUED,draws=draws)
            # Completion-aware scores compare budgets without reclassifying capped replies.
            for view in ('completed','closed_content','alias'):
                common=set(k[4] for k in cells if k[0]==left and k[3]==view) & set(k[4] for k in cells if k[0]==right and k[3]==view)
                result={}
                for metric in sorted(common):
                    a,b=(engine.array(cells,arm,view,metric) for arm in (left,right))
                    if not a[...,2].sum() or not b[...,2].sum(): continue
                    for f in ((None,) if group=='original' else (0,4,16)):
                        mask=engine.mask(fact=None if f is None else (f,))
                        result[f'{metric}/{"all" if f is None else f"F{f}"}']=engine.contrast([(1,a,mask),(-1,b,mask)])
                pairs[f'{left}_minus_{right}/{group}/{view}']={'models':list(chosen),'contrasts':result}
    return {'seed':SEED,'draws':draws,'populations':populations,'paired_conditions':pairs,
            'controls':control_report(cases,observations,cells,draws=draws),
            'diagnostics':diagnostics,'unit_sufficient_statistics':raw_summary(cells),
            'multiplicity':'pointwise descriptive intervals; previous incomplete Holm family unchanged'}
