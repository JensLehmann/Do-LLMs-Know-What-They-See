"""Validate complete Qwen access panels and produce portable compact observations."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from analysis.qwen_access_content import parse_name
from analysis.qwen_access_extension import LABELS, FALLBACK_LABELS, MODEL, REVISION, digest, load_legacy, sha
from analysis.qwen_access_runtime import extract_and_score, rendering, resolve_messages, select_tasks, sources
from analysis import qwen_access_statistics as statistics

NAMES = ('analysis/qwen_access_analysis.py', 'analysis/qwen_access_statistics.py',
         'analysis/qwen_access_content.py', 'analysis/qwen_access_extension.py',
         'analysis/qwen_access_runtime.py', 'exposurelab/qwen_packing.py')


def source_hashes():
    root=Path(__file__).resolve().parents[1]
    return {name:sha(root/name) for name in NAMES}


def write(path, value):
    path=Path(path)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify_long_qualification(results, binding):
    relative = binding.get('long_qualification_path', 'qualification-long-v1/complete.json')
    if relative not in ('qualification-long-v1/complete.json', 'qualification-long-v2/complete.json',
                        'qualification-long-v3/complete.json'):
        raise ValueError('Unrecognized long-qualification receipt path.')
    path = Path(results)/relative
    if binding['long_qualification_sha256'] != sha(path):
        raise ValueError('Long-cache qualification binding differs.')
    qualification = json.loads(path.read_text())
    if (qualification['status'] != 'passed' or qualification['source_files'] != sources()
            or qualification['checks'].get('long_output_cache_verified') is not True
            or qualification['kernel_policy_sha256'] != binding['kernel_policy']['sha256']
            or qualification['kernel_helper_sha256'] != binding['kernel_helper']['sha256']):
        raise ValueError('Long-cache qualification does not cover the measured runtime.')
    if relative == 'qualification-long-v3/complete.json':
        greedy = qualification.get('greedy_membership', {})
        failures = qualification.get('preserved_failed_properties', {})
        if (qualification.get('qualification_method') != 'mathematical_reference_and_exact_greedy_membership_v1'
                or greedy.get('tested_tokens') != 4096 or greedy.get('maximal_tokens') != 4096
                or greedy.get('teacher_forced_diagnostic') is not True
                or any(r['logit_margin'] != 0 for r in greedy.get('different_argmax_indices', []))
                or qualification.get('measured_generation_modified') is not False
                or not qualification.get('contract_sha256') or not qualification.get('evidence_sha256')
                or failures.get('bf16_cross_path_raw_logit_bound') is not False
                or failures.get('bf16_identical_history_raw_logit_bound') is not False
                or failures.get('unique_bitwise_free_transcript') is not False):
            raise ValueError('Generated-answer admission evidence or its numerical limitations differ.')


def freeze(inputs, output):
    if output.exists(): raise FileExistsError(output)
    files={name:sha(inputs/name) for name in ('manifest.json','cases.json','tasks.jsonl',
                                            'answer-grammar.json','olmo-diagnostic-source.py')}
    write(output,{'schema':1,'status':'implementation_frozen_before_scientific_response_access',
                  'created_utc':datetime.now(timezone.utc).isoformat(),'seed':statistics.SEED,
                  'draws':statistics.DRAWS,'source_files':source_hashes(),'inputs':files,
                  'models':LABELS,'fallback_models':FALLBACK_LABELS,
                  'strict_views':['historical','completed'],
                  'sensitivity_views':['historical_content','closed_content','alias'],
                  'scientific_protocol':'protocols/qwen-access/PROTOCOL.md',
                  'comparisons':statistics.fixed_contrasts()})


def modes(task, score, text, grammar, *, censored=False, sensitivity=False, aliases=False):
    """Return bounded scalar values; None means censored/missing, never wrong."""
    mode=task['score_mode']
    variant=task['variant']
    if mode=='familiarity':
        return {'familiarity':score.get('category_score')}
    correct=None if censored else float(score.get('correct') is True)
    if aliases and mode=='name' and not censored:
        correct=float(score.get('alias_correct') is True)
    if sensitivity and not censored and mode in ('name','code') and grammar is not None:
        parsed=parse_name(text or '',grammar,options=task['options'],options_shown=mode=='code' or variant.startswith('labeled_'))
        correct=float(parsed['correct'])
    values={variant:correct}
    if mode=='composition':
        values.update(composition_letter=None if censored else float(score.get('letter_correct') is True),
                      composition_both=correct,
                      composition_name=None if censored else float(score.get('name_correct') is True))
        if aliases and not censored:
            values['composition_name']=float(score.get('alias_name_correct') is True)
            values['composition_both']=float(bool(values['composition_name']) and bool(values['composition_letter']))
    if mode=='binary':
        category='target' if task['candidate']==task['target'] else 'distractor'
        yes=score.get('content_yes' if sensitivity else 'generated_yes')
        no=score.get('content_no' if sensitivity else 'generated_no')
        values={f'verification_{category}_yes':None if censored else float(yes is True),
                f'verification_{category}_no':None if censored else float(no is True)}
        values[f'verification_{category}_correct']=None if censored else float((yes if category=='target' else no) is True)
    if variant=='own_plain_then_choice':
        values['mapping_consistency']=score.get('mapping_consistency') if not censored else None
    return values


def compact(task, record, grammar):
    score=record['scoring']
    censored=score['status'] in statistics.CENSORED
    if score['status']=='execution_incomplete': raise ValueError('Unresolved execution failure.')
    views={
        'completed':modes(task,score,score.get('final_text'),grammar,censored=censored),
        'closed_content':modes(task,score,score.get('final_text'),grammar,censored=censored,sensitivity=True),
        'alias':modes(task,score,score.get('final_text'),grammar,censored=censored,aliases=True),
    }
    if task['arm']=='legacy':
        views['historical']=modes(task,record['legacy_score'],record['legacy_response'],grammar)
        views['historical_content']=modes(task,record['legacy_score'],record['legacy_response'],grammar,sensitivity=True)
    return {
        'task_id':task['task_id'],'unit_id':task['unit_id'],'arm':task['arm'],
        'label':record['label'],'cohort':task['cohort'],'relation':task['relation'],
        'fact_dose':task.get('assignments',{}).get(record['label'],{}).get('fact_dose'),
        'entity_dose':task.get('assignments',{}).get(record['label'],{}).get('entity_dose'),
        'variant':'familiarity' if task['score_mode']=='familiarity' else task['variant'],
        'prompt_variant':task['variant'],'status':score['status'],
        'valid_format':score.get('valid_format'),'category':score.get('category'),
        'content_discrepancy':views['completed']!=views['closed_content'],
        'generated_tokens':len(record['generated_token_ids']),
        'input_tokens':len(record['input_token_ids']), 'seconds':record['seconds'], 'views':views,
    }


def validate(args):
    plan=json.loads(args.plan.read_text())
    if plan['source_files']!=source_hashes(): raise ValueError('Analysis source differs from frozen implementation.')
    if any(sha(args.inputs/name)!=expected for name,expected in plan['inputs'].items()):
        raise ValueError('Analysis packet differs.')
    manifest=json.loads((args.inputs/'manifest.json').read_text())
    if any(sha(args.inputs/name)!=expected for name,expected in manifest['files'].items()):
        raise ValueError('Semantic packet differs.')
    all_tasks=[json.loads(line) for line in (args.inputs/'tasks.jsonl').read_text().splitlines()]
    grammar=json.loads((args.inputs/'answer-grammar.json').read_text())
    legacy=load_legacy(args.inputs/'olmo-diagnostic-source.py')
    inventory_path=args.results/'checkpoint-verification/checkpoints.json'
    inventory=json.loads(inventory_path.read_text())
    inventory_receipt=json.loads((args.results/'checkpoint-verification/complete.json').read_text())
    if inventory_receipt['status']!='complete' or inventory_receipt['checkpoints_sha256']!=sha(inventory_path):
        raise ValueError('Checkpoint verification receipt differs.')
    models=[('legacy',label,'full') for label in LABELS]
    if args.panels=='all':
        decision=json.loads((args.results/'reasoning-workload.json').read_text())
        labels=LABELS if decision['workload']=='full' else FALLBACK_LABELS
        scope='full' if decision['workload']=='full' else 'core'
        if decision['models']!=labels or decision['scope']!=scope or decision['uses_scientific_outcomes'] is not False:
            raise ValueError('Workload selection differs.')
        models += [(arm,label,scope) for arm in ('nonthinking_long','thinking') for label in labels]
    if args.output.exists(): raise FileExistsError('Preserve prior results; use a fresh output directory.')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True,trust_remote_code=False)
    close=tokenizer.encode('</think>',add_special_tokens=False)
    if len(close)!=1: raise ValueError('Reasoning delimiter differs.')
    rawconfig=json.loads((args.tokenizer/'generation_config.json').read_text())
    eos=rawconfig['eos_token_id']
    eos=set(eos if isinstance(eos,list) else [eos])
    observations, receipts=[],[]
    for arm,label,scope in models:
        binding_path=args.results/'bindings'/f'{arm}-{label}.json'
        binding=json.loads(binding_path.read_text())
        if binding['source_files']!=sources() or binding['packet_manifest_sha256']!=sha(args.inputs/'manifest.json'):
            raise ValueError('Measured generation source/packet differs.')
        if (binding['model']!=MODEL or binding['revision']!=REVISION
                or binding['checkpoints'][label]!=inventory[label]):
            raise ValueError('Verified model identity differs.')
        basic_hash=binding.get('qualification_sha256',binding.get('basic_qualification_sha256'))
        if basic_hash!=sha(args.results/'qualification-basic-v2/complete.json'):
            raise ValueError('Baseline qualification binding differs.')
        if arm!='legacy':
            verify_long_qualification(args.results, binding)
        checks=binding['checks']
        required={'checkpoint_inventory_verified','native_rendering_verified','final_parser_verified',
                  'fixed_kernel_policy_verified','original_nonthinking_overlap_verified'}
        if arm!='legacy': required.add('long_output_cache_verified')
        if not all(checks.get(k) is True for k in required): raise ValueError('Qualification incomplete.')
        coverage=[]
        for shard in range(8):
            folder=args.results/'results'/arm/label/f'shard-{shard:02d}'
            done=json.loads((folder/'complete.json').read_text())
            metadata=json.loads((folder/'metadata.json').read_text())
            if done['status']!='complete': raise ValueError('Incomplete shard.')
            if sha(folder/'metadata.json')!=done['metadata_sha256'] or sha(folder/'responses.jsonl')!=done['responses_sha256']:
                raise ValueError('Shard checksum differs.')
            tasks=select_tasks(all_tasks,arm,scope,shard,8)
            rows=[json.loads(line) for line in (folder/'responses.jsonl').read_text().splitlines()]
            identity={k:metadata[k] for k in ('label','arm','scope','shard','shards','source_files','binding_sha256','packet_sha256','task_ids_sha256')}
            expected=dict(label=label,arm=arm,scope=scope,shard=shard,shards=8,source_files=sources(),
                          binding_sha256=sha(binding_path),packet_sha256=sha(args.inputs/'manifest.json'),
                          task_ids_sha256=digest([t['task_id'] for t in tasks]))
            if identity!=expected or metadata['checkpoint_identity']!=binding['checkpoints'][label]:
                raise ValueError('Shard binding differs.')
            if (metadata['model']!=MODEL or metadata['revision']!=REVISION
                    or metadata['thinking']!=(arm=='thinking')
                    or metadata['final_scoring_only'] is not True
                    or metadata['prefix_probabilities_collected'] is not False):
                raise ValueError('Inference interface differs.')
            if len(rows)!=len(tasks) or done['tasks']!=len(tasks): raise ValueError('Incomplete task count.')
            seen={}
            for task,row in zip(tasks,rows,strict=True):
                if row['task_id']!=task['task_id'] or row['task_sha256']!=digest(task) or row['label']!=label or row['arm']!=arm:
                    raise ValueError('Wrong task/order/model.')
                dynamic,messages,missing=resolve_messages(task,seen,legacy)
                if row['messages']!=messages: raise ValueError('Dependent prompt differs.')
                tokens=row['generated_token_ids']
                if len(tokens)>task['max_new_tokens']: raise ValueError('Output exceeded fixed cap.')
                if row['raw_response']!=tokenizer.decode(tokens,skip_special_tokens=False):
                    raise ValueError('Raw tokens/text differ.')
                if missing:
                    if tokens or row['input_token_ids'] or row['rendered_prompt'] is not None:
                        raise ValueError('Censored dependency generated output.')
                    scoring=missing
                else:
                    rendered,ids=rendering(tokenizer,messages,task['thinking'])
                    if row['rendered_prompt']!=rendered or row['input_token_ids']!=ids:
                        raise ValueError('Native input rendering differs.')
                    scoring=extract_and_score(dynamic,tokens,tokenizer,eos,close[0],legacy)
                if row['scoring']!=scoring: raise ValueError('Final-response scoring differs.')
                if arm=='legacy':
                    response=tokenizer.decode(tokens,skip_special_tokens=True)
                    case={k:task[k] for k in ('target','cohort','aliases')}
                    if row['legacy_response']!=response or row['legacy_score']!=legacy.score(response,dynamic,case):
                        raise ValueError('Historical score differs.')
                observations.append(compact(dynamic,row,grammar.get(task['unit_id'])))
                coverage.append(task['task_id'])
                seen[task['task_id']]=row
            if done['statuses']!=dict(Counter(r['scoring']['status'] for r in rows)):
                raise ValueError('Status receipt differs.')
            receipts.append(dict(arm=arm,label=label,shard=shard,tasks=len(rows),
                                 responses_sha256=done['responses_sha256'],metadata_sha256=done['metadata_sha256']))
        wanted=[t['task_id'] for t in all_tasks if t['arm']==arm and (scope=='full' or t['core'])]
        if len(coverage)!=len(set(coverage)) or set(coverage)!=set(wanted): raise ValueError('Panel coverage differs.')
    args.output.mkdir(parents=True)
    compact_path=args.output/'observations.jsonl'
    compact_path.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in observations))
    write(args.output/'validation.json',{'status':'complete','plan_sha256':sha(args.plan),
                                       'panels':args.panels,'observations':len(observations),
                                       'observations_sha256':sha(compact_path),'shards':receipts,
                                       'source_files':source_hashes()})
    print(json.dumps({'status':'complete','observations':len(observations),'panels':args.panels}))


def analyze(args):
    plan=json.loads(args.plan.read_text())
    if plan['source_files']!=source_hashes(): raise ValueError('Analysis implementation changed.')
    receipt=json.loads((args.validated/'validation.json').read_text())
    path=args.validated/'observations.jsonl'
    if receipt['plan_sha256']!=sha(args.plan) or receipt['observations_sha256']!=sha(path):
        raise ValueError('Validated input changed.')
    if args.output.exists(): raise FileExistsError(args.output)
    cases=json.loads((args.inputs/'cases.json').read_text())
    if sha(args.inputs/'cases.json')!=plan['inputs']['cases.json']:
        raise ValueError('Analysis cases differ from the validated packet.')
    observations=[json.loads(line) for line in path.read_text().splitlines()]
    result=statistics.report(cases,observations)
    result['validation_sha256']=sha(args.validated/'validation.json')
    result['plan_sha256']=sha(args.plan)
    result['source_files']=source_hashes()
    write(args.output,result)
    print(json.dumps({'status':'complete','report_sha256':sha(args.output)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('freeze','validate','analyze'):
        p=sub.add_parser(name)
        p.add_argument('--inputs',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True)
        if name!='freeze': p.add_argument('--plan',type=Path,required=True)
        if name=='validate':
            p.add_argument('--results',type=Path,required=True)
            p.add_argument('--tokenizer',type=Path,required=True)
            p.add_argument('--panels',choices=('legacy','all'),required=True)
        if name=='analyze': p.add_argument('--validated',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='freeze': freeze(args.inputs,args.output)
    elif args.command=='validate': validate(args)
    else: analyze(args)


if __name__=='__main__': main()
