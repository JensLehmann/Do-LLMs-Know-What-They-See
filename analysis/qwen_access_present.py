"""Render a concise view of a validated access-analysis report; no new estimates."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value(number, *, percent=False):
    if number is None:return 'unavailable'
    return f'{100*number:.1f}%' if percent else f'{number:.4f}'


def rate(row, *, percent=True):
    if row is None:return 'not in this panel'
    point=value(row['conditional']['estimate'],percent=percent)
    interval=row['conditional']['percentile_95']
    ci='' if interval is None else ' ['+', '.join(value(x,percent=percent) for x in interval)+']'
    missing=int(row['unknown'])
    suffix=f'; {missing}/{int(row["scheduled"])} missing or censored' if missing else ''
    return point+ci+suffix


def render(report, validation):
    continued=[f'run-{i:02d}' for i in range(6)]
    if report['populations']['legacy/primary']['models']!=continued:
        raise ValueError('A main access summary requires all six continuations.')
    lines=['# Qwen access and reasoning results','',
           'All six main continuations and the original checkpoint are included in the access diagnostic. '
           'Numbers in brackets are pointwise 95% bootstrap intervals; the full report identifies their scope.','',
           '## Access at sixteen fact presentations','',
           '| Condition | Plain answer | Direct multiple choice | Answer first, then choose | Supplied-answer mapping |',
           '|---|---:|---:|---:|---:|']
    available=[]
    for arm,title in (('legacy','Original task limits, thinking off'),
                      ('nonthinking_long','4,096 tokens, thinking off'),
                      ('thinking','4,096 tokens, thinking on')):
        key=arm+'/primary'
        if key not in report['populations']:continue
        population=report['populations'][key]
        view='historical' if arm=='legacy' else 'completed'
        rates=population['views'][view]['rates']['F16']
        n=len(population['models'])
        label=f'{title} ({n} continuations)'
        available.append((arm,population,view))
        metrics=('baseline_plain','labeled_after_letter','own_plain_then_choice','supplied_name')
        lines.append('| '+label+' | '+' | '.join(rate(rates.get(m)) for m in metrics)+' |')
    lines += ['', 'The original task-limit row retains the historical parser and short capped replies. '
              'The two 4,096-token rows score completed final answers; reasoning traces are excluded. '
              'Missing or censored outputs are retained in the full-report bounds. A three-continuation '
              'reasoning panel, if present, uses the predefined runs 0, 2 and 5 and conditional unit intervals.',
              '', '## Fact-dose comparisons','',
              '| Condition | Plain answer: F0 | Plain answer: F4 | Plain answer: F16 | Familiarity: F0 | Familiarity: F4 | Familiarity: F16 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm,population,view in available:
        frames=population['views'][view]['rates']
        answer=[rate(frames[f'F{f}'].get('baseline_plain')) for f in (0,4,16)]
        familiarity=[rate(frames[f'F{f}'].get('familiarity'),percent=False) for f in (0,4,16)]
        lines.append('| '+arm+' | '+' | '.join(answer+familiarity)+' |')
    lines += ['', 'Familiarity is the generated category mapped to the fixed 0–1 scale. '
              'It is not a probability taken before reasoning. F0 includes exposure to the names and '
              'their co-occurrence, with zero explicit relation statements.', '',
              '## Verification at sixteen fact presentations','',
              '| Condition | Target Yes (normalized) | Distractor Yes (normalized) | Exact-format labels / prompts | Normalized labels / prompts |',
              '|---|---:|---:|---:|---:|']
    for arm,population,view in available:
        strict=population['views'][view]['rates']['F16']
        semantic_view='historical_content' if arm=='legacy' else 'closed_content'
        rates=population['views'][semantic_view]['rates']['F16']
        keys=[f'verification_{kind}_{answer}' for kind in ('target','distractor') for answer in ('yes','no')]
        strict_valid=sum(strict[k]['value_sum'] for k in keys)
        semantic_valid=sum(rates[k]['value_sum'] for k in keys)
        total=sum(rates[f'verification_{kind}_yes']['scheduled'] for kind in ('target','distractor'))
        lines.append('| '+arm+' | '+rate(rates.get('verification_target_yes'))+' | '+
                     rate(rates.get('verification_distractor_yes'))+
                     f' | {int(strict_valid)}/{int(total)} | {int(semantic_valid)}/{int(total)} |')
    lines += ['', 'Normalization is the predeclared case/punctuation-tolerant Yes/No parser. '
              'Exact-format validity is shown separately because responses such as `No.` '
              'fail the exact `No` instruction. Truncated responses remain censored in the '
              'completion-aware results. Zero Yes rates alone do not establish that every response was No.', '',
              '## Output accounting','', '| Condition | Scheduled outputs | Status counts |', '|---|---:|---|']
    counts=defaultdict(Counter)
    for row in report['diagnostics']:
        for key,count in row.items():
            if key.startswith('status:'):counts[row['arm']][key[7:]]+=count
    for arm,states in sorted(counts.items()):
        lines.append(f'| {arm} | {sum(states.values()):,} | '+
                     '; '.join(f'{key}: {number:,}' for key,number in sorted(states.items()))+' |')
    if sum(sum(c.values()) for c in counts.values())!=validation['observations']:
        raise ValueError('Output-accounting totals do not match validated observations.')
    lines += ['', 'The full report preserves per-run and per-cell results, original-checkpoint and '
              'ordinary-fact controls, instruction/counting checks, canonical/alias/content scoring, '
              'paired condition contrasts, and censoring bounds. The previous incomplete calibration '
              'and Holm family is unchanged.', '',
              f'Validated outputs: {validation["observations"]:,}. Analysis panel: {validation["panels"]}.', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve existing reports; use a fresh output.')
    report=json.loads(args.report.read_text())
    validation=json.loads(args.validation.read_text())
    if validation['status']!='complete' or report['validation_sha256']!=sha(args.validation):
        raise ValueError('Report is not bound to the completed validation.')
    args.output.write_text(render(report,validation))


if __name__=='__main__':main()
