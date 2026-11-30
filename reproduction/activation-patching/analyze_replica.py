"""Summarize Qwen's fixed-site confirmation with its own archived parity targets."""
import argparse
import json
from pathlib import Path
import numpy as np
from analyze import RUNS, load, read, rescue, summary


def main(root,packet,scores,phase="qwen",sitefile=None):
    data=read(packet); refs=read(scores) if scores else data["archive_scores"]
    sites=read(sitefile or root/"sites.json")
    fixtures={i['id']:i for i in data['cases']};fake=[i for i in fixtures.values() if not i['known'] and i['split']=='confirmation'];r={};parity={}
    for label in ['original',*RUNS]:
        folder=root/phase/label;assert read(folder/'complete.json')['n']==64
        rows={x['id']:x for p in folder.glob('*.json') if p.name!='complete.json' for x in [read(p)]}
        assert set(rows)=={uid for uid,i in fixtures.items() if i['split']=='confirmation'};r[label]=rows
        errors={k:[] for k in ('fam','preC','preF','falsefam','recall')};gknown=[];gpre=[]
        for uid,rec in rows.items():
            base=rec if fixtures[uid]['known'] else rec['base']
            for k,expected in refs[label][uid].items():errors[k].append(abs(base['Q' if k=='recall' else k]-expected))
            if fixtures[uid]['known']:gknown.append(base['fam']-base['falsefam'])
            else:gpre.append(base['preC']-base['preF'])
        mae={k:float(np.mean(x)) for k,x in errors.items()};parity[label]={'mae':mae,'prefill_gap':float(np.mean(gpre)),'known_gap':float(np.mean(gknown)),'pass':bool(all(v<(.2 if k=='recall' else .005) for k,v in mae.items()) and np.mean(gpre)>0 and np.mean(gknown)>0)}
    rel=[i['relation'] for i in fake];vals={};runs={}
    for i in fake:
        v={};uid=i['id']
        for label in RUNS:
            x=r[label][uid];b=x['base'];d=i['assign'][label]['fact_dose'];s=rescue(x,'prefill',sites['prefill']);v.setdefault('prefill_rescue',[]).append(s);runs.setdefault(label,{}).setdefault('prefill_rescue',[]).append(s)
            v.setdefault('matched_minus_unrelated',[]).append(x['patch']['preC>preF'][sites['prefill']]-x['unrelated>preF']);v.setdefault('identity_error',[]).append(abs(x['self>preF']-b['preF']))
            if d==16:
                s=rescue(x,'recall',sites['recall']);v.setdefault('recall_rescue_F16',[]).append(s);runs[label].setdefault('recall_rescue_F16',[]).append(s)
            if d in (0,16):v.setdefault(str(d),[]).append((x['Q>fam']-x['Q>falsefam'])-(x['U>fam']-x['U>falsefam']))
            if "rotated_preF" in x:
                for key in (sites["prefill"],"56/block/last"):
                    rotated=.5*sum(x["rotated_preC>"+target+"_"+key]-
                                   x["rotated_preF>"+target+"_"+key] for target in ("preC","preF"))
                    v.setdefault("rotated_"+key,[]).append(rotated)
                v.setdefault("rotated_baseline",[]).append(x["rotated_preC"]-x["rotated_preF"])
        g={k:float(np.mean(y)) for k,y in v.items()};g['recall_to_report_interaction']=g['16']-g['0'];g['original_prefill_rescue']=rescue(r['original'][uid],'prefill',sites['prefill']);
        for k,x in g.items():vals.setdefault(k,[]).append(x)
    qualified=[l for l in RUNS if parity[l]["pass"]]
    sensitivity={}
    if qualified:
        for outcome in ("prefill","recall","rotated_late","rotated_attention"):
            point=[];relations=[]
            for item in fake:
                uid=item["id"]
                group=[r[l][uid] for l in qualified if outcome!="recall" or item["assign"][l]["fact_dose"]==16]
                if not group:continue
                if outcome in ("prefill","recall"):
                    score=np.mean([rescue(x,outcome,sites[outcome]) for x in group])
                elif "rotated_preF" in group[0]:
                    key=sites["prefill"] if outcome=="rotated_attention" else "56/block/last"
                    score=np.mean([.5*sum(x["rotated_preC>"+t+"_"+key]-x["rotated_preF>"+t+"_"+key]
                                          for t in ("preC","preF")) for x in group])
                else:continue
                point.append(score);relations.append(item["relation"])
            if point:sensitivity[outcome]=summary(point,relations)
    out={'sites':sites,'parity':parity,'heldout':{k:summary(y,rel) for k,y in vals.items()},
         'qualified_continuations':qualified,'qualified_only':sensitivity,
         'per_run':{label:{k:float(np.mean(x)) for k,x in by.items()} for label,by in runs.items()}}
    (root/(phase+'-summary.json')).write_text(json.dumps(out,indent=1));return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('packet',type=Path);p.add_argument('--scores',type=Path);p.add_argument('--phase',default='qwen');p.add_argument('--sites',type=Path)
    a=p.parse_args();o=main(a.root,a.packet,a.scores,a.phase,a.sites);print(json.dumps(o['heldout'],indent=1));assert all(q['pass'] for q in o['parity'].values()),o['parity']
