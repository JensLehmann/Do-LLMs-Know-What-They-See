"""Secondary component-only and label-rotation checks on the held-out panel."""
import argparse
import json
from pathlib import Path
import torch
from pilot import Network, forms, atom
from qwen_replica import Qwen


def rotate(messages,values):
    head,claim,choices,tail=messages[-1]['content'].split('\n\n')
    desc=dict(s.split(': ',1) for s in choices.splitlines());letters=list(desc)
    # Reassign each category to the next code while keeping codes in alphabetical order.
    cells={letters[(j+1)%len(letters)]:(desc[c],values[c]) for j,c in enumerate(letters)}
    t='\n\n'.join((head,claim,'\n'.join(c+': '+cells[c][0] for c in letters),tail))
    msg=messages[:-1]+[{'role':'user','content':t}]
    return msg,{c:cells[c][1] for c in letters}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    for key in ('model','label','packet','sites','out','family'):p.add_argument('--'+key,required=True)
    a=p.parse_args();sites=json.loads(Path(a.sites).read_text());data=json.loads(Path(a.packet).read_text());items={i['id']:i for i in data['cases']};dest=Path(a.out);dest.mkdir(exist_ok=True,parents=True);net=(Qwen if a.family=='qwen' else Network)(a.model);n=0
    for uid,i in items.items():
        if i['split']!='confirmation':continue
        n+=1;path=dest/(uid.replace(':','_')+'.json')
        if path.exists():continue
        if i['known']:
            out={k:net.probe(net.fmt(i[k]),i['values' if k=='fam' else 'falsevalues'])[0] for k in ('fam','falsefam')}
        else:
            f=forms(net,i,items[i['unrelated']]);names=[i['target'],i['foil']];c={};b={}
            for k in ('preC','preF','fam','falsefam','Q','U'):
                if k in ('Q','U'):
                    _,c[k]=net.run([f[k][0]],collect=f[k][1]);s=net.seq(f[k][0],names)[0];b[k]=float(s[0]-s[1]);continue
                b[k],c[k]=net.probe(f[k],i['prevalues'] if k.startswith('pre') else i['values'])
            out={'base':b,'patch':{}}
            for task,positive,negative in [('prefill','preC','preF'),('recall','Q','U')]:
                s=sites[task];kw={'recall':names} if task=='recall' else {}
                for src,rec in [(positive,negative),(negative,positive)]:out['patch'][src+'>'+rec]=net.patched(f[rec],i['prevalues'],[(s,c[src][s])],**kw)
            s=sites['prefill'];alt=items[i['unrelated']];_,ac=net.probe(forms(net,alt,i)['preC'],alt['prevalues'])
            for src,d in [('self',c['preF']),('unrelated',ac)]:out[src+'>preF']=net.patched(f['preF'],i['prevalues'],[(s,d[s])])[s]
            for target,donor in [('preC','preF'),('preF','preC')]:
                msg,vs=rotate(i[target],i['prevalues']); rr=net.fmt(msg)
                out['rotated_'+target]=net.probe(rr,vs)[0]
                for key in [s,'56/block/last']:
                    # Both donor histories have the same letter order. Compare them
                    # on the identical rotated recipient to isolate donor content.
                    for source in (target,donor):
                        out['rotated_'+source+'>'+target+'_'+key]=net.patched(rr,vs,[(key,c[source][key])])[key]
            s=sites['recall']
            for src in ('Q','U'):
                for rec in ('fam','falsefam'):out[src+'>'+rec]=net.patched(f[rec],i['values'],[(s,c[src][s])])[s]
        atom(path,{'id':uid,'label':a.label,**out})
    atom(dest/'complete.json',{'n':n,'label':a.label})

if __name__=='__main__':main()
