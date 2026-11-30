"""Confirmation-only transfer of the OLMo-selected sites to Qwen with thinking off."""
import argparse
import json
import hashlib
from pathlib import Path

import torch
from pilot import Network, forms, direct_words, tag, user, atom, HASH


class Qwen(Network):
    def __init__(self,path):
        super().__init__(path)
        base=self.tok.apply_chat_template
        def no_thinking(messages,**kwargs):
            return base(messages,enable_thinking=False,**kwargs)
        self.tok.apply_chat_template=no_thinking


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    for key in ('model','label','packet','sites','out'):p.add_argument('--'+key,required=True)
    a=p.parse_args(); sites=json.loads(Path(a.sites).read_text()); raw=Path(a.packet).read_bytes();assert hashlib.sha256(raw).hexdigest()==HASH
    panel=json.loads(raw);items={i['id']:i for i in panel['cases']};dest=Path(a.out);dest.mkdir(exist_ok=True,parents=True)
    net=Qwen(a.model);n=0
    for uid,i in items.items():
        if i['split']!='confirmation':continue
        n+=1;path=dest/(uid.replace(':','_')+'.json')
        if path.exists():continue
        if i['known']:
            out={k:net.probe(net.fmt(i[k]),i['values' if k=='fam' else 'falsevalues'])[0] for k in ('fam','falsefam')}
        else:
            f=forms(net,i,items[i['unrelated']]); names=[i['target'],i['foil']];c={};b={}
            for k in ('preC','preF','fam','falsefam','Q','U'):
                if k in ('Q','U'):
                    _,c[k]=net.run([f[k][0]],collect=f[k][1]);ll=net.seq(f[k][0],names)[0];b[k]=float(ll[0]-ll[1])
                else:b[k],c[k]=net.probe(f[k],i['prevalues'] if k.startswith('pre') else i['values'])
            out={'base':b,'patch':{}}
            for task,positive,negative in [('prefill','preC','preF'),('recall','Q','U')]:
                site=sites[task];kw={'recall':names} if task=='recall' else {}
                for src,rec in [(positive,negative),(negative,positive)]:out['patch'][src+'>'+rec]=net.patched(f[rec],i['prevalues'],[(site,c[src][site])],**kw)
            site=sites['prefill'];_,alt=net.probe(forms(net,items[i['unrelated']],i)['preC'],items[i['unrelated']]['prevalues'])
            for name,src in [('self',c['preF']),('unrelated',alt)]:out[name+'>preF']=net.patched(f['preF'],i['prevalues'],[(site,src[site])])[site]
            site=sites['recall']
            for src in ('Q','U'):
                for rec in ('fam','falsefam'):out[src+'>'+rec]=net.patched(f[rec],i['values'],[(site,c[src][site])])[site]
        atom(path,{'id':uid,'label':a.label,**out})
    atom(dest/'complete.json',{'n':n,'label':a.label,'packet':HASH})


if __name__=='__main__':main()
