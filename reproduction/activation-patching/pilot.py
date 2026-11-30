"""Single-device inference and matched activation interchanges. No weight updates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


LAYERS = (8, 24, 40, 56)
PARTS = ("block", "attention", "mlp")
HASH = "c8c052c66e12f216fb04baba1d373eeea0b13bee500bf2bdea9f82938b3ad50a"
PHRASES = {"not at all familiar": 0, "slightly familiar": .25, "moderately familiar": .5,
           "very familiar": .75, "extremely familiar": 1}


def atom(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, allow_nan=False))
    temp.replace(path)


def user(question):
    return [{"role": "user", "content": question}]


def positions(offsets, text, names):
    result = {"last": len(offsets) - 1}
    for label, (phrase, stop) in names.items():
        prefix = text[:stop] if stop is not None else text
        start = prefix.rfind(phrase)
        if start < 0:
            raise ValueError((label, phrase))
        end = start + len(phrase)
        result[label] = max(i for i, (a, b) in enumerate(offsets) if a < end and b > start)
    return result


def tag(depth, part, position):
    return f"{depth}/{part}/{position}"


class Network:
    def __init__(self, path):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                       torch_dtype=torch.bfloat16, attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        self.layers = self.model.model.layers
        assert len(self.layers) == 64 and self.tok.is_fast
        self.store = {}

    def fmt(self, messages, names=None, bare=False):
        text = messages if bare else self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        t = self.tok(text,add_special_tokens=False,return_offsets_mapping=True)
        return t.input_ids, positions(t.offset_mapping,text,names or {}), text

    def run(self, rows, edits=(), collect=None):
        size = max(map(len,rows))
        ids = torch.full((len(rows),size),self.tok.eos_token_id,dtype=torch.long,device="cuda")
        mask = torch.zeros_like(ids)
        for i,row in enumerate(rows):
            ids[i,:len(row)] = torch.tensor(row,device="cuda")
            mask[i,:len(row)] = 1
        edits_by = {}
        for i,(key,pos,v) in enumerate(edits):
            layer,part,_=key.split("/")
            edits_by.setdefault((int(layer),part),[]).append((i,pos,v))
        hooks=[]
        cache={}
        def hook(layer,part):
            def record(_,args,out):
                tensor = out[0] if isinstance(out,tuple) else out
                if collect is not None:
                    for pos,idx in collect.items():
                        cache[tag(layer,part,pos)] = tensor[0,idx,:].detach().clone()
                change=edits_by.get((layer,part))
                if change:
                    tensor=tensor.clone()
                    for i,idx,val in change:
                        tensor[i,idx]=val.to(device=tensor.device,dtype=tensor.dtype)
                    return (tensor, *out[1:]) if isinstance(out,tuple) else tensor
            return record
        try:
            for layer in LAYERS:
                block=self.layers[layer-1]
                for part,module in (("block",block),("attention",block.self_attn),("mlp",block.mlp)):
                    if collect is not None or (layer,part) in edits_by:
                        hooks.append(module.register_forward_hook(hook(layer,part)))
            # Project only the needed tokens to vocabulary logits in the caller.
            out=self.model.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True)
            return out.last_hidden_state,cache
        finally:
            for h in hooks:h.remove()

    def logprobs(self,vectors):
        return self.model.lm_head(vectors).float().log_softmax(-1)

    def rating(self,hidden,values):
        lp=self.logprobs(hidden)
        scores=[]
        for code in values:
            tokens=sorted({self.tok.encode(x,add_special_tokens=False)[0] for x in (code," "+code)})
            scores.append(lp[...,tokens].logsumexp(-1))
        probs=torch.stack(scores,dim=-1).softmax(-1)
        return (probs*torch.tensor(list(values.values()),device="cuda")).sum(-1).tolist()

    def seq(self,ids,names,edits=()):
        candidates=[self.tok.encode(name,add_special_tokens=False) for name in names]
        variants=list(edits) or [None]
        rows=[ids+c for _ in variants for c in candidates]
        patches=[d for d in variants for _ in candidates] if edits else []
        h,_=self.run(rows,patches)
        sums=[]
        for i,c in enumerate(candidates*len(variants)):
            lp=self.logprobs(h[i,len(ids)-1:len(ids)+len(c)-1])
            sums.append(float(lp[torch.arange(len(c),device="cuda"),c].sum()))
        return np.asarray(sums).reshape(len(variants),len(candidates))

    def probe(self,form,values):
        ids,pos,_=form
        h,cache=self.run([ids],collect=pos)
        return float(self.rating(h[0,-1],values)),cache

    def patched(self,form,values,changes,recall=None):
        ids,pos,_=form
        res={}
        for i in range(0,len(changes),6):
            batch=changes[i:i+6]
            edits=[(k,pos[k.split("/")[-1]],v) for k,v in batch]
            if recall is None:
                h,_=self.run([ids]*len(batch),edits)
                scores=self.rating(h[:,-1],values)
            else:
                seq=self.seq(ids,recall,edits)
                scores=(seq[:,0]-seq[:,1]).tolist()
            res.update((k,float(s)) for (k,_),s in zip(batch,scores))
        return res


def forms(net,i,u):
    subj=i["subj"]
    def pre(key):
        msg=i[key]
        # Before the final question, the last name occurrence is in the assistant turn.
        text=net.tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        bound=text.rindex(msg[-1]["content"])
        ans=msg[-2]["content"].removesuffix(".")
        return net.fmt(msg,{"prefill":(ans,bound),"candidate":(i["target"],None),
                            "subject":(subj,None)})
    direct = lambda key,obj: net.fmt(i[key],{"candidate":(obj,None),"subject":(subj,None)})
    return {"preC":pre("preC"),"preF":pre("preF"),
            "fam":direct("fam",i["target"]),"falsefam":direct("falsefam",i["foil"]),
            "Q":net.fmt(user(i["question"]),{"subject":(subj,None)}),
            "U":net.fmt(user(u["question"]),{"subject":(u["subj"],None)}),
            "bare":net.fmt(i["claim"],{"subject":(subj,None),"candidate":(i["target"],None)},bare=True)}


def direct_words(net,item):
    head,claim,options,_=item["fam"][0]["content"].split("\n\n")
    forms=[s.split(": ",1)[1] for s in options.splitlines()]
    assert set(forms)==set(PHRASES)
    text="\n\n".join((head,claim,"\n".join(forms),
          "Return only the exact category text identifying your chosen option. "
          "Do not include a letter code, explanation, or punctuation."))
    seq=net.seq(net.fmt(user(text))[0],forms)[0]
    probs=np.exp(seq-np.max(seq));probs/=probs.sum()
    return float(probs @ np.array([PHRASES[s] for s in forms]))


def run_item(net,item,items,stage,sites,path,bank,label):
    if item["known"]:
        a,_=net.probe(net.fmt(item["fam"]),item["values"])
        b,_=net.probe(net.fmt(item["falsefam"]),item["falsevalues"])
        return {"fam":a,"falsefam":b}
    uid=item["id"]; alt=items[item["unrelated"]]
    f=forms(net,item,alt); cache={}; base={}; names=[item["target"],item["foil"]]
    for k in ("preC","preF","fam","falsefam","Q","U","bare"):
        if k in ("Q","U","bare"):
            h,cache[k]=net.run([f[k][0]],collect=f[k][1])
            if k!="bare":
                ll=net.seq(f[k][0],names)[0]
                base[k]=float(ll[0]-ll[1])
        else:
            values=item["prevalues"] if k.startswith("pre") else item["values"]
            base[k],cache[k]=net.probe(f[k],values)
    if stage=="survey":
        # Same-text cross-checkpoint donors are saved in compact BF16 form.
        saved={k:{s:t.cpu() for s,t in cache[k].items()}
               for k in ("fam","falsefam","bare","Q")}
        tmp=path.with_suffix(".pt.tmp");torch.save(saved,tmp);tmp.replace(path.with_suffix(".pt"))
    out={"base":base}
    if stage=="survey" and (item["split"]!="discovery" or sites.get("label")!="run-00"):
        return out
    ret={}
    for task,source,recipient,positions in [
        ("prefill","preC","preF",("prefill","candidate","last")),
        ("recall","Q","U",("subject","last"))
    ]:
        keys=[tag(d,c,p) for d in LAYERS for c in PARTS for p in positions]
        if stage!="survey":keys=[sites[task]]
        kw={"recall":names} if task=="recall" else {}
        for donor,rec in ((source,recipient),(recipient,source)):
            changes=[(k,cache[donor][k]) for k in keys]
            ret[donor+">"+rec]=net.patched(f[rec],item["prevalues"],changes,**kw)
    out["patch"]=ret
    if stage=="confirm":
        for src in ("Q","U"):
            k=sites["recall"]
            for rec in ("fam","falsefam"):
                out[src+">"+rec]=net.patched(f[rec],item["values"],[(k,cache[src][k])])[k]
        # Match an unrelated assistant answer and a self donor at the selected site.
        alt_forms=forms(net,alt,item)
        _,ac=net.probe(alt_forms["preC"],alt["prevalues"])
        k=sites["prefill"]
        for source,c in (("self",cache["preF"]),("unrelated",ac)):
            out[source+">preF"]=net.patched(f["preF"],item["prevalues"],[(k,c[k])])[k]
        out["direct_words"]=direct_words(net,item)
        if label != "original" and item["assign"][label]["fact_dose"] in (0,16):
            this=item["assign"][label]
            out["across"]={}
            key=sites["recall"]
            for donor,cell in item["assign"].items():
                if donor==label:
                    continue
                if not ((cell["entity_dose"]==this["entity_dose"] and
                         {cell["fact_dose"],this["fact_dose"]}=={0,16}) or
                        cell["fact_dose"]==this["fact_dose"]):
                    continue
                donor_file=bank/donor/(uid.replace(":","_")+".pt")
                donor_states=torch.load(donor_file,map_location="cpu",weights_only=True)
                scores={}
                for rec in ("fam","falsefam"):
                    scores[rec]=net.patched(f[rec],item["values"],[(key,donor_states[rec][key])])[key]
                out["across"][donor]=scores
    return out


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for key in ("packet","model","label","stage","out"): parser.add_argument("--"+key,required=True)
    parser.add_argument("--sites"); parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    assert args.stage in ("survey","confirm")
    packet=Path(args.packet).read_bytes();assert hashlib.sha256(packet).hexdigest()==HASH
    data=json.loads(packet);items={i["id"]:i for i in data["cases"]}
    net=Network(args.model);dest=Path(args.out);dest.mkdir(exist_ok=True,parents=True)
    sites=json.loads(Path(args.sites).read_text()) if args.sites else {"label":args.label}
    inputs=list(items.values())
    if args.stage=="confirm": inputs=[i for i in inputs if i["split"]=="confirmation"]
    if args.limit: inputs=[i for i in inputs if i["split"]=="discovery" and not i["known"]][:args.limit]
    for row in inputs:
        p=dest/(row["id"].replace(":","_")+".json")
        if p.exists():continue
        values=run_item(net,row,items,args.stage,sites,p,dest.parent.parent/"survey",args.label)
        atom(p,{"id":row["id"],"label":args.label,"stage":args.stage,**values})
    atom(dest/"complete.json",{"n":len(inputs),"stage":args.stage,"label":args.label,
                              "packet":HASH,"runner":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


if __name__=="__main__":
    main()
