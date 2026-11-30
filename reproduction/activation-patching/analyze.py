"""Check parity, lock the discovery sites, and summarize held-out interchanges."""
import argparse
import json
from pathlib import Path

import numpy as np


RUNS=[f"run-{i:02d}" for i in range(6)]


def read(path):
    return json.loads(path.read_text())


def load(root,stage,label):
    folder=root/stage/label
    done=read(folder/"complete.json")
    records={}
    for path in folder.glob("*.json"):
        if path.name=="complete.json":continue
        r=read(path);records[r["id"]]=r
    assert len(records)==done["n"]==(128 if stage=="survey" else 64)
    return records


def validate(packet,surveys):
    meta={r["id"]:r for r in packet["cases"]}
    results={}
    for l,rows in surveys.items():
        errs={k:[] for k in ("fam","preC","preF","recall","falsefam")}
        pg=[];kg=[]
        for uid,r in rows.items():
            known=meta[uid]["known"];v=r if known else r["base"]
            for k,y in packet["archive_scores"][l][uid].items():
                errs[k].append(abs(v["Q" if k=="recall" else k]-y))
            if known:kg.append(v["fam"]-v["falsefam"])
            else:pg.append(v["preC"]-v["preF"])
        mae={k:float(np.mean(v)) for k,v in errs.items()}
        results[l]={"mae":mae,"prefill_gap":float(np.mean(pg)),"known_gap":float(np.mean(kg)),
                    "pass":bool(all(v < (.2 if k=="recall" else .005) for k,v in mae.items())
                                and np.mean(pg)>0 and np.mean(kg)>0)}
    return results


def rescue(rec,task,key):
    base,p=rec["base"],rec["patch"]
    c,f=("preC","preF") if task=="prefill" else ("Q","U")
    return .5*((p[c+">"+f][key]-base[f])+(base[c]-p[f+">"+c][key]))


def select(packet,root):
    surveys={l:load(root,"survey",l) for l in ["original",*RUNS]}
    parity=validate(packet,surveys)
    (root/"parity.json").write_text(json.dumps(parity,indent=1))
    if not all(r["pass"] for r in parity.values()):raise ValueError(f"Baseline parity failed: {parity}")
    c=[r for r in packet["cases"] if not r["known"] and r["split"]=="discovery"]
    rows=surveys["run-00"]
    sites={};discovery={}
    for task,src in (("prefill","preC>preF"),("recall","Q>U")):
        pool=[rows[i["id"]] for i in c if task=="prefill" or i["assign"]["run-00"]["fact_dose"]==16]
        keys=pool[0]["patch"][src]
        discovery[task]={k:float(np.mean([rescue(r,task,k) for r in pool])) for k in keys}
        sites[task]=max(sorted(keys),key=discovery[task].get)
    (root/"discovery.json").write_text(json.dumps(discovery,indent=1))
    (root/"sites.json").write_text(json.dumps(sites,indent=1))
    return sites


def summary(vals,rels):
    vals=np.array(vals,dtype=float);rels=np.array(rels)
    if len(vals)==0:raise ValueError("empty panel")
    rng=np.random.default_rng(20261120);acc=np.zeros(5000)
    for rel in sorted(set(rels)):
        x=vals[rels==rel];acc+=rng.choice(x,size=(len(acc),len(x))).sum(axis=1)
    interval=np.quantile(acc/len(vals),[.025,.975])
    return {"mean":float(vals.mean()),"conditional_interval":interval.tolist(),"units":len(vals)}


def confirm(packet,root):
    sites=read(root/"sites.json")
    r={l:load(root,"confirm",l) for l in ["original",*RUNS]}
    items=[i for i in packet["cases"] if not i["known"] and i["split"]=="confirmation"]
    metrics={}; per_run={}
    for i in items:
        uid=i["id"];group={}
        def put(k,v):group.setdefault(k,[]).append(v)
        for l in RUNS:
            x=r[l][uid];dose=i["assign"][l]["fact_dose"];b=x["base"];pp=x["patch"]
            put("prefill_rescue",rescue(x,"prefill",sites["prefill"]))
            put("prefill_matched_minus_unrelated",pp["preC>preF"][sites["prefill"]]-x["unrelated>preF"])
            put("identity_error",abs(x["self>preF"]-b["preF"]))
            per_run.setdefault(l,{}).setdefault("prefill_rescue",[]).append(rescue(x,"prefill",sites["prefill"]))
            if dose==16:
                put("recall_rescue_F16",rescue(x,"recall",sites["recall"]))
                per_run[l].setdefault("recall_rescue_F16",[]).append(rescue(x,"recall",sites["recall"]))
            if dose not in (0,16):continue
            suffix=str(dose)
            put("direct_familiarity_F"+suffix,b["fam"])
            put("direct_words_F"+suffix,x["direct_words"])
            # Direct true-minus-foil separation for the same paired codes and the same donor.
            effect=(x["Q>fam"]-x["Q>falsefam"])-(x["U>fam"]-x["U>falsefam"])
            put("recall_to_report_F"+suffix,effect)
            for donor,obs in x["across"].items():
                other=i["assign"][donor]["fact_dose"]
                key="matched_dose" if other==dose else "opposite_dose"
                put("across_"+key+"_F"+suffix,(obs["fam"]-obs["falsefam"])-(b["fam"]-b["falsefam"]))
        for k,v in list(group.items()):group[k]=float(np.mean(v))
        group["recall_to_report_interaction"]=group["recall_to_report_F16"]-group["recall_to_report_F0"]
        group["across_rescue"]=.5*(group["across_opposite_dose_F0"]-group["across_opposite_dose_F16"])
        group["across_control"]=.5*(group["across_matched_dose_F0"]-group["across_matched_dose_F16"])
        group["across_adjusted"]=group["across_rescue"]-group["across_control"]
        group["original_prefill_rescue"]=rescue(r["original"][uid],"prefill",sites["prefill"])
        for k,v in group.items():metrics.setdefault(k,[]).append(v)
    rels=[i["relation"] for i in items]
    return {"sites":sites,"heldout":{k:summary(v,rels) for k,v in metrics.items()},
            "per_run":{l:{k:float(np.mean(v)) for k,v in m.items()} for l,m in per_run.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["select","confirm"]);p.add_argument("packet",type=Path);p.add_argument("root",type=Path)
    args=p.parse_args();data=read(args.packet)
    if args.stage=="select":print(select(data,args.root))
    else:
        result=confirm(data,args.root)
        (args.root/"summary.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=1))
