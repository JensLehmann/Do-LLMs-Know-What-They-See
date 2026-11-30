"""Read out within-fact F16 versus F0 differences from the unmodified prompts."""
import argparse
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
import torch

from analyze import RUNS, summary


def main(root,packet):
    torch.set_num_threads(1)
    units=[u for u in json.loads(packet.read_text())["cases"] if not u["known"]]
    # Read one position per semantic anchor, at the four prespecified block outputs.
    sites=[(f,f"{d}/block/{p}") for f in ("bare","fam","Q")
           for p in (("subject","last") if f=="Q" else ("subject","candidate","last"))
           for d in (8,24,40,56)]
    values=np.empty((len(RUNS),len(units),len(sites),5120),dtype=np.float32)
    split=np.array([u["split"]=="discovery" for u in units])
    pairs={}
    for j,l in enumerate(RUNS):
        for i,u in enumerate(units):
            states=torch.load(root/"survey"/l/(u["id"].replace(":","_")+".pt"),map_location="cpu",weights_only=True)
            values[j,i]=np.stack([states[f][s].float().numpy() for f,s in sites])
        name_count=np.array([u["assign"][l]["entity_dose"] for u in units])
        for m in (64,256):
            match=name_count==m
            # Fitting-unit mean for this run/name frequency; independent of exposure labels.
            values[j,match]-=values[j,match&split].mean(0)
    for i,u in enumerate(units):
        for m in (64,256):
            lo,hi=([j for j,l in enumerate(RUNS) if u["assign"][l]==
                   {"fact_dose":f,"entity_dose":m}][0] for f in (0,16))
            pairs.setdefault((lo,hi),[]).append(i)
    # Each evaluation uses an independent fact set; discovery pairs exclude both
    # evaluation checkpoint endpoints. The search does not pick a winning depth.
    delta={edge:values[edge[1],idx]-values[edge[0],idx] for edge,idx in pairs.items()}
    scores=np.zeros((len(units),len(sites)));counts=np.zeros(len(units))
    for edge,idx in pairs.items():
        fit=np.concatenate([a[split[pairs[e]]] for e,a in delta.items() if set(e).isdisjoint(edge)])
        direction=fit.mean(0)
        test_idx=np.array(idx)[~split[idx]]
        margin=np.einsum("ijk,jk->ij",delta[edge][~split[idx]],direction,dtype=np.float64)
        assert np.isfinite(margin).all()
        scores[test_idx]+=(margin>0)+.5*(margin==0);counts[test_idx]+=1
    assert set(counts[~split])=={2}
    results={f+"/"+s:summary(scores[~split,j]/2,[u["relation"] for i,u in enumerate(units) if not split[i]])
             for j,(f,s) in enumerate(sites)}
    (root/"readouts.json").write_text(json.dumps(results,indent=1))
    print(len(sites),"held-out readouts completed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("packet",type=Path);a=p.parse_args()
    main(a.root,a.packet)
