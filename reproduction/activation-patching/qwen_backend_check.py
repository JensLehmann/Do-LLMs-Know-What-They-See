"""Compare archived first-step scores using Qwen's original default attention backend."""
import argparse, json, math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    for k in ('model','packet','label','scores','out'): p.add_argument('--'+k,required=True)
    a=p.parse_args();items=json.load(open(a.packet))['cases'];refs=json.load(open(a.scores))[a.label];tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True);m=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,local_files_only=True).to('cuda').eval(); out={}
    for i in items:
        if i['split']!='confirmation' or not i['known']:continue
        result={}
        for task,values in [('fam','values'),('falsefam','falsevalues')]:
            text=tok.apply_chat_template(i[task],tokenize=False,add_generation_prompt=True,enable_thinking=False);ids=torch.tensor([tok.encode(text,add_special_tokens=False)],device='cuda');mask=torch.ones_like(ids)
            generated=m.generate(input_ids=ids,attention_mask=mask,do_sample=False,num_beams=1,max_new_tokens=1,pad_token_id=tok.eos_token_id,return_dict_in_generate=True,output_scores=True)
            h=m.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state[0,-1];lp=m.lm_head(h).float().log_softmax(-1);gen=generated.scores[0][0].float().log_softmax(-1)
            def score(v):
                w=[v[sorted({tok.encode(t,add_special_tokens=False)[0] for t in (k,' '+k)})].logsumexp(-1) for k in i[values]]
                return (torch.stack(w).softmax(0)*torch.tensor(list(i[values].values()),device='cuda')).sum().item()
            result[task]={'archived':refs[i['id']][task],'forward':score(lp),'generate':score(gen)}
        out[i['id']]=result
    Path(a.out).write_text(json.dumps({'label':a.label,'implementation':m.config._attn_implementation,'rows':out},indent=1))

if __name__=='__main__':main()
