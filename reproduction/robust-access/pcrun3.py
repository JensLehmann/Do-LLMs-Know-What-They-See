"""Sharded copy of the follow-up runner (pcrun2 + --shard/--num-shards).

Greedy single-example inference for the positive-control/answer-first packet.

Each task is rendered with the model's native chat template (Qwen: thinking
disabled), decoded greedily and recorded with first-step log probabilities of
the permitted response codes. Staged tasks generate an answer and then branch
into independent follow-up turns. Cloze tasks score each candidate name as a
continuation of the rendered question. Completed task IDs are skipped on restart.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha_bytes(Path(path).read_bytes())


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Model:
    def __init__(self, path, family, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.family, self.device = family, device
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        kwargs = {"local_files_only": True, "dtype": torch.bfloat16}
        if family in ("olmo", "olmo2"):
            kwargs["attn_implementation"] = "sdpa"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        except TypeError:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        self.model.to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()

    def render_raw(self, text):
        ids = self.tok.encode(text + "\nAnswer:", add_special_tokens=True)
        return text + "\nAnswer:", ids

    def render(self, messages):
        extra = {"enable_thinking": False} if self.family == "qwen" else {}
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
        ids = self.tok.encode(text, add_special_tokens=False)
        return text, ids

    def generate(self, messages, max_new_tokens, codes, raw=None):
        torch = self.torch
        text, ids = self.render_raw(raw) if raw is not None else self.render(messages)
        input_ids = torch.tensor([ids], device=self.device)
        start = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                      do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.eos_token_id, return_dict_in_generate=True,
                                      output_scores=True)
        gen = out.sequences[0, len(ids):].tolist()
        record = {"response": self.tok.decode(gen, skip_special_tokens=True).strip(),
                  "generated_token_ids": gen, "prompt_sha256": sha_bytes(text.encode()),
                  "prompt_tokens": len(ids), "hit_token_cap": len(gen) >= max_new_tokens,
                  "eos_terminated": bool(gen and gen[-1] in self.eos),
                  "elapsed_seconds": round(time.monotonic() - start, 4)}
        if codes and out.scores:
            first = torch.log_softmax(out.scores[0][0].float(), dim=-1)
            code_lp = {}
            for code in codes:
                spellings = {}
                for spelling in (code, " " + code):
                    tids = self.tok.encode(spelling, add_special_tokens=False)
                    spellings[spelling] = {"ids": tids, "first_logprob": float(first[tids[0]])}
                code_lp[code] = spellings
            record["code_first_logprobs"] = code_lp
        return record

    def cloze(self, messages, candidates):
        torch = self.torch
        _, ids = self.render(messages)
        scores = {}
        for name in candidates:
            cand = self.tok.encode(name, add_special_tokens=False)
            full = torch.tensor([ids + cand], device=self.device)
            with torch.inference_mode():
                logits = self.model(full).logits[0].float()
            lp = torch.log_softmax(logits[len(ids) - 1:-1], dim=-1)
            token_lp = [float(lp[i, t]) for i, t in enumerate(cand)]
            scores[name] = {"sum_logprob": sum(token_lp), "tokens": len(cand), "token_logprobs": token_lp}
        return {"candidate_scores": scores}


def run_task(model, task):
    if task["kind"] == "generate":
        return model.generate(task["messages"], task["max_new_tokens"], task.get("codes"))
    if task["kind"] == "raw":
        return model.generate(None, task["max_new_tokens"], task.get("codes"), raw=task["text"])
    if task["kind"] == "cloze":
        return model.cloze(task["messages"], task["candidates"])
    if task.get("prefill") is not None:
        first = {"response": task["prefill"], "prefilled": True}
    else:
        first = model.generate(task["first_messages"], task["first_max_new_tokens"], None)
    follow = {}
    for f in task["follow_ups"]:
        messages = task["first_messages"] + [{"role": "assistant", "content": first["response"]},
                                             {"role": "user", "content": f["content"]}]
        follow[f["variant"]] = model.generate(messages, f["max_new_tokens"], f.get("codes"))
    return {"first": first, "follow_ups": follow}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--tasks-sha256", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--family", choices=("olmo", "qwen", "olmo2"), required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N tasks only")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    if sha_file(a.tasks) != a.tasks_sha256:
        raise SystemExit("task file differs from the frozen packet")
    tasks = [json.loads(line) for line in a.tasks.open()]
    if a.limit:
        tasks = tasks[:a.limit]
    if not 0 <= a.shard < a.num_shards:
        raise SystemExit("bad shard")
    tasks = tasks[a.shard::a.num_shards]
    a.output.mkdir(parents=True, exist_ok=True)
    out_path = a.output / "records.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            try:
                done.add(json.loads(line)["task_id"])
            except json.JSONDecodeError:
                break
    model = Model(a.model_path, a.family, a.device)
    import torch
    meta = {"label": a.label, "family": a.family, "model_path": a.model_path,
            "tasks_sha256": a.tasks_sha256, "runner_sha256": sha_file(__file__),
            "chat_template_sha256": sha_bytes((getattr(model.tok, "chat_template", None) or "").encode()),
            "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
            "gpu": torch.cuda.get_device_name(a.device), "started_utc": now(),
            "decoding": "greedy, single example, bf16, tf32 disabled"}
    (a.output / f"metadata-{int(time.time())}.json").write_text(json.dumps(meta, indent=1))
    started, n = time.monotonic(), len(done)
    with out_path.open("a") as stream:
        for task in tasks:
            if task["task_id"] in done:
                continue
            result = run_task(model, task)
            stream.write(json.dumps({"task_id": task["task_id"], "label": a.label, **result},
                                    sort_keys=True) + "\n")
            stream.flush()
            n += 1
            if n % 50 == 0:
                (a.output / "progress.json").write_text(json.dumps(
                    {"completed": n, "total": len(tasks), "updated_utc": now(),
                     "elapsed_seconds": round(time.monotonic() - started, 1)}))
    (a.output / "complete.json").write_text(json.dumps(
        {"status": "complete", "tasks": len(tasks), "records_sha256": sha_file(out_path),
         "finished_utc": now()}))


if __name__ == "__main__":
    main()
