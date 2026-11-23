"""Measure full-model training memory and speed without producing a study model.

Uses synthetic token packs and the same sharded FP32 student, BF16 forward,
replicated frozen reference, and token-weighted KL objective as train_reference.
No experimental facts, checkpoints, or scientific exposure ledgers are produced.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import random
import statistics
import time

from exposurelab.io import atomic_json, file_digest
from exposurelab.model_layers import decoder_layer_class
from exposurelab.packing import make_attention_mask
from exposurelab.provenance import environment_record, source_snapshot
from exposurelab.retention import forward_kl_sum, weighted_objective


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--updates", type=int, default=6)
    p.add_argument("--block-size", type=int, default=2048)
    p.add_argument("--global-batch", type=int, default=32)
    p.add_argument("--microbatch-packs", type=int, default=1)
    p.add_argument("--optimizer-foreach", choices=("auto", "false"), default="auto")
    p.add_argument("--kl-coefficient", type=float, default=5.0)
    args = p.parse_args()
    if args.updates < 4 or args.block_size % 64:
        raise ValueError("Use at least four updates and 64-token document blocks.")
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoModelForCausalLM
    dist.init_process_group("nccl")
    rank, world, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    assert args.global_batch % world == 0
    assert (args.global_batch // world) % args.microbatch_packs == 0
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    torch.manual_seed(4261 + rank)
    started = time.monotonic()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)

    def progress(status):
        if rank == 0:
            atomic_json(args.output / "state.json", {
                "status": status, "elapsed_seconds": time.monotonic() - started})
            print(status, flush=True)

    progress("loading_fp32_student")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float32,
        attn_implementation="sdpa", trust_remote_code=False)
    parameters = sum(x.numel() for x in model.parameters())
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layer = decoder_layer_class(model)
    progress("wrapping_sharded_student")
    model = FSDP(
        model, device_id=local_rank, use_orig_params=True,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={layer}),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                       reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16))
    progress("loading_replicated_bf16_reference")
    reference = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", trust_remote_code=False).to(local_rank).eval()
    reference.requires_grad_(False)
    reference.config.use_cache = False
    versions = {name: value._version for name, value in reference.named_parameters()}
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-6, weight_decay=.01,
        foreach=False if args.optimizer_foreach == "false" else None)
    rng = random.Random(725 + rank)
    tokens = torch.tensor([[rng.randrange(32, min(8192, reference.config.vocab_size))
                            for _ in range(args.block_size)]
                           for _ in range(args.microbatch_packs)], device=local_rank)
    docs = (torch.arange(args.block_size, device=local_rank)[None] // 64).expand(
        args.microbatch_packs, -1)
    positions = (torch.arange(args.block_size, device=local_rank)[None] % 64).expand(
        args.microbatch_packs, -1)
    labels = tokens.clone()
    labels[:, ::64] = -100
    target_mask = (labels != -100) & (docs % 4 != 0)
    attention = make_attention_mask(docs, torch.bfloat16)
    nll_count = int((labels[:, 1:] != -100).sum())
    replay_count = int(target_mask[:, 1:].sum())
    global_nll = nll_count * args.global_batch // args.microbatch_packs
    global_replay = replay_count * args.global_batch // args.microbatch_packs
    microbatches = args.global_batch // world // args.microbatch_packs
    model.train()
    torch.cuda.reset_peak_memory_stats(local_rank)
    dist.barrier()
    progress("measuring_updates")
    observations = []
    for update in range(args.updates):
        torch.cuda.synchronize(local_rank)
        begin = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        nll_total = torch.zeros((), device=local_rank)
        kl_total = torch.zeros((), device=local_rank)
        for _ in range(microbatches):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(input_ids=tokens, labels=labels, position_ids=positions,
                               attention_mask=attention, use_cache=False)
                with torch.no_grad():
                    reference_logits = reference(
                        input_ids=tokens, position_ids=positions,
                        attention_mask=attention, use_cache=False).logits
                kl = forward_kl_sum(result.logits, reference_logits, target_mask, chunk_size=128)
                del reference_logits
                loss = weighted_objective(
                    result.loss, nll_count, kl, global_nll_tokens=global_nll,
                    global_replay_tokens=global_replay, coefficient=args.kl_coefficient,
                    world_size=world)
            loss.backward()
            nll_total += result.loss.detach().float()
            kl_total += kl.detach().float()
            del loss, result, kl
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite benchmark gradient.")
        optimizer.step()
        assert all(not value.requires_grad and value.grad is None
                   and value._version == versions[name]
                   for name, value in reference.named_parameters())
        torch.cuda.synchronize(local_rank)
        dist.barrier()
        seconds = time.monotonic() - begin
        values = torch.tensor([
            seconds, torch.cuda.max_memory_allocated(local_rank),
            torch.cuda.max_memory_reserved(local_rank)], device=local_rank, dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        if rank == 0:
            record = {
                "update": update + 1, "seconds_max_rank": values[0].item(),
                "peak_allocated_bytes_max_rank": int(values[1]),
                "peak_reserved_bytes_max_rank": int(values[2]),
                "rank0_nll_mean": nll_total.item() / microbatches,
                "rank0_kl_per_token": kl_total.item() / (replay_count * microbatches)}
            observations.append(record)
            with (args.output / "updates.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    if rank == 0:
        steady = [x["seconds_max_rank"] for x in observations[2:]]
        atomic_json(args.output / "report.json", {
            "status": "passed", "purpose": "capacity_runtime_not_scientific_training",
            "model": args.model, "revision": args.revision, "parameters": parameters,
            "world_size": world, "block_size": args.block_size,
            "microbatch_packs": args.microbatch_packs,
            "optimizer_foreach": args.optimizer_foreach,
            "global_batch_packs": args.global_batch, "updates": observations,
            "mean_seconds_per_update_after_two_warmups": statistics.mean(steady),
            "compute_only_hours_for_4425_updates": statistics.mean(steady) * 4425 / 3600,
            "peak_allocated_bytes": max(x["peak_allocated_bytes_max_rank"] for x in observations),
            "peak_reserved_bytes": max(x["peak_reserved_bytes_max_rank"] for x in observations),
            "checkpoint_and_input_io_measured": False, "experimental_facts_consumed": 0,
            "checkpoint_exported": False, "elapsed_seconds": time.monotonic() - started,
            "benchmark_source_sha256": file_digest(Path(__file__)),
            "source": source_snapshot(), "environment": environment_record(),
        })
        progress("passed")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
