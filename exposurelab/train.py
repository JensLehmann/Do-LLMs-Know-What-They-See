"""Single-node FSDP training with transactionally checkpointed exposure counts.

Launch with torchrun. GPU runtime validation is required before scientific runs.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import random
import time
import uuid

from .io import atomic_json, digest, file_digest, read_json, read_jsonl
from .ledger import ExposureLedger
from .batching import forward_microbatch, rank_microbatches
from .checkpoints import model_files, prune_checkpoints
from .alignment import background_control, pack_totals
from .provenance import environment_record, source_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--global-batch-packs", type=int, default=32)
    parser.add_argument("--microbatch-packs", type=int, default=1,
                        help="Packs per rank per forward; does not change the global update size.")
    parser.add_argument("--total-packs", type=int, required=True,
                        help="Shared cross-run padded budget, divisible by global batch.")
    parser.add_argument("--warmup-fraction", type=float, default=.03)
    parser.add_argument("--checkpoint-minutes", type=float, default=10)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--max-hours", type=float, default=4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--background-only", action="store_true")
    parser.add_argument("--stop-after-updates", type=int,
                        help="Runtime-validation interruption; saves an incomplete checkpoint.")
    args = parser.parse_args()
    if args.learning_rate <= 0 or not 0 <= args.warmup_fraction < 1 or args.max_hours <= 0:
        raise SystemExit("Invalid training schedule.")
    if args.keep_checkpoints < 2 or args.checkpoint_minutes <= 0:
        raise SystemExit("Retain at least two checkpoints and use a positive checkpoint interval.")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        raise SystemExit("The diagnostic stop update must be positive.")
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP, FullStateDictConfig, MixedPrecision,
        ShardedStateDictConfig, StateDictType,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("This entrypoint requires a CUDA node.")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if args.global_batch_packs % world or args.total_packs % args.global_batch_packs:
        raise SystemExit("Global batch and padded budget must divide exactly across ranks/updates.")
    if args.global_batch_packs < world:
        raise SystemExit("Each rank needs at least one pack per update.")
    microbatches = rank_microbatches(
        args.global_batch_packs, world, rank, args.microbatch_packs)
    manifest = read_json(args.prepared / "manifest.json")
    if manifest.get("requires_cross_run_token_budget_alignment", True):
        raise SystemExit("Run exposurelab.alignment before training compared variants.")
    if args.total_packs != manifest["packs"]:
        raise SystemExit("Use the exact aligned pack budget; extra replay would change token totals.")
    if manifest["alignment"]["global_batch_packs"] != args.global_batch_packs:
        raise SystemExit("Use the batch size recorded by token alignment.")
    for filename, key in (("packs.jsonl", "packs_sha256"),
                          ("background-packs.jsonl", "background_packs_sha256")):
        if file_digest(args.prepared / filename) != manifest[key]:
            raise SystemExit(f"Prepared data checksum mismatch: {filename}")
    packs = list(read_jsonl(args.prepared / "packs.jsonl"))
    padding = list(read_jsonl(args.prepared / "background-packs.jsonl"))
    if args.total_packs < len(packs) or not padding:
        raise SystemExit("The common token budget must cover every experimental pack.")
    if any(pack["records"] for pack in padding):
        raise SystemExit("Background padding must not repeat experimental presentations.")
    if pack_totals(packs) != (manifest["alignment"]["nonpadding_tokens"],
                              manifest["alignment"]["documents"]):
        raise SystemExit("Aligned data do not have their declared actual token/loss budgets.")
    if args.background_only:
        replay_tokens = [token for pack in padding
                         for token, doc in zip(pack["input_ids"], pack["document_ids"], strict=True)
                         if doc >= 0]
        packs = background_control(packs, replay_tokens, manifest["eos_id"])
    config = {
        "schema": 1, "prepared_manifest_sha256": digest(manifest),
        "source_snapshot_sha256": source_snapshot()["sha256"],
        "model": manifest["model"], "revision": manifest["revision"],
        "learning_rate": args.learning_rate, "seed": args.seed,
        "global_batch_packs": args.global_batch_packs, "total_packs": args.total_packs,
        "microbatch_packs": args.microbatch_packs,
        "warmup_fraction": args.warmup_fraction, "world_size": world,
        "background_only": args.background_only, "block_size": manifest["block_size"],
        "document_attention": "block_diagonal_causal", "master_parameter_dtype": "float32",
        "forward_dtype": "bfloat16",
    }
    readiness_error = [None]
    if rank == 0:
        if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
            readiness_error[0] = "Output is nonempty; use an explicit matching resume checkpoint."
        elif args.resume is not None:
            prior = read_json(args.resume / "metadata.json")
            if prior["training_config"] != config:
                readiness_error[0] = "Resume checkpoint has a different training configuration."
    dist.broadcast_object_list(readiness_error, src=0)
    if readiness_error[0]:
        raise SystemExit(readiness_error[0])
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output / "runtime.json", {
            **environment_record(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(local_rank), "world_size": world,
            "numpy": np.__version__,
        })
        atomic_json(args.output / "training-config.json", config)
        atomic_json(args.output / "source-snapshot.json", source_snapshot())
    dist.barrier()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    model = AutoModelForCausalLM.from_pretrained(
        manifest["model"], revision=manifest["revision"], torch_dtype=torch.float32,
        attn_implementation="sdpa", trust_remote_code=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layer_class = type(model.model.layers[0])
    model = FSDP(
        model, device_id=local_rank, use_orig_params=True,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_class}),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       buffer_dtype=torch.bfloat16),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    ledger = ExposureLedger(manifest["packs_sha256"])
    cursor, update = 0, 0
    shard_config = ShardedStateDictConfig(offload_to_cpu=True)
    if args.resume is not None:
        prior = read_json(args.resume / "metadata.json")
        if prior["training_config"] != config:
            raise SystemExit("Checkpoint training config differs; refusing to change the experiment on resume.")
        # Only locally produced checkpoint files are loaded, never arbitrary remote pickle files.
        state = torch.load(args.resume / f"rank-{rank:02d}.pt", map_location="cpu", weights_only=False)
        with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT, shard_config):
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(FSDP.optim_state_dict_to_load(model, optimizer, state["optimizer"]))
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], local_rank)
        ledger = ExposureLedger.from_state(read_json(args.resume / "ledger.json"),
                                           manifest["packs_sha256"])
        cursor, update = ledger.next_pack, ledger.next_update
        del state
    total_updates = args.total_packs // args.global_batch_packs
    warmup = max(1, round(total_updates * args.warmup_fraction))
    started, last_checkpoint = time.monotonic(), time.monotonic()

    def get_pack(index):
        return packs[index]

    def save_checkpoint(status):
        name = [f"step-{update:06d}-{uuid.uuid4().hex[:8]}" if rank == 0 else None]
        dist.broadcast_object_list(name, src=0)
        temp = args.output / ("." + name[0])
        target = args.output / name[0]
        temp.mkdir(exist_ok=True)
        with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT, shard_config):
            state = {
                "model": model.state_dict(),
                "optimizer": FSDP.optim_state_dict(model, optimizer),
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(local_rank),
            }
            with (temp / f"rank-{rank:02d}.pt").open("wb") as output:
                torch.save(state, output)
                output.flush()
                os.fsync(output.fileno())
            del state
        dist.barrier()
        if rank == 0:
            atomic_json(temp / "ledger.json", ledger.state_dict())
            atomic_json(temp / "metadata.json", {"training_config": config, "status": status})
            os.replace(temp, target)
            atomic_json(args.output / "latest.json", {"checkpoint": str(target), "status": status})
            prune_checkpoints(args.output, args.keep_checkpoints)
        dist.barrier()

    model.train()
    while cursor < args.total_packs:
        end = cursor + args.global_batch_packs
        batch = [get_pack(i) for i in range(cursor, end)]
        denominator = sum(sum(label != -100 for label in pack["labels"][1:]) for pack in batch)
        if denominator == 0:
            raise RuntimeError("Empty training update.")
        factor = min((update + 1) / warmup, max(0.0, (total_updates - update) /
                                               max(1, total_updates - warmup)))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * factor
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=local_rank)
        for offsets in microbatches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                local_loss, n = forward_microbatch(
                    model, [batch[offset] for offset in offsets], local_rank, torch.bfloat16)
                loss = local_loss * n * world / denominator
            loss.backward()
            loss_sum += local_loss.detach().float() * n
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradients: do not commit an exposure update.")
        optimizer.step()
        if rank == 0:
            ledger.commit(update, cursor, end, [record for pack in batch for record in pack["records"]])
        cursor, update = end, update + 1
        dist.all_reduce(loss_sum)
        if rank == 0:
            with (args.output / "training.jsonl").open("a") as output:
                output.write(json.dumps({"update": update, "packs": cursor,
                                         "loss": loss_sum.item() / denominator,
                                         "lr": optimizer.param_groups[0]["lr"],
                                         "elapsed_seconds": time.monotonic() - started}) + "\n")
        stop = torch.tensor([int(time.monotonic() - started >= args.max_hours * 3600 or
                                 (args.stop_after_updates is not None and
                                  update >= args.stop_after_updates))
                             if rank == 0 else 0], device=local_rank)
        dist.broadcast(stop, src=0)
        checkpoint_due = torch.tensor([int(time.monotonic() - last_checkpoint >=
                                          args.checkpoint_minutes * 60) if rank == 0 else 0],
                                      device=local_rank)
        dist.broadcast(checkpoint_due, src=0)
        if stop.item() and cursor < args.total_packs:
            save_checkpoint("incomplete_time_limit")
            if rank == 0:
                print("Saved a resumable partial run; final exposure doses are not yet delivered.", flush=True)
            dist.destroy_process_group()
            return
        if checkpoint_due.item():
            save_checkpoint("in_progress")
            last_checkpoint = time.monotonic()
    expected = manifest["expected_counts"]
    if args.background_only:
        expected = {"entities": {}, "pairs": {}, "facts": {}, "passages": 0}
    completion_error = [None]
    if rank == 0:
        try:
            ledger.assert_complete(expected)
        except ValueError as error:
            completion_error[0] = str(error)
    dist.broadcast_object_list(completion_error, src=0)
    if completion_error[0]:
        raise RuntimeError(completion_error[0])
    save_checkpoint("complete")
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        full_state = model.state_dict()
        if rank == 0:
            final = args.output / "final-model"
            model.module.save_pretrained(final, state_dict=full_state, safe_serialization=True)
            tokenizer = AutoTokenizer.from_pretrained(args.prepared / "tokenizer", local_files_only=True)
            tokenizer.save_pretrained(final)
            atomic_json(final / "experiment-provenance.json",
                        {"status": "complete", "training_config": config,
                         "ledger_sha256": digest(ledger.state_dict()),
                         "committed_passages": len(ledger.passage_ids),
                         "model_files_sha256": model_files(final)})
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
