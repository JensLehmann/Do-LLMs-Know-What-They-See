"""Qwen text-only full-parameter training with document-isolated DeltaNet.

Derived from train_reference.py; original OLMo sources and experiments are
unchanged. Requires the separate Qwen packing and loading correctness gates.
"""

from __future__ import annotations

import argparse
from functools import partial
import gc
import json
import os
from pathlib import Path
import random
import time
import uuid

from .io import atomic_json, digest, file_digest, read_json, read_jsonl
from .ledger import ExposureLedger
from .packing import make_attention_mask
from .checkpoints import model_files, prune_checkpoints
from .alignment import pack_totals
from .provenance import environment_record, source_snapshot
from .retention import forward_kl_sum, replay_target_mask, weighted_objective
from .qwen_packing import install_document_isolation, load_text_model
from .qwen_checkpoint_gate_v2 import NUMERICAL_POLICY, STATUS as CHECKPOINT_GATE_STATUS
from .batching import rank_microbatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--global-batch-packs", type=int, default=32)
    parser.add_argument("--microbatch-packs", type=int, default=1)
    parser.add_argument("--optimizer-foreach", choices=("auto", "false"), default="auto")
    parser.add_argument("--total-packs", type=int, required=True,
                        help="Shared cross-run padded budget, divisible by global batch.")
    parser.add_argument("--warmup-fraction", type=float, default=.03)
    parser.add_argument("--checkpoint-minutes", type=float, default=10)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--max-hours", type=float, default=4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint-request", type=Path,
                        help="Optional operator file requesting a safe partial checkpoint.")
    parser.add_argument("--reference-masks", type=Path, required=True)
    parser.add_argument("--reference-kl-coefficient", type=float, required=True)
    parser.add_argument("--reference-kl-chunk-size", type=int, default=128)
    parser.add_argument("--document-isolation-gate", type=Path, required=True,
                        help="Passed qwen_packing_probe receipt for this exact adapter.")
    parser.add_argument("--checkpoint-function-gate", type=Path, required=True,
                        help="Passed real-checkpoint loading/rendering/packed-forward receipt.")
    parser.add_argument("--stop-after-updates", type=int,
                        help="Runtime-validation interruption; saves an incomplete checkpoint.")
    args = parser.parse_args()
    if args.learning_rate <= 0 or not 0 <= args.warmup_fraction < 1 or args.max_hours <= 0:
        raise SystemExit("Invalid training schedule.")
    if args.keep_checkpoints < 2 or args.checkpoint_minutes <= 0:
        raise SystemExit("Retain at least two checkpoints and use a positive checkpoint interval.")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        raise SystemExit("The diagnostic stop update must be positive.")
    if args.reference_kl_coefficient <= 0 or args.reference_kl_chunk_size < 1:
        raise SystemExit("Use a positive reference coefficient and chunk size.")
    isolation_gate = read_json(args.document_isolation_gate)
    if (
        isolation_gate.get("status") != "passed_tiny_model_forward_gradient_and_isolation"
        or isolation_gate.get("adapter_sha256") != file_digest(Path(__file__).with_name("qwen_packing.py"))
        or not isolation_gate.get("gradient_checkpointing_tested")
        or isolation_gate.get("numerical_policy") != NUMERICAL_POLICY
    ):
        raise SystemExit("Qwen document-isolation forward/gradient gate is absent or stale.")
    checkpoint_gate = read_json(args.checkpoint_function_gate)
    if (
        checkpoint_gate.get("status") != CHECKPOINT_GATE_STATUS
        or checkpoint_gate.get("schema") != 2
        or checkpoint_gate.get("adapter_sha256") != isolation_gate["adapter_sha256"]
        or checkpoint_gate.get("numerical_policy") != NUMERICAL_POLICY
        or checkpoint_gate.get("gate_source_sha256") != file_digest(Path(__file__).with_name("qwen_checkpoint_gate_v2.py"))
        or checkpoint_gate.get("diagnostic_source_sha256") != file_digest(Path(__file__).with_name("qwen_checkpoint_diagnose.py"))
        or checkpoint_gate.get("rendering", {}).get("chat_template_kwargs", {}).get("enable_thinking") is not False
    ):
        raise SystemExit("Qwen checkpoint-function/non-thinking gate is absent or stale.")
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP, FullStateDictConfig, MixedPrecision,
        ShardedStateDictConfig, StateDictType,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("This entrypoint requires a CUDA node.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = NUMERICAL_POLICY["allow_tf32"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = NUMERICAL_POLICY["allow_bf16_reduced_precision_reduction"]
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if args.global_batch_packs % world or args.total_packs % args.global_batch_packs:
        raise SystemExit("Global batch and padded budget must divide exactly across ranks/updates.")
    if args.global_batch_packs < world:
        raise SystemExit("Each rank needs at least one pack per update.")
    rank_batches = rank_microbatches(
        args.global_batch_packs, world, rank, args.microbatch_packs)
    manifest = read_json(args.prepared / "manifest.json")
    if checkpoint_gate.get("revision") != manifest["revision"]:
        raise SystemExit("Checkpoint-function gate was measured at another revision.")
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
    reference_manifest = read_json(args.reference_masks / "manifest.json")
    if (reference_manifest["status"] != "reference_masks_verified_not_trained"
            or reference_manifest["packed_input_sha256"] != manifest["packs_sha256"]
            or reference_manifest["prepared_manifest_sha256"] != file_digest(args.prepared / "manifest.json")
            or reference_manifest["spans_sha256"] != file_digest(args.reference_masks / "spans.jsonl")
            or reference_manifest["retention_helper_sha256"] != file_digest(Path(__file__).with_name("retention.py"))):
        raise SystemExit("Reference masks differ from their verified source.")
    reference_rows = list(read_jsonl(args.reference_masks / "spans.jsonl"))
    if len(reference_rows) != len(packs):
        raise SystemExit("Reference masks do not cover every pack.")
    for index, (pack, row) in enumerate(zip(packs, reference_rows, strict=True)):
        mask = replay_target_mask(pack, row["replay_spans"])
        if (row["pack_index"] != index or sum(mask[1:]) != row["reference_tokens"]
                or sum(x != -100 for x in pack["labels"][1:]) != row["nll_tokens"]):
            raise SystemExit("Reference token counts or pack order differ.")
    config = {
        "schema": 1, "prepared_manifest_sha256": digest(manifest),
        "source_snapshot_sha256": source_snapshot()["sha256"],
        "model": manifest["model"], "revision": manifest["revision"],
        "learning_rate": args.learning_rate, "seed": args.seed,
        "global_batch_packs": args.global_batch_packs, "total_packs": args.total_packs,
        "warmup_fraction": args.warmup_fraction, "world_size": world,
        "background_only": False, "block_size": manifest["block_size"],
        "reference_kl_coefficient": args.reference_kl_coefficient,
        "reference_kl_direction": "KL(original_reference || student)",
        "reference_kl_temperature": 1.0,
        "reference_kl_chunk_size": args.reference_kl_chunk_size,
        "reference_mask_manifest_sha256": file_digest(args.reference_masks / "manifest.json"),
        "reference_model": manifest["model"], "reference_revision": manifest["revision"],
        "reference_dtype": "bfloat16", "reference_trainable_parameters": 0,
        "reference_parameter_layout": "full_shard",
        "document_attention": "block_diagonal_full_attention_document_reset_deltanet",
        "document_isolation_gate_sha256": file_digest(args.document_isolation_gate),
        "checkpoint_function_gate_sha256": file_digest(args.checkpoint_function_gate),
        "qwen_document_isolation_mode": "fused", "master_parameter_dtype": "float32",
        "qwen_numerical_policy": dict(NUMERICAL_POLICY),
        "forward_dtype": "bfloat16",
        "microbatch_packs": args.microbatch_packs,
        "optimizer_foreach": args.optimizer_foreach,
        "torch_cpu_threads": 1,
        "input_gc_policy": "freeze_loaded_inputs_before_model_initialization",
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
    # These large nested lists are immutable for the entire run. Keep them out
    # of cyclic-GC traversals; tensors/model objects created below remain under
    # normal collection. Do this before seeding so finalizers cannot perturb RNG.
    gc.collect()
    gc.freeze()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    model = load_text_model(
        manifest["model"], revision=manifest["revision"], dtype=torch.float32,
    )
    install_document_isolation(model, mode="fused")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layer_class = type(model.model.layers[0])
    model = FSDP(
        model, device_id=local_rank, use_orig_params=True,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_class}),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       buffer_dtype=torch.bfloat16),
    )
    reference_model = load_text_model(
        manifest["model"], revision=manifest["revision"], dtype=torch.bfloat16,
    ).to(local_rank).eval()
    install_document_isolation(reference_model, mode="fused")
    reference_model.requires_grad_(False)
    reference_model.config.use_cache = False
    # Validate the reference function before changing only its parameter layout.
    probe = packs[rank]
    probe_ids = torch.tensor([probe["input_ids"]], dtype=torch.long, device=local_rank)
    probe_positions = torch.tensor([probe["position_ids"]], dtype=torch.long, device=local_rank)
    probe_docs = torch.tensor([probe["document_ids"]], dtype=torch.long, device=local_rank)
    probe_attention = make_attention_mask(probe_docs, torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected_reference = reference_model(
            input_ids=probe_ids, position_ids=probe_positions,
            attention_mask=probe_attention, document_ids=probe_docs, use_cache=False).logits
    reference_model = FSDP(
        reference_model, device_id=local_rank, use_orig_params=True,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_class}),
    ).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sharded_reference = reference_model(
            input_ids=probe_ids, position_ids=probe_positions,
            attention_mask=probe_attention, document_ids=probe_docs, use_cache=False).logits
    reference_difference = (expected_reference.float() - sharded_reference.float()).abs().max()
    dist.all_reduce(reference_difference, op=dist.ReduceOp.MAX)
    if reference_difference.item() != 0.0:
        raise RuntimeError("Sharding changed the frozen reference's probe logits.")
    if rank == 0:
        atomic_json(args.output / "reference-sharding-validation.json", {
            "status": "passed", "maximum_logit_difference": reference_difference.item(),
            "world_size": world, "reference_dtype": "bfloat16",
        })
    del probe_ids, probe_positions, probe_docs, probe_attention
    del expected_reference, sharded_reference, reference_difference
    reference_versions = {name: value._version for name, value in reference_model.named_parameters()}
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=.01,
        foreach=False if args.optimizer_foreach == "false" else None)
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
        profile_phases = update < 8
        phases = {}
        def phase_start():
            if profile_phases:
                torch.cuda.synchronize(local_rank)
            return time.monotonic()
        def phase_end(name, since):
            if profile_phases:
                torch.cuda.synchronize(local_rank)
                phases[name] = phases.get(name, 0.0) + time.monotonic() - since
        phase_begin = phase_start()
        end = cursor + args.global_batch_packs
        batch = [get_pack(i) for i in range(cursor, end)]
        denominator = sum(sum(label != -100 for label in pack["labels"][1:]) for pack in batch)
        replay_denominator = sum(row["reference_tokens"] for row in reference_rows[cursor:end])
        if denominator == 0:
            raise RuntimeError("Empty training update.")
        factor = min((update + 1) / warmup, max(0.0, (total_updates - update) /
                                               max(1, total_updates - warmup)))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * factor
        optimizer.zero_grad(set_to_none=True)
        phase_end("input_and_zero_grad", phase_begin)
        loss_sum = torch.zeros((), device=local_rank)
        kl_sum = torch.zeros((), device=local_rank)
        for offsets in rank_batches:
            phase_begin = phase_start()
            microbatch = [batch[offset] for offset in offsets]
            def tensor(key):
                return torch.tensor([pack[key] for pack in microbatch],
                                    dtype=torch.long, device=local_rank)
            ids, labels, docs = tensor("input_ids"), tensor("labels"), tensor("document_ids")
            n = (labels[:, 1:] != -100).sum()
            phase_end("tensor_construction", phase_begin)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                phase_begin = phase_start()
                output = model(input_ids=ids, labels=labels if n.item() else None,
                               position_ids=tensor("position_ids"),
                               attention_mask=make_attention_mask(docs, torch.bfloat16),
                               document_ids=docs, use_cache=False)
                phase_end("student_forward", phase_begin)
                # Every FSDP rank must participate in the same forward/backward
                # collectives, even when its alignment slot is entirely masked.
                local_loss = output.loss if n.item() else output.logits.float().sum() * 0.0
                mask = torch.tensor([
                    replay_target_mask(batch[offset],
                                       reference_rows[cursor + offset]["replay_spans"])
                    for offset in offsets], dtype=torch.bool, device=local_rank)
                # Every rank must enter reference FSDP collectives, including a
                # rank whose current microbatch has no supervised replay tokens.
                phase_begin = phase_start()
                with torch.no_grad():
                    reference_logits = reference_model(
                        input_ids=ids, position_ids=tensor("position_ids"),
                        attention_mask=make_attention_mask(docs, torch.bfloat16),
                        document_ids=docs, use_cache=False).logits
                phase_end("reference_forward", phase_begin)
                phase_begin = phase_start()
                local_kl = forward_kl_sum(output.logits, reference_logits, mask,
                                          chunk_size=args.reference_kl_chunk_size)
                phase_end("reference_loss", phase_begin)
                del reference_logits
                loss = weighted_objective(
                    local_loss, n, local_kl, global_nll_tokens=denominator,
                    global_replay_tokens=replay_denominator,
                    coefficient=args.reference_kl_coefficient, world_size=world)
            phase_begin = phase_start()
            loss.backward()
            phase_end("backward", phase_begin)
            loss_sum += local_loss.detach().float() * n
            kl_sum += local_kl.detach().float()
            del output, local_loss, local_kl, loss
        phase_begin = phase_start()
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradients: do not commit an exposure update.")
        optimizer.step()
        phase_end("clip_and_optimizer", phase_begin)
        phase_begin = phase_start()
        if any(value.requires_grad or value.grad is not None or value._version != reference_versions[name]
               for name, value in reference_model.named_parameters()):
            raise RuntimeError("Frozen reference parameter changed or received gradients.")
        if rank == 0:
            ledger.commit(update, cursor, end, [record for pack in batch for record in pack["records"]])
        cursor, update = end, update + 1
        dist.all_reduce(loss_sum)
        dist.all_reduce(kl_sum)
        phase_end("checks_ledger_and_reductions", phase_begin)
        if rank == 0:
            with (args.output / "training.jsonl").open("a") as output:
                output.write(json.dumps({"update": update, "packs": cursor,
                                         "loss": loss_sum.item() / denominator,
                                         "reference_kl_per_token": kl_sum.item() / replay_denominator if replay_denominator else 0,
                                         "reference_tokens": replay_denominator,
                                         "rank0_peak_memory_bytes": torch.cuda.max_memory_allocated(local_rank),
                                         "profiled_phase_seconds": phases if profile_phases else None,
                                         "lr": optimizer.param_groups[0]["lr"],
                                         "elapsed_seconds": time.monotonic() - started}) + "\n")
        stop = torch.tensor([int(time.monotonic() - started >= args.max_hours * 3600 or
                                 (args.checkpoint_request is not None and args.checkpoint_request.exists()) or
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
                if args.checkpoint_request is not None and args.checkpoint_request.exists():
                    args.checkpoint_request.replace(
                        args.output / f"runtime-checkpoint-request-{update:06d}.json")
                print("Saved a resumable partial run; final exposure doses are not yet delivered.", flush=True)
            dist.destroy_process_group()
            return
        if checkpoint_due.item():
            save_checkpoint("in_progress")
            last_checkpoint = time.monotonic()
    if any(value.requires_grad or value.grad is not None or value._version != reference_versions[name]
           for name, value in reference_model.named_parameters()):
        raise RuntimeError("Frozen reference parameter changed or received gradients.")
    expected = manifest["expected_counts"]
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
