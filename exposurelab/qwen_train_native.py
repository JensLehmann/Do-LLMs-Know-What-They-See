"""Qwen full-parameter CPT using native, one-document-per-row minibatches.

Preserves the original 32-pack optimizer updates and committed exposure ledger.
Student and reference use the unmodified native forward with 2-D masks. This
separate prototype requires its own qualified native-document batching gate.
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
from .checkpoints import model_files, prune_checkpoints
from .alignment import pack_totals
from .provenance import environment_record, source_snapshot
from .retention import forward_kl_sum, replay_target_mask, weighted_objective
from .qwen_packing import load_text_model
from .qwen_chat import MODEL_ID, MODEL_REVISION


MODE = "native_document_batches"
GATE_STATUS = "passed_native_document_batching_v1"
NUMERICAL_POLICY = {
    "allow_tf32": False,
    "allow_bf16_reduced_precision_reduction": True,
    "attention_implementation": "sdpa",
    "sdpa_backend_policy": "automatic",
}


def validate_native_gate(path, *, token_budget, max_rows):
    """No old packed-adapter gate can qualify this separate implementation."""
    gate = read_json(path)
    if (gate.get("schema") != 1 or gate.get("status") != GATE_STATUS
            or gate.get("revision") != MODEL_REVISION
            or gate.get("planner_sha256") != file_digest(Path(__file__).with_name("qwen_native_batching.py"))
            or gate.get("loader_sha256") != file_digest(Path(__file__).with_name("qwen_packing.py"))
            or gate.get("trainer_sha256") != file_digest(Path(__file__))
            or gate.get("gate_sha256") != file_digest(Path(__file__).with_name("qwen_native_gate.py"))
            or gate.get("objective_helper_sha256") != file_digest(Path(__file__).with_name("retention.py"))
            or gate.get("numerical_policy") != NUMERICAL_POLICY):
        raise ValueError("Native-document gate is absent, failed, from another revision or stale.")
    if {"token_budget": token_budget, "max_rows": max_rows} not in gate.get("qualified_planner_configs", []):
        raise ValueError("Selected native batching dimensions were not qualified by this gate.")
    return gate


def plan_native_update(packs, reference_rows, world_size, *, token_budget, max_rows, eos_id, pad_id):
    """Verify that native row grouping exactly preserves an original update.

    This CPU-only check does not reinterpret tokenization or supervision. Each
    source span must appear exactly once on its original pack's FSDP rank.
    """
    from .qwen_native_batching import plan_update, summarize_plan

    if len(packs) != 32 or len(reference_rows) != 32 or world_size < 1 or 32 % world_size:
        raise ValueError("Native updates must preserve exactly 32 original packs and their rank assignment.")
    plan = plan_update(packs, reference_rows, world_size, token_budget=token_budget,
                       max_rows=max_rows, eos_id=eos_id, pad_id=pad_id)
    if len(plan) != world_size or len({len(batches) for batches in plan}) != 1 or not plan[0]:
        raise ValueError("Every rank must enter the same nonzero number of forward/backward calls.")
    expected, source_masks = {}, {}
    for offset, (pack, reference) in enumerate(zip(packs, reference_rows, strict=True)):
        mask = replay_target_mask(pack, reference["replay_spans"])
        source_masks[offset] = mask
        if (sum(mask[1:]) != reference["reference_tokens"]
                or sum(label != -100 for label in pack["labels"][1:]) != reference["nll_tokens"]):
            raise ValueError("Original update reference-mask denominators differ.")
        start = 0
        while start < len(pack["document_ids"]):
            document = pack["document_ids"][start]
            if document < 0:
                if any(value >= 0 for value in pack["document_ids"][start:]):
                    raise ValueError("Original pack has internal padding.")
                break
            end = start+1
            while end < len(pack["document_ids"]) and pack["document_ids"][end] == document:
                end += 1
            expected[(offset, start, end)] = document
            start = end
    seen, names = set(), set()
    observed_tokens = observed_nll = observed_reference = 0
    for rank, batches in enumerate(plan):
        for batch in batches:
            row_count, width = len(batch["input_ids"]), batch["bucket_length"]
            if row_count < 1 or row_count > max_rows or width < 1:
                raise ValueError("Invalid native batch dimensions.")
            for key in ("input_ids", "labels", "attention_mask", "position_ids", "reference_mask"):
                if len(batch[key]) != row_count or any(len(row) != width for row in batch[key]):
                    raise ValueError("Native batch fields must be equal rectangular 2-D arrays.")
            if len(batch["provenance"]) != row_count or len(batch["real_document_ids"]) != row_count:
                raise ValueError("Native rows lack exact document provenance.")
            local_nll = local_reference = 0
            for row_index in range(row_count):
                identifiers = batch["real_document_ids"][row_index]
                provenance = batch["provenance"][row_index]
                ids, labels, attention, positions, reference_mask = [
                    batch[key][row_index] for key in (
                        "input_ids", "labels", "attention_mask", "position_ids", "reference_mask")]
                if identifiers is None:
                    if (provenance is not None or ids[0] != eos_id
                            or any(value != pad_id for value in ids[1:])
                            or attention != [1]+[0]*(width-1)
                            or any(value != -100 for value in labels)
                            or any(reference_mask) or any(positions)):
                        raise ValueError("Dummy row must be one visible EOS and zero supervised/reference targets.")
                    continue
                key = (provenance["pack_offset"], provenance["start"], provenance["end"])
                if key not in expected or key in seen or identifiers in names or key[0] % world_size != rank:
                    raise ValueError("Duplicated, missing, invented or reassigned source document.")
                offset, start, end = key
                source = packs[offset]
                length = end-start
                mask = source_masks[offset][start:end]
                if (length > width or provenance["pack_index"] != reference_rows[offset]["pack_index"]
                        or provenance["source_document_id"] != expected[key]
                        or ids != source["input_ids"][start:end]+[pad_id]*(width-length)
                        or labels != source["labels"][start:end]+[-100]*(width-length)
                        or positions != source["position_ids"][start:end]+[0]*(width-length)
                        or attention != [1]*length+[0]*(width-length)
                        or reference_mask != mask+[False]*(width-length)):
                    raise ValueError("Native batch changed source tokens, labels, positions or reference targets.")
                nll = sum(value != -100 for value in labels[1:])
                replay = sum(reference_mask[1:])
                if labels[0] != -100 or reference_mask[0]:
                    raise ValueError("A document's first token must never be a cross-document target.")
                if provenance["nll_tokens"] != nll or provenance["reference_tokens"] != replay:
                    raise ValueError("Native document token counts disagree with its provenance.")
                seen.add(key); names.add(identifiers)
                observed_tokens += length
                local_nll += nll; local_reference += replay
            if (batch["nll_tokens"] != local_nll or batch["reference_tokens"] != local_reference
                    or batch["dummy_batch"] != all(x is None for x in batch["real_document_ids"])):
                raise ValueError("Native batch denominators or dummy marker differ.")
            observed_nll += local_nll; observed_reference += local_reference
    summary = summarize_plan(plan)
    nll = sum(sum(x != -100 for x in pack["labels"][1:]) for pack in packs)
    replay = sum(row["reference_tokens"] for row in reference_rows)
    if (seen != set(expected) or observed_tokens != sum(pack["nonpadding_tokens"] for pack in packs)
            or observed_nll != nll or observed_reference != replay or nll == 0):
        raise ValueError("Native regrouping failed to preserve the complete optimizer update.")
    for key, value in (("documents", len(expected)), ("nonpadding_tokens", observed_tokens),
                       ("nll_tokens", nll), ("reference_tokens", replay)):
        if summary[key] != value:
            raise ValueError("Native plan summary differs from independently verified counts: " + key)
    return plan, summary


def native_tensors(batch, *, device):
    """Return only native model arguments; document identifiers never cross here."""
    import torch

    return {key: torch.tensor(batch[key], dtype=torch.long, device=device)
            for key in ("input_ids", "attention_mask", "position_ids")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--global-batch-packs", type=int, default=32)
    parser.add_argument("--native-token-budget", type=int, default=2048)
    parser.add_argument("--native-max-rows", type=int, default=32)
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
    parser.add_argument("--native-document-gate", type=Path, required=True,
                        help="Passed schema1 native-document batching gate for this exact planner/loader.")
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
    if args.global_batch_packs != 32 or args.native_token_budget < 2048 or args.native_max_rows < 1:
        raise SystemExit("Preserve 32-pack updates; native batches need a positive row limit and >=2048-token budget.")
    native_gate = validate_native_gate(args.native_document_gate, token_budget=args.native_token_budget,
                                      max_rows=args.native_max_rows)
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
    manifest = read_json(args.prepared / "manifest.json")
    if (manifest["model"] != MODEL_ID or manifest["revision"] != MODEL_REVISION
            or native_gate["revision"] != manifest["revision"]):
        raise SystemExit("Native gate or data target another model revision.")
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
    probe_plan, probe_summary = plan_native_update(
        packs[:32], reference_rows[:32], world,
        token_budget=args.native_token_budget, max_rows=args.native_max_rows,
        eos_id=manifest["eos_id"], pad_id=manifest["pad_id"])
    snapshot = source_snapshot()
    config = {
        "schema": 1, "prepared_manifest_sha256": digest(manifest),
        "source_snapshot_sha256": snapshot["sha256"],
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
        "document_attention": "native_causal_2d_attention_one_document_per_row",
        "native_document_gate_sha256": file_digest(args.native_document_gate),
        "native_batch_planner_sha256": native_gate["planner_sha256"],
        "native_loader_sha256": native_gate["loader_sha256"],
        "native_trainer_sha256": native_gate["trainer_sha256"],
        "native_gate_source_sha256": native_gate["gate_sha256"],
        "native_objective_helper_sha256": native_gate["objective_helper_sha256"],
        "qwen_document_isolation_mode": MODE, "master_parameter_dtype": "float32",
        "qwen_numerical_policy": dict(NUMERICAL_POLICY),
        "forward_dtype": "bfloat16",
        "native_token_budget": args.native_token_budget,
        "native_max_rows": args.native_max_rows,
        "native_planner_config": {"token_budget": args.native_token_budget, "max_rows": args.native_max_rows},
        "native_probe_plan_sha256": digest(probe_plan),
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
        atomic_json(args.output / "source-snapshot.json", snapshot)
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
    reference_model.requires_grad_(False)
    reference_model.config.use_cache = False
    # Validate the reference function before changing only its parameter layout.
    probe = probe_plan[rank][0]
    probe_inputs = native_tensors(probe, device=local_rank)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected_reference = reference_model(**probe_inputs, use_cache=False).logits
    reference_model = FSDP(
        reference_model, device_id=local_rank, use_orig_params=True,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_class}),
    ).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sharded_reference = reference_model(**probe_inputs, use_cache=False).logits
    reference_difference = (expected_reference.float() - sharded_reference.float()).abs().max()
    dist.all_reduce(reference_difference, op=dist.ReduceOp.MAX)
    if reference_difference.item() != 0.0:
        raise RuntimeError("Sharding changed the frozen reference's probe logits.")
    if rank == 0:
        atomic_json(args.output / "reference-sharding-validation.json", {
            "status": "passed", "maximum_logit_difference": reference_difference.item(),
            "world_size": world, "reference_dtype": "bfloat16",
            "document_mode": MODE, "native_probe_plan_sha256": digest(probe_plan),
            "native_update_plan_summary": probe_summary,
        })
    del probe_inputs, probe_plan, probe_summary, probe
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
        plan, plan_summary = plan_native_update(
            batch, reference_rows[cursor:end], world,
            token_budget=args.native_token_budget, max_rows=args.native_max_rows,
            eos_id=manifest["eos_id"], pad_id=manifest["pad_id"])
        rank_batches = plan[rank]
        denominator, replay_denominator = plan_summary["nll_tokens"], plan_summary["reference_tokens"]
        del plan
        factor = min((update + 1) / warmup, max(0.0, (total_updates - update) /
                                               max(1, total_updates - warmup)))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * factor
        optimizer.zero_grad(set_to_none=True)
        phase_end("input_and_zero_grad", phase_begin)
        loss_sum = torch.zeros((), device=local_rank)
        kl_sum = torch.zeros((), device=local_rank)
        for native_batch in rank_batches:
            phase_begin = phase_start()
            inputs = native_tensors(native_batch, device=local_rank)
            labels = torch.tensor(native_batch["labels"], dtype=torch.long, device=local_rank)
            mask = torch.tensor(native_batch["reference_mask"], dtype=torch.bool, device=local_rank)
            n = native_batch["nll_tokens"]
            phase_end("tensor_construction", phase_begin)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                phase_begin = phase_start()
                output = model(**inputs, labels=labels if n else None, use_cache=False)
                phase_end("student_forward", phase_begin)
                # Every FSDP rank must participate in the same forward/backward
                # collectives, even when its alignment slot is entirely masked.
                local_loss = output.loss if n else output.logits.float().sum() * 0.0
                # Every rank must enter reference FSDP collectives, including a
                # rank whose current microbatch has no supervised replay tokens.
                phase_begin = phase_start()
                with torch.no_grad():
                    reference_logits = reference_model(**inputs, use_cache=False).logits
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
            del output, local_loss, local_kl, loss, inputs, labels, mask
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
                                         "document_mode": MODE,
                                         "native_forwards_per_rank": len(rank_batches),
                                         "native_plan_summary": plan_summary,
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
