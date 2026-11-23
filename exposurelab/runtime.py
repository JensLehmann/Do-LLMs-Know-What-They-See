"""Shared model loading and input construction; imported only on a model host."""

from pathlib import Path
import re

from .io import digest, read_json
from .checkpoints import verify_model_files


def model_identity(model: str, revision: str | None) -> dict:
    path = Path(model)
    if path.is_dir():
        provenance_path = path / "experiment-provenance.json"
        if not provenance_path.exists():
            raise ValueError("Local model requires an experiment-provenance.json from completed training.")
        provenance = read_json(provenance_path)
        if provenance.get("status") != "complete":
            raise ValueError("Only completed, dose-validated local models may enter this evaluator.")
        verify_model_files(path, provenance.get("model_files_sha256", {}))
        return {"path": str(path.resolve()), "experiment_provenance_sha256": digest(provenance)}
    if revision is None or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Hub models require an immutable 40-character commit SHA.")
    return {"model": model, "revision": revision}


def load_model(model: str, revision: str | None, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    identity = model_identity(model, revision)
    kwargs = {"trust_remote_code": False}
    if "revision" in identity:
        kwargs["revision"] = revision
    else:
        kwargs["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(model, **kwargs)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    loaded = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=dtype, attn_implementation="sdpa", **kwargs
    ).to(device).eval()
    return loaded, tokenizer, identity


def prompt_tokens(tokenizer, text: str, mode: str) -> list[int]:
    if mode == "chat":
        if not tokenizer.chat_template:
            raise ValueError("Chat mode requested but this tokenizer has no chat template.")
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
    if mode == "completion":
        return tokenizer.encode(text + "\nAnswer:", add_special_tokens=True)
    raise ValueError("Unknown prompt format.")


def check_confirmation_gate(tasks: list[dict], protocol_path: Path | None) -> None:
    is_main_test = any(row["unit_id"].startswith("confirmatory:") and row["split"] == "test"
                       for row in tasks)
    if not is_main_test:
        return
    if protocol_path is None:
        raise ValueError("Confirmatory test inference requires the frozen protocol.")
    protocol = read_json(protocol_path)
    if protocol.get("status") != "frozen" or not protocol.get("pilot_report_sha256"):
        raise ValueError("Protocol must be frozen after an auditable pilot report.")
    if not protocol.get("primary_analysis") or not protocol.get("exclusions"):
        raise ValueError("Frozen protocol must specify analyses and exclusions.")
