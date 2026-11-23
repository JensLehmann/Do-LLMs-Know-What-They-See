"""Inference-only, fail-closed selection of already-qualified Triton configs.

Draft for root review. This changes no model method, tensor operation, prompt or
score. It replaces Autotuner.run's *selection* only: exact admitted configs are
inserted, then the original native Autotuner.run executes unchanged. No kernel
benchmark or disk-config lookup can be reached on an unadmitted invocation.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
from types import MappingProxyType


class PolicyError(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_record(config):
    fields = ("kwargs", "num_warps", "num_stages", "num_ctas", "maxnreg", "ir_override")
    record = {name: getattr(config, name, None) for name in fields}
    record["pre_hook"] = None
    if getattr(config, "pre_hook", None) is not None or record["ir_override"] is not None:
        raise PolicyError("Config hooks/IR overrides are outside this policy.")
    canonical(record)
    return record


def runtime_key(tuner, args, kwargs):
    # Byte-for-byte logical equivalent of Triton3.7.1 Autotuner.run key building.
    all_args = {**dict(zip(tuner.arg_names, args)), **kwargs}
    tracked = {k: v for k, v in all_args.items() if k in tuner.arg_names}
    key = [tracked[k] for k in tuner.keys if k in tracked]
    key.extend(str(v.dtype) for v in tracked.values() if hasattr(v, "dtype"))
    # Native keys are flat primitives; reject objects or nested structures.
    if not all(type(v) in (str, int, float, bool, type(None)) for v in key):
        raise PolicyError("Unsupported runtime tuning key.")
    canonical(key)
    return key


def describe_tuner(tuner):
    """Stable native source identity, without executing a kernel."""
    from triton.runtime.jit import JITFunction
    fn = tuner.fn
    visited = set()
    while not isinstance(fn, JITFunction):
        if id(fn) in visited or not hasattr(fn, "fn"):
            raise PolicyError("Cannot identify native JIT function.")
        visited.add(id(fn))
        fn = fn.fn
    pyfn = fn.fn
    path = inspect.getsourcefile(pyfn)
    if not path:
        raise PolicyError("No kernel source file.")
    return {
        "kernel_id": f"{pyfn.__module__}:{pyfn.__name__}",
        "source_file_sha256": file_hash(path),
        "jit_source_sha256": hashlib.sha256(fn.src.encode()).hexdigest(),
        "keys": list(tuner.keys),
        "arg_names": list(tuner.arg_names),
        "candidate_configs_sha256": digest([config_record(c) for c in tuner.configs]),
    }


def validate_policy(policy):
    if policy.get("schema") != 1 or policy.get("status") != "frozen_for_native_inference_validation":
        raise PolicyError("Require a separately reviewed frozen validation policy; draft rejected.")
    if policy.get("scope") != "qwen_native_inference_only":
        raise PolicyError("Wrong numerical policy scope.")
    if not policy.get("kernels") or not isinstance(policy["kernels"], list):
        raise PolicyError("No qualified kernel entries.")
    seen = set()
    for kernel in policy["kernels"]:
        identity = kernel["identity"]
        kid = identity["kernel_id"]
        if kid in seen:
            raise PolicyError("Duplicate kernel identity.")
        seen.add(kid)
        entries = kernel["entries"]
        if not entries:
            raise PolicyError("No qualified keys.")
        keyset = set()
        for entry in entries:
            key = entry["key"]
            if not isinstance(key, list) or not all(type(v) in (str, int, float, bool, type(None)) for v in key):
                raise PolicyError("Invalid serialized tuning key.")
            serial = canonical(key)
            if serial in keyset:
                raise PolicyError("Duplicate logical key.")
            keyset.add(serial)
            config = entry["config"]
            if config.get("pre_hook") is not None or config.get("ir_override") is not None:
                raise PolicyError("Unsupported config hook or IR override.")
            if not isinstance(config.get("kwargs"), dict):
                raise PolicyError("Missing config kwargs.")
            if any(type(config.get(k)) is not int or config[k] <= 0 for k in ("num_warps", "num_stages", "num_ctas")):
                raise PolicyError("Invalid kernel launch config.")
    return policy


def load_policy(path, expected_sha256):
    if file_hash(path) != expected_sha256:
        raise PolicyError("Policy file hash mismatch.")
    return validate_policy(json.loads(Path(path).read_text()))


class SelectionGuard:
    """Pure selection layer; fake native classes make its contracts CPU-testable."""
    def __init__(self, policy, config_factory, describer=describe_tuner, inference_check=lambda: True):
        self.policy = validate_policy(policy)
        self.factory = config_factory
        self.describer = describer
        self.inference_check = inference_check
        self.kernels = {k["identity"]["kernel_id"]: k for k in policy["kernels"]}
        self.bound = {}
        self.calls = Counter()
        self.closed = False

    def invoke(self, native_run, tuner, args, kwargs):
        if self.closed:
            raise PolicyError("Numerical policy context has already ended.")
        if not self.inference_check():
            raise PolicyError("Numerical policy is restricted to inference without gradients.")
        binding = self.bound.get(id(tuner))
        if binding is None:
            identity = self.describer(tuner)
            kid = identity["kernel_id"]
            spec = self.kernels.get(kid)
            if spec is None or identity != spec["identity"]:
                raise PolicyError(f"Unqualified kernel/source/candidate set: {kid}")
        else:
            identity, spec = binding["identity"], binding["spec"]
            kid = identity["kernel_id"]
            if (tuner.fn is not binding["fn"] or list(tuner.keys) != identity["keys"]
                    or list(tuner.arg_names) != identity["arg_names"]
                    or tuple(map(id, tuner.configs)) != binding["candidate_ids"]):
                raise PolicyError("Native kernel or candidate list changed after qualification.")
        key = runtime_key(tuner, args, kwargs)
        serial = canonical(key)
        entries = {canonical(e["key"]): e for e in spec["entries"]}
        if serial not in entries:
            raise PolicyError(f"Unseen key rejected before native selection: {kid} {serial}")
        record = entries[serial]["config"]
        candidates = {canonical(config_record(c)): c for c in tuner.configs}
        if canonical(record) not in candidates:
            raise PolicyError(f"Config is absent from native candidate set: {kid}")
        cfg = candidates[canonical(record)]
        if tuner.early_config_prune is not None:
            admitted = tuner.early_config_prune(list(tuner.configs), dict(zip(tuner.arg_names, args)), **kwargs)
            if canonical(record) not in {canonical(config_record(c)) for c in admitted}:
                raise PolicyError(f"Qualified config pruned for actual invocation: {kid}")
        if id(tuner) not in self.bound:
            cache = {}
            for entry in spec["entries"]:
                config = self.factory(**entry["config"])
                if config_record(config) != entry["config"]:
                    raise PolicyError("Native Config serialization changed.")
                cache[tuple(entry["key"])] = config
            original_cache = tuner.cache
            tuner.cache = MappingProxyType(cache)
            self.bound[id(tuner)] = {"cache": tuner.cache, "original_cache": original_cache,
                "tuner": tuner, "identity": identity, "spec": spec, "fn": tuner.fn,
                "candidate_ids": tuple(map(id, tuner.configs))}
        elif tuner.cache is not self.bound[id(tuner)]["cache"]:
            raise PolicyError("Qualified in-memory config cache was replaced.")
        if config_record(tuner.cache[tuple(key)]) != record:
            raise PolicyError("Qualified config cache was mutated.")
        if len(tuner.configs) == 1 and config_record(tuner.configs[0]) != record:
            raise PolicyError("Singleton native path differs from qualified config.")
        result = native_run(tuner, *args, **kwargs)
        if tuner.cache is not self.bound[id(tuner)]["cache"] or config_record(tuner.best_config) != record:
            raise PolicyError("Native selection departed from qualified config.")
        self.calls[(kid, serial)] += 1
        return result

    def restore_caches(self):
        """Restore the exact prior objects, even after a guarded invocation fails."""
        for binding in self.bound.values():
            binding["tuner"].cache = binding["original_cache"]
        self.bound.clear()
        self.closed = True

    def receipt(self):
        return {"schema": 1, "policy_content_sha256": digest(self.policy),
                "unseen_keys_allowed": False, "online_autotuning_allowed": False,
                "calls": [{"kernel_id": k, "key": json.loads(key), "count": n}
                          for (k, key), n in sorted(self.calls.items())]}

def validate_device(policy, actual):
    expected = policy.get("device")
    if expected != {"name": "NVIDIA H200", "capability": [9, 0]}:
        raise PolicyError("Policy must explicitly bind the qualified H200/CC9.0 device.")
    if actual != expected:
        raise PolicyError(f"Unqualified CUDA device: {actual}")


@contextmanager
def installed_policy(path, expected_sha256):
    """Wrap every native Autotuner, including newly imported FLA subclasses.

    FLA's config lookup must be disabled: the immutable exact-key cache is the
    sole source. Triton's disk cache is bypassed by prepopulation, and missing
    keys fail before native_run. Leave both library/model implementations intact.
    """
    import importlib
    import importlib.metadata
    import torch
    import triton
    from triton.runtime.autotuner import Autotuner
    from fla.ops.utils.cache import FLA_CACHE_MODE, FlaCacheMode
    policy = load_policy(path, expected_sha256)
    expected_runtime = policy["runtime"]
    actual = {"torch": torch.__version__, "triton": triton.__version__,
              "fla-core": importlib.metadata.version("fla-core"),
              "transformers": importlib.metadata.version("transformers")}
    if actual != expected_runtime:
        raise PolicyError(f"Runtime mismatch: {actual}")
    if not torch.cuda.is_available():
        raise PolicyError("Qualified CUDA device unavailable.")
    device_index = torch.cuda.current_device()
    actual_device = {"name": torch.cuda.get_device_name(device_index),
                     "capability": list(torch.cuda.get_device_capability(device_index))}
    validate_device(policy, actual_device)
    runtime_sources = policy.get("runtime_sources", {})
    if not runtime_sources or "triton.runtime.autotuner" not in runtime_sources or "fla.ops.utils.cache" not in runtime_sources:
        raise PolicyError("Missing native selection implementation hashes.")
    for module_name, expected in runtime_sources.items():
        module = importlib.import_module(module_name)
        if not module.__file__ or file_hash(module.__file__) != expected:
            raise PolicyError(f"Native runtime source mismatch: {module_name}")
    if (torch.backends.cuda.matmul.allow_tf32
            or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction):
        raise PolicyError("Existing BF16/TF32 inference policy differs; no automatic changes allowed.")
    if FLA_CACHE_MODE is not FlaCacheMode.DISABLED:
        raise PolicyError("Require FLA_CACHE_MODE=disabled; exact policy cache is authoritative.")
    if policy.get("helper_sha256") != file_hash(__file__):
        raise PolicyError("Pinning helper hash mismatch.")
    guard = SelectionGuard(policy, triton.Config,
                           inference_check=lambda: not torch.is_grad_enabled())
    with _guard_autotuner(Autotuner, guard):
        yield guard


@contextmanager
def _guard_autotuner(Autotuner, guard):
    """Lifecycle separated from CUDA imports for direct CPU contract tests."""
    if getattr(Autotuner.run, "_qwen_selection_guard", False):
        raise PolicyError("Numerical policy already installed.")
    native = Autotuner.run
    def checked_run(tuner, *args, **kwargs):
        return guard.invoke(native, tuner, args, kwargs)
    checked_run._qwen_selection_guard = True
    Autotuner.run = checked_run
    try:
        yield guard
    finally:
        replaced = Autotuner.run is not checked_run
        try:
            guard.restore_caches()
        finally:
            Autotuner.run = native
        if replaced:
            raise PolicyError("Autotuner.run was replaced while policy was active.")
