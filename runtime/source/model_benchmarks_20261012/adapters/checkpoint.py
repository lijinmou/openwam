"""Strict, complete checkpoint inventory for once-only random initialization.

The parent creates native-compatible component files. This layer verifies their
identity/coverage and loads state dicts strictly; it never creates huge weights.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
import json
import math
import hashlib
from pathlib import Path
from .contract import MODEL_REVISIONS, file_sha, canonical_sha

REQUIRED_COMPONENTS = {
    "unsupported_model": {"policy", "tokenizer", "normalization"},
    "motus": {"policy", "vae", "text_encoder", "tokenizer", "vlm_processor"},
    "openwam": {"policy", "vae", "text_encoder", "tokenizer", "normalization"},
    "vpp2": {"policy", "vae", "clip", "text_encoder", "tokenizer", "normalization"},
}


def safe_relative(root: Path, relative: str) -> Path:
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts:
        raise ValueError("Checkpoint paths must stay inside its bundle")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Checkpoint symlink escapes its bundle")
    return result


def verify_bundle(root: Path, model: str, *, verify_payload=True, require_complete=True):
    manifest = json.loads((root / "benchmark_checkpoint.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("model") != model:
        raise ValueError("Wrong checkpoint schema/model")
    if manifest.get("git_commit") != MODEL_REVISIONS[model] or manifest.get("initialization") != "native_random":
        raise ValueError("Wrong source revision or initialization policy")
    components = manifest.get("components", [])
    names = [c["name"] for c in components]
    if len(set(names)) != len(names) or not REQUIRED_COMPONENTS[model] <= set(names):
        raise ValueError("Missing or duplicate complete native components")
    seen = {}
    for component in components:
        if not component.get("files"):
            raise ValueError(f"Empty checkpoint component: {component['name']}")
        for entry in component["files"]:
            path = safe_relative(root, entry["path"])
            identity = (entry["size"], entry.get("sha256"))
            if entry["path"] in seen:
                # Self-containedOpenWAM safetensors carries several registered
                # components. Explicit sharedreferences must beidentical; do
                # notduplicate tensofGiB justtosatisfy component labels.
                if seen[entry["path"]] != identity:
                    raise ValueError("Conflicting sharedcheckpoint component file identity")
                continue
            seen[entry["path"]] = identity
            if not path.is_file() or path.stat().st_size != entry["size"]:
                raise ValueError(f"Missing/truncated checkpoint asset: {entry['path']}")
            if len(entry.get("sha256", "")) != 64:
                raise ValueError("Checkpoint file has no integrity identity")
            if verify_payload and file_sha(path) != entry["sha256"]:
                raise ValueError(f"Changed checkpoint asset: {entry['path']}")
    if not manifest.get("tensor_manifest") or not manifest.get("reconstruction"):
        raise ValueError("Checkpoint lacks exact tensor/config/freeze reconstruction evidence")
    if require_complete and manifest["reconstruction"].get("require_initialization_completion_marker"):
        marker = root / "initialization_complete.json"
        if not marker.is_file():
            raise ValueError("Complete native train/inference reconstruction has not passed")
        completion = json.loads(marker.read_text())
        if (completion.get("status") != "COMPLETE_RANDOM_CHECKPOINT_STRICTLY_RELOADED"
                or completion.get("checkpoint_manifest_sha256") != canonical_sha(manifest)):
            raise ValueError("Checkpoint initialization completion marker conflicts")
    return manifest, canonical_sha(manifest)


def component_file(root, manifest, name, *, suffix=None):
    component = next(c for c in manifest["components"] if c["name"] == name)
    paths = [safe_relative(root, f["path"]) for f in component["files"]
             if suffix is None or f["path"].endswith(suffix)]
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {name} {suffix or ''} file")
    return paths[0]


def tensor_manifest(module):
    parameters = dict(module.named_parameters(remove_duplicate=False))
    return {name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                   "numel": tensor.numel(), "requires_grad": bool(parameters[name].requires_grad)
                   if name in parameters else False, "kind": "parameter" if name in parameters else "buffer"}
            for name, tensor in module.state_dict().items()}


def validate_tensor_manifest(module, expected):
    actual = tensor_manifest(module)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        changed = [name for name in expected.keys() & actual.keys() if expected[name] != actual[name]]
        raise ValueError(f"Model/freeze/dtype mismatch missing={missing[:5]}, extra={extra[:5]}, changed={changed[:5]}")
    return {"parameters": sum(p.numel() for p in module.parameters()),
            "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
            "tensor_manifest_sha256": canonical_sha(actual)}


def validate_external_module(module, manifest, name, mode):
    """Non-registered Motus VAE/T5 cannot vanish from freeze/dtype/count audit."""
    by_mode = manifest.get("external_tensor_manifests", {})
    expected = by_mode.get(mode, {}).get(name)
    if expected is None:
        raise ValueError(f"Missing strict external-module tensor audit: {mode}/{name}")
    counts = validate_tensor_manifest(module, expected)
    if counts["trainable"]:
        raise ValueError(f"Native frozen auxiliary was made trainable: {name}")
    return counts


def strict_load_state(module, state):
    current = module.state_dict()
    if set(current) != set(state):
        raise ValueError("Checkpoint keys differ; partial load is forbidden")
    for key, value in current.items():
        if tuple(state[key].shape) != tuple(value.shape) or state[key].dtype != value.dtype:
            raise ValueError(f"Checkpoint tensor shape/precision differs: {key}; "
                             f"saved={tuple(state[key].shape)}/{state[key].dtype}, "
                             f"constructed={tuple(value.shape)}/{value.dtype}")
    has_meta = any(tensor.device.type == "meta" for tensor in current.values())
    result = module.load_state_dict(state, strict=True, assign=has_meta)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError("Strict checkpoint load did not consume all tensors")
    if any(tensor.device.type == "meta" for tensor in module.state_dict().values()):
        raise ValueError("Strict load leftunmaterializedmeta tensors")
    return result


def verify_bundle_cohort(root, model, distributed):
    """One full SHA pass per cohort; every rank checks header, size and digest.

    Full checkpoints can be tens of GiB. Sixteen simultaneous full SHA scans of
    a shared NAS are not additional correctness and starve initialization I/O.
    This runs before the timed workload, using the already initialized group.
    The saved bundle must be immutable; each rank still strictly loads tensors.
    """
    # SHA256 on a cold shared filesystem can take longer than NCCL's 600s
    # training timeout. This CPU-only metadata phase must never enqueue CUDA
    # work or initialize an NCCL communicator while rank0 is still reading.
    group = distributed.new_group(backend="gloo", timeout=timedelta(seconds=7200))
    try:
        message = [None]
        rank = distributed.get_rank()
        print(f"CHECKPOINT_VERIFY rank={rank} CPU_integrity_begin", flush=True)
        if rank == 0:
            try:
                _, digest = verify_bundle(root, model, verify_payload=True)
                message[0] = {"ok": True, "digest": digest}
            except Exception as error:
                message[0] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        distributed.broadcast_object_list(message, src=0, group=group)
        if not message[0]["ok"]:
            raise ValueError("Checkpoint cohort integrity verification failed: " + message[0]["error"])
        manifest, local_digest = None, None
        try:
            manifest, local_digest = verify_bundle(root, model, verify_payload=False)
            local = {"ok": local_digest == message[0]["digest"], "digest": local_digest}
        except Exception as error:
            local = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        peers = [None] * distributed.get_world_size(group=group)
        distributed.all_gather_object(peers, local, group=group)
        if any(not item.get("ok") or item.get("digest") != message[0]["digest"] for item in peers):
            raise ValueError("Ranks are reading different or invalid saved checkpoint manifests")
        print(f"CHECKPOINT_VERIFY rank={rank} CPU_integrity_passed", flush=True)
        return manifest, local_digest
    finally:
        distributed.destroy_process_group(group)


def cpu_batch_digest(batch):
    """Hash actual CPU warmup inputs, never a plan-only identity or CUDA copy.

    Called on only the first four warmup batches outside the measured window.
    Dictionary ordering, tensor storage addresses and worker PIDs are ignored.
    Full decoded pixels/text/state/cached training embeddings are included.
    """
    digest = hashlib.sha256()

    def marker(value):
        digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")).encode())
        digest.update(b"\0")

    def visit(value):
        if hasattr(value, "detach") and hasattr(value, "device"):
            import torch
            if value.device.type != "cpu":
                raise ValueError("Input digest must not cause GPU-to-CPU work")
            array = value.detach().contiguous()
            marker(["tensor", str(array.dtype), list(array.shape)])
            digest.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif type(value).__module__.startswith("numpy") and hasattr(value, "dtype"):
            import numpy as np
            if not hasattr(value, "shape") or value.shape == ():
                visit(value.item())
                return
            marker(["numpy", str(value.dtype), list(value.shape)])
            digest.update(np.ascontiguousarray(value).tobytes())
        elif hasattr(value, "mode") and hasattr(value, "tobytes") and hasattr(value, "size"):
            marker(["image", value.mode, list(value.size)])
            digest.update(value.tobytes())
        elif isinstance(value, Mapping):
            # HF BatchFeature/BatchEncoding are mappings, not dict subclasses.
            # Keep the original marker so existing dict input hashes do not
            # change; container class/order must not change tensor identity.
            marker(["dict", sorted(value)])
            for key in sorted(value):
                marker(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            marker([type(value).__name__, len(value)])
            for item in value:
                visit(item)
        elif isinstance(value, Path):
            marker(["path", str(value)])
        elif value is None or isinstance(value, (bool, str, int, float)):
            marker([type(value).__name__, value])
        else:
            raise TypeError(f"Unsupported warmup input type, do not use address-dependent repr: {type(value)}")

    visit(batch)
    return digest.hexdigest()

