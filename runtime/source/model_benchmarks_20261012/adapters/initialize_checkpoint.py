"""Once-only complete native random checkpoints, CPU-only and restart-safe.

Native constructors/initializers set every model's original structure. Frozen
encoders are saved too. No fake features, pretrained weight download, removed
module, lower precision or benchmark GPU work occurs here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import inspect
import json
import os
from pathlib import Path
import shutil
import time

from .checkpoint import tensor_manifest, strict_load_state, verify_bundle
from .contract import MODEL_REVISIONS, canonical_sha, file_sha
from .legacy import ROOT
from .native_factory import activate_repo, make_model, read_state


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


@contextmanager
def default_dtype(dtype):
    import torch
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def finite_model(module):
    """Complete finite scan in bounded CPU chunks, no multi-GB boolean tensor."""
    import torch
    count = 0
    for tensor in module.state_dict().values():
        if tensor.device.type != "cpu":
            raise ValueError("Initialization must be complete CPU tensors")
        if tensor.is_floating_point() or tensor.is_complex():
            flat = tensor.reshape(-1)
            for start in range(0, flat.numel(), 4_000_000):
                if not bool(torch.isfinite(flat[start:start + 4_000_000]).all()):
                    raise ValueError("Native random initializer produced non-finite tensor")
        count += tensor.numel()
    return count


def save_native(path, module, seed, *, safetensors=False):
    import torch
    receipt = path.with_suffix(path.suffix + ".receipt.json")
    manifest = tensor_manifest(module)
    identity = {"initialization": "native_random", "seed": seed,
                "tensor_manifest_sha256": canonical_sha(manifest)}
    print(json.dumps({"phase": "verify_or_save_component", "file": str(path),
                      "parameters": sum(p.numel() for p in module.parameters()),
                      "time": time.time()}), flush=True)
    if path.exists():
        old = json.loads(receipt.read_text())
        if any(old.get(k) != v for k, v in identity.items()) or file_sha(path) != old["sha256"]:
            raise ValueError("Existing complete random component conflicts; preserve, do not overwrite")
        strict_load_state(module, read_state(path))
        return old, manifest
    if receipt.exists() or path.with_suffix(path.suffix + ".partial").exists():
        raise ValueError("Unfinished component exists; preserve evidence and choose explicit recovery")
    path.parent.mkdir(parents=True, exist_ok=True)
    scanned = finite_model(module)
    temporary = path.with_suffix(path.suffix + ".partial")
    if safetensors:
        # Call the original native saver, not a remapped/pruned state dict.
        module.save_checkpoint(str(temporary))
    else:
        torch.save(module.state_dict(), temporary)
    temporary.replace(path)
    saved = {**identity, "size": path.stat().st_size, "sha256": file_sha(path),
             "finite_state_elements_scanned": scanned, "CPU_only": True,
             "parameter_count": sum(p.numel() for p in module.parameters()),
             "trainable_parameter_count": sum(p.numel() for p in module.parameters() if p.requires_grad),
             "saved_at": time.time()}
    strict_load_state(module, read_state(path))
    saved["strict_saved_state_load"] = True
    atomic(receipt, saved)
    print(json.dumps({"phase": "component_verified", "file": str(path),
                      "bytes": saved["size"], "time": time.time()}), flush=True)
    return saved, manifest


def copy_resources(source, destination, *, skip=()):
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.rglob("*"):
        if not path.is_file() or path.name.endswith(".partial") or str(path.relative_to(source)) in skip:
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if file_sha(target) != file_sha(path):
                raise ValueError("Existing checkpoint config/tokenizer conflicts")
        else:
            shutil.copy2(path, target)


def component(root, name, paths):
    return {"name": name, "files": [{"path": str(path.relative_to(root)), "size": path.stat().st_size,
            "sha256": file_sha(path)} for path in paths]}


def files(directory):
    return sorted(p for p in directory.rglob("*") if p.is_file() and not p.name.endswith(".partial"))


def initialize_motus(root, resources, seed):
    import torch
    from omegaconf import OmegaConf
    repo = activate_repo("motus", ROOT)
    from wan.modules.vae2_2 import WanVAE_
    from wan.modules.t5 import umt5_xxl
    from models.motus import Motus, MotusConfig
    native = root / "native"
    copy_resources(resources / "files/Wan-AI/Wan2.2-TI2V-5B", native / "wan", skip=("config.json",))
    copy_resources(resources / "files/Qwen/Qwen3-VL-2B-Instruct", native / "vlm")
    # HF config metadata is not accepted by the native WanModel constructor.
    wan_path = native / "wan/config.json"
    data = json.loads((resources / "files/Wan-AI/Wan2.2-TI2V-5B/config.json").read_text())
    metadata_keys = {k: data.pop(k) for k in list(data) if k.startswith("_")}
    if metadata_keys:
        atomic(native / "wan/HF_config_metadata.json", metadata_keys)
    if wan_path.exists() and json.loads(wan_path.read_text()) != data:
        raise ValueError("Native architecture config conflicts on restart")
    atomic(wan_path, data)
    torch.manual_seed(seed + 1)
    vae = WanVAE_(z_dim=48, dim=160, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                  attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0).eval().requires_grad_(False)
    vae_path = native / "wan/Wan2.2_VAE.pth"
    _, vae_manifest = save_native(vae_path, vae, seed + 1)
    del vae; gc.collect()
    torch.manual_seed(seed + 2)
    text = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device="cpu").eval().requires_grad_(False)
    text_path = native / "wan/models_t5_umt5-xxl-enc-bf16.pth"
    _, text_manifest = save_native(text_path, text, seed + 2)
    del text; gc.collect()
    cfg = OmegaConf.load(repo / "configs/robotwin.yaml")
    cfg.dataset.data_mode = "clean"
    cfg.model.load_pretrained_backbones = False
    cfg.model.wan.config_path = str(native / "wan")
    cfg.model.wan.checkpoint_path = str(native / "wan")
    cfg.model.wan.vae_path = str(vae_path)
    cfg.model.vlm.checkpoint_path = str(native / "vlm")
    from .config_builders import motus_config_kwargs
    kwargs = motus_config_kwargs(cfg)
    kwargs.update(device="cpu", load_pretrained_backbones=False)
    torch.manual_seed(seed + 3)
    model = Motus(MotusConfig(**kwargs))
    model.video_model.vae.model.eval().requires_grad_(False)
    policy = native / "policy.pt"
    _, policy_manifest = save_native(policy, model, seed + 3)
    cfg_path = root / "native_config.yaml"
    OmegaConf.save(cfg, cfg_path)
    relative_kwargs = dict(kwargs)
    for key in ("wan_config_path", "wan_checkpoint_path", "vae_path", "vlm_checkpoint_path"):
        relative_kwargs[key] = str(Path(relative_kwargs[key]).relative_to(root))
    result = {"tensor_manifest": policy_manifest,
              "external_tensor_manifests": {"train": {"vae": vae_manifest},
                                            "inference": {"vae": vae_manifest, "text_encoder": text_manifest}},
              "reconstruction": {"native_config": "native_config.yaml", "cpu_construction_verified": True,
                  "motus_config": relative_kwargs, "text_encoder_checkpoint": str(text_path.relative_to(root)),
                  "tokenizer_dir": "native/wan/google/umt5-xxl", "vlm_processor_dir": "native/vlm",
                  "state_bindings": [{"module": "", "path": "native/policy.pt"}]},
              "components": [component(root, "policy", [policy, cfg_path]), component(root, "vae", [vae_path]),
                  component(root, "text_encoder", [text_path]),
                  component(root, "tokenizer", files(native / "wan/google/umt5-xxl")),
                  component(root, "vlm_processor", files(native / "vlm"))]}
    del model; gc.collect()
    return result


def initialize_openwam(root, resources, seed):
    import torch
    from omegaconf import OmegaConf, open_dict
    activate_repo("openwam", ROOT)
    native = root / "native"
    resource = resources / "files/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo"
    copy_resources(resource, native, skip=("config.yaml",))
    cfg = OmegaConf.load(resource / "config.yaml")
    with open_dict(cfg):
        cfg.training.initialize_model_on_cpu = True
        cfg.model.video_backbone.device = "cpu"
    OmegaConf.save(cfg, native / "config.yaml")
    from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
    torch.manual_seed(seed + 11)
    _, model, _ = build_architecture_from_ckpt_dir(str(native), weights_required=False)
    model.freeze_modules(list(cfg.model.freeze))
    model.set_dtype_device(torch.bfloat16, torch.device("cpu"))
    model.init_training_schedulers(1000)
    policy = native / "checkpoint_step_000000.safetensors"
    _, tensors = save_native(policy, model, seed + 11, safetensors=True)
    cfg_path = root / "native_config.yaml"
    OmegaConf.save(cfg, cfg_path)
    result = {"tensor_manifest": tensors, "reconstruction": {"native_config": "native_config.yaml",
                  "cpu_construction_verified": True, "native_dir": "native",
                  "state_bindings": [{"module": "", "path": "native/checkpoint_step_000000.safetensors"}]},
              "components": [component(root, "policy", [policy, cfg_path]), component(root, "vae", [policy]),
                  component(root, "text_encoder", [policy]), component(root, "tokenizer", files(native / "tokenizer")),
                  component(root, "normalization", [native / "normalization_stats.npy"])]}
    del model; gc.collect()
    return result


def initialize_vpp2(root, resources, seed):
    import torch
    from omegaconf import OmegaConf, open_dict
    from hydra.utils import instantiate
    repo = activate_repo("vpp2", ROOT)
    from vpp2.models.wan21_14b.wan_video_vae import WanVideoVAE
    from vpp2.models.wan21_14b.wan_video_clip import WanImageEncoderCLIP
    from vpp2.models.wan21_14b.wan_video_text_encoder import WanTextEncoder, init_weights
    native = root / "native/wan"
    source = resources / "files/Haodong082399/VPP2/checkpoints/Wan2.1-I2V-14B-480P"
    copy_resources(source, native)
    auxiliary = []
    for index, (factory, name, dtype) in enumerate((
        (lambda: WanVideoVAE(z_dim=16), "Wan2.1_VAE.pth", torch.float32),
        (WanImageEncoderCLIP, "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", torch.float16),
        (WanTextEncoder, "models_t5_umt5-xxl-enc-bf16.pth", torch.bfloat16))):
        torch.manual_seed(seed + 21 + index)
        with default_dtype(dtype):
            module = factory().to(dtype=dtype).eval().requires_grad_(False)
            if index == 2:
                # Native source exposes but deliberately skips its initializer
                # only for pretrained loads. Random initialization invokes it.
                module.apply(init_weights)
        path = native / name
        save_native(path, module, seed + 21 + index)
        auxiliary.append(path)
        del module; gc.collect()
    cfg = OmegaConf.load(repo / "configs/robodojo/train_100k.yaml")
    with open_dict(cfg):
        cfg.paths.wan = str(native)
        cfg.paths.video_init = None
        cfg.paths.action_init = None
        cfg.model.skip_dit_load_from_pretrain = True
        cfg.model.load_text_encoder = True
        cfg.model.redirect_common_files = False
        cfg.benchmark_native_scheduler_steps_per_update = 1
    torch.manual_seed(seed + 24)
    model = instantiate(cfg.model, device="cpu", model_dtype=torch.bfloat16)
    model.eval().requires_grad_(False)
    model.set_train_mode("joint")
    model.dit.train().requires_grad_(True)
    model.proprio_encoder.train().requires_grad_(True)
    core = root / "native/policy.pt"
    # Keep T5 as one separately reusable component, not a second policy copy.
    text = model.text_encoder
    model.text_encoder = None
    _, training_tensors = save_native(core, model, seed + 24)
    model.text_encoder = text
    inference_tensors = tensor_manifest(model)
    cfg_path = root / "native_config.yaml"
    OmegaConf.save(cfg, cfg_path)
    train_bindings = [{"module": "", "path": "native/policy.pt"}]
    # Strict root state differs only by the complete online frozen text module.
    inference_bindings = [{"module": "", "path": "native/policy.pt", "exclude_native_auxiliary": "text_encoder"}]
    norm = root / "native/normalization_ee16.json"
    shutil.copy2(repo / "configs/robodojo/normalization_ee16.json", norm)
    result = {"tensor_manifest": {"train": training_tensors, "inference": inference_tensors},
              "reconstruction": {"native_config": "native_config.yaml", "cpu_construction_verified": True,
                  "vpp2_asset_paths": {"model_id": "native/wan", "tokenizer_model_id": "native/wan/google/umt5-xxl"},
                  "state_bindings": {"train": train_bindings, "inference": inference_bindings},
                  "vpp2_complete_inference_root_load": True,
                  "native_scheduler_audit": "Accelerator(step_scheduler_with_optimizer=False); exactly_one_LR_step_per_update"},
              "components": [component(root, "policy", [core, cfg_path]), component(root, "vae", [auxiliary[0]]),
                  component(root, "clip", [auxiliary[1]]), component(root, "text_encoder", [auxiliary[2]]),
                  component(root, "tokenizer", files(native / "google/umt5-xxl")),
                  component(root, "normalization", [norm])]}
    del model, text; gc.collect()
    return result


def initialize(model, output, resources, seed):
    import torch
    if torch.cuda.is_initialized():
        raise ValueError("Checkpoint preparation must not initialize CUDA")
    # Also required when resuming from an already saved manifest in a fresh
    # process: the construction branch may be skipped on that path.
    activate_repo(model, ROOT)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "initialization.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = output / "benchmark_checkpoint.json"
    verified = json.loads((resources / "verified.json").read_text())
    if verified.get("status") != "ALL_SMALL_RESOURCES_VERIFIED":
        raise ValueError("Strict small-resource verification is required")
    identity = {"PID": os.getpid(), "started": time.time(), "model": model, "seed": seed,
                "script": str(Path(__file__).resolve()), "GPU_used": False, "CPU_only": True}
    previous_identity = output / "initialization_identity.json"
    if previous_identity.exists():
        atomic(output / f"initialization_identity_before_{os.getpid()}.json",
               json.loads(previous_identity.read_text()))
    atomic(output / "initialization_identity.json", identity)
    print(json.dumps({"phase": "initializing", **identity}), flush=True)
    if manifest_path.exists():
        result = verify_bundle(output, model, require_complete=False)[0]
        if result["seed"] != seed:
            raise ValueError("Initialization seed changed on restart")
    else:
        result = {"schema_version": 1, "model": model, "git_commit": MODEL_REVISIONS[model],
                  "initialization": "native_random", "seed": seed,
                  **globals()[f"initialize_{model}"](output, resources, seed)}
        result["reconstruction"]["require_initialization_completion_marker"] = True
        atomic(manifest_path, result)
        verify_bundle(output, model, require_complete=False)
    # Verify the actual benchmark reconstruction once, not just serialization.
    for mode in ("train", "inference"):
        proof_path = output / f"strict_reconstruction_{mode}.json"
        if proof_path.exists():
            old = json.loads(proof_path.read_text())
            if old.get("checkpoint_manifest_sha256") != canonical_sha(result):
                raise ValueError("Old strict reconstruction proof conflicts")
            continue
        print(json.dumps({"phase": "strict_reconstruction", "model": model,
                          "mode": mode, "time": time.time()}), flush=True)
        actual, cfg, counts = make_model(model, output, result, mode)
        finite_model(actual)
        atomic(proof_path, {"status": "STRICT_RECONSTRUCTION_PASSED",
            "model": model, "mode": mode, "counts": counts, "checkpoint_manifest_sha256": canonical_sha(result),
            "GPU_used": False, "CPU_only": True})
        del actual; gc.collect()
    atomic(output / "initialization_complete.json", {"status": "COMPLETE_RANDOM_CHECKPOINT_STRICTLY_RELOADED",
        "model": model, "completed": time.time(), "checkpoint_manifest_sha256": canonical_sha(result), "GPU_used": False})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("motus", "openwam", "vpp2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    result = initialize(args.model, args.output, args.resources, args.seed)
    print(json.dumps({"model": args.model, "manifest_sha256": canonical_sha(result)}))


if __name__ == "__main__":
    main()
