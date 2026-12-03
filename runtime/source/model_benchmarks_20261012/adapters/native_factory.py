"""Build/load pinned native classes from complete saved random checkpoints.

All large assets are supplied by the once-only initialization job, never fetched
by a benchmark rank. Construction remains CPU-first; precision exceptions and
freeze sets are verified from the saved tensor manifest before placement.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from .checkpoint import safe_relative, strict_load_state, validate_tensor_manifest, validate_external_module
from .contract import MODEL_REVISIONS
from .actions_only import bind_actions_only
from .output_boundary import bind_output_boundary, finish_output
from .native_calls import disabled_inference_optimizations, vpp2_inference_kwargs


def activate_repo(model, root):
    repo = root / "model_benchmarks_20261012" / "repos" / model
    # A packaged archive carries repository_revision.json rather than .git.
    if (repo / ".git").exists():
        actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True)
        if dirty:
            raise ValueError(f"Native model repository is dirty: {model}")
    else:
        actual = json.loads((repo / "repository_revision.json").read_text())["git_commit"]
    if actual != MODEL_REVISIONS[model]:
        raise ValueError("Native model revision differs")
    target = repo / "src" if model == "vpp2" else repo
    paths = [target]
    if model == "motus":
        # models.motus adds this itself, but auxiliary-first initialization
        # imports wan before models.motus. Every entry point needs the same
        # pinned vendored package, not a separately installed WAN version.
        vendored = repo / "bak"
        if not (vendored / "wan/__init__.py").is_file():
            raise ValueError("Pinned Motus vendored WAN package is missing")
        paths.append(vendored)
    for path in reversed(paths):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    return repo


def read_state(path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    import torch
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def apply_state_bindings(model, root, manifest, mode):
    """Explicit native submodules permit separate auxiliary and policy files.

    Entries are {module: dotted.native.attr, path: file, state_key: optional}.
    No prefix-remapping, skipped keys, downcast or invented zero tensor.
    """
    bindings = manifest["reconstruction"].get("state_bindings", [])
    if isinstance(bindings, dict):
        if set(bindings) != {"train", "inference"}:
            raise ValueError("Mode-specific strict checkpoint bindings require both train/inference")
        bindings = bindings[mode]
    if not bindings:
        raise ValueError("Saved random checkpoint needs strict state bindings")
    for binding in bindings:
        owner = model
        if binding["module"]:
            for attr in binding["module"].split("."):
                owner = getattr(owner, attr)
        state = read_state(safe_relative(root, binding["path"]))
        if binding.get("state_key"):
            state = state[binding["state_key"]]
        exclude = binding.get("exclude_native_auxiliary")
        if exclude:
            if not (mode == "inference" and manifest["model"] == "vpp2"
                    and exclude == "text_encoder" and binding["module"] == ""
                    and manifest["reconstruction"].get("vpp2_complete_inference_root_load")):
                raise ValueError("Only the separately strictly-loaded complete VPP2 online T5 may be external")
            auxiliary = owner.text_encoder
            if auxiliary is None or any(p.requires_grad for p in auxiliary.parameters()):
                raise ValueError("VPP2 complete frozen online T5 is absent/trainable")
            owner.text_encoder = None
            try:
                strict_load_state(owner, state)
            finally:
                owner.text_encoder = auxiliary
        else:
            strict_load_state(owner, state)


def make_model(model_name, bundle, manifest, mode, *, batch_size=None):
    from omegaconf import OmegaConf
    import torch
    reconstruction = manifest["reconstruction"]
    if not reconstruction.get("cpu_construction_verified"):
        raise ValueError("Native CPU construction needs its initialization audit before GPU deployment")
    cfg = OmegaConf.load(safe_relative(bundle, reconstruction["native_config"]))
    if model_name == 'unsupported_model':
        from .unsupported_model_native import runtime_config, bind_prepared
        from unsupported_legacy.models import build_model_from_unsupported_legacy_config
        cfg = runtime_config(bundle,manifest)
        model = build_model_from_unsupported_legacy_config(cfg)
        model.set_compute_dtype(torch.bfloat16 if mode=='train' else torch.float32)
        bind_prepared(model)
    elif model_name == "motus":
        from models.motus import Motus, MotusConfig
        kwargs = dict(reconstruction["motus_config"])
        if batch_size is not None:
            kwargs["batch_size"] = int(batch_size)
        kwargs.update(device="cpu", load_pretrained_backbones=False)
        for key in ("wan_config_path", "vae_path", "vlm_checkpoint_path"):
            kwargs[key] = str(safe_relative(bundle, kwargs[key]))
        kwargs["wan_checkpoint_path"] = kwargs["wan_config_path"]
        model = Motus(MotusConfig(**kwargs))
        # Auxiliary VAE is a non-Module wrapper in the native Motus class.
        model.video_model.vae.model.eval().requires_grad_(False)
    elif model_name == "openwam":
        from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
        from omegaconf import open_dict
        with open_dict(cfg):
            OmegaConf.update(cfg, "model.video_backbone.device", "cpu", force_add=True)
            OmegaConf.update(cfg, "training.initialize_model_on_cpu", True, force_add=True)
        _, model, _ = build_architecture_from_ckpt_dir(
            str(safe_relative(bundle, reconstruction["native_dir"])), weights_required=True, override_cfg=cfg)
        # The native loader constructs some non-meta layers in FP32; its
        # training/deploy caller normally performs dtype placement afterwards.
        # Match initialization's native BF16 placement before strict binding,
        # including backbone-owned precision exceptions. Never relax checks.
        if cfg.training.mixed_precision != "bf16":
            raise ValueError("Approved OpenWAM workload requires native BF16 mixed precision")
        model.set_dtype_device(torch.bfloat16, torch.device("cpu"))
        model.freeze_modules(list(cfg.model.freeze))
        model.init_training_schedulers(1000)
        model.set_training_runtime(
            use_gradient_checkpointing=bool(cfg.training.use_gradient_checkpointing),
            use_gradient_checkpointing_offload=bool(cfg.training.use_gradient_checkpointing_offload),
            max_timestep_boundary=float(cfg.training.max_timestep_boundary),
            min_timestep_boundary=float(cfg.training.min_timestep_boundary))
    else:
        from hydra.utils import instantiate
        from omegaconf import open_dict
        with open_dict(cfg):
            for key, value in reconstruction["vpp2_asset_paths"].items():
                OmegaConf.update(cfg.model, key, str(safe_relative(bundle, value)), force_add=True)
            cfg.model.skip_dit_load_from_pretrain = True
            cfg.model.load_text_encoder = mode == "inference"
        model = instantiate(cfg.model, device="cpu", model_dtype=torch.bfloat16)
        model.eval().requires_grad_(False)
        model.set_train_mode("joint")
        model.dit.train().requires_grad_(True)
        if model.proprio_encoder is not None:
            model.proprio_encoder.train().requires_grad_(True)
    apply_state_bindings(model, bundle, manifest, mode)
    expected = manifest["tensor_manifest"]
    if set(expected) == {"train", "inference"}:
        expected = expected[mode]
    counts = validate_tensor_manifest(model, expected)
    if model_name == "motus":
        external = validate_external_module(model.video_model.vae.model, manifest, "vae", mode)
        counts["parameters"] += external["parameters"]
        counts["external_frozen_parameters"] = external["parameters"]
    return model, cfg, counts


def move_native(model_name, model, device):
    """Device-only transfer preserves native BF16/FP32/FP16 exceptions."""
    import torch
    model.to(device=device)
    if model_name == "motus":
        model.video_model.vae.model.to(device=device)
        for owner in (model, model.video_model, model.video_module, model.action_module, model.und_module):
            owner.device = torch.device(device)
        model.grid_sizes = model.grid_sizes.to(device)
        model.video_module.grid_sizes = model.grid_sizes
        model.video_model.vae.device = torch.device(device)
        # Wan2_2_VAE is not nn.Module: scale is an ordinary tensor list,
        # not registered buffers. Relocate without changing its FP32 values.
        model.video_model.vae.scale = [value.to(device=device) for value in model.video_model.vae.scale]
    elif model_name == "openwam":
        model.set_dtype_device(model.dtype, device)
        model.move_frozen_to_device(device)
    elif model_name == 'vpp2':
        model.device = torch.device(device)
        model._restore_auxiliary_component_dtypes()


def build_optimizer(model_name, model, cfg):
    import torch
    if model_name == 'unsupported_model':
        from unsupported_legacy.engine.optim import build_optimizer as native
        from tools.train import normalize_optimizer_cfg
        options=normalize_optimizer_cfg(cfg)
        return native(model,options),options
    if model_name == "motus":
        wan = [p for p in model.video_model.wan_model.parameters() if p.requires_grad]
        wan_ids = {id(p) for p in wan}
        rest = [p for p in model.parameters() if p.requires_grad and id(p) not in wan_ids]
        groups = [{"params": rest, "lr": float(cfg.training.learning_rate)},
                  {"params": wan, "lr": float(cfg.training.get("wan_learning_rate", cfg.training.learning_rate))}]
        options = {"betas": (0.9, 0.95), "weight_decay": float(cfg.training.weight_decay)}
    elif model_name == "openwam":
        from openwam.train.utils.optimizer_groups import build_trainable_parameters
        from types import SimpleNamespace
        t = cfg.training
        groups = build_trainable_parameters(SimpleNamespace(architecture=model),
                    action_lr=float(t.action_lr) if t.get("action_lr") else None,
                    video_lr=float(t.video_lr) if t.get("video_lr") else None)
        options = {"lr": float(t.learning_rate), "weight_decay": float(t.weight_decay),
                   "betas": tuple(t.get("adam_betas", [0.9, 0.95]))}
    else:
        from vpp2.trainer import JointTrainer
        from types import SimpleNamespace
        state = SimpleNamespace(train_mode="joint", _uses_video_action_lr_groups=lambda: bool(cfg.get("joint_learning_rates")),
                                _get_action_expert_modules=JointTrainer._get_action_expert_modules,
                                video_learning_rate=float(cfg.joint_learning_rates.video) if cfg.get("joint_learning_rates") else float(cfg.learning_rate),
                                action_learning_rate=float(cfg.joint_learning_rates.action) if cfg.get("joint_learning_rates") else float(cfg.learning_rate))
        state._collect_trainable_params = lambda native: JointTrainer._collect_trainable_params(state, native)
        params = state._collect_trainable_params(model)
        if cfg.get("joint_learning_rates"):
            video, action = JointTrainer._joint_parameter_groups(state, model)
            groups = [{"params": video, "lr": float(cfg.joint_learning_rates.video)},
                      {"params": action, "lr": float(cfg.joint_learning_rates.action)}]
        else:
            groups = params
        options = {"lr": float(cfg.learning_rate), "weight_decay": float(cfg.weight_decay),
                   "betas": tuple(cfg.get("optimizer_betas", [0.9, 0.95]))}
    return torch.optim.AdamW(groups, **options), options


def infer_native(model_name, model, cfg, bundle, manifest, *, random_init=False):
    """Returns prepare -> native GPU action predict -> native postprocess hooks."""
    import torch
    if model_name == 'unsupported_model':
        from .unsupported_model_native import inference
        return inference(model,cfg)
    if model_name == "motus":
        from wan.modules.t5 import T5EncoderModel
        from transformers import AutoProcessor
        from data.robotwin2.robotwin_agilex_dataset import preprocess_vlm_messages, tensor_to_pil
        r = manifest["reconstruction"]
        if random_init:
            from .native_random_inference import motus_text_encoder
            t5=motus_text_encoder(bundle,manifest,model.device)
        else:
            t5 = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=model.device,
                   checkpoint_path=str(safe_relative(bundle, r["text_encoder_checkpoint"])),
                   tokenizer_path=str(safe_relative(bundle, r["tokenizer_dir"])))
        text_counts = validate_external_module(t5.model, manifest, "text_encoder", "inference")
        processor = AutoProcessor.from_pretrained(str(safe_relative(bundle, r["vlm_processor_dir"])), local_files_only=True)
        actions_only, audit = bind_actions_only(model)
        audit["external_text_encoder_frozen_parameters"] = text_counts["parameters"]

        def prepare(batch, seed):
            if not batch.get("prompt"):
                raise ValueError("Online inference must retain real native instruction")
            prompt = batch["prompt"] if isinstance(batch["prompt"], str) else batch["prompt"][0]
            frame = batch["first_frame"]
            image = tensor_to_pil(frame.squeeze(0).cpu())
            return {"first_frame": frame, "state": batch["initial_state"], "prompt": prompt,
                    "vlm_inputs": [preprocess_vlm_messages(prompt, image, processor)]}

        def predict(item, seed):
            embeddings = t5([item["prompt"]], model.device)
            if torch.is_tensor(embeddings):
                embeddings = [embeddings.squeeze(0)]
            return actions_only(first_frame=item["first_frame"], state=item["state"],
                num_inference_steps=10, language_embeddings=embeddings, vlm_inputs=item["vlm_inputs"])[1]
        return prepare, predict, lambda result: result.detach().float().cpu().numpy(), audit
    if model_name == "openwam":
        from openwam.deploy.engine import JointInferenceEngine
        from openwam.deploy.model_loader import _build_normalizer
        from omegaconf import OmegaConf
        overrides = disabled_inference_optimizations(model_name)
        deploy = OmegaConf.load(Path(__file__).resolve().parents[1] / "repos/openwam/configs/deploy.yaml")
        for key, value in overrides.items():
            OmegaConf.update(deploy, key, value)
        native_dir = safe_relative(bundle, manifest["reconstruction"]["native_dir"])
        model.attach_normalizer(_build_normalizer(cfg, str(native_dir)))
        model.generate, output_audit = bind_output_boundary(model, model_name)
        engine = JointInferenceEngine(deploy, architecture=model)

        def prepare(batch, seed):
            item = batch[0]
            return {"prompt": item["prompt"], "first_frame_image": item["first_frame_image"],
                    "proprio": item["_benchmark_deploy_proprio"], "num_frames": int(cfg.dataloader.num_frames),
                    "height": int(cfg.dataloader.height), "width": int(cfg.dataloader.width),
                    "seed": seed, "denoise_steps": 10, "denoise_mode": "sync", "tiled": True}
        return prepare, lambda item, seed: engine.generate(item)["actions"], \
            lambda result: finish_output(model_name, result, model), {**overrides, **output_audit}
    infer_action, output_audit = bind_output_boundary(model, model_name)
    def prepare(batch, seed):
        prompt = batch["prompt"] if isinstance(batch["prompt"], str) else batch["prompt"][0]
        result = {"prompt": prompt, "input_image": batch["video"][:, :, 0],
                  "condition_video": batch["condition_video"], "proprio": batch["proprio"][:, 0]}
        if "condition_observation_video" in batch:
            result["condition_observation_video"] = batch["condition_observation_video"]
        return result
    def predict(item, seed):
        kwargs = vpp2_inference_kwargs(item, seed)
        if "condition_observation_video" in item:
            kwargs["condition_observation_video"] = item["condition_observation_video"]
        return infer_action(**kwargs)["action"]
    return prepare, predict, lambda result: finish_output(model_name, result, model), \
        {**disabled_inference_optimizations(model_name), **output_audit}
