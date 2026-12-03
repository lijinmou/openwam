"""Native dataset factories; offline converted media stays compressed video."""
from __future__ import annotations

from pathlib import Path


class MotusEpisodeReplay:
    """Fix native random episode selection while retaining its frame sampling.

    Motus ignores idx in __getitem__. Restricting its temporary episode list is
    essential: passing fixed integer indices alone does NOT fix input identity.
    Frame/augmentation randomness is seeded by the generic worker wrapper.
    """
    def __init__(self, base):
        self.base = base
        if base.task_mode == "single":
            episodes = list(base.episode_files)
        else:
            episodes = [episode for task in sorted(base.task_to_episodes)
                        for episode in base.task_to_episodes[task]]
        self.episodes = sorted(episodes, key=lambda e: (e["task_name"], e["episode_name"]))
        if not self.episodes:
            raise ValueError("No complete Motus converted episodes")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        from .motus_text_entries import install
        install(type(self.base))
        episode = self.episodes[index]
        base = self.base
        old_mode, old_episodes = base.task_mode, getattr(base, "episode_files", None)
        original_indices, original_text = base._calculate_sampling_indices, base._load_text_instruction
        evidence = {"task": episode["task_name"], "episode": episode["episode_name"]}
        prompt = []
        def indices(count):
            result = original_indices(count)
            evidence.update(condition_frame=int(result[0]), video_frames=list(map(int, result[1])),
                            action_frames=list(map(int, result[2])))
            return result
        def instruction(*args, **kwargs):
            text = original_text(*args, **kwargs)
            prompt.append(text)
            return text
        try:
            base.task_mode, base.episode_files = "single", [episode]
            base._calculate_sampling_indices, base._load_text_instruction = indices, instruction
            result = base[index]
            if result is None or not prompt:
                raise ValueError("Incomplete native Motus sample/instruction")
            result["prompt"] = prompt[-1]
            result["_benchmark_source"] = evidence
            return result
        finally:
            base.task_mode, base.episode_files = old_mode, old_episodes
            base._calculate_sampling_indices, base._load_text_instruction = original_indices, original_text


class MotusCollator:
    def __call__(self, samples):
        from data.dataset import collate_fn
        result = collate_fn(samples)
        if result is None:
            raise ValueError("Native collator dropped the whole batch")
        result["prompt"] = [sample["prompt"] for sample in samples]
        return result


class OpenWAMInferenceReplay:
    """Native reader yields normalized model state; deploy expects raw state.

    Invert the reader's own normalization/unify mapping in the worker, before
    the native deploy engine normalizes it once. This preserves the full native
    deploy entry and prevents a second normalization of model-space vectors.
    """
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        raw = self.base.denormalize_action(sample["proprio"].detach().cpu().numpy())
        sample["_benchmark_deploy_proprio"] = raw
        sample["_benchmark_source"] = {"deploy_proprio_space": "raw_physical",
                                       "reader_proprio_space": "normalized_unified"}
        return sample


def build_dataset(model, cfg, *, mode):
    from omegaconf import OmegaConf, open_dict
    if model == 'unsupported_model':
        from .unsupported_model_native import dataset
        return dataset(cfg,mode=mode)
    if model == "motus":
        from data.dataset import create_dataset
        # One prepared clean folder containing exactly the selected episodes.
        if cfg.dataset.data_mode != "clean":
            raise ValueError("Approved Motus subset is clean, not randomized/both")
        with open_dict(cfg):
            cfg.dataset.image_aug = bool(cfg.dataset.get("image_aug", False)) and mode == "train"
        return MotusEpisodeReplay(create_dataset(cfg, val=mode == "inference")), MotusCollator()
    if model == "openwam":
        from openwam.dataloader.registry import build_dataset as native
        path = OmegaConf.select(cfg, "dataloader.normalization_stats_path", default=None)
        if not path or not Path(path).is_file():
            raise ValueError("Explicit original OpenWAM normalization required; subset auto-fit forbidden")
        dataset = native(cfg.dataloader, split="train" if mode == "train" else "val")
        return (OpenWAMInferenceReplay(dataset) if mode == "inference" else dataset), list
    from hydra.utils import instantiate
    import torch
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    if not data_cfg.get("pretrained_norm_stats") or not Path(data_cfg.pretrained_norm_stats).is_file():
        raise ValueError("Original VPP2 EE16 normalization required")
    if not data_cfg.get("critical_phase_index") or not Path(data_cfg.critical_phase_index).exists():
        raise ValueError("VPP2 critical sampling evidence/index must be prepared, not disabled")
    if mode == "inference":
        # Native deterministic eval removes train jitter/critical selection, but
        # preserves real video/history/state processing and raw prompt.
        data_cfg.is_training_set = False
        data_cfg.val_set_proportion = 0.0
        data_cfg.balance_column = None
        data_cfg.balance_weight_overrides = None
        # Cached training text is not used in online inference. The model loads
        # its complete T5 and encodes the original prompt on each request.
        data_cfg.allow_missing_text_embeddings = True
    return instantiate(data_cfg), torch.utils.data.default_collate

