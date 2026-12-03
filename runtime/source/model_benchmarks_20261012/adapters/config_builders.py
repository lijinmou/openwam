"""Pure original-config mappings; no checkpoint/model/optimizer simplification."""
from __future__ import annotations


def vpp2_subset_balance_weights(weights, tasks):
    """Condition official task weights on the approved three-task pool.

    Keep each present task's native weight; absent full-corpus task keys are
    rejected by the native reader and cannot affect this benchmark subset.
    """
    if set(tasks) != {'build_tower', 'classify_objects', 'cover_blocks'}:
        raise ValueError('Unexpected VPP2 benchmark task pool')
    return {key: value for key, value in weights.items() if key in tasks}


def motus_config_kwargs(cfg):
    return dict(wan_checkpoint_path=cfg.model.wan.checkpoint_path, vae_path=cfg.model.wan.vae_path,
        wan_config_path=cfg.model.wan.config_path, vlm_checkpoint_path=cfg.model.vlm.checkpoint_path,
        video_precision=cfg.model.wan.precision, action_state_dim=cfg.common.state_dim, action_dim=cfg.common.action_dim,
        action_expert_dim=cfg.model.action_expert.hidden_size,
        action_expert_ffn_dim_multiplier=cfg.model.action_expert.ffn_dim_multiplier,
        action_expert_norm_eps=cfg.model.action_expert.norm_eps,
        und_expert_hidden_size=cfg.model.und_expert.hidden_size,
        und_expert_ffn_dim_multiplier=cfg.model.und_expert.ffn_dim_multiplier,
        und_expert_norm_eps=cfg.model.und_expert.norm_eps,
        vlm_adapter_input_dim=cfg.model.und_expert.vlm.input_dim,
        vlm_adapter_projector_type=cfg.model.und_expert.vlm.projector_type,
        global_downsample_rate=cfg.common.global_downsample_rate,
        video_action_freq_ratio=cfg.common.video_action_freq_ratio, num_video_frames=cfg.common.num_video_frames,
        video_height=cfg.common.video_height, video_width=cfg.common.video_width, batch_size=cfg.training.batch_size,
        video_loss_weight=cfg.model.loss_weights.video_loss_weight,
        action_loss_weight=cfg.model.loss_weights.action_loss_weight,
        training_mode=cfg.get("training_mode", "finetune"),
        load_pretrained_backbones=cfg.model.get("load_pretrained_backbones"))
