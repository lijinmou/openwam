"""Reuse native schedules without shortening their LR horizon to 200 steps."""
from __future__ import annotations


class StepScheduler:
    def __init__(self, scheduler, multiplier=1):
        self.scheduler, self.multiplier = scheduler, multiplier

    def step(self):
        for _ in range(self.multiplier):
            self.scheduler.step()


def build_scheduler(model, optimizer, cfg, world_size):
    if model == "motus":
        from utils.scheduler import create_scheduler
        return StepScheduler(create_scheduler(optimizer, cfg))
    if model == "openwam":
        if cfg.training.get("lr_scheduler") != "cosine":
            return None
        from openwam.train.utils.training_utils import build_cosine_scheduler
        total = cfg.training.get("max_steps")
        if not total:
            raise ValueError("Reference schedule horizon must be explicit; do not infer it from the small data pool")
        return StepScheduler(build_cosine_scheduler(optimizer, total_opt_steps=int(total),
                             cfg=cfg, num_processes=world_size), world_size)
    from vpp2.trainer import JointTrainer
    from types import SimpleNamespace
    # Call the native method on the minimal state it consumes, avoiding the
    # trainer constructor (which would create a second Accelerator/optimizer).
    state = SimpleNamespace(optimizer=optimizer, lr_tail=cfg.get("lr_tail"),
            lr_continuation=None, lr_min_ratio=float(cfg.get("lr_min_ratio", .01)),
            learning_rate=float(cfg.learning_rate),
            _uses_video_action_lr_groups=lambda: bool(cfg.get("joint_learning_rates")))
    total = cfg.get("max_steps")
    if not total:
        raise ValueError("Reference VPP2 LR horizon must be explicit")
    scheduler = JointTrainer._build_scheduler(state, cfg.lr_scheduler_type,
                                            int(total), int(cfg.warmup_steps))
    # Native Accelerator defaults to advancing its non-split scheduler once
    # per data-parallel process. The saved config must record this behavior;
    # without evidence choose neither a different LR nor an invented horizon.
    advance = cfg.get("benchmark_native_scheduler_steps_per_update")
    if advance is None:
        raise ValueError("VPP2 native AcceleratedScheduler advancement must be recorded by initialization audit")
    return StepScheduler(scheduler, int(advance))

