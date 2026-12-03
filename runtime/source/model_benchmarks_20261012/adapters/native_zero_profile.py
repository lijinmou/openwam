"""Native ZeRO-1/2 training, instrumented without replacing the native update.

Accelerate.backward invokes both DeepSpeed.backward and DeepSpeed.step. Move
the phase boundary at the actual step call, so the unchanged legacy parser sees
exactly ONE backward and ONE optimizer range per real update (not overlapping
ranges and not two optimizer updates). No sync or file IO is added to a step.
"""
from __future__ import annotations

from contextlib import nullcontext
import sys

from .contract import file_sha, NATIVE_ZERO_ENGINES
from .native_zero_common import native_accelerator, audit_engine, sample_masters
from ..packaging.native_zero_policy import NATIVE_STAGES, NATIVE_CONFIGS, audit_json_value


def backward_update(engine, accelerator, loss, tail, phase):
    """Observe the real Accelerate update; preserve calls, order and arguments.

The optimizer context stays open through native clip/wrapper/scheduler/zero_grad
tail calls. The old parser keys CPU records by (step, phase); multiple optimizer
ranges would overwrite each other. Restore instance methods even on failure.
    """
    before = engine.global_steps
    original = {name: getattr(engine, name) for name in ('backward', 'step')}
    saved = {name: (name in engine.__dict__, engine.__dict__.get(name)) for name in original}
    calls = {'backward': 0, 'step': 0}
    active = None

    def switch(name):
        nonlocal active
        if active is not None:
            previous, active = active, None
            previous.__exit__(None, None, None)
        context = phase(name)
        context.__enter__()
        active = context

    def observed_backward(*args, **kwargs):
        calls['backward'] += 1
        if calls != {'backward': 1, 'step': 0}:
            raise RuntimeError('Native Accelerate backward called twice/out of order')
        return original['backward'](*args, **kwargs)

    def observed_step(*args, **kwargs):
        calls['step'] += 1
        if calls != {'backward': 1, 'step': 1}:
            raise RuntimeError('Native Accelerate optimizer step missing backward or duplicated')
        switch('cpu_optimizer')
        return original['step'](*args, **kwargs)

    try:
        engine.backward, engine.step = observed_backward, observed_step
        switch('cpu_backward')
        accelerator.backward(loss)
        if calls != {'backward': 1, 'step': 1}:
            raise RuntimeError('Unsupported Accelerate semantics: expected one backward and one step')
        tail()
        if accelerator.optimizer_step_was_skipped or engine.global_steps != before + 1:
            raise RuntimeError('Native update was skipped, missing or doubled')
    finally:
        error = sys.exc_info()
        try:
            if active is not None:
                active.__exit__(*error)
        finally:
            for name, (existed, value) in saved.items():
                if existed:
                    setattr(engine, name, value)
                else:
                    delattr(engine, name)


class NativeZeroProfile:
    def __init__(self, spec, repo, model, wrapped, cfg, counts, device):
        from omegaconf import open_dict
        from .native_factory import move_native, build_optimizer
        from .schedulers import build_scheduler
        from .gpu_smoke import frozen_hash
        self.spec, self.model, self.cfg, self.counts = spec, model, cfg, counts
        self.completed = 0
        if spec.engine != NATIVE_ZERO_ENGINES[spec.model]:
            raise ValueError('Native profile engine/model mismatch')
        with open_dict(cfg):
            if spec.model == 'vpp2':
                cfg.batch_size = spec.batch_size
            else:
                cfg.training.batch_size = spec.batch_size
        self.accelerator = native_accelerator(spec.model, repo, cfg, spec.batch_size, spec.world_size)
        move_native(spec.model, model, device)
        optimizer, self.optimizer_options = build_optimizer(spec.model, model, cfg)
        # Build on the actual native optimizer before Accelerate wraps it, just
        # as in the capacity path; never substitute the profiler's FP32 wrapper.
        self.scheduler = build_scheduler(spec.model, optimizer, cfg, spec.world_size)
        native_modes = [(m, m.training) for m in model.modules()]
        before = {n: (tuple(p.shape), str(p.dtype), p.requires_grad) for n, p in model.named_parameters()}
        self.engine, self.optimizer = self.accelerator.prepare(wrapped, optimizer)
        self.engine.train()
        if spec.model != 'motus':
            for module, training in native_modes:
                module.training = training
        after = {n: (tuple(p.shape), str(p.dtype), p.requires_grad) for n, p in model.named_parameters()}
        if before.keys() != after.keys() or any((v[0], v[2]) != (after[n][0], after[n][2]) for n, v in before.items()):
            raise ValueError('Native ZeRO changed parameter shapes or frozen set')
        self.conversions = [{'name': n, 'before': v[1], 'after': after[n][1]}
                            for n, v in before.items() if v[1] != after[n][1]]
        self.config_sha = file_sha(repo/NATIVE_CONFIGS[spec.model])
        self.initial_global_steps = int(self.engine.global_steps)
        self.initial_masters = sample_masters(self.engine)
        # Native DS BF16 conversion precedes this hash. Do not mistake the
        # repository's own conversion for a changed benchmark freeze strategy.
        self.initial_frozen = frozen_hash(model, spec.model)
        self.final_proof = {}
        self.audit(require_states=False)
        self.optimizer.zero_grad(set_to_none=True)

    def forward(self, batch):
        with self.accelerator.autocast():
            return self.engine(batch)

    def _tail(self):
        import torch
        if self.spec.model == 'motus':
            torch.nn.utils.clip_grad_norm_(self.engine.parameters(), float(self.cfg.training.grad_clip_norm))
        else:
            maximum = float(self.cfg.training.max_grad_norm if self.spec.model == 'openwam' else self.cfg.max_grad_norm)
            self.accelerator.clip_grad_norm_(self.engine.parameters(), maximum)
        self.optimizer.step()  # Native DeepSpeedOptimizerWrapper no-op, not a second update.
        if self.scheduler is not None:
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    def backward_step(self, loss, phase):
        backward_update(self.engine, self.accelerator, loss, self._tail, phase)
        self.completed += 1

    def audit(self, *, require_states):
        proof = audit_engine(self.engine, self.counts['trainable'], self.spec.world_size,
                             NATIVE_STAGES[self.spec.model], require_states=require_states)
        proof.update(engine=self.spec.engine, native_config_sha256=self.config_sha,
                     native_DeepSpeed_dtype_conversion=self.conversions,
                     resolved_native_deepspeed_config=self.accelerator.state.deepspeed_plugin.deepspeed_config,
                     initial_global_steps=self.initial_global_steps, completed_optimizer_updates=self.completed,
                     parameter_shapes_and_freeze_set_unchanged=True,
                     phase_contract='actual_Accelerate_backward_then_step_single_ranges_v1',
                     **self.final_proof)
        return audit_json_value(proof)

    def finish_timed_window(self):
        """Audits are AFTER profiler.stop and AFTER peak-memory measurement."""
        import torch
        import torch.distributed as dist
        from .gpu_smoke import frozen_hash
        if self.completed != self.spec.total:
            raise ValueError('Incomplete native timed optimizer updates')
        changed = sum(not torch.equal(p.detach().reshape(-1)[ids].cpu(), old)
                      for p, (ids, old) in zip(self.engine.optimizer.single_partition_of_fp32_groups,
                                              self.initial_masters))
        count = torch.tensor(changed, device=next(self.model.parameters()).device)
        dist.all_reduce(count)
        if int(count) == 0:
            raise ValueError('No sampled native FP32 master changed in the training cohort')
        if frozen_hash(self.model, self.spec.model) != self.initial_frozen:
            raise ValueError('Frozen parameter bytes changed in training')
        self.final_proof = {'frozen_parameter_bytes_unchanged': True,
                            'cohort_sampled_master_change_count': int(count)}
        self.initial_masters = None
        return self.audit(require_states=True)

    def replay_step(self, batch, counter):
        """Count native forward/backward, exclude optimizer and collectives FLOPs.

Keep native ZeRO hooks and gradient partitioning: a bare loss.backward on a
partitioned optimizer is NOT an equivalent replay. These extra updates are
outside Nsight/the measured window, never latency/peak samples, never saved as
a checkpoint. The timed engine audit is already persisted before replay.
        """
        import torch
        with counter.phase('forward'):
            loss = self.forward(batch)
        if not bool(torch.isfinite(loss).all()):
            raise FloatingPointError('Nonfinite native ZeRO FLOPs replay loss')
        backward_update(self.engine, self.accelerator, loss, self._tail,
                        lambda name: counter.phase('backward') if name == 'cpu_backward' else nullcontext())
        return loss
