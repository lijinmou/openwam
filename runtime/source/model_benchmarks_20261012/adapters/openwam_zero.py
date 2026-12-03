"""OpenWAM native BF16 training with explicit ZeRO-1/2/3 GPU state shards.

The repository's strict checkpoint loader, loss, AdamW groups, LR schedule,
clipping and frozen encoders are reused. ZeRO-3 starts from the loaded CPU
model and partitions each trainable parameter before the next GPU placement.
No new EMA, offload, checkpoint format or automatic fallback is introduced.
"""
from __future__ import annotations

import importlib.util

from .contract import canonical_sha, file_sha
from .native_zero_profile import NativeZeroProfile
from .openwam_zero_policy import (OPENWAM_ZERO_ENGINES, ENGINE_STAGES, CONTRACT,
                                 PHASE_CONTRACT, BUCKET_ELEMENTS, zero_config)
from ..packaging.native_zero_policy import audit_json_value, exact_sample_indices


def parameter_layout(model):
    """Logical layout works both before placement and on partitioned params."""
    return [{'name': name, 'shape': list(getattr(p, 'ds_shape', p.shape)),
             'numel': int(getattr(p, 'ds_numel', p.numel())),
             'dtype': str(p.dtype), 'requires_grad': p.requires_grad}
            for name, p in model.named_parameters()]


def build_accelerator(repo, cfg, batch, world, stage):
    """Use OpenWAM's actual builder, then resolve the requested partition knobs."""
    module_spec = importlib.util.spec_from_file_location(
        'native_openwam_zero_train_entry', repo / 'scripts/train.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    accelerator = module._build_accelerator(cfg)
    plugin = accelerator.state.deepspeed_plugin
    config = zero_config(plugin.deepspeed_config, batch, world, stage)
    # hf_ds_config and deepspeed_config share this dict. Keep that identity so
    # Accelerate resolves the same native clipping/precision/batch settings.
    plugin.deepspeed_config.clear()
    plugin.deepspeed_config.update(config)
    # Our CPU checkpoint is already constructed and strictly loaded. Explicit
    # zero.Init(module=...) below owns its pre-partitioning, not HF construction.
    if stage == 3:
        plugin.zero3_init_flag = False
    return accelerator


def trainable_wrapper(model, cfg):
    """Own only the reviewed Wan + separate ActionDiT joint trainable forest.

    Frozen text/VAE preprocessing calls native helper methods and is kept
    outside DS's parameter conversion/hooks. The architecture itself remains
    an unregistered reference; all native forward/loss methods still execute.
    """
    import torch
    from .native_calls import train_call
    architecture = cfg.model.architecture
    if (str(architecture.framework) != 'dual_system'
            or str(architecture.variant) != 'joint_self_attn'
            or not type(model.video_backbone).__module__.startswith(
                'openwam.model.video_backbone.wan')):
        raise ValueError('OpenWAM ZeRO-3 currently covers the native Wan dual-system joint-self-attention workload')

    class JointLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.video_dit = model.video_backbone.dit
            self.action_backbone = model.action_backbone
            if getattr(model, 'proprio_encoder', None) is not None:
                self.proprio_encoder = model.proprio_encoder
            object.__setattr__(self, '_native', model)

        def forward(self, batch):
            return train_call('openwam', self._native, batch, config=cfg)

    wrapped = JointLoss()
    actual = list(wrapped.parameters())
    expected = [p for p in model.parameters() if p.requires_grad]
    if ({id(p) for p in actual} != {id(p) for p in expected}
            or any(not p.requires_grad for p in actual)):
        raise ValueError('OpenWAM ZeRO-3 wrapper must own exactly the native trainable parameters')
    return wrapped


def register_manual_access(model, wrapped, register):
    """Register the small modulations read by the native MoT Python driver.

    DualSystemMoTDriver calls backbone.pre/post_attn_at_layer directly, so
    neither transformer block's forward hook runs. Q/K/V/O, norms, cross-attn,
    FFNs, patch/time/text embeddings and final heads ARE called as modules.
    The called loss wrapper owns only external modulation gathers, never a
    full-model leaf gather. Weight.dtype/device reads need no tensor values.
    """
    targets = []
    for prefix, blocks in (
            ('video_backbone.dit.blocks', model.video_backbone.dit.blocks),
            ('action_backbone.blocks', model.action_backbone.blocks)):
        for index, block in enumerate(blocks):
            direct = dict(block.named_parameters(recurse=False))
            if set(direct) != {'modulation'}:
                raise ValueError('Unreviewed direct parameter access in OpenWAM joint block')
            param = direct['modulation']
            shape = tuple(getattr(param, 'ds_shape', param.shape))
            numel = int(getattr(param, 'ds_numel', param.numel()))
            if len(shape) != 3 or shape[:2] != (1, 6) or numel >= 100_000:
                raise ValueError('OpenWAM external modulation no longer fits the small-parameter contract')
            targets.append((f'{prefix}.{index}.modulation', param))
    if not targets:
        raise ValueError('Missing OpenWAM native joint modulation parameters')
    for _, param in targets:
        register(wrapped, param)
    return [name for name, _ in targets], sum(int(getattr(p, 'ds_numel', p.numel())) for _, p in targets)


def move_frozen_and_buffers(model, wrapped, device):
    """Device-only auxiliary placement; never call model.to(cuda) for ZeRO-3."""
    import torch
    frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
    covered = set()

    def place(module):
        params = list(module.parameters())
        if params and all(not p.requires_grad for p in params):
            module.to(device=device)
            covered.update(id(p) for p in params)
        else:
            for child in module.children():
                place(child)

    place(model)
    if covered != frozen_ids:
        raise ValueError('OpenWAM frozen auxiliary placement coverage differs')
    for module in wrapped.modules():
        for key, value in module._buffers.items():
            if value is not None:
                module._buffers[key] = value.to(device=device)
    # Wan's complex RoPE tables are plain attributes, not registered buffers.
    # Keep their original precision, just as the native prepare() .to(device).
    dit = model.video_backbone.dit
    if torch.is_tensor(dit.freqs):
        dit.freqs = dit.freqs.to(device=device)
    else:
        dit.freqs = type(dit.freqs)(value.to(device=device) for value in dit.freqs)
    model._device = torch.device(device)
    model.video_backbone._device = torch.device(device)


class OpenWAMZeroProfile(NativeZeroProfile):
    def __init__(self, spec, repo, model, wrapped, cfg, counts, device, *, startup=None):
        import torch
        from omegaconf import open_dict
        from .native_factory import build_optimizer, move_native
        from .native_zero_common import sample_masters
        from .schedulers import build_scheduler
        from .gpu_smoke import frozen_hash
        from ..packaging.zero_runtime import validate_deepspeed_version, validate_zero_runtime
        if (spec.model != 'openwam' or spec.mode != 'train'
                or spec.engine not in OPENWAM_ZERO_ENGINES):
            raise ValueError('OpenWAM ZeRO is an explicit training-only option')
        self.stage = ENGINE_STAGES[spec.engine]
        self.deepspeed_version = validate_deepspeed_version(model='openwam')
        self.runtime = validate_zero_runtime(self.stage, bucketed=self.stage in (1, 2))
        t = cfg.training
        if (str(t.mixed_precision) != 'bf16' or int(t.gradient_accumulation_steps) != 1
                or str(t.offload_optimizer_device) != 'none'
                or bool(t.use_gradient_checkpointing_offload)):
            raise ValueError('Native OpenWAM BF16/accumulation1/no-offload workload changed')
        self.spec, self.model, self.cfg, self.counts = spec, model, cfg, counts
        self.completed, self.final_proof = 0, {}
        self.external, self.external_numel = [], 0
        self.config_sha = file_sha(repo / 'configs/train.yaml')
        self.layout_before = parameter_layout(model)
        if sum(p['numel'] for p in self.layout_before if p['requires_grad']) != counts['trainable']:
            raise ValueError('OpenWAM strict checkpoint trainable count differs')
        with open_dict(cfg):
            t.batch_size = spec.batch_size
            t.zero_stage = self.stage
        self.accelerator = build_accelerator(repo, cfg, spec.batch_size, spec.world_size, self.stage)
        native_modes = [(module, module.training) for module in model.modules()]
        if self.stage == 3:
            if any(p.device.type != 'cpu' or hasattr(p, 'ds_id') for p in model.parameters()):
                raise ValueError('Load OpenWAM checkpoint strictly on CPU before ZeRO-3 partitioning')
            if any(p.requires_grad and p.dtype != torch.bfloat16 for p in model.parameters()):
                raise ValueError('Reviewed Wan joint trainable storage must retain its native BF16 dtype')
            self.frozen_dtypes = {n: str(p.dtype) for n, p in model.named_parameters() if not p.requires_grad}
            self.initial_frozen = frozen_hash(model, 'openwam')
            wrapped = trainable_wrapper(model, cfg)
        else:
            move_native('openwam', model, device)
        optimizer, self.optimizer_options = build_optimizer('openwam', model, cfg)
        self.scheduler = build_scheduler('openwam', optimizer, cfg, spec.world_size)
        if self.stage == 3:
            import deepspeed
            from .vpp2_zero3 import initialize_partition_backend
            move_frozen_and_buffers(model, wrapped, device)
            if frozen_hash(model, 'openwam') != self.initial_frozen:
                raise ValueError('OpenWAM frozen placement changed checkpoint bytes')
            initialize_partition_backend(spec.world_size)
            if startup:
                startup.ready('openwam_zero3_partition', canonical_sha({
                    'layout': self.layout_before,
                    'config': audit_json_value(self.accelerator.state.deepspeed_plugin.deepspeed_config)}))
            deepspeed.zero.Init(module=wrapped, remote_device=None, dtype=torch.bfloat16,
                config_dict_or_path=self.accelerator.state.deepspeed_plugin.deepspeed_config)
            self.external, self.external_numel = register_manual_access(
                model, wrapped, deepspeed.zero.register_external_parameter)
            if startup:
                startup.mark('openwam_zero3_partition_done')
        self.engine, self.optimizer = self.accelerator.prepare(wrapped, optimizer)
        self.engine.train()
        for module, training in native_modes:
            module.training = training
        self.layout = parameter_layout(model)
        if (len(self.layout) != len(self.layout_before)
                or any((a['name'], a['shape'], a['numel'], a['requires_grad']) !=
                       (b['name'], b['shape'], b['numel'], b['requires_grad'])
                       for a, b in zip(self.layout_before, self.layout))):
            raise ValueError('OpenWAM ZeRO changed logical shapes or freeze set')
        self.conversions = [{'name': a['name'], 'before': a['dtype'], 'after': b['dtype']}
                            for a, b in zip(self.layout_before, self.layout) if a['dtype'] != b['dtype']]
        if self.stage == 3:
            if self.conversions:
                raise ValueError('OpenWAM ZeRO-3 changed native checkpoint precision')
            self.initial_masters = []
            for param in self.engine.optimizer.fp32_partitioned_groups_flat:
                indices = torch.tensor(exact_sample_indices(param.numel()), device=param.device, dtype=torch.long)
                self.initial_masters.append((indices, param.detach().reshape(-1)[indices].cpu().clone()))
        else:
            self.initial_masters = sample_masters(self.engine)
            # Native DS BF16 conversion precedes this hash, as in the previous
            # native-ZeRO2 profile; do not call this a changed freeze strategy.
            self.initial_frozen = frozen_hash(model, 'openwam')
        self.initial_global_steps = int(self.engine.global_steps)
        self.audit(require_states=False)
        self.optimizer.zero_grad(set_to_none=True)
        if startup:
            startup.mark('openwam_zero_ready')

    # forward/backward_step/replay_step/_tail intentionally inherit the actual
    # native Accelerate backward+step protocol, scheduler and clip order. In
    # particular, a second engine.step() here would double-update the model.

    def _audit_zero3(self, *, require_states):
        import torch
        optimizer = self.engine.optimizer
        if (self.engine.zero_optimization_stage() != 3 or optimizer.offload_optimizer
                or optimizer.offload_param or parameter_layout(self.model) != self.layout):
            raise ValueError('Actual OpenWAM ZeRO-3 stage/offload/parameter layout differs')
        params = [p for p in self.model.parameters() if p.requires_grad]
        grouped = [p for group in optimizer.fp16_groups for p in group]
        if (len(grouped) != len(params)
                or {id(p) for p in grouped} != {id(p) for p in params}):
            raise ValueError('OpenWAM native optimizer parameter coverage changed')
        from .local_sharding import partition_world
        world = partition_world(self.spec.world_size)
        partition = sum((p.ds_numel + world - 1) // world for p in params)
        for p in params:
            if (p.ds_tensor.dtype != torch.bfloat16 or p.ds_tensor.device.type != 'musa'
                    or p.ds_tensor.numel() != (p.ds_numel + world - 1) // world):
                raise ValueError('OpenWAM trainable parameter is not a native BF16 GPU shard')
        masters = optimizer.fp32_partitioned_groups_flat
        if (sum(p.numel() for p in masters) != partition
                or any(p.dtype != torch.float32 or p.device.type != 'musa' for p in masters)):
            raise ValueError('OpenWAM FP32 master shards differ')
        gradients = optimizer.grad_partitions_flat_buffer
        if gradients.numel() != partition or gradients.device.type != 'musa':
            raise ValueError('OpenWAM gradient partition is not resident on GPU')
        moments = []
        for param in masters:
            state = optimizer.optimizer.state.get(param, {})
            for key in ('exp_avg', 'exp_avg_sq'):
                value = state.get(key)
                if value is None:
                    if require_states:
                        raise ValueError('OpenWAM native AdamW moment missing after update')
                    continue
                if (value.dtype != torch.float32 or value.device.type != 'musa'
                        or value.numel() != param.numel()):
                    raise ValueError('OpenWAM native AdamW moment shard differs')
                moments.append(value)
        if require_states:
            for tensor in [*masters, *moments]:
                flat = tensor.detach().reshape(-1)
                for start in range(0, flat.numel(), 4_194_304):
                    if not bool(torch.isfinite(flat[start:start + 4_194_304]).all()):
                        raise FloatingPointError('Nonfinite OpenWAM optimizer master/moment')
        if {n: str(p.dtype) for n, p in self.model.named_parameters() if not p.requires_grad} != self.frozen_dtypes:
            raise ValueError('OpenWAM frozen auxiliary precision/freeze set changed')
        return {'zero_stage': 3, 'offload': 'none', 'optimizer_class': type(optimizer).__name__,
                'master_dtype': 'FP32', 'master_device': 'musa', 'master_partition_groups': len(masters),
                'master_numel_per_rank': partition, 'global_trainable_numel': self.counts['trainable'],
                'AdamW_moment_numel_per_rank': sum(p.numel() for p in moments),
                'parameter_shard_numel_per_rank': partition, 'parameter_shard_dtype': 'BF16',
                'parameter_shard_device': 'musa', 'gradient_shard_numel_per_rank': gradients.numel(),
                'gradient_shard_dtype': str(gradients.dtype), 'gradient_shard_device': 'musa',
                'gradient_partitioned': True, 'parameters_partitioned': True,
                'persisted_parameter_names': [n for n, p in self.model.named_parameters()
                                              if p.requires_grad and getattr(p, 'ds_persist', False)],
                'persisted_parameter_tensors': sum(bool(getattr(p, 'ds_persist', False)) for p in params),
                'persisted_parameter_numel': sum(p.ds_numel for p in params if getattr(p, 'ds_persist', False)),
                'checkpoint_loaded_on_cpu_before_partition': True, 'frozen_auxiliary_dtype_unchanged': True,
                'native_gradient_clipping': self.engine.gradient_clipping(),
                'global_steps': int(self.engine.global_steps)}

    def audit(self, *, require_states):
        from .native_zero_common import audit_engine
        if self.stage == 3:
            proof = self._audit_zero3(require_states=require_states)
        else:
            proof = audit_engine(self.engine, self.counts['trainable'], self.spec.world_size,
                                 self.stage, require_states=require_states)
            actual_bucket = int(self.engine.optimizer.allgather_bucket_size)
            if actual_bucket != BUCKET_ELEMENTS:
                raise ValueError('OpenWAM actual optimizer AllGather bucket differs')
            proof.update(parameters_partitioned=False, actual_allgather_bucket_size=actual_bucket)
        config = audit_json_value(self.accelerator.state.deepspeed_plugin.deepspeed_config)
        proof.update(engine=self.spec.engine, deepspeed_version=self.deepspeed_version,
            deepspeed_runtime=self.runtime, native_config_sha256=self.config_sha,
            native_DeepSpeed_dtype_conversion=self.conversions,
            resolved_native_deepspeed_config=config, parameter_layout=self.layout,
            parameter_shapes_and_freeze_set_unchanged=True, EMA_enabled=False,
            external_parameter_names=self.external, external_parameter_numel=self.external_numel,
            openwam_zero_adapter_contract=CONTRACT, zero_config_sha256=canonical_sha(config),
            zero_parameter_layout_sha256=canonical_sha(self.layout),
            phase_contract=PHASE_CONTRACT, initial_global_steps=self.initial_global_steps,
            completed_optimizer_updates=self.completed, **self.final_proof)
        return audit_json_value(proof)

    def finish_timed_window(self):
        """State/byte proofs run after profiler stop and measured memory capture."""
        import torch
        import torch.distributed as dist
        from .gpu_smoke import frozen_hash
        if self.completed != self.spec.total:
            raise ValueError('Incomplete OpenWAM timed optimizer updates')
        optimizer = self.engine.optimizer
        masters = (optimizer.fp32_partitioned_groups_flat if self.stage == 3
                   else optimizer.single_partition_of_fp32_groups)
        if len(masters) != len(self.initial_masters):
            raise ValueError('OpenWAM optimizer shard layout changed')
        changed = sum(not torch.equal(p.detach().reshape(-1)[ids].cpu(), old)
                      for p, (ids, old) in zip(masters, self.initial_masters))
        count = torch.tensor(changed, device=masters[0].device)
        dist.all_reduce(count)
        if int(count) <= 0 or frozen_hash(self.model, 'openwam') != self.initial_frozen:
            raise ValueError('OpenWAM master update/frozen byte proof failed')
        self.final_proof = {'frozen_parameter_bytes_unchanged': True,
                            'cohort_sampled_master_change_count': int(count)}
        self.initial_masters = None
        return self.audit(require_states=True)
