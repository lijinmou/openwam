"""VPP2 joint training with explicit ZeRO-3, no CPU/NVMe offload.

The pinned model repositories are untouched. Strict checkpoint loading happens
on CPU in native_factory; zero.Init(module=...) partitions each loaded parameter
before moving the next one. Never call the native root's .to(cuda) here.

Frozen VAE/CLIP stay outside the DeepSpeed-owned module: native forward calls
their dtype-restoration helpers, which must not operate on sharded parameters.
The native MoT bypasses block.forward and reads block.modulation directly;
these small parameters are registered on the actually called MoT module.
"""
from __future__ import annotations

import json
from .contract import VPP2_ZERO3_ENGINE, canonical_sha, file_sha
from .native_zero_profile import NativeZeroProfile
from .vpp2_zero3_policy import (CONTRACT, PHASE_CONTRACT, PERSISTENCE_THRESHOLD,
                                zero3_config, validate_runtime_proof)
from ..packaging.native_zero_policy import NATIVE_CONFIGS, exact_sample_indices, audit_json_value


def validate_runtime_versions():
    """Exact versions in the shipped VPP2 closure, not a developer-only venv.

    Accelerate 1.5.2 _prepare_deepspeed passes the supplied GPU optimizer to
    DS and wraps backward as backward+step; zero3_init_flag=False leaves our
    explicit pre-partition path intact. The opt-in GPU fixture uses this path.
    """
    from ..packaging.zero_runtime import validate_deepspeed_version
    import accelerate
    actual = {'deepspeed': validate_deepspeed_version(model='vpp2'),
              'accelerate': accelerate.__version__}
    if actual != {'deepspeed': '0.19.3+3791c4da', 'accelerate': '1.12.0'}:
        raise ValueError(f'Re-audit ZeRO-3 hooks/shard layout before changing pinned runtime versions: {actual}')
    return actual


def initialize_partition_backend(expected_world):
    """Bind DS to the existing torch group BEFORE zero.Init parses config.

    Bind explicitly so DeepSpeedConfig sees the existing cohort's world size,
    rather than relying on an Init implementation's distributed-init order.
    """
    import torch.distributed as dist
    import deepspeed
    if not dist.is_initialized() or dist.get_world_size() != expected_world:
        raise ValueError('Existing torch rank group does not match requested ZeRO workload')
    deepspeed.init_distributed(dist_backend='mccl', auto_mpi_discovery=False,
                              dist_init_required=False)
    if (not deepspeed.comm.is_initialized()
            or deepspeed.comm.get_world_size() != expected_world
            or deepspeed.comm.get_rank() != dist.get_rank()):
        raise ValueError('DeepSpeed rank group differs from existing torch group')


def trainable_wrapper(model, cfg):
    import torch
    from .native_calls import train_call

    class JointForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mot = model.mot
            if model.proprio_encoder is not None:
                self.proprio_encoder = model.proprio_encoder
            # Deliberately NOT registered: the native root also owns frozen
            # encoders and aliases of both experts, which DS must not recast.
            object.__setattr__(self, '_native', model)

        def forward(self, batch):
            return train_call('vpp2', self._native, batch, config=cfg)

    wrapped = JointForward()
    actual = list(wrapped.parameters())
    expected = [p for p in model.parameters() if p.requires_grad]
    if ({id(p) for p in actual} != {id(p) for p in expected}
            or any(not p.requires_grad for p in actual)):
        raise ValueError('VPP2 wrapper must own exactly all joint trainable parameters')
    return wrapped


def parameter_layout(model, *, partitioned=False):
    return [{'name': name, 'shape': list(p.ds_shape if partitioned else p.shape),
             'numel': int(p.ds_numel if partitioned else p.numel()), 'dtype': str(p.dtype)}
            for name, p in model.named_parameters() if p.requires_grad]


def native_checkpointing(model):
    """Record native activation checkpointing flags without changing them."""
    return {f'{name}.{flag}': bool(getattr(expert, flag))
            for name, expert in (('video', model.video_expert), ('action', model.action_expert))
            for flag in ('use_gradient_checkpointing', 'use_gradient_checkpointing_offload')
            if hasattr(expert, flag)}


def register_manual_access(model, register):
    """Only bypassed block modulation; never gather the full joint MoT as a leaf.

pre_dit reads time_embedding[0].weight only for dtype/device (valid even when
partitioned); its values are used through Linear.__call__ and normal DS hooks.
Both output heads are also called normally and own their modulation parameters.
"""
    registered, total = [], 0
    for name, expert in (('video', model.video_expert), ('action', model.action_expert)):
        if model.mot.mixtures[name] is not expert:
            raise ValueError('Unexpected VPP2 expert alias topology')
        for index, block in enumerate(expert.blocks):
            own = dict(block.named_parameters(recurse=False))
            if set(own) != {'modulation'}:
                raise ValueError('Unreviewed direct parameter access in VPP2 block')
            param = own['modulation']
            size = int(getattr(param, 'ds_numel', param.numel()))
            shape = tuple(getattr(param, 'ds_shape', param.shape))
            if len(shape) != 3 or shape[:2] != (1, 6) or size > 1_000_000:
                raise ValueError('Unexpected manual modulation parameter; refusing large gather')
            registered.append((f'{name}.blocks.{index}.modulation', param))
            total += size
    if not registered or total > 10_000_000:
        raise ValueError('Missing/unbounded VPP2 external parameters')
    # Validate every target before modifying any registry.
    for _, param in registered:
        register(model.mot, param)
    return [name for name, _ in registered]


def move_frozen_and_buffers(model, wrapped, device):
    """GPU-resident frozen encoders; no root .to() or precision conversion."""
    import torch
    trainable_ids = {id(p) for p in wrapped.parameters()}
    frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
    covered = set()
    for name in ('vae', 'clip_encoder', 'text_encoder'):
        auxiliary = getattr(model, name, None)
        if auxiliary is None:
            continue
        params = list(auxiliary.parameters())
        if any(p.requires_grad or id(p) in trainable_ids for p in params):
            raise ValueError('Frozen auxiliary overlaps trainable shards')
        covered.update(id(p) for p in params)
        auxiliary.to(device=device)
    if covered != frozen_ids:
        raise ValueError('Unreviewed frozen parameters outside native VAE/CLIP/text encoders')
    for module in wrapped.modules():
        for key, value in module._buffers.items():
            if value is not None:
                module._buffers[key] = value.to(device=device)
    # Native RoPE caches are unregistered complex tensors. Do not cast them.
    for expert in (model.video_expert, model.action_expert):
        frequencies = expert.freqs
        expert.freqs = (frequencies.to(device=device) if torch.is_tensor(frequencies)
                        else tuple(t.to(device=device) for t in frequencies))
    model.device = torch.device(device)
    model._restore_auxiliary_component_dtypes()


class VPP2Zero3Profile(NativeZeroProfile):
    """Same Accelerate update/scheduler/phase/replay contract, different shards."""

    def __init__(self, spec, repo, model, cfg, counts, device, *, startup=None):
        import torch
        import deepspeed
        from accelerate import Accelerator, DeepSpeedPlugin
        from omegaconf import open_dict
        from .native_factory import build_optimizer
        from .schedulers import build_scheduler
        from .gpu_smoke import frozen_hash
        from ..packaging.zero_runtime import validate_zero_runtime
        if spec.model != 'vpp2' or spec.mode != 'train' or spec.engine != VPP2_ZERO3_ENGINE:
            raise ValueError('VPP2-specific ZeRO-3 adapter, no implicit fallback')
        self.runtime_versions = validate_runtime_versions()
        self.zero_runtime = validate_zero_runtime(3, bucketed=True)
        validate_runtime_proof(self.zero_runtime)
        if cfg.train_mode != 'joint' or str(cfg.mixed_precision) != 'bf16' or int(cfg.gradient_accumulation_steps) != 1:
            raise ValueError('VPP2 joint/BF16/accumulation1 workload changed')
        self.spec, self.model, self.cfg, self.counts = spec, model, cfg, counts
        self.completed, self.final_proof = 0, {}
        with open_dict(cfg):
            cfg.batch_size = spec.batch_size
        self.layout = parameter_layout(model)
        if (sum(x['numel'] for x in self.layout) != counts['trainable']
                or any(x['dtype'] != 'torch.bfloat16' for x in self.layout)
                or any(p.device.type != 'cpu' or hasattr(p, 'ds_id') for p in model.parameters())):
            raise ValueError('Expected complete strictly loaded CPU BF16 joint parameters')
        self.frozen_dtypes = {n: str(p.dtype) for n, p in model.named_parameters() if not p.requires_grad}
        self.checkpointing = native_checkpointing(model)
        self.initial_frozen = frozen_hash(model, 'vpp2')
        if startup: startup.mark('frozen_cpu_hash_done')
        wrapped = trainable_wrapper(model, cfg)
        native_modes = [(m, m.training) for m in model.modules()]
        self.config_sha = file_sha(repo/NATIVE_CONFIGS['vpp2'])
        config = zero3_config(json.loads((repo/NATIVE_CONFIGS['vpp2']).read_text()), spec.batch_size, spec.world_size)
        plugin = DeepSpeedPlugin(hf_ds_config=config, zero3_init_flag=False)
        self.accelerator = Accelerator(deepspeed_plugin=plugin, gradient_accumulation_steps=1,
                                       mixed_precision='bf16', step_scheduler_with_optimizer=False)
        optimizer, self.optimizer_options = build_optimizer('vpp2', model, cfg)
        self.scheduler = build_scheduler('vpp2', optimizer, cfg, spec.world_size)
        move_frozen_and_buffers(model, wrapped, device)
        if startup: startup.mark('frozen_gpu_placement_done')
        if frozen_hash(model, 'vpp2') != self.initial_frozen:
            raise ValueError('Auxiliary placement changed saved frozen parameter bytes')
        # Existing-module conversion is eager in this DS release. It sends ONE
        # loaded parameter to GPU then partitions it, not a complete GPU model.
        initialize_partition_backend(spec.world_size)
        if startup:
            startup.ready('zero3_partition', canonical_sha({
                'layout': self.layout, 'config': config, 'frozen': self.initial_frozen}))
        deepspeed.zero.Init(module=wrapped, config_dict_or_path=config,
                            remote_device=None, dtype=torch.bfloat16)
        if startup: startup.mark('zero3_partition_done')
        if parameter_layout(model, partitioned=True) != self.layout:
            raise ValueError('ZeRO initialization changed logical parameter shapes/dtypes')
        self.engine, self.optimizer = self.accelerator.prepare(wrapped, optimizer)
        if startup: startup.mark('accelerate_prepare_done')
        self.engine.train()
        for module, training in native_modes:
            module.training = training
        self.external = register_manual_access(model, deepspeed.zero.register_external_parameter)
        self.initial_global_steps = int(self.engine.global_steps)
        self.conversions = []
        self.initial_masters = []
        for param in self.engine.optimizer.fp32_partitioned_groups_flat:
            ids = torch.tensor(exact_sample_indices(param.numel()), device=param.device, dtype=torch.long)
            self.initial_masters.append((ids, param.detach().reshape(-1)[ids].cpu().clone()))
        self.audit(require_states=False)
        self.optimizer.zero_grad(set_to_none=True)

    def audit(self, *, require_states):
        import torch
        from .local_sharding import partition_world
        engine, world = self.engine, partition_world(self.spec.world_size)
        optimizer = engine.optimizer
        if (engine.zero_optimization_stage() != 3 or optimizer.offload_optimizer or optimizer.offload_param
                or parameter_layout(self.model, partitioned=True) != self.layout):
            raise ValueError('Actual ZeRO-3 stage/offload/logical parameter layout differs')
        parameters = list(engine.module.parameters())
        expected_persistent = {id(p) for p in parameters if p.ds_numel <= PERSISTENCE_THRESHOLD}
        persistent = optimizer.parameter_offload.persistent_parameters
        if ({id(p) for p in persistent} != expected_persistent
                or len(persistent) != len(expected_persistent)
                or any(bool(p.ds_persist) != (id(p) in expected_persistent) for p in parameters)):
            raise ValueError('VPP2 ZeRO-3 small-parameter persistence policy differs')
        grouped = [p for group in optimizer.fp16_groups for p in group]
        if len(grouped) != len(parameters) or {id(p) for p in grouped} != {id(p) for p in parameters}:
            raise ValueError('Missing/duplicate joint parameters in actual optimizer shards')
        expected = sum((x['numel']+world-1)//world for x in self.layout)
        for param in parameters:
            part = param.ds_tensor
            if (not param.requires_grad or part.device.type != 'musa' or part.dtype != torch.bfloat16
                    or part.numel() != (param.ds_numel+world-1)//world):
                raise ValueError('Model parameter is not a BF16 GPU shard')
        masters = optimizer.fp32_partitioned_groups_flat
        if sum(p.numel() for p in masters) != expected or any(p.device.type != 'musa' or p.dtype != torch.float32 for p in masters):
            raise ValueError('Native AdamW master shards must be FP32 on GPU')
        gradients = optimizer.grad_partitions_flat_buffer
        if gradients.numel() != expected or gradients.device.type != 'musa':
            raise ValueError('Gradients are not partitioned on GPU')
        moments = []
        for param in masters:
            state = optimizer.optimizer.state.get(param, {})
            for key in ('exp_avg', 'exp_avg_sq'):
                if key not in state:
                    if require_states:
                        raise ValueError('AdamW moments missing after real updates')
                    continue
                tensor = state[key]
                if tensor.numel() != param.numel() or tensor.dtype != torch.float32 or tensor.device.type != 'musa':
                    raise ValueError('AdamW moment shard layout/dtype/device differs')
                moments.append(tensor)
        if require_states:
            for tensor in [*masters, *moments]:
                flat = tensor.detach().reshape(-1)
                for start in range(0, flat.numel(), 4_194_304):
                    if not bool(torch.isfinite(flat[start:start+4_194_304]).all()):
                        raise FloatingPointError('Nonfinite optimizer master/moment')
        if {n: str(p.dtype) for n, p in self.model.named_parameters() if not p.requires_grad} != self.frozen_dtypes:
            raise ValueError('Frozen auxiliary precision/freeze set changed')
        if native_checkpointing(self.model) != self.checkpointing:
            raise ValueError('Native VPP2 activation checkpointing changed')
        dc = audit_json_value(self.accelerator.state.deepspeed_plugin.deepspeed_config)
        return audit_json_value({'engine': self.spec.engine, 'zero_stage': 3, 'offload': 'none',
            'optimizer_class': type(optimizer).__name__, 'master_dtype': 'FP32', 'master_device': 'musa',
            'master_numel_per_rank': expected, 'AdamW_moment_numel_per_rank': sum(t.numel() for t in moments),
            'global_trainable_numel': self.counts['trainable'], 'parameter_layout': self.layout,
            'parameter_shard_numel_per_rank': expected, 'parameter_shard_dtype': 'BF16',
            'parameter_shard_device': 'musa', 'gradient_shard_numel_per_rank': gradients.numel(),
            'gradient_shard_dtype': str(gradients.dtype), 'gradient_shard_device': 'musa',
            'parameters_partitioned': True, 'gradient_partitioned': True,
            'persistent_parameter_threshold': PERSISTENCE_THRESHOLD,
            'persistent_parameter_count': len(persistent),
            'persistent_parameter_replicated_numel_per_rank': sum(int(p.ds_numel) for p in persistent),
            'zero_runtime': self.zero_runtime, 'runtime_versions': self.runtime_versions,
            'native_gradient_checkpointing': self.checkpointing,
            'native_config_sha256': self.config_sha, 'resolved_native_deepspeed_config': dc,
            'native_DeepSpeed_dtype_conversion': self.conversions,
            'zero3_adapter_contract': CONTRACT, 'zero3_config_sha256': canonical_sha(dc),
            'zero3_parameter_layout_sha256': canonical_sha(self.layout),
            'checkpoint_loaded_on_cpu_before_partition': True,
            'parameter_shapes_and_freeze_set_unchanged': True, 'frozen_auxiliary_dtype_unchanged': True,
            'external_modulation_parameters': len(self.external), 'external_modulation_names': self.external,
            'global_steps': engine.global_steps, 'initial_global_steps': self.initial_global_steps,
            'completed_optimizer_updates': self.completed, 'native_gradient_clipping': engine.gradient_clipping(),
            'phase_contract': PHASE_CONTRACT, **self.final_proof})

    def finish_timed_window(self):
        import torch
        import torch.distributed as dist
        from .gpu_smoke import frozen_hash
        if self.completed != self.spec.total:
            raise ValueError('Incomplete ZeRO-3 optimizer updates')
        masters = self.engine.optimizer.fp32_partitioned_groups_flat
        if len(masters) != len(self.initial_masters):
            raise ValueError('Optimizer shard layout changed after initialization')
        changed = sum(not torch.equal(p.detach().reshape(-1)[ids].cpu(), old)
                      for p, (ids, old) in zip(masters, self.initial_masters))
        count = torch.tensor(changed, device=masters[0].device)
        dist.all_reduce(count)
        if int(count) <= 0 or frozen_hash(self.model, 'vpp2') != self.initial_frozen:
            raise ValueError('Unchanged masters or changed frozen bytes after joint updates')
        self.final_proof = {'frozen_parameter_bytes_unchanged': True,
                            'cohort_sampled_master_change_count': int(count)}
        self.initial_masters = None
        return self.audit(require_states=True)
