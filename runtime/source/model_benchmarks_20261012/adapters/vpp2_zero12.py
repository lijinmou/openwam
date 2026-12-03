"""VPP2 joint ZeRO-1/2 with native Accelerate, AdamW and BF16 precision.

The trainable experts remain complete GPU replicas in both stages. Frozen
VAE/CLIP stay outside the DeepSpeed module so their FP32/FP16 exceptions are
preserved. Stage 2 uses the common DeepSpeed 0.19.3+3791c4da package with #7965 and the
25M-element optimizer all-gather implementation. Neither path implies that a
particular GPU has enough memory; no offload or fallback is performed here.
"""
from __future__ import annotations

import json

from .contract import VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE, canonical_sha, file_sha
from .native_zero_common import audit_engine, sample_masters
from .native_zero_profile import NativeZeroProfile
from .vpp2_zero3 import (move_frozen_and_buffers, native_checkpointing,
                         parameter_layout, trainable_wrapper,
                         validate_runtime_versions, initialize_partition_backend)
from .vpp2_zero3_policy import (ALLGATHER_BUCKET_ELEMENTS, PHASE_CONTRACT,
                                validate_runtime_proof)
from .vpp2_zero12_policy import CONTRACT, zero12_config
from ..packaging.native_zero_policy import NATIVE_CONFIGS, audit_json_value


def optimizer_parameter_groups(model, optimizer):
    """Name the actual native groups before DeepSpeed replaces their storage."""
    names = {id(param): name for name, param in model.named_parameters() if param.requires_grad}
    result, seen = [], []
    for group in optimizer.param_groups:
        params = list(group['params'])
        if not params or any(id(param) not in names for param in params):
            raise ValueError('Native VPP2 optimizer includes empty/frozen/unowned parameters')
        seen.extend(id(param) for param in params)
        result.append({'parameter_names': [names[id(param)] for param in params],
                       'numel': sum(param.numel() for param in params)})
    if len(seen) != len(set(seen)) or set(seen) != set(names):
        raise ValueError('Native VPP2 optimizer does not cover each joint parameter exactly once')
    return result


class VPP2Zero12Profile(NativeZeroProfile):
    """Native update/replay contract with explicit stage-1/2 construction.

    The runner's general wrapper registers the frozen native root. Replace it
    with the same trainable-only wrapper used by VPP2 ZeRO-3; the public
    signature still accepts ``wrapped`` for the shared runner interface.
    NativeZeroProfile supplies forward, backward_step, _tail and replay_step;
    its backward_update observes Accelerate's single backward+step call.
    """

    def __init__(self, spec, repo, model, wrapped, cfg, counts, device, *, startup=None):
        from accelerate import Accelerator, DeepSpeedPlugin
        from omegaconf import open_dict
        from .native_factory import build_optimizer
        from .schedulers import build_scheduler
        from .gpu_smoke import frozen_hash
        from ..packaging.zero_runtime import validate_zero_runtime
        if (spec.model != 'vpp2' or spec.mode != 'train'
                or spec.engine not in (VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE)):
            raise ValueError('Explicit VPP2 joint ZeRO-1/2 adapter required; no implicit fallback')
        if (cfg.train_mode != 'joint' or str(cfg.mixed_precision) != 'bf16'
                or int(cfg.gradient_accumulation_steps) != 1):
            raise ValueError('VPP2 joint/BF16/accumulation1 workload changed')
        self.spec, self.model, self.cfg, self.counts = spec, model, cfg, counts
        self.stage = 1 if spec.engine == VPP2_ZERO1_ENGINE else 2
        self.completed, self.final_proof = 0, {}
        self.runtime_versions = validate_runtime_versions()
        self.zero_runtime = validate_zero_runtime(self.stage, bucketed=True)
        validate_runtime_proof(self.zero_runtime)
        with open_dict(cfg):
            cfg.batch_size = spec.batch_size
        self.layout = parameter_layout(model)
        if (sum(param['numel'] for param in self.layout) != counts['trainable']
                or any(param['dtype'] != 'torch.bfloat16' for param in self.layout)
                or any(param.device.type != 'cpu' or hasattr(param, 'ds_id')
                       for param in model.parameters())):
            raise ValueError('Expected complete strictly loaded CPU BF16 VPP2 joint parameters')
        self.signature = {name: (tuple(param.shape), str(param.dtype), param.requires_grad)
                          for name, param in model.named_parameters()}
        self.frozen_dtypes = {name: str(param.dtype) for name, param in model.named_parameters()
                              if not param.requires_grad}
        self.checkpointing = native_checkpointing(model)
        self.initial_frozen = frozen_hash(model, 'vpp2')
        if startup:
            startup.mark('frozen_cpu_hash_done')
        wrapped = trainable_wrapper(model, cfg)
        native_modes = [(module, module.training) for module in model.modules()]
        self.config_sha = file_sha(repo/NATIVE_CONFIGS['vpp2'])
        config = zero12_config(json.loads((repo/NATIVE_CONFIGS['vpp2']).read_text()),
                               self.stage, spec.batch_size, spec.world_size)
        plugin = DeepSpeedPlugin(hf_ds_config=config, zero3_init_flag=False)
        self.accelerator = Accelerator(deepspeed_plugin=plugin, gradient_accumulation_steps=1,
                                       mixed_precision='bf16', step_scheduler_with_optimizer=False)
        # Device-only movement of the trainable wrapper does not traverse the
        # native root's aliases or recast the frozen VAE/CLIP components.
        wrapped.to(device=device)
        move_frozen_and_buffers(model, wrapped, device)
        if startup:
            startup.mark('vpp2_zero12_gpu_placement_done')
        if frozen_hash(model, 'vpp2') != self.initial_frozen:
            raise ValueError('GPU placement changed native frozen VPP2 parameter bytes')
        optimizer, self.optimizer_options = build_optimizer('vpp2', model, cfg)
        self.optimizer_groups = optimizer_parameter_groups(model, optimizer)
        self.group_parameter_ids = [[id(param) for param in group['params']]
                                    for group in optimizer.param_groups]
        self.scheduler = build_scheduler('vpp2', optimizer, cfg, spec.world_size)
        initialize_partition_backend(spec.world_size)
        if startup:
            startup.ready('vpp2_zero12_initialize', canonical_sha({
                'layout': self.layout, 'config': config,
                'groups': self.optimizer_groups, 'frozen': self.initial_frozen}))
        self.engine, self.optimizer = self.accelerator.prepare(wrapped, optimizer)
        if startup:
            startup.mark('accelerate_prepare_done')
        self.engine.train()
        for module, training in native_modes:
            module.training = training
        after = {name: (tuple(param.shape), str(param.dtype), param.requires_grad)
                 for name, param in model.named_parameters()}
        if (self.signature.keys() != after.keys()
                or any((before[0], before[2]) != (after[name][0], after[name][2])
                       for name, before in self.signature.items())):
            raise ValueError('VPP2 ZeRO-1/2 changed parameter shapes or the native freeze set')
        self.conversions = [{'name': name, 'before': before[1], 'after': after[name][1]}
                            for name, before in self.signature.items() if before[1] != after[name][1]]
        if self.conversions:
            raise ValueError('VPP2 ZeRO-1/2 changed native BF16/FP32/FP16 parameter precision')
        self.initial_global_steps = int(self.engine.global_steps)
        self.initial_masters = sample_masters(self.engine)
        self.audit(require_states=False)
        self.optimizer.zero_grad(set_to_none=True)

    def audit(self, *, require_states):
        import torch
        optimizer = self.engine.optimizer
        proof = audit_engine(self.engine, self.counts['trainable'], self.spec.world_size,
                             self.stage, require_states=require_states)
        if not isinstance(optimizer.optimizer, torch.optim.AdamW):
            raise ValueError('VPP2 must retain the native torch AdamW optimizer')
        if (bool(optimizer.overlap_comm) != (self.stage == 2)
                or optimizer.allgather_bucket_size != ALLGATHER_BUCKET_ELEMENTS
                or optimizer.reduce_bucket_size != ALLGATHER_BUCKET_ELEMENTS
                or (self.stage == 2 and (not optimizer.contiguous_gradients or not optimizer.reduce_scatter))):
            raise ValueError('VPP2 ZeRO-1/2 actual bucket/overlap implementation differs')
        if parameter_layout(self.model) != self.layout:
            raise ValueError('VPP2 ZeRO-1/2 logical trainable parameter layout changed')
        parameters = list(self.engine.module.parameters())
        groups = optimizer.bit16_groups
        grouped = [param for group in groups for param in group]
        if (len(grouped) != len(parameters)
                or {id(param) for param in grouped} != {id(param) for param in parameters}
                or [[id(param) for param in group] for group in groups] != self.group_parameter_ids
                or any(not param.requires_grad or param.device.type != 'musa'
                       or param.dtype != torch.bfloat16 or hasattr(param, 'ds_id')
                       for param in parameters)):
            raise ValueError('VPP2 ZeRO-1/2 BF16 model replicas/native optimizer groups differ')
        partitions = [2 * ((group['numel'] + 2*self.spec.world_size - 1) // (2*self.spec.world_size))
                      for group in self.optimizer_groups]
        masters = optimizer.single_partition_of_fp32_groups
        if (len(masters) != len(partitions)
                or [param.numel() for param in masters] != partitions
                or list(optimizer.partition_size) != partitions
                or list(optimizer.partition_count) != [self.spec.world_size]*len(partitions)
                or len(optimizer.bit16_groups_flat) != len(partitions)
                or any(flat.numel() != partition*self.spec.world_size
                       or flat.dtype != torch.bfloat16 or flat.device.type != 'musa'
                       for flat, partition in zip(optimizer.bit16_groups_flat, partitions))):
            raise ValueError('VPP2 ZeRO-1/2 actual group storage/padding differs')
        if ({name: (tuple(param.shape), str(param.dtype), param.requires_grad)
             for name, param in self.model.named_parameters()} != self.signature
                or {name: str(param.dtype) for name, param in self.model.named_parameters()
                    if not param.requires_grad} != self.frozen_dtypes
                or native_checkpointing(self.model) != self.checkpointing):
            raise ValueError('VPP2 frozen auxiliary precision/checkpointing changed')
        dc = audit_json_value(self.accelerator.state.deepspeed_plugin.deepspeed_config)
        proof.update(
            engine=self.spec.engine, native_config_sha256=self.config_sha,
            native_DeepSpeed_dtype_conversion=self.conversions,
            resolved_native_deepspeed_config=dc,
            initial_global_steps=self.initial_global_steps,
            completed_optimizer_updates=self.completed,
            parameter_layout=self.layout, optimizer_parameter_groups=self.optimizer_groups,
            master_partition_sizes=partitions, partition_count=list(optimizer.partition_count),
            parameter_storage='replicated_BF16', parameter_dtype='BF16', parameter_device='musa',
            parameter_numel_per_rank=sum(param.numel() for param in parameters),
            parameters_partitioned=False, parameter_shapes_and_freeze_set_unchanged=True,
            frozen_auxiliary_dtype_unchanged=True, checkpoint_loaded_on_cpu_before_partition=True,
            native_gradient_checkpointing=self.checkpointing,
            runtime_versions=self.runtime_versions, zero_runtime=self.zero_runtime,
            allgather_bucket_elements=ALLGATHER_BUCKET_ELEMENTS,
            allgather_bucket_scope='zero12_optimizer_flat_groups_only',
            zero2_overlap_comm=bool(optimizer.overlap_comm),
            vpp2_zero12_adapter_contract=CONTRACT,
            zero_config_sha256=canonical_sha(dc),
            zero_parameter_layout_sha256=canonical_sha(self.layout),
            phase_contract=PHASE_CONTRACT, **self.final_proof)
        return audit_json_value(proof)

    def finish_timed_window(self):
        if len(self.engine.optimizer.single_partition_of_fp32_groups) != len(self.initial_masters):
            raise ValueError('VPP2 optimizer shard layout changed after initialization')
        return super().finish_timed_window()
