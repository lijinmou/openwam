"""Motus native Accelerate training with explicit ZeRO-1, -2 or -3.

The checkpoint, native loss, optimizer groups, scheduler, post-backward clipping
and Accelerate's single backward+step update retain their original semantics.
ZeRO-3 partitions the already-loaded CPU model before any full-model GPU move.
Only the non-Module VAE remains outside DeepSpeed parameter ownership.
"""
from __future__ import annotations

import hashlib
import json

from .contract import MOTUS_ZERO_ENGINES, canonical_sha, file_sha
from .motus_zero_policy import (CONTRACT, EXTERNAL_CONTRACT, PHASE_CONTRACT,
                                PERSISTENCE_ELEMENTS, engine_stage, zero_config,
                                validate_profile_audit)
from .native_zero_profile import NativeZeroProfile
from ..packaging.native_zero_policy import audit_json_value, exact_sample_indices


def parameter_layout(model):
    """Logical shapes survive zero.Init replacing .data with empty tensors."""
    return [{'name': name, 'shape': list(getattr(param, 'ds_shape', param.shape)),
             'numel': int(getattr(param, 'ds_numel', param.numel())),
             'dtype': str(param.dtype), 'requires_grad': param.requires_grad}
            for name, param in model.named_parameters()]


def frozen_hash(model, *, partitioned):
    """Hash each frozen GPU shard and the original complete external VAE."""
    import torch
    digest = hashlib.sha256()
    values = [(name, p.ds_tensor if partitioned else p)
              for name, p in model.named_parameters() if not p.requires_grad]
    values += [('external_vae.' + name, p)
               for name, p in model.video_model.vae.model.named_parameters()]
    for name, value in values:
        digest.update(name.encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def place_auxiliary_and_buffers(model, wrapped, device):
    """Device-only movement; calling model.to() would touch all ZeRO shards."""
    import torch
    vae = model.video_model.vae
    if any(p.requires_grad for p in vae.model.parameters()):
        raise ValueError('Motus external VAE must remain frozen')
    vae.model.to(device=device)
    vae.device = torch.device(device)
    vae.scale = [value.to(device=device) for value in vae.scale]
    for owner in (model, model.video_model, model.video_module, model.action_module, model.und_module):
        owner.device = torch.device(device)
    model.grid_sizes = model.grid_sizes.to(device=device)
    model.video_module.grid_sizes = model.grid_sizes
    # WAN RoPE is an unregistered complex tensor: never cast its dtype.
    model.video_model.wan_model.freqs = model.video_model.wan_model.freqs.to(device=device)
    for module in wrapped.modules():
        for name, value in module._buffers.items():
            if value is not None:
                module._buffers[name] = value.to(device=device)


def bind_manual_access(model, wrapped, register):
    """Give bypassed native methods an actual per-layer __call__ boundary.

    Motus never invokes WAN/Action/Understanding block.forward. Registering all
    their QKV tensors on the root would gather every layer at once. These empty
    callable modules own only the external parameters used by their one native
    call; normal child Linear/norm/attention hooks remain untouched.
    """
    import torch
    if hasattr(wrapped, '_motus_zero3_calls'):
        raise ValueError('Motus ZeRO-3 call boundaries were already installed')
    layers = int(model.config.num_layers)
    wan, action, und = (model.video_model.wan_model.blocks,
                        model.action_expert.blocks, model.und_expert.blocks)
    if any(len(blocks) != layers for blocks in (wan, action, und)):
        raise ValueError('Motus trimodal layer topology differs')
    # Validate before installing method bindings or modifying any registry.
    for index in range(layers):
        for block, expected in ((wan[index], {'modulation'}),
                                (action[index], {'modulation', 'wan_action_qkv'}),
                                (und[index], {'wan_und_qkv'})):
            if set(dict(block.named_parameters(recurse=False))) != expected:
                raise ValueError('Unreviewed direct Motus block parameter access')
    direct = dict(model.action_expert.named_parameters(recurse=False))
    registers = direct.get('registers')
    if set(direct) != ({'registers'} if registers is not None else set()):
        raise ValueError('Unreviewed direct Motus action-expert parameter access')

    class NativeCall(torch.nn.Module):
        def __init__(self, native):
            super().__init__()
            object.__setattr__(self, '_native_call', native)

        def forward(self, *args, **kwargs):
            return self._native_call(*args, **kwargs)

    calls = torch.nn.ModuleDict()
    boundaries = []
    methods = ((model.video_module, 'compute_adaln_modulation', 1, 'video_modulation'),
               (model.action_module, 'compute_adaln_modulation', 1, 'action_modulation'),
               (model.video_module, 'process_joint_attention', 4, 'joint_attention'))
    bindings = []
    for owner, method, index_position, label in methods:
        native = getattr(owner, method)
        for index in range(layers):
            key = f'{label}_{index}'
            call = NativeCall(native)
            calls[key] = call
            if label == 'video_modulation':
                params = [(f'video_model.wan_model.blocks.{index}.modulation', wan[index].modulation)]
            elif label == 'action_modulation':
                params = [(f'action_expert.blocks.{index}.modulation', action[index].modulation)]
            else:
                params = [(f'action_expert.blocks.{index}.wan_action_qkv', action[index].wan_action_qkv),
                          (f'und_expert.blocks.{index}.wan_und_qkv', und[index].wan_und_qkv)]
            boundaries.append((key, call, params))

        def dispatch(*args, _label=label, _position=index_position, **kwargs):
            index = args[_position] if len(args) > _position else kwargs['layer_idx']
            if not isinstance(index, int) or not 0 <= index < layers:
                raise ValueError('Unexpected Motus layer index')
            return calls[f'{_label}_{index}'](*args, **kwargs)

        bindings.append((owner, method, dispatch))
    wrapped.add_module('_motus_zero3_calls', calls)
    proof = []
    for key, call, params in boundaries:
        for name, param in params:
            register(call, param)
            proof.append({'boundary': key, 'parameter': name,
                          'numel': int(getattr(param, 'ds_numel', param.numel()))})
    if registers is not None:
        if int(getattr(registers, 'ds_numel', registers.numel())) > PERSISTENCE_ELEMENTS:
            raise ValueError('Motus root register tokens unexpectedly exceed the small-parameter limit')
        register(wrapped, registers)
        proof.append({'boundary': 'native_training_root', 'parameter': 'action_expert.registers',
                      'numel': int(getattr(registers, 'ds_numel', registers.numel()))})
    for owner, method, dispatch in bindings:
        object.__setattr__(owner, method, dispatch)
    return proof


class MotusZeroProfile(NativeZeroProfile):
    """Reuse native forward, clipping tail, scheduler, update and MFU replay."""

    def __init__(self, spec, repo, model, wrapped, cfg, counts, device, *, startup=None):
        import torch
        import deepspeed
        from accelerate import Accelerator, DeepSpeedPlugin
        from omegaconf import open_dict
        from .native_factory import build_optimizer, move_native
        from .schedulers import build_scheduler
        from .vpp2_zero3 import initialize_partition_backend
        from ..packaging.zero_runtime import validate_zero_runtime
        if spec.model != 'motus' or spec.mode != 'train' or spec.engine not in MOTUS_ZERO_ENGINES:
            raise ValueError('Explicit Motus ZeRO training engine required; no fallback')
        self.stage = engine_stage(spec.engine)
        self.runtime = validate_zero_runtime(self.stage, bucketed=True)
        self.spec, self.model, self.cfg, self.counts = spec, model, cfg, counts
        self.completed, self.final_proof = 0, {}
        if int(cfg.training.get('gradient_accumulation_steps', 1)) != 1:
            raise ValueError('Native Motus gradient accumulation must remain one')
        with open_dict(cfg):
            cfg.training.batch_size = spec.batch_size
        self.checkpoint_layout = parameter_layout(model)
        if (sum(p['numel'] for p in self.checkpoint_layout if p['requires_grad']) != counts['trainable']
                or any(p.device.type != 'cpu' or hasattr(p, 'ds_id') for p in model.parameters())
                or {id(p) for p in wrapped.parameters()} != {id(p) for p in model.parameters()}):
            raise ValueError('Complete strictly loaded CPU Motus model/wrapper required')
        self.frozen_dtypes = {name: str(p.dtype) for name, p in model.named_parameters() if not p.requires_grad}
        self.vae_dtypes = {name: str(p.dtype) for name, p in model.video_model.vae.model.named_parameters()}
        self.config_sha = file_sha(repo / 'configs/zero1.json')
        config = zero_config(self.stage, spec.batch_size, spec.world_size,
                             json.loads((repo / 'configs/zero1.json').read_text()))
        plugin = DeepSpeedPlugin(hf_ds_config=config, zero3_init_flag=False)
        # Same construction/autocast/update semantics as NativeZeroProfile.
        self.accelerator = Accelerator(deepspeed_plugin=plugin, gradient_accumulation_steps=1,
                                       mixed_precision='bf16')
        if self.stage in (1, 2):
            # Native stage-1 builds AdamW only after the device-only transfer.
            move_native('motus', model, device)
        optimizer, self.optimizer_options = build_optimizer('motus', model, cfg)
        names = {id(p): name for name, p in model.named_parameters()}
        self.optimizer_groups = [dict(parameter_names=[names[id(p)] for p in group['params']],
                                      options={key: value for key, value in group.items() if key != 'params'})
                                 for group in optimizer.param_groups]
        assigned = [id(p) for group in optimizer.param_groups for p in group['params']]
        if (len(assigned) != len(set(assigned))
                or set(assigned) != {id(p) for p in model.parameters() if p.requires_grad}):
            raise ValueError('Native Motus optimizer groups omit/duplicate trainable parameters')
        self.scheduler = build_scheduler('motus', optimizer, cfg, spec.world_size)
        self.optimizer_group_ids = [tuple(id(p) for p in group['params'])
                                    for group in optimizer.param_groups]
        self.external = []
        if self.stage == 3:
            # Match DS's native BF16 conversion on CPU FIRST. Existing-module
            # zero.Init moves/partitions parameters but does not cast their dtype.
            # The non-Module VAE keeps every original FP32/other dtype exception.
            before_frozen = frozen_hash(model, partitioned=False)
            wrapped.bfloat16()
            if frozen_hash(model, partitioned=False) != before_frozen:
                raise ValueError('Native BF16 conversion changed frozen Motus/VAE bytes')
            place_auxiliary_and_buffers(model, wrapped, device)
            if startup:
                startup.mark('motus_frozen_auxiliary_placement_done')
            initialize_partition_backend(spec.world_size)
            # Register tiny call modules before DS recursively installs hooks.
            self.external = bind_manual_access(model, wrapped, deepspeed.zero.register_external_parameter)
            if startup:
                startup.ready('motus_zero3_partition', canonical_sha({
                    'layout': parameter_layout(model), 'config': config,
                    'external': self.external}))
            deepspeed.zero.Init(module=wrapped, config_dict_or_path=config,
                                remote_device=None, dtype=torch.bfloat16)
            if startup:
                startup.mark('motus_zero3_partition_done')
        else:
            if startup:
                startup.ready('motus_zero12_initialize', canonical_sha({
                    'layout': self.checkpoint_layout, 'config': config}))
        self.engine, self.optimizer = self.accelerator.prepare(wrapped, optimizer)
        self.engine.train()
        self.layout = parameter_layout(model)
        before = {p['name']: p for p in self.checkpoint_layout}
        after = {p['name']: p for p in self.layout}
        if before.keys() != after.keys() or any(
                (p['shape'], p['numel'], p['requires_grad']) !=
                (after[name]['shape'], after[name]['numel'], after[name]['requires_grad'])
                for name, p in before.items()):
            raise ValueError('Motus ZeRO changed logical shapes or frozen set')
        if any(p['dtype'] != 'torch.bfloat16' for p in self.layout):
            raise ValueError('Motus native DeepSpeed BF16 parameter conversion differs')
        self.conversions = [{'name': name, 'before': p['dtype'], 'after': after[name]['dtype']}
                            for name, p in before.items() if p['dtype'] != after[name]['dtype']]
        if any(item['before'] != 'torch.float32' or item['after'] != 'torch.bfloat16'
               or not item['name'].startswith(('action_expert.time_embedding.',
                                                'action_expert.time_projection.'))
               for item in self.conversions):
            raise ValueError('Unreviewed Motus native DeepSpeed precision conversion')
        self.initial_global_steps = int(self.engine.global_steps)
        self.initial_masters = []
        for param in self._masters():
            ids = torch.tensor(exact_sample_indices(param.numel()), dtype=torch.long, device=param.device)
            self.initial_masters.append((ids, param.detach().reshape(-1)[ids].cpu().clone()))
        # DS conversion precedes baseline, matching the existing native adapter.
        self.initial_frozen = frozen_hash(model, partitioned=self.stage == 3)
        self.audit(require_states=False)
        self.optimizer.zero_grad(set_to_none=True)
        if startup:
            startup.mark('motus_zero_ready')

    def _masters(self):
        optimizer = self.engine.optimizer
        return (optimizer.fp32_partitioned_groups_flat if self.stage == 3
                else optimizer.single_partition_of_fp32_groups)

    def audit(self, *, require_states):
        import torch
        from .native_zero_common import audit_engine
        from .local_sharding import partition_world
        opt, world = self.engine.optimizer, partition_world(self.spec.world_size)
        if parameter_layout(self.model) != self.layout:
            raise ValueError('Motus logical parameter layout/precision changed')
        frozen = {name: str(p.dtype) for name, p in self.model.named_parameters() if not p.requires_grad}
        vae = {name: str(p.dtype) for name, p in self.model.video_model.vae.model.named_parameters()}
        if (frozen != self.frozen_dtypes or vae != self.vae_dtypes
                or any(p.requires_grad or p.device.type != 'musa'
                       for p in self.model.video_model.vae.model.parameters())):
            raise ValueError('Motus frozen VLM/external VAE dtype/device/freeze policy changed')
        proof = {}
        if self.stage in (1, 2):
            proof.update(audit_engine(self.engine, self.counts['trainable'], world,
                                      self.stage, require_states=require_states))
            if any(p.dtype != torch.bfloat16 or p.device.type != 'musa' for p in self.model.parameters()):
                raise ValueError('Motus native replicated BF16 parameter placement differs')
            actual_groups = [tuple(id(p) for p in group) for group in opt.bit16_groups]
        else:
            parameters = list(self.model.parameters())
            trainable = [p for p in parameters if p.requires_grad]
            grouped = [p for group in opt.fp16_groups for p in group]
            expected = sum((p.ds_numel + world - 1) // world for p in trainable)
            if (self.engine.zero_optimization_stage() != 3 or opt.offload_optimizer or opt.offload_param
                    or len(grouped) != len(trainable)
                    or {id(p) for p in grouped} != {id(p) for p in trainable}
                    or any(p.ds_tensor.numel() != (p.ds_numel + world - 1) // world
                           or p.ds_tensor.device.type != 'musa' or p.ds_tensor.dtype != torch.bfloat16
                           for p in parameters)):
                raise ValueError('Motus actual ZeRO-3 parameter shards/optimizer coverage differ')
            masters = self._masters()
            gradients = opt.grad_partitions_flat_buffer
            if (sum(p.numel() for p in masters) != expected or gradients.numel() != expected
                    or gradients.device.type != 'musa' or gradients.dtype != torch.bfloat16
                    or any(p.device.type != 'musa' or p.dtype != torch.float32 for p in masters)):
                raise ValueError('Motus ZeRO-3 FP32 GPU master/gradient partitions differ')
            moments = []
            for param in masters:
                for key in ('exp_avg', 'exp_avg_sq'):
                    value = opt.optimizer.state.get(param, {}).get(key)
                    if value is None:
                        if require_states:
                            raise ValueError('Motus AdamW state missing after real update')
                        continue
                    if value.dtype != torch.float32 or value.device.type != 'musa' or value.numel() != param.numel():
                        raise ValueError('Motus AdamW shard dtype/device/shape differs')
                    moments.append(value)
            if require_states:
                for value in [*masters, *moments]:
                    flat = value.detach().reshape(-1)
                    for start in range(0, flat.numel(), 4_194_304):
                        if not bool(torch.isfinite(flat[start:start + 4_194_304]).all()):
                            raise FloatingPointError('Nonfinite Motus optimizer shard')
            persistent = [p for p in parameters if getattr(p, 'ds_persist', False)]
            if any(bool(getattr(p, 'ds_persist', False)) != (p.ds_numel <= PERSISTENCE_ELEMENTS)
                   for p in parameters):
                raise ValueError('Motus small-parameter persistence policy differs')
            qkv_ids = {id(p) for blocks, name in ((self.model.action_expert.blocks, 'wan_action_qkv'),
                                                 (self.model.und_expert.blocks, 'wan_und_qkv'))
                       for block in blocks for p in [getattr(block, name)]}
            root_external = getattr(self.engine.module, '_external_params', {})
            if qkv_ids.intersection(root_external):
                raise ValueError('Motus root unexpectedly gathers all external QKV parameters')
            named = dict(self.model.named_parameters())
            for entry in self.external:
                owner = (self.engine.module if entry['boundary'] == 'native_training_root'
                         else self.engine.module._motus_zero3_calls[entry['boundary']])
                if id(named[entry['parameter']]) not in getattr(owner, '_external_params', {}):
                    raise ValueError('Motus external parameter registration was lost')
            actual_groups = [[] for _ in self.optimizer_group_ids]
            for index, group in enumerate(opt.fp16_groups):
                actual_groups[opt.sub_group_to_group_id[index]].extend(id(p) for p in group)
            actual_groups = [tuple(group) for group in actual_groups]
            proof.update(zero_stage=3, optimizer_class=type(opt).__name__, offload='none',
                         master_dtype='FP32', master_device='musa', master_numel_per_rank=expected,
                         master_partition_groups=len(masters), AdamW_moment_numel_per_rank=sum(p.numel() for p in moments),
                         parameter_shard_numel_per_rank=sum(p.ds_tensor.numel() for p in parameters),
                         parameter_shard_dtype='BF16', parameter_shard_device='musa',
                         gradient_shard_numel_per_rank=gradients.numel(),
                         gradient_shard_dtype=str(gradients.dtype), gradient_shard_device='musa',
                         gradient_partitioned=True, global_trainable_numel=self.counts['trainable'],
                         native_gradient_clipping=self.engine.gradient_clipping(), global_steps=int(self.engine.global_steps),
                         stage3_param_persistence_threshold=PERSISTENCE_ELEMENTS,
                         persisted_parameter_tensors=len(persistent),
                         persisted_parameter_numel=sum(p.ds_numel for p in persistent),
                         persistent_parameter_policy_verified=True, external_parameter_contract=EXTERNAL_CONTRACT,
                         external_parameter_boundary_count=len({entry['boundary'] for entry in self.external}),
                         external_parameter_names=self.external, external_qkv_root_registration=False)
        if actual_groups != self.optimizer_group_ids:
            raise ValueError('Motus native optimizer group membership/order changed')
        # DS/Accelerate may resolve disabled clipping/default bounds to +inf.
        # Normalize only the evidence copy; never mutate the live engine config.
        resolved = audit_json_value(self.accelerator.state.deepspeed_plugin.deepspeed_config)
        proof.update(engine=self.spec.engine, native_config_sha256=self.config_sha,
                     native_DeepSpeed_dtype_conversion=self.conversions,
                     resolved_native_deepspeed_config=resolved, parameter_layout=self.layout,
                     initial_global_steps=self.initial_global_steps, completed_optimizer_updates=self.completed,
                     parameter_shapes_and_freeze_set_unchanged=True, parameters_partitioned=self.stage == 3,
                     checkpoint_loaded_on_cpu_before_partition=True, frozen_auxiliary_dtype_unchanged=True,
                     native_optimizer_groups_unchanged=True, native_optimizer_groups=self.optimizer_groups,
                     EMA_enabled=False, phase_contract=PHASE_CONTRACT,
                     motus_zero_adapter_contract=CONTRACT, zero_config_sha256=canonical_sha(resolved),
                     zero_parameter_layout_sha256=canonical_sha(self.layout), deepspeed_runtime=self.runtime,
                     native_precision_note='Preserves native DeepSpeed BF16 conversion; native Action time embedding/projection FP32 compute assertions are not rewritten.',
                     **self.final_proof)
        return audit_json_value(proof)

    def finish_timed_window(self):
        """Expensive state checks run only after profiling and peak-memory readout."""
        import torch
        import torch.distributed as dist
        if self.completed != self.spec.total:
            raise ValueError('Incomplete Motus native training window')
        changed = sum(not torch.equal(p.detach().reshape(-1)[ids].cpu(), old)
                      for p, (ids, old) in zip(self._masters(), self.initial_masters))
        cohort = torch.tensor(changed, device=self._masters()[0].device, dtype=torch.int64)
        dist.all_reduce(cohort)
        if int(cohort.item()) <= 0:
            raise ValueError('No sampled Motus FP32 master changed in the cohort')
        if frozen_hash(self.model, partitioned=self.stage == 3) != self.initial_frozen:
            raise ValueError('Motus frozen VLM/VAE bytes changed during training')
        self.final_proof = {'frozen_parameter_bytes_unchanged': True,
                            'cohort_sampled_master_change_count': int(cohort.item())}
        self.initial_masters = None
        return self.audit(require_states=True)
