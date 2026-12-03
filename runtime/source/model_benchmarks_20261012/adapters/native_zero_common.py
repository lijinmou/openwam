"""Shared native Accelerate/ZeRO construction and GPU-state audits.

Used by both capacity probes and the full profiling adapter. No generated
replacement optimizer configuration, offload, or native model modification.
"""
from __future__ import annotations

import importlib.util
import json

from ..packaging.native_zero_policy import NATIVE_STAGES, NATIVE_CONFIGS, exact_sample_indices


def validate_profile_audit(audit, metadata):
    """CPU-only strict acceptance of real sharded training, not stage-0 checks."""
    from .contract import NATIVE_ZERO_ENGINES, file_sha
    from .legacy import ROOT
    engine = metadata['parallel_mode']
    model = next((m for m, name in NATIVE_ZERO_ENGINES.items() if name == engine), None)
    if model is None:
        raise ValueError('Not a native ZeRO profiling engine')
    stage, world = NATIVE_STAGES[model], int(metadata['world_size'])
    expected = metadata['trainable_parameter_count']
    masters = audit.get('master_numel_per_rank', 0)
    groups = audit.get('master_partition_groups', 0)
    config_sha = file_sha(ROOT/'model_benchmarks_20261012/repos'/model/NATIVE_CONFIGS[model])
    if (audit.get('engine') != engine or audit.get('zero_stage') != stage
            or metadata.get('native_zero_stage') != stage or world not in (8, 16)
            or audit.get('offload') != 'none' or audit.get('master_dtype') != 'FP32'
            or audit.get('master_device') != 'musa' or groups <= 0 or masters <= 0
            or audit.get('global_trainable_numel') != expected
            or not expected <= masters*world <= expected+2*world*groups
            or audit.get('AdamW_moment_numel_per_rank') != 2*masters
            or audit.get('gradient_partitioned') is not (stage == 2)):
        raise ValueError('Native ZeRO FP32 master/AdamW/gradient partition audit failed')
    if (audit.get('native_config_sha256') != config_sha or metadata.get('native_config_sha256') != config_sha
            or audit.get('parameter_shapes_and_freeze_set_unchanged') is not True
            or audit.get('frozen_parameter_bytes_unchanged') is not True
            or audit.get('cohort_sampled_master_change_count', 0) <= 0
            or audit.get('completed_optimizer_updates') != metadata['steps']
            or audit.get('global_steps') != audit.get('initial_global_steps', -1)+metadata['steps']
            or audit.get('phase_contract') != 'actual_Accelerate_backward_then_step_single_ranges_v1'):
        raise ValueError('Native configuration/freeze/actual optimizer update evidence failed')
    dc = audit.get('resolved_native_deepspeed_config', {})
    zero = dc.get('zero_optimization', {})
    if (zero.get('stage') != stage or dc.get('gradient_accumulation_steps') != 1
            or dc.get('train_micro_batch_size_per_gpu') != metadata['batch_size_per_rank']
            or dc.get('train_batch_size') != metadata['batch_size_per_rank']*world
            or any(zero.get(k, {}).get('device', 'none') != 'none' for k in ('offload_param', 'offload_optimizer'))):
        raise ValueError('Resolved native ZeRO workload differs')
    if model == 'vpp2' and metadata.get('native_training_workload') != 'joint_video_action':
        raise ValueError('VPP2 performance must cover joint Video14B+Action2B training')
    if audit.get('native_DeepSpeed_dtype_conversion') != metadata.get('native_DeepSpeed_dtype_conversion'):
        raise ValueError('Native engine precision evidence differs across ranks')


def native_accelerator(model, repo, cfg, batch, world):
    """Use the native plugin/builder; resolve only original batch-size auto fields."""
    from accelerate import Accelerator, DeepSpeedPlugin
    if model == 'openwam':
        if int(cfg.training.zero_stage) != 2 or str(cfg.training.offload_optimizer_device) != 'none':
            raise ValueError('Original OpenWAM ZeRO-2/no-offload configuration changed')
        spec = importlib.util.spec_from_file_location('native_openwam_train_entry', repo/'scripts/train.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        accelerator = module._build_accelerator(cfg)
        plugin = accelerator.state.deepspeed_plugin
    else:
        raw = json.loads((repo/NATIVE_CONFIGS[model]).read_text())
        if int(raw['zero_optimization']['stage']) != NATIVE_STAGES[model]:
            raise ValueError('Original native ZeRO stage changed')
        plugin = DeepSpeedPlugin(hf_ds_config=raw)
        if model == 'motus':
            accumulation = int(cfg.training.get('gradient_accumulation_steps', 1))
            kwargs = {'mixed_precision': 'bf16'}
        else:
            if cfg.train_mode != 'joint': raise ValueError('VPP2 must train Video14B+Action2B joint')
            accumulation = int(cfg.gradient_accumulation_steps)
            kwargs = {'mixed_precision': str(cfg.mixed_precision), 'step_scheduler_with_optimizer': False}
        if accumulation != 1: raise ValueError('Benchmark uses native accumulation1')
        accelerator = Accelerator(deepspeed_plugin=plugin, gradient_accumulation_steps=accumulation, **kwargs)
    if int(cfg.training.gradient_accumulation_steps if model == 'openwam' else
           cfg.get('gradient_accumulation_steps', 1) if model == 'vpp2' else
           cfg.training.get('gradient_accumulation_steps', 1)) != 1:
        raise ValueError('Native accumulation changed')
    dc = plugin.deepspeed_config
    for key, value in {'train_micro_batch_size_per_gpu': batch,
                       'gradient_accumulation_steps': 1, 'train_batch_size': batch*world}.items():
        if dc.get(key) not in ('auto', value):
            raise ValueError('Native batch setting differs: '+key)
        dc[key] = value
    for key in ('offload_optimizer', 'offload_param'):
        if dc['zero_optimization'].get(key, {}).get('device', 'none') != 'none':
            raise ValueError('Native benchmark disallows CPU/NVMe offload')
    return accelerator


def audit_engine(engine, expected, world, stage, *, require_states):
    import torch
    from .local_sharding import partition_world
    world = partition_world(world)
    optimizer = engine.optimizer
    if (engine.zero_optimization_stage() != stage or bool(optimizer.cpu_offload)
            or bool(optimizer.partition_gradients) != (stage == 2)):
        raise ValueError('Actual native ZeRO stage/offload/gradient partition differs')
    masters = optimizer.single_partition_of_fp32_groups
    count = sum(p.numel() for p in masters)
    if (not expected <= count*world <= expected+2*world*len(masters)
            or any(p.dtype != torch.float32 or p.device.type != 'musa' for p in masters)):
        raise ValueError('FP32 optimizer master partition is not actually sharded/on GPU')
    moments = []
    for p in masters:
        state = optimizer.optimizer.state.get(p, {})
        for key in ('exp_avg', 'exp_avg_sq'):
            if key in state:
                t = state[key]
                if t.dtype != torch.float32 or t.device.type != 'musa' or t.numel() != p.numel():
                    raise ValueError('Native AdamW moment dtype/device/partition changed')
                moments.append(t)
            elif require_states:
                raise ValueError('No native AdamW moment after actual update')
    if require_states:
        # Bounded diagnostic workspace; don't allocate a full-model bool mask
        # which would itself create an artificial memory-capacity failure.
        for tensor in [*masters, *moments]:
            flat = tensor.detach().reshape(-1)
            for start in range(0, flat.numel(), 4_194_304):
                if not bool(torch.isfinite(flat[start:start+4_194_304]).all()):
                    raise FloatingPointError('Nonfinite native optimizer master/moment')
    return {'zero_stage': stage, 'optimizer_class': type(optimizer).__name__,
            'master_dtype': 'FP32', 'master_device': 'musa', 'master_partition_groups': len(masters),
            'offload': 'none', 'gradient_partitioned': bool(optimizer.partition_gradients),
            'master_numel_per_rank': count, 'global_trainable_numel': expected,
            'AdamW_moment_numel_per_rank': sum(t.numel() for t in moments),
            'native_gradient_clipping': engine.gradient_clipping(), 'global_steps': engine.global_steps}


def sample_masters(engine):
    import torch
    result = []
    for p in engine.optimizer.single_partition_of_fp32_groups:
        ids = torch.tensor(exact_sample_indices(p.numel()), dtype=torch.long, device=p.device)
        result.append((ids, p.detach().reshape(-1)[ids].cpu().clone()))
    return result



