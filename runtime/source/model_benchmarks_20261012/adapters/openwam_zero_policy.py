"""OpenWAM's explicit ZeRO-1/2/3 profiling contract (no offload).

Configuration policy is CPU-only. Runtime audits must still demonstrate actual
GPU state partitioning; these settings alone are not a validation result.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os

from .contract import OPENWAM_ZERO_ENGINES, canonical_sha, file_sha

ENGINE_STAGES = dict(zip(OPENWAM_ZERO_ENGINES, (1, 2, 3)))
CONTRACT = 'openwam_native_bf16_adamw_zero123_no_offload_v1'
PHASE_CONTRACT = 'actual_Accelerate_backward_then_step_single_ranges_v1'
BUCKET_ELEMENTS = 100_000_000
PERSISTENCE_ELEMENTS = 100_000
ZERO3_OVERRIDES = {
    'stage3_param_persistence_threshold': PERSISTENCE_ELEMENTS,
    'stage3_prefetch_bucket_size': BUCKET_ELEMENTS,
    'stage3_max_live_parameters': 6_000_000_000,
    'stage3_max_reuse_distance': 1_000_000_000,
    'stage3_gather_16bit_weights_on_model_save': False,
}


def _int_env(name, default):
    value = os.environ.get(name)
    return default if value in (None, "") else int(value)


def zero3_overrides():
    """Reviewed ZeRO-3 knobs, overridable one at a time for A/B experiments.

    Every variable is unset by default, so the out-of-the-box config is exactly
    ``ZERO3_OVERRIDES``.  Values are element counts, matching DeepSpeed.
    """
    result = dict(ZERO3_OVERRIDES)
    result['stage3_param_persistence_threshold'] = _int_env(
        "OPENWAM_ZERO3_PERSIST_THRESHOLD", result['stage3_param_persistence_threshold'])
    result['stage3_prefetch_bucket_size'] = _int_env(
        "OPENWAM_ZERO3_PREFETCH_BUCKET", result['stage3_prefetch_bucket_size'])
    result['stage3_max_live_parameters'] = _int_env(
        "OPENWAM_ZERO3_MAX_LIVE_PARAMS", result['stage3_max_live_parameters'])
    result['stage3_max_reuse_distance'] = _int_env(
        "OPENWAM_ZERO3_MAX_REUSE_DISTANCE", result['stage3_max_reuse_distance'])
    return result


def zero_config(native, batch, world, stage):
    """Resolve the native builder's config, changing only requested ZeRO knobs."""
    if (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
            or world not in ((8, 16, 32, 48, 56, 64, 80) if stage in (1, 3) else (8, 16))
            or stage not in (1, 2, 3)):
        raise ValueError('OpenWAM ZeRO requires a positive batch and an approved rank count')
    result = deepcopy(native)
    zero = result.get('zero_optimization', {})
    if zero.get('stage') != stage or 'optimizer' in result or 'scheduler' in result:
        raise ValueError('Use the requested native stage and external native AdamW/scheduler')
    if any(zero.get(k, {}).get('device', 'none') != 'none'
           for k in ('offload_optimizer', 'offload_param')):
        raise ValueError('OpenWAM benchmark does not permit CPU/NVMe offload')
    for key, value in {'train_micro_batch_size_per_gpu': batch,
                       'gradient_accumulation_steps': 1,
                       'train_batch_size': batch * world}.items():
        if result.get(key) not in ('auto', value):
            raise ValueError('Native OpenWAM batch/accumulation differs: ' + key)
        result[key] = value
    if (result.get('bf16', {}).get('enabled', 'auto') not in (True, 'auto')
            or result.get('fp16', {}).get('enabled', False) not in (False, 'auto')):
        raise ValueError('OpenWAM must keep its native BF16 mixed precision')
    result['bf16'] = {'enabled': True}
    result['fp16'] = {'enabled': False}
    zero.update(stage=stage, overlap_comm=True, contiguous_gradients=True,
                reduce_bucket_size=_int_env("OPENWAM_ZERO3_REDUCE_BUCKET", BUCKET_ELEMENTS))
    if stage in (1, 2):
        zero['allgather_bucket_size'] = BUCKET_ELEMENTS
    else:
        zero.update(zero3_overrides())
    result['zero_optimization'] = zero
    from .local_sharding import configure
    return configure(result)


def validate_profile_audit(audit, metadata):
    """Validate new OpenWAM evidence; legacy native-ZeRO2 uses its old policy."""
    engine = metadata.get('parallel_mode')
    stage = ENGINE_STAGES.get(engine)
    from .local_sharding import metadata_world
    world = metadata_world(metadata)
    expected = metadata['trainable_parameter_count']
    layout = audit.get('parameter_layout', [])
    if (stage is None or world not in ((8, 16, 32, 48, 56, 64, 80) if stage in (1, 3) else (8, 16))
            or audit.get('engine') != engine
            or audit.get('zero_stage') != stage or metadata.get('native_zero_stage') != stage
            or not layout or len({p['name'] for p in layout}) != len(layout)
            or any(p['numel'] != math.prod(p['shape']) for p in layout)
            or sum(p['numel'] for p in layout if p['requires_grad']) != expected
            or audit.get('global_trainable_numel') != expected):
        raise ValueError('OpenWAM ZeRO stage/parameter coverage differs')
    from .legacy import ROOT
    native_sha = file_sha(ROOT / 'model_benchmarks_20261012/repos/openwam/configs/train.yaml')
    config = audit.get('resolved_native_deepspeed_config', {})
    zero = config.get('zero_optimization', {})
    identities = {'openwam_zero_adapter_contract': CONTRACT,
                  'zero_config_sha256': canonical_sha(config),
                  'zero_parameter_layout_sha256': canonical_sha(layout),
                  'native_config_sha256': native_sha}
    if any(audit.get(k) != v or metadata.get(k) != v for k, v in identities.items()):
        raise ValueError('OpenWAM native config/layout identity differs')
    checks = {'offload': 'none', 'master_dtype': 'FP32', 'master_device': 'musa',
              'gradient_partitioned': stage != 1, 'parameters_partitioned': stage == 3,
              'parameter_shapes_and_freeze_set_unchanged': True,
              'frozen_parameter_bytes_unchanged': True,
              'phase_contract': PHASE_CONTRACT,
              'completed_optimizer_updates': metadata['steps'], 'EMA_enabled': False}
    if any(audit.get(k) != v for k, v in checks.items()):
        raise ValueError('OpenWAM actual shards/update/freeze evidence failed')
    masters = audit.get('master_numel_per_rank', 0)
    groups = audit.get('master_partition_groups', 0)
    if (masters <= 0 or groups <= 0
            or audit.get('AdamW_moment_numel_per_rank') != 2 * masters
            or audit.get('global_steps') != audit.get('initial_global_steps', -1) + metadata['steps']
            or audit.get('cohort_sampled_master_change_count', 0) <= 0
            or audit.get('native_DeepSpeed_dtype_conversion') != metadata.get('native_DeepSpeed_dtype_conversion')):
        raise ValueError('OpenWAM optimizer partition/real update evidence failed')
    runtime = audit.get('deepspeed_runtime', {})
    if (not audit.get('deepspeed_version') or not runtime.get('version')
            or 7965 not in runtime.get('upstream_fixes', [])
            or any(not isinstance(runtime.get(k), str) or len(runtime[k]) != 64
                   for k in ('stage12_sha256', 'utils_sha256'))
            or stage in (1, 2) and runtime.get('bucketed_allgather') is not True):
        raise ValueError('Complete patched DeepSpeed 0.19.3+3791c4da runtime proof missing')
    if (zero.get('stage') != stage or zero.get('overlap_comm') is not True
            or zero.get('contiguous_gradients') is not True
            or zero.get('reduce_bucket_size') != BUCKET_ELEMENTS
            or any(zero.get(k, {}).get('device', 'none') != 'none'
                   for k in ('offload_param', 'offload_optimizer'))
            or config.get('bf16', {}).get('enabled') is not True
            or config.get('fp16', {}).get('enabled', False) is not False
            or config.get('gradient_accumulation_steps') != 1
            or config.get('train_micro_batch_size_per_gpu') != metadata['batch_size_per_rank']
            or config.get('train_batch_size') != metadata['batch_size_per_rank'] * metadata['world_size']
            or config.get('gradient_clipping') != audit.get('native_gradient_clipping')
            or metadata.get('native_training_workload') != 'joint_video_action'):
        raise ValueError('OpenWAM resolved workload/precision/ZeRO settings differ')
    if stage in (1, 2):
        if (not expected <= masters * world <= expected + 2 * world * groups
                or zero.get('allgather_bucket_size') != BUCKET_ELEMENTS
                or audit.get('actual_allgather_bucket_size') != BUCKET_ELEMENTS):
            raise ValueError('OpenWAM ZeRO-1/2 master/allgather partition proof failed')
    else:
        active = [p for p in layout if p['requires_grad']]
        partition = sum((p['numel'] + world - 1) // world for p in active)
        external = [p for p in active if '.blocks.' in p['name'] and p['name'].endswith('.modulation')]
        persistent = [p for p in active if p['numel'] <= PERSISTENCE_ELEMENTS]
        shard_checks = {'master_numel_per_rank': partition,
                        'parameter_shard_numel_per_rank': partition,
                        'gradient_shard_numel_per_rank': partition,
                        'parameter_shard_dtype': 'BF16', 'parameter_shard_device': 'musa',
                        'gradient_shard_device': 'musa',
                        'checkpoint_loaded_on_cpu_before_partition': True,
                        'frozen_auxiliary_dtype_unchanged': True,
                        'native_DeepSpeed_dtype_conversion': []}
        if (any(audit.get(k) != v for k, v in shard_checks.items())
                or any(zero.get(k) != v for k, v in ZERO3_OVERRIDES.items())
                or any(p['dtype'] != 'torch.bfloat16' for p in active)
                or not external
                or audit.get('external_parameter_names') != [p['name'] for p in external]
                or audit.get('external_parameter_numel') != sum(p['numel'] for p in external)
                or audit.get('persisted_parameter_names') != [p['name'] for p in persistent]
                or audit.get('persisted_parameter_tensors') != len(persistent)
                or audit.get('persisted_parameter_numel') != sum(p['numel'] for p in persistent)):
            raise ValueError('OpenWAM ZeRO-3 GPU shard/precision/manual-access proof failed')
