"""CPU-only policy for the explicitly selected VPP2 joint ZeRO-3 adapter.

This is NOT the upstream ZeRO-1 configuration. Keep the native optimizer,
LR schedule, precision exceptions and loss; change only state partitioning.
"""
from __future__ import annotations

from copy import deepcopy
from .contract import VPP2_ZERO3_ENGINE, canonical_sha, file_sha

CONTRACT = 'vpp2_joint_zero3_gpu_shards_persist100k_ds0187_v2'
LEGACY_CONTRACT = 'vpp2_joint_zero3_gpu_shards_v1'
PHASE_CONTRACT = 'actual_Accelerate_backward_then_step_single_ranges_v1'
DEEPSPEED_VERSION = '0.19.3+3791c4da'
ALLGATHER_BUCKET_ELEMENTS = 25_000_000
PERSISTENCE_THRESHOLD = 100_000
ZERO3_OVERRIDES = {
    'stage': 3,
    # Keep only small parameters resident. Large parameters remain sharded;
    # the prefetch target is not a maximum size for an individual fetch.
    'stage3_param_persistence_threshold': PERSISTENCE_THRESHOLD,
    'stage3_prefetch_bucket_size': ALLGATHER_BUCKET_ELEMENTS,
    'reduce_bucket_size': ALLGATHER_BUCKET_ELEMENTS,
    'stage3_max_live_parameters': 200_000_000,
    'stage3_max_reuse_distance': 0,
    'stage3_gather_16bit_weights_on_model_save': False,
}
# Acceptance of already-recorded v1 results only. No current construction path
# uses these values or selects the historical DeepSpeed runtime.
LEGACY_ZERO3_OVERRIDES = {
    'stage': 3,
    'stage3_param_persistence_threshold': 0,
    'stage3_prefetch_bucket_size': 50_000_000,
    'stage3_max_live_parameters': 200_000_000,
    'stage3_max_reuse_distance': 0,
    'stage3_gather_16bit_weights_on_model_save': False,
}


def validate_runtime_proof(proof):
    """The common package proof covers ZeRO-1/2 optimizer DP-group gathers.

    It deliberately does not claim a 25M limit for ZeRO-3 parameter fetches.
    Runtime source hashes are recorded at startup, outside measured updates.
    """
    import re
    if (not isinstance(proof, dict) or proof.get('version') != DEEPSPEED_VERSION
            or proof.get('upstream_fixes') != [7965]
            or proof.get('bucketed_allgather') is not True
            or proof.get('bucketed_allgather_scope') != 'zero12_optimizer_flat_groups_only'
            or any(not isinstance(proof.get(key), str)
                   or re.fullmatch(r'[0-9a-f]{64}', proof[key]) is None
                   for key in ('stage12_sha256', 'utils_sha256'))):
        raise ValueError('VPP2 requires the unified DeepSpeed 0.19.3+3791c4da package/runtime proof')


def resolved_native_config(native, batch, world):
    """Resolve only batch/precision fields of the original joint configuration."""
    if (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
            or world not in (8, 16, 32, 48, 56, 64, 80)):
        raise ValueError('VPP2 ZeRO requires positive batch and an approved complete Nx8 cohort')
    result = deepcopy(native)
    zero = result.get('zero_optimization', {})
    if zero.get('stage') != 1 or 'optimizer' in result or 'scheduler' in result:
        raise ValueError('Expected original VPP2 ZeRO-1 with external native AdamW/scheduler')
    if any(zero.get(k, {}).get('device', 'none') != 'none'
           for k in ('offload_optimizer', 'offload_param')):
        raise ValueError('CPU/NVMe offload is not authorized')
    for key, value in {'train_micro_batch_size_per_gpu': batch,
                       'gradient_accumulation_steps': 1, 'train_batch_size': batch*world}.items():
        if result.get(key) not in ('auto', value):
            raise ValueError('Native batch/accumulation differs: '+key)
        result[key] = value
    # The native Accelerator uses BF16 too. Make it explicit for zero.Init,
    # which executes before Accelerator.prepare has resolved the DS engine.
    if result.get('fp16', {}).get('enabled', False):
        raise ValueError('VPP2 training precision must remain BF16')
    result['bf16'] = {'enabled': True}
    return result


def zero3_config(native, batch, world):
    result = resolved_native_config(native, batch, world)
    result['zero_optimization'].update(ZERO3_OVERRIDES)
    from .local_sharding import configure
    return configure(result)


def validate_profile_audit(audit, metadata):
    """Dispatch explicit, matching contracts; never infer historical acceptance.

    The v1 branch preserves its original acceptance rules and configuration so
    historical results remain readable. Current adapters always emit v2 and
    must provide its complete runtime and small-parameter-persistence proof.
    """
    audit_contract = audit.get('zero3_adapter_contract')
    metadata_contract = metadata.get('zero3_adapter_contract')
    if audit_contract == metadata_contract == LEGACY_CONTRACT:
        return _validate_profile_audit(audit, metadata, legacy=True)
    if audit_contract != CONTRACT or metadata_contract != CONTRACT:
        raise ValueError('VPP2 ZeRO-3 audit/metadata contracts are missing, unknown or different')
    return _validate_profile_audit(audit, metadata, legacy=False)


def _validate_profile_audit(audit, metadata, *, legacy):
    """Shared original shard/update/freeze checks, with fixed version policies."""
    from .legacy import ROOT
    from ..packaging.native_zero_policy import NATIVE_CONFIGS
    import json
    native_path = ROOT/'model_benchmarks_20261012/repos/vpp2'/NATIVE_CONFIGS['vpp2']
    native_sha = file_sha(native_path)
    from .local_sharding import metadata_world
    world, expected = metadata_world(metadata), metadata['trainable_parameter_count']
    dc = audit.get('resolved_native_deepspeed_config', {})
    zero = dc.get('zero_optimization', {})
    layout = audit.get('parameter_layout', [])
    if not legacy:
        validate_runtime_proof(audit.get('zero_runtime'))
    if (metadata.get('parallel_mode') != VPP2_ZERO3_ENGINE or audit.get('engine') != VPP2_ZERO3_ENGINE
            or audit.get('zero_stage') != 3 or metadata.get('native_zero_stage') != 3
            or world not in (8, 16, 32, 48, 56, 64, 80) or audit.get('global_trainable_numel') != expected
            or not layout or sum(x['numel'] for x in layout) != expected
            or len({x['name'] for x in layout}) != len(layout)):
        raise ValueError('Invalid VPP2 ZeRO-3 engine/parameter coverage')
    import math
    if any(x['numel'] != math.prod(x['shape']) or x['dtype'] != 'torch.bfloat16' for x in layout):
        raise ValueError('ZeRO-3 logical shape/dtype proof differs')
    partition = sum((x['numel']+world-1)//world for x in layout)
    required = {'master_numel_per_rank': partition, 'parameter_shard_numel_per_rank': partition,
                       'gradient_shard_numel_per_rank': partition,
                       'AdamW_moment_numel_per_rank': 2*partition,
                       'master_dtype': 'FP32', 'master_device': 'musa',
                       'parameter_shard_dtype': 'BF16', 'parameter_shard_device': 'musa',
                       'gradient_shard_device': 'musa', 'offload': 'none',
                       'gradient_partitioned': True, 'parameters_partitioned': True,
                       'parameter_shapes_and_freeze_set_unchanged': True,
                       'frozen_parameter_bytes_unchanged': True,
                       'frozen_auxiliary_dtype_unchanged': True,
                       'checkpoint_loaded_on_cpu_before_partition': True,
                       'phase_contract': PHASE_CONTRACT,
                       'completed_optimizer_updates': metadata['steps']}
    if not legacy:
        persistent = [x for x in layout if x['numel'] <= PERSISTENCE_THRESHOLD]
        required.update(persistent_parameter_threshold=PERSISTENCE_THRESHOLD,
                        persistent_parameter_count=len(persistent),
                        persistent_parameter_replicated_numel_per_rank=sum(x['numel'] for x in persistent))
    for key, value in required.items():
        if audit.get(key) != value:
            raise ValueError('ZeRO-3 shard/update/freeze proof failed: '+key)
    if (audit.get('global_steps') != audit.get('initial_global_steps', -1)+metadata['steps']
            or audit.get('cohort_sampled_master_change_count', 0) <= 0
            or audit.get('external_modulation_parameters', 0) <= 0):
        raise ValueError('ZeRO-3 actual updates/manual-access proof missing')
    hashes = {'zero3_parameter_layout_sha256': canonical_sha(layout),
              'zero3_config_sha256': canonical_sha(dc), 'native_config_sha256': native_sha,
              'zero3_adapter_contract': LEGACY_CONTRACT if legacy else CONTRACT}
    if any(audit.get(k) != v or metadata.get(k) != v for k, v in hashes.items()):
        raise ValueError('ZeRO-3 configuration/layout identity differs')
    configured = resolved_native_config(json.loads(native_path.read_text()),
                                        metadata['batch_size_per_rank'], int(metadata['world_size']))
    configured['zero_optimization'].update(LEGACY_ZERO3_OVERRIDES if legacy else ZERO3_OVERRIDES)
    if (any(zero.get(k) != v for k, v in configured['zero_optimization'].items())
            or any(zero.get(k, {}).get('device', 'none') != 'none'
                   for k in ('offload_param', 'offload_optimizer'))
            or dc.get('bf16', {}).get('enabled') is not True
            or dc.get('fp16', {}).get('enabled', False)
            or dc.get('gradient_accumulation_steps') != 1
            or dc.get('train_micro_batch_size_per_gpu') != metadata['batch_size_per_rank']
            or dc.get('train_batch_size') != metadata['batch_size_per_rank']*metadata['world_size']
            or metadata.get('native_training_workload') != 'joint_video_action'
            or audit.get('native_DeepSpeed_dtype_conversion') != []
            or metadata.get('native_DeepSpeed_dtype_conversion') != []):
        raise ValueError('ZeRO-3 resolved workload/precision/configuration differs')
