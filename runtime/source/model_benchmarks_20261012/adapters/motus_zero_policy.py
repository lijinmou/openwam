"""CPU policy for explicit Motus ZeRO stages; no capacity or performance claims."""
from __future__ import annotations

from copy import deepcopy
import json
import math

from .contract import MOTUS_ZERO_ENGINES, canonical_sha, file_sha

CONTRACT = 'motus_native_accelerate_zero123_no_offload_v1'
PHASE_CONTRACT = 'actual_Accelerate_backward_then_step_single_ranges_v1'
EXTERNAL_CONTRACT = 'motus_per_layer_native_call_external_parameters_v1'
BUCKET_ELEMENTS = 25_000_000
PERSISTENCE_ELEMENTS = 100_000


def engine_stage(engine):
    if engine not in MOTUS_ZERO_ENGINES:
        raise ValueError('Explicit Motus ZeRO-1/2/3 engine required')
    return MOTUS_ZERO_ENGINES.index(engine) + 1


def zero_config(stage, batch, world, native=None):
    """Change partitioning/buckets, preserving native BF16 and clipping policy."""
    if (not isinstance(stage, int) or stage not in (1, 2, 3) or isinstance(stage, bool)
            or isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
            or world not in (8, 16)):
        raise ValueError('Motus ZeRO requires a positive batch and 8/16 ranks')
    if native is None:
        native = {'bf16': {'enabled': True},
                  'train_micro_batch_size_per_gpu': 'auto', 'train_batch_size': 'auto',
                  'gradient_accumulation_steps': 'auto',
                  'zero_optimization': {'stage': 1, 'overlap_comm': True,
                                        'contiguous_gradients': True, 'sub_group_size': 1e9}}
    result = deepcopy(native)
    zero = result.get('zero_optimization', {})
    if (zero.get('stage') != 1 or 'optimizer' in result or 'scheduler' in result
            or result.get('bf16', {}).get('enabled') is not True
            or result.get('fp16', {}).get('enabled', False)):
        raise ValueError('Expected original Motus BF16 ZeRO-1 with native optimizer/scheduler')
    for name in ('offload_optimizer', 'offload_param'):
        if zero.get(name, {}).get('device', 'none') != 'none':
            raise ValueError('Motus CPU/NVMe offload is not authorized')
    for name, value in {'train_micro_batch_size_per_gpu': batch,
                        'train_batch_size': batch * world,
                        'gradient_accumulation_steps': 1}.items():
        if result.get(name) not in ('auto', value):
            raise ValueError('Native Motus batch/accumulation differs: ' + name)
        result[name] = value
    zero.update(stage=stage, overlap_comm=True, contiguous_gradients=True,
                reduce_scatter=True, reduce_bucket_size=BUCKET_ELEMENTS,
                allgather_bucket_size=BUCKET_ELEMENTS)
    if stage == 3:
        zero.update(stage3_param_persistence_threshold=PERSISTENCE_ELEMENTS,
                    stage3_prefetch_bucket_size=BUCKET_ELEMENTS,
                    stage3_max_live_parameters=100_000_000,
                    stage3_max_reuse_distance=0,
                    stage3_gather_16bit_weights_on_model_save=False)
    result['zero_optimization'] = zero
    from .local_sharding import configure
    return configure(result)


def validate_profile_audit(audit, metadata):
    """Require recorded real GPU shards/updates, separately from adapter support."""
    from .legacy import ROOT
    stage = engine_stage(metadata['parallel_mode'])
    from .local_sharding import metadata_world
    world, steps = metadata_world(metadata), int(metadata['steps'])
    layout = audit.get('parameter_layout', [])
    expected = metadata['trainable_parameter_count']
    config = audit.get('resolved_native_deepspeed_config', {})
    native_path = ROOT / 'model_benchmarks_20261012/repos/motus/configs/zero1.json'
    configured = zero_config(stage, metadata['batch_size_per_rank'], int(metadata['world_size']),
                             json.loads(native_path.read_text()))
    if (not layout or len({x['name'] for x in layout}) != len(layout)
            or sum(x['numel'] for x in layout if x['requires_grad']) != expected
            or any(x['numel'] != math.prod(x['shape']) or x['dtype'] != 'torch.bfloat16'
                   for x in layout)):
        raise ValueError('Motus logical parameter coverage/precision differs')
    checks = {'engine': metadata['parallel_mode'], 'zero_stage': stage,
              'offload': 'none', 'master_dtype': 'FP32', 'master_device': 'musa',
              'gradient_partitioned': stage in (2, 3), 'parameters_partitioned': stage == 3,
              'global_trainable_numel': expected, 'completed_optimizer_updates': steps,
              'parameter_shapes_and_freeze_set_unchanged': True,
              'checkpoint_loaded_on_cpu_before_partition': True,
              'frozen_parameter_bytes_unchanged': True, 'frozen_auxiliary_dtype_unchanged': True,
              'native_optimizer_groups_unchanged': True, 'EMA_enabled': False,
              'motus_zero_adapter_contract': CONTRACT, 'phase_contract': PHASE_CONTRACT}
    if any(audit.get(k) != v for k, v in checks.items()):
        raise ValueError('Motus ZeRO stage/freeze/update/native optimizer proof failed')
    masters, groups = audit.get('master_numel_per_rank', 0), audit.get('master_partition_groups', 0)
    if (masters <= 0 or groups <= 0 or audit.get('AdamW_moment_numel_per_rank') != 2 * masters
            or audit.get('global_steps') != audit.get('initial_global_steps', -1) + steps
            or audit.get('cohort_sampled_master_change_count', 0) <= 0):
        raise ValueError('Motus optimizer shards or actual update proof missing')
    if stage == 3:
        trainable_shards = sum((x['numel'] + world - 1) // world
                               for x in layout if x['requires_grad'])
        all_shards = sum((x['numel'] + world - 1) // world for x in layout)
        if (masters != trainable_shards
                or audit.get('gradient_shard_numel_per_rank') != trainable_shards
                or audit.get('parameter_shard_numel_per_rank') != all_shards
                or audit.get('parameter_shard_dtype') != 'BF16'
                or audit.get('parameter_shard_device') != 'musa'
                or audit.get('gradient_shard_device') != 'musa'
                or audit.get('gradient_shard_dtype') != 'torch.bfloat16'
                or audit.get('external_parameter_contract') != EXTERNAL_CONTRACT
                or audit.get('external_parameter_boundary_count', 0) <= 0
                or audit.get('external_qkv_root_registration') is not False
                or audit.get('stage3_param_persistence_threshold') != PERSISTENCE_ELEMENTS
                or audit.get('persistent_parameter_policy_verified') is not True):
            raise ValueError('Motus ZeRO-3 shards/manual access/persistence proof failed')
    elif not expected <= masters * world <= expected + 2 * world * groups:
        raise ValueError('Motus ZeRO-1/2 FP32 optimizer partition coverage differs')
    hashes = {'motus_zero_adapter_contract': CONTRACT,
              'zero_config_sha256': canonical_sha(config),
              'zero_parameter_layout_sha256': canonical_sha(layout),
              'native_config_sha256': file_sha(native_path)}
    if any(audit.get(k) != v or metadata.get(k) != v for k, v in hashes.items()):
        raise ValueError('Motus config/parameter/adapter identity differs')
    if (metadata.get('native_zero_stage') != stage
            or not isinstance(audit.get('native_DeepSpeed_dtype_conversion'), list)
            or audit.get('native_DeepSpeed_dtype_conversion') != metadata.get('native_DeepSpeed_dtype_conversion')
            or any(config.get(k) != v for k, v in configured.items() if k != 'zero_optimization')
            or any(config.get('zero_optimization', {}).get(k) != v
                   for k, v in configured['zero_optimization'].items())
            or any(config.get('zero_optimization', {}).get(k, {}).get('device', 'none') != 'none'
                   for k in ('offload_optimizer', 'offload_param'))):
        raise ValueError('Motus resolved native workload/configuration differs')
    runtime = audit.get('deepspeed_runtime', {})
    if runtime.get('version') != '0.19.3+3791c4da':
        raise ValueError('Motus requires complete DeepSpeed 0.19.3+3791c4da')
    if stage in (1, 2) and (runtime.get('bucketed_allgather') is not True
                           or len(runtime.get('utils_sha256', '')) != 64):
        raise ValueError('Motus true bucketed ZeRO-1/2 AllGather proof missing')
    if stage == 2 and (runtime.get('upstream_fixes') != [7965]
                       or len(runtime.get('stage12_sha256', '')) != 64):
        raise ValueError('Motus ZeRO-2 overlap lifetime proof missing')
