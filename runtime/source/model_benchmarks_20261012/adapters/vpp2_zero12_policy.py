"""Explicit VPP2 joint ZeRO-1/2 policy; no offload or workload substitution.

ZeRO-1/2 retain complete BF16 trainable replicas. Their capacity is a runtime
question: this policy never claims they fit a particular accelerator.
"""
from __future__ import annotations

import json
import math

from .contract import (VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE, VPP2_ZERO_ENGINES,
                       canonical_sha, file_sha)
from .vpp2_zero3_policy import (ALLGATHER_BUCKET_ELEMENTS, PHASE_CONTRACT,
                                resolved_native_config, validate_runtime_proof)

CONTRACT = 'vpp2_joint_zero12_native_adamw_gpu_shards_ds0187_v1'
ZERO12_ENGINES = (VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE)


def zero12_config(native, stage, batch, world):
    if isinstance(stage, bool) or stage not in (1, 2):
        raise ValueError('Explicit VPP2 ZeRO-1 or ZeRO-2 required')
    result = resolved_native_config(native, batch, world)
    zero = result['zero_optimization']
    zero.update(stage=stage, overlap_comm=(stage == 2),
                reduce_bucket_size=ALLGATHER_BUCKET_ELEMENTS,
                allgather_bucket_size=ALLGATHER_BUCKET_ELEMENTS)
    if stage == 2:
        # The unified package validates upstream #7965 before enabling this.
        zero.update(contiguous_gradients=True, reduce_scatter=True)
    return result


def validate_profile_audit(audit, metadata):
    """Accept actual native AdamW GPU shards with full BF16 model replicas."""
    from .legacy import ROOT
    from ..packaging.native_zero_policy import NATIVE_CONFIGS
    engine = metadata.get('parallel_mode')
    if engine not in ZERO12_ENGINES:
        raise ValueError('Explicit VPP2 ZeRO-1/2 evidence required')
    stage = 1 if engine == VPP2_ZERO1_ENGINE else 2
    world = metadata.get('world_size')
    expected = metadata.get('trainable_parameter_count')
    steps = metadata.get('steps')
    layout = audit.get('parameter_layout', [])
    groups = audit.get('optimizer_parameter_groups', [])
    masters = audit.get('master_numel_per_rank', 0)
    dc = audit.get('resolved_native_deepspeed_config', {})
    if (world not in (8, 16) or not isinstance(expected, int) or expected <= 0
            or not isinstance(steps, int) or steps <= 0
            or audit.get('engine') != engine or audit.get('zero_stage') != stage
            or metadata.get('native_zero_stage') != stage
            or metadata.get('native_training_workload') != 'joint_video_action'
            or audit.get('global_trainable_numel') != expected
            or not layout or sum(p['numel'] for p in layout) != expected
            or len({p['name'] for p in layout}) != len(layout)
            or any(p['numel'] != math.prod(p['shape']) or p['dtype'] != 'torch.bfloat16'
                   for p in layout)):
        raise ValueError('VPP2 ZeRO-1/2 joint workload/parameter coverage differs')
    names = [name for group in groups for name in group.get('parameter_names', [])]
    layout_sizes = {p['name']: p['numel'] for p in layout}
    if (not groups or len(names) != len(layout) or set(names) != set(layout_sizes)
            or len(set(names)) != len(names)
            or any(group.get('numel') != sum(layout_sizes[name] for name in group['parameter_names'])
                   for group in groups)):
        raise ValueError('VPP2 native optimizer group coverage differs')
    # DS ZeRO-1/2 aligns each full flat group to 2 * world BF16 elements.
    partitions = [2 * ((group['numel'] + 2*world - 1) // (2*world)) for group in groups]
    if (masters != sum(partitions)
            or audit.get('master_partition_sizes') != partitions
            or audit.get('master_partition_groups') != len(partitions)
            or audit.get('partition_count') != [world] * len(partitions)):
        raise ValueError('VPP2 native flat optimizer shards/padding differ')
    required = {
        'offload': 'none', 'master_dtype': 'FP32', 'master_device': 'musa',
        'AdamW_moment_numel_per_rank': 2*masters,
        'parameter_storage': 'replicated_BF16', 'parameter_numel_per_rank': expected,
        'parameters_partitioned': False, 'gradient_partitioned': stage == 2,
        'parameter_dtype': 'BF16', 'parameter_device': 'musa',
        'checkpoint_loaded_on_cpu_before_partition': True,
        'parameter_shapes_and_freeze_set_unchanged': True,
        'frozen_parameter_bytes_unchanged': True, 'frozen_auxiliary_dtype_unchanged': True,
        'native_DeepSpeed_dtype_conversion': [],
        'completed_optimizer_updates': steps, 'phase_contract': PHASE_CONTRACT,
        'allgather_bucket_elements': ALLGATHER_BUCKET_ELEMENTS,
        'allgather_bucket_scope': 'zero12_optimizer_flat_groups_only',
        'zero2_overlap_comm': stage == 2,
        'vpp2_zero12_adapter_contract': CONTRACT,
    }
    if (any(audit.get(key) != value for key, value in required.items())
            or metadata.get('native_DeepSpeed_dtype_conversion') != []
            or audit.get('global_steps') != audit.get('initial_global_steps', -1) + steps
            or audit.get('cohort_sampled_master_change_count', 0) <= 0):
        raise ValueError('VPP2 ZeRO-1/2 update/precision/frozen-state proof failed')
    validate_runtime_proof(audit.get('zero_runtime'))
    native_path = ROOT/'model_benchmarks_20261012/repos/vpp2'/NATIVE_CONFIGS['vpp2']
    hashes = {
        'native_config_sha256': file_sha(native_path),
        'vpp2_zero12_adapter_contract': CONTRACT,
        'zero_config_sha256': canonical_sha(dc),
        'zero_parameter_layout_sha256': canonical_sha(layout),
    }
    if any(audit.get(key) != value or metadata.get(key) != value for key, value in hashes.items()):
        raise ValueError('VPP2 ZeRO-1/2 adapter/configuration/layout identity differs')
    configured = zero12_config(json.loads(native_path.read_text()), stage,
                               metadata['batch_size_per_rank'], world)
    zero = dc.get('zero_optimization', {})
    if (any(zero.get(key) != value for key, value in configured['zero_optimization'].items())
            or any(zero.get(key, {}).get('device', 'none') != 'none'
                   for key in ('offload_param', 'offload_optimizer'))
            or 'optimizer' in dc or 'scheduler' in dc
            or dc.get('bf16', {}).get('enabled') is not True
            or dc.get('fp16', {}).get('enabled', False)
            or dc.get('gradient_accumulation_steps') != 1
            or dc.get('train_micro_batch_size_per_gpu') != metadata['batch_size_per_rank']
            or dc.get('train_batch_size') != metadata['batch_size_per_rank']*world):
        raise ValueError('VPP2 ZeRO-1/2 resolved native configuration differs')
