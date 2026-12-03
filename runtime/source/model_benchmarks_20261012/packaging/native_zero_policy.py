"""Native ZeRO capacity policy, separate from performance runners."""
from __future__ import annotations

import json
import math
from pathlib import Path

NATIVE_STAGES = {'motus': 1, 'openwam': 2, 'vpp2': 1}
NATIVE_CONFIGS = {'motus': 'configs/zero1.json', 'openwam': 'configs/train.yaml',
                  'vpp2': 'configs/robodojo/deepspeed_zero1.json'}


def exact_sample_indices(numel, limit=64):
    """Bounded integer-only audit indices, also safe for billion-element shards.

    float32 linspace rounds numel-1 UP for large native master partitions,
    producing an out-of-bounds CUDA index in the audit itself.
    """
    if numel < 0 or limit < 1:
        raise ValueError('Invalid master sampling bounds')
    count = min(numel, limit)
    if count < 2:
        return list(range(count))
    return [i*(numel-1)//(count-1) for i in range(count)]


def audit_json_value(value):
    """Preserve native Infinity as labelled evidence, not invalid JSON numbers.

    DeepSpeed uses +inf to denote no gradient clipping. This conversion is
    ONLY for audit output, never fed back into an engine/config/loss.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_float': 'NaN' if math.isnan(value) else
                '+Infinity' if value > 0 else '-Infinity'}
    if isinstance(value, dict):
        return {key: audit_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [audit_json_value(item) for item in value]
    return value


class BatchSearch:
    """Only powers of two; stop at first real OOM, never binary-search."""
    def __init__(self, limit=32):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit & (limit-1):
            raise ValueError('Invalid batch search limit')
        self.limit, self.low, self.high = limit, 0, None
        self.next_batch, self.status = 1, 'RUNNING'
        self.history = []

    def observe(self, batch, status):
        if batch != self.next_batch or self.status != 'RUNNING':
            raise ValueError('Out-of-order/duplicate batch trial')
        if status not in {'PASS', 'CUDA_OOM', 'ERROR'}:
            raise ValueError('Unknown capacity outcome')
        self.history.append({'batch_size': batch, 'status': status})
        if status == 'ERROR':
            self.status, self.next_batch = 'ERROR_NOT_CAPACITY_BOUNDARY', None
        elif status == 'CUDA_OOM':
            self.high = batch
            self.status = 'BS1_CUDA_OOM' if self.low == 0 else 'POWER2_CAPACITY_VERIFIED'
            self.next_batch = None
        else:
            self.low = max(self.low, batch)
            if self.low == self.limit:
                self.status, self.next_batch = 'AT_LEAST_SEARCH_LIMIT_NOT_EXACT_MAXIMUM', None
            else:
                self.next_batch = batch*2
        return self.next_batch

    def report(self):
        return {'status': self.status, 'largest_passed_batch_per_GPU': self.low or None,
                'first_failing_upper_bound': self.high, 'search_limit': self.limit,
                'exact_within_probe': False, 'search_policy': 'powers_of_two_only',
                'largest_passing_power2_verified': self.status == 'POWER2_CAPACITY_VERIFIED',
                'not_full_dataset_worst_case': True, 'history': self.history}


def classify_trial(rank_records, world):
    """Require complete successful coverage; only a real rank OOM authorizes search."""
    parts = list(rank_records)
    ranks = [p.get('rank') for p in parts]
    if len(ranks) != len(set(ranks)):
        return 'ERROR'
    # A real dtype/data/optimizer error is never turned into a memory verdict.
    real_oom = any(p.get('status') == 'CUDA_OOM' for p in parts)
    if any(p.get('status') == 'ERROR' and not (real_oom and p.get('error_type') == 'DistBackendError')
           for p in parts):
        return 'ERROR'
    if real_oom:
        return 'CUDA_OOM'
    if (len(parts) != world or set(ranks) != set(range(world))
            or any(p.get('status') != 'PASS' or p.get('completed') != 6 for p in parts)):
        return 'ERROR'
    keys = ('model', 'nodes', 'batch_size', 'checkpoint_manifest_sha256',
            'native_zero_stage', 'replay_plan_sha256')
    if any(p.get(k) is None for p in parts for k in keys):
        return 'ERROR'
    if any(any(p.get(k) != parts[0].get(k) for k in keys) for p in parts[1:]):
        return 'ERROR'
    if any(p['native_zero_stage'] != NATIVE_STAGES.get(p['model'])
           or p.get('engine_audit', {}).get('zero_stage') != p['native_zero_stage']
           or p.get('engine_audit', {}).get('global_steps') != 6
           or p.get('engine_audit', {}).get('offload') != 'none'
           or p.get('frozen_parameter_bytes_unchanged') is not True for p in parts):
        return 'ERROR'
    return 'PASS'


def read_rank_records(trial):
    return [json.loads(p.read_text()) for p in Path(trial).glob('node*/rank*.json')]
