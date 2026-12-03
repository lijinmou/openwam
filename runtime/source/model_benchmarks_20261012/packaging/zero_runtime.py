"""Validate the DeepSpeed runtime used by the benchmark."""
from pathlib import Path

DEEPSPEED_VERSION = '0.19.3+3791c4da'


def validate_deepspeed_version(model='ZeRO'):
    import deepspeed
    from importlib.metadata import version
    actual = deepspeed.__version__
    metadata_version = version('deepspeed')
    import os
    if actual != DEEPSPEED_VERSION or metadata_version != DEEPSPEED_VERSION:
        if os.environ.get('OPENWAM_ALLOW_STACK_MISMATCH') != '1':
            raise ValueError(f'{model} requires complete official DeepSpeed {DEEPSPEED_VERSION}; '
                         f'loaded={actual}, metadata={metadata_version}. Old overlays are not accepted.')
    return actual


def validate_zero_runtime(stage, *, bucketed=True):
    """One startup check, never a per-step source scan or a GPU test."""
    import inspect
    import deepspeed.runtime.utils as utils
    import deepspeed.runtime.zero.stage_1_and_2 as stage12
    from ..adapters.contract import file_sha
    if stage not in (1, 2, 3):
        raise ValueError('Expected ZeRO-1/2/3')
    version = validate_deepspeed_version('new-model ZeRO')
    cls = stage12.DeepSpeedZeroOptimizer
    for method in (cls.allreduce_and_copy, cls.allreduce_and_copy_with_multiple_ranks):
        source = inspect.getsource(method)
        if 'allreduced.record_stream' not in source or 'buf.record_stream' not in source:
            raise ValueError('DeepSpeed upstream #7965 lifetime fix is missing')
    source = inspect.getsource(utils.all_gather_dp_groups)
    has_buckets = ('group.numel() <= allgather_bucket_size' in source
                   and '(partition_numel + shard_size - 1) // shard_size' in source)
    if bucketed and not has_buckets:
        raise ValueError('Effective ZeRO-1/2 AllGather bucket fix is missing')
    return dict(version=version, stage12_sha256=file_sha(Path(stage12.__file__)),
                utils_sha256=file_sha(Path(utils.__file__)), upstream_fixes=[7965],
                bucketed_allgather=has_buckets,
                bucketed_allgather_scope='zero12_optimizer_flat_groups_only')
