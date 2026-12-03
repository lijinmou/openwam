"""Read live optimizer/parameter process groups before the timing window."""

def capture_shard_group(profile):
    import torch.distributed as dist
    ds_engine = profile.engine
    stage = int(ds_engine.zero_optimization_stage())
    if stage != profile.stage:
        raise ValueError('Adapter and live DeepSpeed stages disagree')
    group = ds_engine.optimizer.dp_process_group
    if group is None:
        raise ValueError('An explicit live optimizer process group is required')
    ranks = dist.get_process_group_ranks(group)
    groups = list(getattr(ds_engine.optimizer, 'real_dp_process_group', []))
    for parameter in profile.model.parameters():
        if hasattr(parameter, 'ds_process_group'):
            groups.append(parameter.ds_process_group)
    for candidate in groups:
        if candidate is None or dist.get_process_group_ranks(candidate) != ranks:
            raise ValueError('Optimizer and parameter shard groups disagree')
    return {'ranks': ranks, 'zero_stage': stage,
            'global_rank': dist.get_rank(), 'group_rank': dist.get_rank(group),
            'world_size': dist.get_world_size(group), 'backend': dist.get_backend(group),
            'source': 'live DeepSpeed optimizer.dp_process_group',
            'additional_groups_checked': len(groups)}
