def all_gather_dp_groups(groups_flat, partitioned_param_groups, dp_process_group, start_alignment_factor,
                         allgather_bucket_size):
    # Do not bypass the requested bucket bound for an oversized flat group.
    if dist.has_all_gather_into_tensor() and all(
            group.numel() <= allgather_bucket_size for group in groups_flat):
        return all_gather_into_tensor_dp_groups(groups_flat, partitioned_param_groups, dp_process_group)

    for group_id, partitioned_params in enumerate(partitioned_param_groups):
        partition_id = dist.get_rank(group=dp_process_group[group_id])
        dp_world_size = dist.get_world_size(group=dp_process_group[group_id])
        if dp_world_size == 1:
            continue
        # Bound combined output, not only the local input; retain NCCL alignment.
        shard_size = allgather_bucket_size // dp_world_size
        shard_size -= shard_size % start_alignment_factor
        if shard_size < start_alignment_factor:
            raise ValueError('allgather_bucket_size is smaller than one aligned DP shard')
        partition_numel = partitioned_params[partition_id].numel()
        num_shards = (partition_numel + shard_size - 1) // shard_size
        for shard_id in range(num_shards):
            num_elements = min(shard_size, partition_numel - shard_id * shard_size)
            shard_list = [params.narrow(0, shard_id * shard_size, num_elements).detach()
                          for params in partitioned_params]
            dist.all_gather(shard_list, shard_list[partition_id], dp_process_group[group_id])
