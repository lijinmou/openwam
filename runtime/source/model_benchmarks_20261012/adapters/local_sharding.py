"""Opt-in Nx8 hybrid ZeRO: four NUMA-local or eight node-local shards.

ZeRO-3 uses upstream MiCS. ZeRO-1/2 keep the upstream local optimizer and
average corresponding gradient shards BEFORE overflow/norm/clipping/AdamW.
No extra model update, precision conversion, or per-step validation.
"""
from copy import deepcopy
import os

FLAG = 'NEW_MODEL_NODE_LOCAL_SHARDS'
_state = None


def enabled():
    return os.environ.get(FLAG) in ('4', '8')


def shard_size():
    if not enabled():
        raise ValueError('Local sharding is not enabled')
    return int(os.environ[FLAG])


def local_hca(rank):
    """Explicit nearest-rail map for other hosts; retain the Ali default."""
    node, half = rank // 8, (rank % 8) // 4
    mapping = os.environ.get('NEW_MODEL_LOCAL_HCAS')
    if mapping:
        devices = mapping.split(',')
        if len(devices) != 2 or any(not device.strip() for device in devices):
            raise ValueError('NEW_MODEL_LOCAL_HCAS requires two real nearest-NUMA HCA names')
        return half, devices[half].strip()
    rail = 1-half if node == 0 else half
    return rail, f'erdma_{rail}'


def partition_world(world):
    if enabled():
        if world < 8 or world % 8:
            raise ValueError('Node-local sharding requires complete eight-GPU nodes')
        return shard_size()
    return world


def metadata_world(metadata):
    return int(metadata.get('zero_shard_world_size', metadata['world_size']))


def configure(config):
    if enabled() and config['zero_optimization']['stage'] == 3:
        config['zero_optimization'].update(mics_shard_size=shard_size(), mics_hierarchical_params_gather=False)
    return config


def metadata():
    world = int(os.environ.get('WORLD_SIZE', '16'))
    return (dict(zero_sharding_scope='numa_local_4' if shard_size() == 4 else 'node_local_8',
                 zero_shard_world_size=shard_size(), zero_replica_world_size=world//shard_size(),
                 gradient_average_world_size=world)
            if enabled() else {})


def buckets(tensors, limit=25_000_000):
    """Bound communication scratch; do not issue a collective per parameter."""
    pending, count = [], 0
    for tensor in tensors:
        for piece in tensor.detach().reshape(-1).split(limit):
            if not piece.numel():
                continue
            if pending and count + piece.numel() > limit:
                yield pending
                pending, count = [], 0
            pending.append(piece)
            count += piece.numel()
    if pending:
        yield pending


class LocalMPU:
    def __init__(self, group, rank):
        self.group, self.rank = group, rank

    def get_data_parallel_group(self): return self.group
    def get_data_parallel_world_size(self): return shard_size()
    def get_data_parallel_rank(self): return self.rank % shard_size()
    def get_model_parallel_group(self): return None
    def get_model_parallel_world_size(self): return 1
    def get_model_parallel_rank(self): return 0
    def get_tensor_model_parallel_rank(self): return 0
    def get_tensor_model_parallel_world_size(self): return 1


def install_mics_collective_wait():
    """Use PyTorch's aggregate Work, not an IllegalWork inside its context.

    DeepSpeed 0.19.3+3791c4da returns the last inner placeholder with modern PyTorch.
    MiCS then catches its wait error and incorrectly makes parameters AVAILABLE.
    Keep the same asynchronous coalesced collective, but wait on its real Work.
    This opt-in change is process-local; no shared DeepSpeed package is edited.
    """
    import importlib
    import torch
    from deepspeed.runtime.zero.mics import MiCS_AllGatherCoalescedHandle
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    backend = importlib.import_module('deepspeed.comm.torch')
    c10d = torch.distributed.distributed_c10d

    def all_gather_coalesced(self, output_tensors, input_tensors, group=None, async_op=False):
        if not input_tensors or len(output_tensors) != len(input_tensors):
            raise ValueError('MiCS requires paired nonempty gather buffers')
        with c10d._coalescing_manager(group=group, async_ops=async_op) as manager:
            for output, value in zip(output_tensors, input_tensors):
                torch.distributed.all_gather_into_tensor(output, value, group=group, async_op=True)
        return manager if async_op else None

    def wait(self, **kwargs):
        if self.complete:
            return
        self.allgather_handle.wait()  # Propagate errors; never consume incomplete parameters.
        for param in self.params:
            if param.ds_status != ZeroParamStatus.INFLIGHT:
                raise RuntimeError('MiCS parameter not in flight before completed gather')
            param.ds_status = ZeroParamStatus.AVAILABLE
        self.complete = True

    backend.TorchBackend.all_gather_coalesced = all_gather_coalesced
    MiCS_AllGatherCoalescedHandle.wait = wait


def install():
    global _state
    if not enabled() or _state is not None:
        return
    import torch
    import torch.distributed as dist
    import deepspeed
    from deepspeed.runtime.zero.mics import MiCS_Init
    if not dist.is_initialized() or dist.get_world_size() < 8 or dist.get_world_size() % 8:
        raise ValueError('Initialize a world containing complete eight-GPU nodes')
    world = dist.get_world_size()
    size = shard_size()
    install_mics_collective_wait()
    rank = dist.get_rank()
    # The old XML describes an eight-GPU/world communicator, not peer pairs.
    # Pin each GPU half to its nearest rail; the eight peer groups jointly use
    # both HCAs. Keep IB/GDR and original dtype/algorithm/channel settings.
    os.environ.pop('NCCL_GRAPH_FILE', None)
    rail, hca = local_hca(rank)
    os.environ['NCCL_IB_HCA'] = f'={hca}:1'
    local_group = peer_group = None
    for start in range(0, world, size):
        group = dist.new_group(list(range(start, start+size)), backend='mccl')
        if start <= rank < start+size:
            local_group = group
    for local in range(size):
        group = dist.new_group(list(range(local, world, size)), backend='mccl')
        if rank % size == local:
            peer_group = group
    _state = dict(rank=rank, local_group=local_group, peer_group=peer_group,
                  local_mpu=LocalMPU(local_group, rank), rail=rail)
    original_init = deepspeed.initialize

    def initialize(*args, **kwargs):
        config = kwargs.get('config', kwargs.get('config_params'))
        if not isinstance(config, dict) or args:
            raise ValueError('Hybrid ZeRO requires the existing explicit keyword configuration')
        stage = int(config['zero_optimization']['stage'])
        configure(config)
        if stage in (1, 2):
            config = deepcopy(config)
            # External sampling/schedule/global batch still span the full world.
            config['train_batch_size'] = config['train_micro_batch_size_per_gpu'] * size
            kwargs.pop('config_params', None)
            kwargs.update(config=config, mpu=_state['local_mpu'])
        result = original_init(*args, **kwargs)
        engine = result[0]
        opt = engine.optimizer
        group = opt.dp_process_group
        expected = list(range((rank//size)*size, (rank//size+1)*size))
        if dist.get_world_size(group) != size or dist.get_process_group_ranks(group) != expected:
            raise ValueError('Actual ZeRO shards differ from the requested contiguous local group')
        proof = dict(**metadata(), rank=rank, shard_group=expected,
                     replica_group=list(range(rank%size, world, size)), zero_stage=stage,
                     implementation='upstream_MiCS' if stage == 3 else 'upstream_local_Zero_plus_gradient_replication',
                     gradient_replication_calls=0, gradient_replication_elements=0,
                     effective_engine_batch=engine.train_batch_size(), local_HCA=hca)
        if stage == 3:
            proof['mics_allgather_wait'] = 'actual_PyTorch_coalescing_manager_Work_fail_closed'
        engine._node_local_sharding = proof
        if stage in (1, 2):
            original_step = opt.step

            def step(*a, **kw):
                stream = getattr(opt, 'reduction_stream', None)
                if stream is not None:
                    torch.cuda.current_stream().wait_stream(stream)
                values = [g for key in sorted(opt.averaged_gradients)
                          for g in opt.averaged_gradients[key] if g is not None]
                if not values:
                    raise RuntimeError('No reduced local gradient shards before optimizer update')
                from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
                for bucket in buckets(values):
                    flat = _flatten_dense_tensors(bucket)
                    flat.div_(world//size)
                    dist.all_reduce(flat, group=peer_group)
                    for original, averaged in zip(bucket, _unflatten_dense_tensors(flat, bucket)):
                        original.copy_(averaged)
                    proof['gradient_replication_elements'] += flat.numel()
                proof['gradient_replication_calls'] += 1
                return original_step(*a, **kw)
            opt.step = step
        else:
            original_reduce = opt.allreduce_mics_shard_grads

            def reduce(params, grads):
                if grads and opt.is_gradient_accumulation_boundary:
                    proof['gradient_replication_calls'] += 1
                    proof['gradient_replication_elements'] += sum(g.numel() for g in grads)
                return original_reduce(params, grads)
            opt.allreduce_mics_shard_grads = reduce
        return result

    deepspeed.initialize = initialize
    deepspeed.zero.Init = MiCS_Init


def verify_replicas(engine):
    """Tiny post-window check; never collect full parameters or add updates."""
    if not enabled():
        return {}
    import torch
    import torch.distributed as dist
    from ..packaging.native_zero_policy import exact_sample_indices
    proof = engine._node_local_sharding
    opt = engine.optimizer
    masters = (opt.fp32_partitioned_groups_flat if proof['zero_stage'] == 3
               else opt.single_partition_of_fp32_groups)
    pieces = []
    for value in masters:
        flat = value.detach().reshape(-1)
        indices = torch.tensor(exact_sample_indices(flat.numel(), limit=16),
                               device=flat.device, dtype=torch.long)
        pieces.append(flat[indices])
    sample = torch.cat(pieces)
    reference = sample.clone()
    dist.broadcast(reference, src=proof['replica_group'][0], group=_state['peer_group'])
    delta = float((sample-reference).abs().max())
    passed = bool(torch.allclose(sample, reference, rtol=1e-6, atol=1e-7))
    if not passed or proof['gradient_replication_calls'] <= 0:
        raise ValueError(f'Cross-node updated shard replicas diverged: max_abs={delta}')
    return dict(proof, replica_master_samples=sample.numel(), replica_sample_max_abs_difference=delta,
                updated_replicas_match=True, actual_optimizer_updates=int(engine.global_steps))
