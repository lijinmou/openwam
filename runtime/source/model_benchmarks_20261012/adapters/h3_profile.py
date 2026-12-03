"""H3 community training with the shared 20-step collector/parser contract.

Random native model; real Robodojo-derived H3 caches. No checkpoint, validation,
capacity gate, profiler during warmup, or FLOPs hook in the timing window.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace

from .contract import canonical_sha, file_sha
from .instrumentation import Phase, make_loader, move_to_device
from .legacy import profile_io

# Match train.py's capacity-tested allocator before DeepSpeed imports can
# initialize CUDA. Setting this only when train.py is imported is too late.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

PARAMETERS = 33_122_992_896
REVISION = '74d535b2cae5cd56f9565059e6f2b6c9ddb39df4'


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


class H3Dataset:
    def __init__(self, root):
        self.files = sorted(Path(root).glob('*.pt'))
        if not self.files:
            raise FileNotFoundError('No real H3 input caches')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        import torch
        item = torch.load(self.files[index], map_location='cpu', weights_only=False)
        if item.get('encoder_initialization') != 'random' or not item.get('caption'):
            raise ValueError('H3 requires actual caption and native random encoder provenance')
        item['_benchmark_source'] = item['source']
        return item


def collate(items):
    if len(items) == 1:
        return items[0]
    import torch
    item = dict(items[0])
    for key in ('latent_frames', 'height', 'width', 'audio_frames', 'num_frames'):
        if any(other[key] != item[key] for other in items):
            raise ValueError(f'H3 batch needs a common packed layout: {key}')
    for key in ('video', 'audio', 'prompt'):
        item[key] = torch.stack([other[key] for other in items], dim=0)
    return item


def validate_h3_evidence(output, metadata):
    """H3 random initialization has no fictitious saved-checkpoint manifest."""
    output = Path(output)
    if (metadata.get('h3_contract') != 'native_random_h3_cached_video_training_v1'
            or metadata['parameter_count'] != PARAMETERS or metadata['world_size'] < 8 or metadata['world_size'] % 8
            or metadata['batch_size_per_rank'] < 1 or metadata['num_workers_per_rank'] != 4
            or metadata.get('warmup_capture') is not False or metadata.get('checkpoint_saved') is not False):
        raise ValueError('H3 workload contract differs')
    devices = []
    node = metadata.get('node_rank', 0)
    for rank in range(node * 8, (node + 1) * 8):
        report = json.loads((output/f'h3_result_r{rank}.json').read_text())
        if (report['rank'] != rank or report['status'] != 'PASS'
                or report['timed_updates'] != metadata['steps']
                or report['extra_mfu_updates'] != 3 or report['actual_optimizer_updates'] != metadata['steps'] + 3
                or report['parameter_count'] != PARAMETERS or report['no_checkpoints'] is not True
                or report['initialization_identity'] != metadata['initialization_identity']
                or report['deepspeed_runtime']['version'] != '0.19.3+3791c4da'
                or not report['master_sample_changed'] or report['master_dtype'] != 'torch.float32'
                or report['optimizer_state_dtypes'] != ['torch.float32']):
            raise ValueError(f'H3 actual training/update evidence failed on rank {rank}')
        batch = metadata['batch_size_per_rank']
        if report.get('batch_size_per_rank', 1) != batch:
            raise ValueError('H3 completed batch size differs from metadata')
        if metadata.get('parameter_partition_placement') == 'GPU':
            placement = report.get('parameter_placement', {})
            if (not placement.get('all_parameter_shards_on_GPU')
                    or placement.get('parameter_shard_devices') != {f'cuda:{rank % 8}': 638}):
                raise ValueError('H3 parameter partitions are not GPU resident')
        losses = json.loads((output/f'losses_r{rank}.json').read_text())
        samples = json.loads((output/f'samples_r{rank}.json').read_text())['steps']
        if len(losses) != metadata['steps'] or not all(math.isfinite(x) for x in losses):
            raise ValueError('H3 finite loss coverage incomplete')
        if [s['step'] for s in samples] != list(range(metadata['steps'])) or not all(s['source_evidence'] for s in samples):
            raise ValueError('H3 real input coverage incomplete')
        if any(len(s['source_evidence']) != batch or len(s.get('sample_ids', [None])) != batch for s in samples):
            raise ValueError('H3 source/sample evidence does not cover the actual batch')
        device = json.loads((output/f'device_r{rank}.json').read_text())
        devices.append(device['gpu_uuid'])
    if len(set(devices)) != 8:
        raise ValueError('H3 physical GPU identities are not unique')
    return dict(native_workload_validated=True, model='minimax_h3', ranks=8,
                rank_step_rows=8*metadata['measured_steps'], native_optimizer_updates_per_rank=metadata['steps'],
                MFU_extra_updates=3, random_weights_not_serialized=True,
                data_scope=metadata['data_work_scope'])


def execute(args):
    started = time.monotonic()
    import torch
    import torch.distributed as dist
    import deepspeed
    from diffusers import MiniMaxH3Transformer3DModel
    from train import forward_loss, layout_for, gpu_partition_placement
    from .checkpoint import cpu_batch_digest
    from .minimal_capture import MinimalCapture
    from .operator_flops import OperatorWork, model_spec, operator_work
    from ..packaging.zero_runtime import validate_zero_runtime
    from profiler_metrics_20261012.runtime import MetricsRun
    from profiler_metrics_20261012.peaks import peak_for_scope

    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if world < 8 or world % 8:
        raise ValueError('H3 training requires complete eight-GPU nodes')
    node = rank // 8
    torch.cuda.set_device(local)
    device = torch.device('musa', local)
    torch.manual_seed(args.seed)
    dist.init_process_group('mccl')
    from . import local_sharding
    local_sharding.install()
    validate_only = getattr(args, 'validate_only', False)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/f'main_r{rank}.jsonl').exists():
        raise FileExistsError('Existing measured output; choose a new run')
    os.environ['NEW_MODEL_COLLECTOR'] = 'minimal'
    import deepspeed.utils.nvtx
    deepspeed.utils.nvtx.enable_nvtx = False
    runtime = validate_zero_runtime(args.zero_stage, bucketed=True)
    config_path = args.model/'transformer/config.json'
    init_identity = canonical_sha(dict(config_sha256=file_sha(config_path), seed=args.seed, mode='random'))
    config = json.loads(config_path.read_text())
    ds_config = json.loads(args.deepspeed_config.read_text())
    ds_config['train_micro_batch_size_per_gpu'] = args.batch_size
    ds_config['zero_optimization']['stage'] = args.zero_stage
    ds_config['zero_optimization']['allgather_bucket_size'] = 25_000_000
    ds_config['steps_per_print'] = 1_000_000
    local_sharding.configure(ds_config)
    if args.zero_stage in (1, 2):
        ds_config['zero_optimization']['overlap_comm'] = args.zero_stage == 2
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        if args.zero_stage == 3:
            with deepspeed.zero.Init(config_dict_or_path=ds_config, dtype=torch.bfloat16, remote_device=device):
                native = MiniMaxH3Transformer3DModel.from_config(config)
        else:
            with torch.device(device):
                native = MiniMaxH3Transformer3DModel.from_config(config)
    finally:
        torch.set_default_dtype(previous)
    count = sum(getattr(p, 'ds_numel', p.numel()) for p in native.parameters())
    if count != PARAMETERS:
        raise ValueError(f'Full H3 architecture changed: {count}')
    native.enable_gradient_checkpointing(deepspeed.checkpointing.checkpoint)
    optimizer = torch.optim.AdamW(native.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    engine, optimizer, _, _ = deepspeed.initialize(model=native, model_parameters=native.parameters(), optimizer=optimizer, config=ds_config)
    engine.train()
    placement = gpu_partition_placement(engine.module) if args.zero_stage == 3 else None
    if placement is not None:
        save(args.output/f'parameter_placement_r{rank}.json', placement)
    masters = engine.optimizer.fp32_partitioned_groups_flat if args.zero_stage == 3 else engine.optimizer.single_partition_of_fp32_groups
    master = next(p for p in masters if p.numel() >= 16)
    master_before = master[:16].detach().clone()

    props = torch.cuda.get_device_properties(local)
    device_record = dict(rank=rank, gpu_uuid=str(props.uuid), gpu_name=props.name, total_memory_bytes=props.total_memory)
    save(args.output/f'device_r{rank}.json', device_record)
    total = args.warmup + args.measured
    dataset = H3Dataset(args.cache)
    records = [dict(epoch=s*args.batch_size//len(dataset), augmentation_seed=args.seed+s, noise_seed=args.seed+10000+s,
                    samples=[dict(native_index=(s*args.batch_size+rank+i)%len(dataset),
                        sample_id=f'clip{(s*args.batch_size+rank+i)%len(dataset)}')
                        for i in range(args.batch_size)]) for s in range(total)]
    spec = SimpleNamespace(workers=4, seed=args.seed)
    loader = make_loader(dataset, collate, records, spec, args.output, rank, not validate_only,
                         defer_capture=not validate_only)
    io = profile_io()
    iterator = io.profile_iterator(loader)
    events, samples, losses, completions, sampled = [], [], [], [], {}
    io.register_events(args.output, rank, events)
    collector = None if validate_only else MinimalCapture(args.output, rank)
    metrics = None
    torch.cuda.synchronize()
    dist.barrier()
    warmup_started = time.monotonic()
    measured_started = warmup_started
    for step in range(total):
        if step == args.warmup and not validate_only:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            metrics = MetricsRun(args.output, rank, local, [device], node_rank=node, local_world_size=8, enabled=True, torch_module=torch)
            if not metrics.enabled or metrics.registration['errors']:
                raise ValueError('H3 GPU metrics registration failed')
            dist.barrier()
            collector.start()
            loader.dataset.buffer.capture_gate.value = True
            boundary = torch.cuda.Event(enable_timing=True); boundary.record(); completions.append(boundary)
            measured_started = time.monotonic()
            print(f'H3_STAGE rank={rank} warmup_done seconds={measured_started-warmup_started:.3f}', flush=True)
        def phase(name):
            return Phase(events, rank, step, name, False, record=step >= args.warmup)
        torch.manual_seed(records[step]['noise_seed'])
        with phase('cpu_step'):
            with phase('cpu_batch_next'):
                packet = next(iterator)
                cpu_item = packet.data
                if step == 0:
                    actual_batch = cpu_item['video'].shape[0] if cpu_item['video'].ndim == 3 else 1
                    if actual_batch != args.batch_size:
                        raise ValueError('H3 requested microbatch differs from actual tensor batch axis')
                if not validate_only and not args.probe_no_mfu and args.warmup <= step < args.warmup + 3:
                    sampled[step] = cpu_item
            with phase('cpu_h2d'):
                item = move_to_device(cpu_item, device)
                layout = layout_for(item, device)
            with phase('cpu_forward'):
                u = torch.rand((), device=device).clamp(0.02, 0.98)
                sv, sa = 12*u/(1+11*u), 3*u/(1+2*u)
                loss, _, _, _ = forward_loss(engine, item, layout, device, sv, sa)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'H3 nonfinite loss rank={rank} step={step}')
            with phase('cpu_backward'):
                engine.backward(loss)
            with phase('cpu_optimizer'):
                before = engine.global_steps
                engine.step()
                if engine.global_steps != before + 1:
                    raise RuntimeError('H3 optimizer update was skipped')
            losses.append(loss.detach())
            if step >= args.warmup:
                completion = torch.cuda.Event(enable_timing=True); completion.record(); completions.append(completion)
            samples.append(dict(rank=rank, step=step, epoch=records[step]['epoch'], sample_ids=packet.sample_ids,
                                source_evidence=packet.source_evidence))
        if rank == 0 and (step+1) % 5 == 0:
            print(f'H3_TRAIN updates={step+1}/{total}', flush=True)
    torch.cuda.synchronize()
    measured_ended = time.monotonic()
    peak = torch.cuda.max_memory_allocated()
    dist.barrier()
    if validate_only:
        topology = local_sharding.verify_replicas(engine)
        save(args.output/f'local_shard_r{rank}.json', topology)
        save(args.output/f'light_validation_r{rank}.json', dict(status='PASS', rank=rank,
             updates=int(engine.global_steps), losses=[float(x) for x in losses],
             peak_allocated_bytes=peak, batch_size_per_rank=args.batch_size,
             master_sample_changed=not torch.equal(master[:16].detach(), master_before),
             parameter_placement=placement, topology=topology))
        dist.barrier()
        dist.destroy_process_group()
        return
    stop_started = time.monotonic()
    collector.stop()
    loader.dataset.buffer.capture_gate.value = False
    metrics.finish(success=True)
    stop_seconds = time.monotonic()-stop_started
    elapsed_ms = [a.elapsed_time(b) for a,b in zip(completions, completions[1:])]
    save(args.output/f'losses_r{rank}.json', [float(x) for x in losses])
    save(args.output/f'samples_r{rank}.json', dict(rank=rank, steps=samples))
    save(args.output/f'cuda_steps_r{rank}.json', dict(rank=rank, gpu_update_intervals_ms=elapsed_ms))

    # Only three uncollected extra updates; optimizer/communication FLOPs excluded.
    mfu_started = time.monotonic()
    work, sampled_hashes = [], {}
    mfu_spec = model_spec('minimax_h3', REVISION, training=True)
    for step, cpu_item in sampled.items():
        sampled_hashes[step] = cpu_batch_digest(cpu_item)
        torch.manual_seed(records[step]['noise_seed'])
        item = move_to_device(cpu_item, device)
        layout = layout_for(item, device)
        counter = OperatorWork('minimax_h3', True)
        with counter.phase('forward'):
            u = torch.rand((), device=device).clamp(0.02, 0.98)
            loss, _, _, _ = forward_loss(engine, item, layout, device, 12*u/(1+11*u), 3*u/(1+2*u))
        with counter.phase('backward'):
            engine.backward(loss)
        engine.step()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('H3 sampled MFU loss is nonfinite')
        evidence = counter.evidence()
        flops = operator_work(mfu_spec, evidence)['required_model_flops']
        work.append(dict(step=step, evidence=evidence, flops=flops))
        print(f'H3_MFU rank={rank} sample={len(work)}/3 source_step={step}', flush=True)
    torch.cuda.synchronize()
    mfu_ended = time.monotonic()
    reference = peak_for_scope(SimpleNamespace(gpu_uuid=str(props.uuid), node_id=f'node{node}'), props.name, 'bf16')
    stage_seconds = dict(startup=warmup_started-started, warmup=measured_started-warmup_started,
                         measured=measured_ended-measured_started, mfu_extra=mfu_ended-mfu_started, capture_stop=stop_seconds)
    save(args.output/f'sampled_mfu_work_r{rank}.json', dict(model_spec=mfu_spec, work=work, input_hashes=sampled_hashes))
    save(args.output/f'timing_mfu_r{rank}.json', dict(rank=rank, gpu_uuid=str(props.uuid), sample_steps=list(sampled),
         sample_flops=[w['flops'] for w in work], step_gpu_ms=elapsed_ms, window_gpu_ms=completions[0].elapsed_time(completions[-1]),
         timed_updates=total, extra_mfu_updates=len(work), peak_flops_per_second=reference.flops_per_second,
         peak_reference=asdict(reference), stage_seconds=stage_seconds))
    moments = sorted({str(v.dtype) for state in engine.optimizer.optimizer.state.values() for k,v in state.items() if k in ('exp_avg','exp_avg_sq')})
    placement = gpu_partition_placement(engine.module) if args.zero_stage == 3 else None
    topology = local_sharding.verify_replicas(engine)
    if topology:
        save(args.output/f'local_shard_r{rank}.json', topology)
    save(args.output/f'h3_result_r{rank}.json', dict(status='PASS', rank=rank, parameter_count=count, timed_updates=total,
         extra_mfu_updates=len(work), actual_optimizer_updates=engine.global_steps, initialization_identity=init_identity,
         master_sample_changed=not torch.equal(master[:16].detach(), master_before), master_dtype=str(master.dtype),
         optimizer_state_dtypes=moments, no_checkpoints=True, deepspeed_runtime=runtime,
         peak_allocated_bytes=peak, stage_seconds=stage_seconds, batch_size_per_rank=args.batch_size,
         tensor_batch_axis=actual_batch, parameter_placement=placement))
    if local == 0:
        save(args.output/'run.json', dict(model=f'MiniMax-H3 / ZeRO-{args.zero_stage} / random', model_key='minimax_h3',
             h3_contract='native_random_h3_cached_video_training_v1', parameter_count=count, trainable_parameter_count=count,
             node_count=world//8, node_rank=node, world_size=world, batch_size_per_rank=args.batch_size, num_workers_per_rank=4,
             visible_gpus=os.environ.get('CUDA_VISIBLE_DEVICES'), optimizer='AdamW',
             steps=total, warmup_steps=args.warmup, measured_steps=args.measured, seq_len=1, gpu_name=props.name,
             random_weights=True, checkpoint_saved=False, initialization_identity=init_identity, seed=args.seed,
             profile=True, mfu_sample_count=len(work), mfu_sample_steps=list(sampled), mfu_reference_precision='bf16',
             capture_after_warmup=True, warmup_capture=False, normal_window_FLOPs_hooks=False,
             first_measured_boundary='first_cpu_step_after_synchronized_warmup',
             parallel_mode=f'h3_zero{args.zero_stage}_no_offload', native_zero_stage=args.zero_stage,
             parameter_partition_placement='GPU' if placement is not None else None,
             data_work_scope='H3_native_offline_latent_cache_read_not_raw_video_decode',
             data_pipeline_contract='H3_offline_random_VAE_Qwen3VL_cache_worker_read',
             source_resolution=[256,256], source_frames=22, real_audio_supervision=False,
             host=socket.gethostname(), git_commit=REVISION, model_config_sha256=file_sha(config_path),
             data_cache_identity=canonical_sha({p.name:file_sha(p) for p in dataset.files}),
             precision='BF16 parameters / FP32 AdamW masters and moments',
             pytorch=torch.__version__, cuda=torch.version.cuda, deepspeed=deepspeed.__version__,
             peak_gpu_allocated_bytes=peak, **local_sharding.metadata()))
    dist.barrier()
    dist.destroy_process_group()
    print(f'H3_COMPLETE rank={rank} updates={total}+{len(work)}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deepspeed-config', type=Path, required=True)
    p.add_argument('--zero-stage', type=int, choices=(1,2,3), default=3)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--measured', type=int, default=20)
    p.add_argument('--seed', type=int, default=20261017)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--validate-only', action='store_true', help='Exactly two native updates; no capture or MFU')
    p.add_argument('--probe-no-mfu',action='store_true',help='Communication candidate only: skip extra FLOPs replay')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    if args.validate_only and args.warmup + args.measured != 2:
        p.error('Light validation is exactly two updates')
    if args.measured < 3 and not args.validate_only:
        p.error('Three extra MFU samples require at least three measured steps')
    profile_io().buffered_main(execute)(args)


if __name__ == '__main__':
    main()
