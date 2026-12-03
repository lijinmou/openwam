"""Six real updates with the repository's native Accelerate/ZeRO settings.

No Nsight/formal timing, no model edits, no offload/stage fallback. Every batch
trial is a fresh torchrun process that loads the SAME saved complete weights.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

from .checkpoint import verify_bundle_cohort, validate_tensor_manifest, cpu_batch_digest
from .contract import canonical_sha, file_sha
from .gpu_smoke import data_config, frozen_hash
from .instrumentation import make_loader
from .legacy import ROOT
from .native_factory import activate_repo, make_model, move_native, build_optimizer
from .native_calls import train_call, prepare_training_batch
from .replay import make_plan, validate_plan
from .runner import atomic_json as write_atomic_json
from .schedulers import build_scheduler
from .native_zero_common import native_accelerator, audit_engine, sample_masters
from ..packaging.native_zero_policy import NATIVE_STAGES, NATIVE_CONFIGS, audit_json_value


def atomic_json(destination, state):
    # Do not mutate the native engine configuration when recording its audits.
    write_atomic_json(destination, audit_json_value(state))


def sample_pool(model, dataset, derived):
    if model == 'openwam':
        from .validate_openwam_data import episode_windows
        selected = [{'native_index': x['index'], 'episode': x['episode'], 'frame': x['frame_start']}
                    for x in episode_windows(dataset)]
    else:
        from .validate_converted_data import select_episode_indices
        selected = select_episode_indices(model, dataset)
    source = canonical_sha(json.loads((derived.parent/'derived_manifest.json').read_text()))
    return [{'sample_id': str(i), 'native_index': x['native_index'], 'episode': x['episode'],
             'frame': x.get('frame', 0), 'source_sha256': source} for i, x in enumerate(selected)]


def execute(a, state, destination):
    import torch
    import torch.distributed as dist
    from .datasets import build_dataset
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    world = a.nodes*8
    if int(os.environ['WORLD_SIZE']) != world: raise ValueError('Wrong allocated world size')
    torch.cuda.set_device(local)
    device = torch.device('musa', local)
    props = torch.cuda.get_device_properties(local)
    if 'H20' not in props.name.upper(): raise ValueError('User requested H20, got '+props.name)
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    state.update(gpu_name=props.name, gpu_uuid=str(props.uuid), total_memory_bytes=total,
                 free_memory_before_bytes=free, stage='checkpoint_integrity')
    atomic_json(destination, state)
    # Original Accelerate performs this group initialization as well.
    dist.init_process_group('mccl', device_id=device)
    repo = activate_repo(a.model, ROOT)
    manifest, digest = verify_bundle_cohort(a.checkpoint, a.model, dist)
    state['checkpoint_manifest_sha256'] = digest
    torch.manual_seed(1234)
    model, cfg, counts = make_model(a.model, a.checkpoint, manifest, 'train', batch_size=a.batch_size)
    from omegaconf import open_dict
    with open_dict(cfg):
        if a.model == 'vpp2': cfg.batch_size = a.batch_size
        else: cfg.training.batch_size = a.batch_size
    dataset, collator = build_dataset(a.model, data_config(a.model, a.checkpoint, manifest, a.derived), mode='train')
    spec = SimpleNamespace(model=a.model, world_size=world, batch_size=a.batch_size,
                           seed=1234, warmup=1, total=6, workers=4)
    plan = make_plan(spec, sample_pool(a.model, dataset, a.derived))
    state['replay_plan_sha256'] = validate_plan(plan, spec)
    if rank == 0: atomic_json(a.output/'replay_plan.json', plan)
    state['counts'] = counts
    state['native_config_sha256'] = file_sha(repo/NATIVE_CONFIGS[a.model])
    loader = make_loader(dataset, collator, plan['ranks'][str(rank)], spec, destination.parent, rank, False)
    accelerator = native_accelerator(a.model, repo, cfg, a.batch_size, world)
    state.update(stage='native_gpu_placement')
    atomic_json(destination, state)
    move_native(a.model, model, device)
    optimizer, options = build_optimizer(a.model, model, cfg)
    scheduler = build_scheduler(a.model, optimizer, cfg, world)
    class NativeLoss(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.native = model
        def forward(self, batch):
            return train_call(a.model, self.native, batch, config=cfg)
    wrapped = NativeLoss()
    state.update(stage='native_accelerate_prepare', optimizer_options=options)
    atomic_json(destination, state)
    native_modes = [(m, m.training) for m in model.modules()]
    before_dtype = {n: str(p.dtype) for n, p in model.named_parameters()}
    before_frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    engine, optimizer = accelerator.prepare(wrapped, optimizer)
    engine.train()
    if a.model != 'motus':
        for m, mode in native_modes: m.training = mode
    if before_frozen != {n for n, p in model.named_parameters() if not p.requires_grad}:
        raise ValueError('Native frozen parameter set changed')
    state['native_DeepSpeed_dtype_conversion'] = [
        {'name': n, 'before': before_dtype[n], 'after': str(p.dtype)}
        for n, p in model.named_parameters() if before_dtype[n] != str(p.dtype)]
    state['resolved_native_deepspeed_config'] = accelerator.state.deepspeed_plugin.deepspeed_config
    state['engine_audit'] = audit_engine(engine, counts['trainable'], world, NATIVE_STAGES[a.model], require_states=False)
    initial = sample_masters(engine)
    frozen = frozen_hash(model, a.model)
    records = []
    iterator = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    for step in range(6):
        state.update(stage=f'native_training_step_{step}', completed=step)
        atomic_json(destination, state)
        packet = next(iterator)
        if len(packet.sample_ids) != a.batch_size: raise ValueError('Native collator shrank capacity batch')
        batch_hash = cpu_batch_digest(packet.data)
        torch.manual_seed(plan['ranks'][str(rank)][step]['noise_seed'])
        batch = prepare_training_batch(a.model, model, packet.data, device)
        before = engine.global_steps
        with accelerator.autocast(): loss = engine(batch)
        if not bool(torch.isfinite(loss).all()): raise FloatingPointError('Nonfinite native loss')
        # Accelerate's native DeepSpeed backward includes engine.step(). The
        # optimizer wrapper below is a no-op, just as in each original loop.
        accelerator.backward(loss)
        if a.model == 'motus':
            torch.nn.utils.clip_grad_norm_(engine.parameters(), float(cfg.training.grad_clip_norm))
        else:
            max_norm = float(cfg.training.max_grad_norm if a.model == 'openwam' else cfg.max_grad_norm)
            accelerator.clip_grad_norm_(engine.parameters(), max_norm)
        optimizer.step()
        if accelerator.optimizer_step_was_skipped: raise RuntimeError('Native optimizer update skipped')
        if scheduler is not None: scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if engine.global_steps != before+1: raise RuntimeError('Native update was missing or doubled')
        torch.cuda.synchronize()
        records.append({'step': step, 'loss': float(loss.detach()), 'optimizer_updates': engine.global_steps,
                        'input_sha256': batch_hash, 'sample_ids': packet.sample_ids,
                        'source_evidence': packet.source_evidence})
        print(f'NATIVE_ZERO_STEP model={a.model} rank={rank} bs={a.batch_size} step={step+1}/6', flush=True)
    audit = audit_engine(engine, counts['trainable'], world, NATIVE_STAGES[a.model], require_states=True)
    changed = sum(not torch.equal(p.detach().reshape(-1)[ids].cpu(), old)
                  for p, (ids, old) in zip(engine.optimizer.single_partition_of_fp32_groups, initial))
    change_count = torch.tensor(changed, device=device)
    dist.all_reduce(change_count)
    if int(change_count) == 0: raise ValueError('No sampled native FP32 master update in the cohort')
    if frozen_hash(model, a.model) != frozen: raise ValueError('Frozen parameters changed during native updates')
    state.update(status='PASS', stage='complete', completed=6, steps=records, engine_audit=audit,
                 frozen_parameter_bytes_unchanged=True, sampled_changed_master_groups=changed,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(), finished=time.time(),
                 memory_peak_scope='entire_probe_including_initialization_updates_and_bounded_audits')
    atomic_json(destination, state)
    # No post-failure collective/finally destroy: a single-rank exception must
    # remain visible to the external supervisor, which owns this launch group.
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=tuple(NATIVE_STAGES), required=True)
    p.add_argument('--nodes', type=int, choices=(1, 2), required=True)
    p.add_argument('--node-rank', type=int, required=True)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--derived', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rank = int(os.environ['RANK'])
    destination = a.output/f'node{a.node_rank}'/f'rank{rank}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists(): raise FileExistsError('Existing rank trial identity')
    state = {'status': 'RUNNING', 'model': a.model, 'nodes': a.nodes, 'rank': rank,
             'batch_size': a.batch_size, 'native_zero_stage': NATIVE_STAGES[a.model],
             'completed': 0, 'offload': 'none', 'formal_performance_result': False, 'started': time.time()}
    import torch
    try:
        execute(a, state, destination)
    except BaseException as exc:
        state.update(status='CUDA_OOM' if isinstance(exc, torch.cuda.OutOfMemoryError) else 'ERROR',
                     error=repr(exc), traceback=traceback.format_exc(), finished=time.time())
        if torch.cuda.is_initialized():
            try:
                state.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved())
            except Exception as memory_error:
                state['allocator_snapshot_error'] = repr(memory_error)
        state['error_type'] = type(exc).__name__
        atomic_json(destination, state)
        raise


if __name__ == '__main__': main()
