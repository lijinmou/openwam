"""Unmeasured actual native workload replay; never used as a latency sample."""
from .operator_flops import OperatorWork, model_spec, operator_work
from .contract import MODEL_REVISIONS
from .instrumentation import sample_rng, move_to_device, source_evidence
from .native_calls import prepare_training_batch, train_call
from .checkpoint import cpu_batch_digest


def replay(spec, metrics, dataset, collator, records, model, config, device,
           warmup_hashes, actual_samples, *, prepare=None, predict=None, postprocess=None, actions=None,
           training_step=None, steps=None, input_hashes=None):
    import numpy as np
    import torch
    getter = getattr(dataset, '_get', None) or dataset.__getitem__
    metrics.set_model_spec(model_spec(spec.model, MODEL_REVISIONS[spec.model],training=spec.mode=='train'))
    selected = list(range(len(records))) if steps is None else list(steps)
    if len(set(selected)) != len(selected) or any(s not in range(len(records)) for s in selected):
        raise ValueError('Invalid/duplicate FLOPs sample steps')
    for index, step in enumerate(selected):
        record = records[step]
        samples = []
        for sample in record['samples']:
            with sample_rng(record['augmentation_seed']):
                samples.append(getter(sample['native_index']))
        batch = collator(samples)
        if source_evidence(samples) != actual_samples[step]['source_evidence']:
            raise ValueError(f'FLOPs replay actual episode/frame differs at step {step}')
        if step < len(warmup_hashes) and cpu_batch_digest(batch) != warmup_hashes[step]:
            raise ValueError('FLOPs replay CPU input differs from timed workload')
        if input_hashes is not None and cpu_batch_digest(batch) != input_hashes[step]:
            raise ValueError(f'Sampled MFU input differs from measured step {step}')
        torch.manual_seed(record['noise_seed'])
        counter = OperatorWork(spec.model, spec.mode == 'train')
        if spec.mode == 'train':
            if training_step is None:
                model.zero_grad(set_to_none=True)
            batch = prepare_training_batch(spec.model, model, batch, device)
            if training_step is not None:
                loss = training_step(batch, counter)
            else:
                with counter.phase('forward'):
                    loss = train_call(spec.model, model, batch, config=config)
                with counter.phase('backward'):
                    loss.backward()
            if not bool(torch.isfinite(loss).all()):
                raise ValueError('Nonfinite FLOPs replay loss')
            del loss
        else:
            item = move_to_device(prepare(batch, record['noise_seed']), device)
            with torch.inference_mode(), counter.phase('forward'):
                result = predict(item, record['noise_seed'])
            result = postprocess(result)
            if not np.isfinite(result).all() or not np.allclose(result, actions[step], rtol=2e-3, atol=2e-3):
                raise ValueError(f'FLOPs replay changed native action output at request {step}')
            del item, result
        evidence = counter.evidence()
        # Validate complete operator coverage NOW, not only in final reporting.
        from .operator_flops import operator_work
        operator_work(metrics.model_spec, evidence)
        metrics.record_work(step, evidence)
        if steps is not None or step % 10 == 0:
            print(f'FLOPS_REPLAY rank={metrics.rank} {index+1}/{len(selected)} source_step={step}', flush=True)
        del batch, samples
    torch.cuda.synchronize()


def sample_steps(warmup, measured, count):
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= measured:
        raise ValueError('MFU sample count must be within the measured window')
    return list(range(warmup, warmup + count))


class SampledWork:
    """FLOPs-only sink: no trace, NVML monitor, session or collection subprocess."""
    def __init__(self, rank):
        self.rank, self.work, self.model_spec = rank, [], None

    def set_model_spec(self, spec):
        self.model_spec = spec

    def record_work(self, step, evidence):
        self.work.append({'step': step, 'evidence': evidence,
                          'flops': operator_work(self.model_spec, evidence)['required_model_flops']})


def timing_summary(parts, warmup, measured, count, *, allow_missing_peak=False):
    """Explicit sampled estimate; never expand three observations into20 records."""
    import math
    import statistics
    expected_steps = sample_steps(warmup, measured, count)
    rank_start = min(p['rank'] for p in parts)
    expected_ranks = set(range(rank_start, rank_start + len(parts)))
    if {p['rank'] for p in parts} != expected_ranks:
        raise ValueError('Missing/duplicate timing ranks')
    if len({p['gpu_uuid'] for p in parts}) != len(parts):
        raise ValueError('Repeated physical GPU')
    for p in parts:
        if (p['sample_steps'] != expected_steps or len(p['sample_flops']) != count
                or len(p['step_gpu_ms']) != measured or p['timed_updates'] != warmup + measured
                or p['extra_mfu_updates'] != count):
            raise ValueError('Incomplete timing/MFU sample coverage')
        if any(not math.isfinite(v) or v <= 0 for v in p['sample_flops'] + p['step_gpu_ms']):
            raise ValueError('Invalid FLOPs or timings')
    maxima = [max(p['step_gpu_ms'][i] for p in parts) for i in range(measured)]
    means = [statistics.mean(p['step_gpu_ms'][i] for p in parts) for i in range(measured)]
    elapsed = max(p['window_gpu_ms'] for p in parts) / 1000
    peak = (sum(p['peak_flops_per_second'] for p in parts)
            if all(p['peak_flops_per_second'] is not None for p in parts) else None)
    work_per_global_step = sum(statistics.mean(p['sample_flops']) for p in parts)
    if elapsed <= 0 or (peak is None and not allow_missing_peak) or (peak is not None and (not math.isfinite(peak) or peak <= 0)):
        raise ValueError('Matching theoretical GPU peak/timing unavailable')
    return {'mode': 'timing_only_sampled_mfu', 'ranks': len(parts), 'warmup': warmup,
            'measured': measured, 'mfu_sample_steps': expected_steps,
            'step_p50_rank_max_ms': statistics.median(maxima),
            'step_p95_rank_max_ms': sorted(maxima)[math.ceil(.95 * measured) - 1],
            'step_p50_rank_mean_ms': statistics.median(means),
            'step_p95_rank_mean_ms': sorted(means)[math.ceil(.95 * measured) - 1],
            'timing_kind': 'consecutive CUDA completion events; continuous window, no per-step sync',
            'continuous_measured_window_seconds': elapsed,
            'sampled_mfu_percent': (100 * work_per_global_step * measured / (peak * elapsed) if peak is not None else None),
            'MFU_kind': f'{count}-step sampled FLOPs estimate over normal {measured}-step timing; NOT full-window FLOPs observation',
            'mean_sampled_flops_per_global_step': work_per_global_step,
            'theoretical_flops_per_second': peak, 'peak_reference': [p['peak_reference'] for p in parts],
            'stage_seconds_max_rank': {key: max(p['stage_seconds'][key] for p in parts)
                                       for key in ['startup', 'warmup', 'measured', 'mfu_extra']},
            'Nsight': False, 'warmup_capture': False, 'normal_window_FLOPs_hooks': False}
