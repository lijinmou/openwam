"""20-step detail window and three separate FLOPs updates for legacy runners.

Reuse the deployed CUPTI allowlist and original model-specific FLOPs counters.
No hooks in normal training, no Nsight process, no full-window replay.
"""
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace


class LightWindow:
    def __init__(self, output, rank, local_rank, warmup, total, count, enabled, buffer):
        self.output, self.rank, self.local_rank = Path(output), rank, local_rank
        self.warmup, self.total, self.count, self.enabled = warmup, total, count, enabled
        self.buffer, self.samples, self.events = buffer, [], []
        self.started = time.monotonic()
        self.metrics = self.collector = None
        if enabled and buffer is not None:
            buffer.capture_gate.value = False

    def before(self, step):
        if step != self.warmup:
            return
        import torch
        import torch.distributed as dist
        from .runtime import MetricsRun
        from model_benchmarks_20261012.adapters.minimal_capture import MinimalCapture
        torch.cuda.synchronize()
        self.warmup_end = time.monotonic()
        if self.enabled:
            self.metrics = MetricsRun(self.output, self.rank, self.local_rank,
                                     [torch.device('cuda', self.local_rank)], torch_module=torch)
        if dist.is_initialized():
            dist.barrier()
        if self.enabled:
            self.collector = MinimalCapture(self.output, self.rank)
            self.collector.start()
            self.buffer.capture_gate.value = True
        self.measured_start = time.monotonic()
        # Discard the optional preceding warmup completion: only the drained
        # measured-window boundary belongs to the 20 timing intervals.
        self.events.clear()
        self.complete(step - 1)
        print(f'TIMING_STAGE rank={self.rank} warmup_done seconds={self.warmup_end-self.started:.3f}', flush=True)

    def retain(self, step, batch):
        if self.enabled and self.warmup <= step < self.warmup + self.count:
            self.samples.append((step, batch))

    def complete(self, step):
        if step >= self.warmup - 1:
            import torch
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append(event)

    def stop(self):
        import torch
        import torch.distributed as dist
        torch.cuda.synchronize()
        self.measured_end = time.monotonic()
        if dist.is_initialized():
            dist.barrier()
        if self.enabled:
            self.buffer.capture_gate.value = False
            self.collector.stop()
            self.metrics.finish(success=True)
        self.capture_end = time.monotonic()

    def mfu(self, spec, train_step, counter, *, precision='bf16'):
        if not self.enabled:
            return
        import math
        import torch
        from .peaks import peak_for_scope
        from .runtime import normalized_cuda_uuid
        started = time.monotonic()
        work = []
        for step, batch in self.samples:
            evidence = train_step(batch)
            audit = counter(spec, evidence)
            flops = audit['required_model_flops']
            if not math.isfinite(flops) or flops <= 0:
                raise ValueError('Invalid sampled model FLOPs')
            work.append({'step': step, 'evidence': evidence, 'flops': flops})
        torch.cuda.synchronize()
        props = torch.cuda.get_device_properties(self.local_rank)
        uuid = normalized_cuda_uuid(props.uuid)
        peak = peak_for_scope(SimpleNamespace(gpu_uuid=uuid, node_id='node0'), props.name, precision)
        self.output.joinpath(f'sampled_mfu_work_r{self.rank}.json').write_text(json.dumps({
            'model_spec': spec, 'work': work, 'model_state': 'post-window; three extra real updates; not latency samples'}))
        self.output.joinpath(f'timing_mfu_r{self.rank}.json').write_text(json.dumps({
            'rank': self.rank, 'gpu_uuid': uuid, 'sample_steps': [w['step'] for w in work],
            'sample_flops': [w['flops'] for w in work],
            'step_gpu_ms': [a.elapsed_time(b) for a,b in zip(self.events,self.events[1:])],
            'window_gpu_ms': self.events[0].elapsed_time(self.events[-1]),
            'timed_updates': self.total, 'extra_mfu_updates': len(work),
            'peak_flops_per_second': peak.flops_per_second, 'peak_reference': asdict(peak),
            'stage_seconds': {'startup': 0, 'warmup': self.warmup_end-self.started,
                'measured': self.measured_end-self.measured_start,
                'capture_stop': self.capture_end-self.measured_end, 'mfu_extra': time.monotonic()-started}}))
        self.samples.clear()
        print(f'TIMING_STAGE rank={self.rank} measured={self.measured_end-self.measured_start:.3f}s mfu_extra={time.monotonic()-started:.3f}s', flush=True)

    def metadata(self):
        return dict(collector='minimal', capture_after_warmup=True,
            first_measured_boundary='first_cpu_step_after_synchronized_warmup',
            mfu_sample_count=self.count, mfu_reference_precision='bf16',
            legacy_light_window=True, warmup_capture=False, normal_window_FLOPs_hooks=False)
