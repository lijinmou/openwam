"""One real update of CPU/MUSA profiling; never a replacement timing result."""
import collections
import contextlib
import functools
import json
import os
import time
import traceback
from pathlib import Path


def install(torch, backend, output):
    if int(os.environ.get('RANK', '0')) != 0:
        return
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    output = Path(output)
    counts = collections.Counter()
    transfers = collections.Counter()
    cpu_heavy = collections.Counter()
    fp64 = collections.Counter()
    gpu_to_cpu = []

    def tensors(value):
        return [x for x in tree_flatten(value)[0] if isinstance(x, torch.Tensor)]

    class Audit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            xs = tensors((args, kwargs))
            result = func(*args, **kwargs)
            ys = tensors(result)
            name = str(func)
            counts[name] += 1
            if any(x.dtype in (torch.float64, torch.complex128) and x.device.type == backend for x in xs):
                fp64[name] += 1
            if any(x.device.type == backend for x in xs) and any(y.device.type == 'cpu' and y.numel() for y in ys):
                gpu_to_cpu.append(dict(op=name, outputs=[dict(shape=list(y.shape),dtype=str(y.dtype),device=str(y.device)) for y in ys],stack=traceback.format_stack(limit=8)))
            if '_to_copy' in name or 'copy_' in name:
                transfers[str((name,tuple(sorted({x.device.type for x in xs})),tuple(sorted({y.device.type for y in ys}))))] += 1
            if xs and all(x.device.type == 'cpu' for x in xs) and any(x.numel() >= 64 for x in xs):
                if any(k in name for k in ['mm.', 'bmm.', 'convolution', 'attention', 'sin.', 'cos.', 'exp.', 'layer_norm', 'softmax']):
                    cpu_heavy[name] += 1
            return result

    state = dict(updates=0, inside_engine=False, started=False, stopped=False)
    profiler = None
    audit = None

    def boundary(kind):
        nonlocal profiler, audit
        state['updates'] += 1
        if state['updates'] == 2:
            torch.cuda.synchronize()
            profiler = torch.profiler.profile(activities=list(torch.profiler.supported_activities()), record_shapes=True, with_stack=False)
            profiler.start()
            audit = Audit()
            audit.__enter__()
            state.update(started=True, start_time=time.time(), trigger=kind)
        elif state['updates'] == 3 and state['started']:
            audit.__exit__(None, None, None)
            torch.cuda.synchronize()
            profiler.stop()
            state.update(stopped=True, stop_time=time.time())
            profiler.export_chrome_trace(str(output/'diagnostic_trace_r0.json'))
            rows=[]
            for e in profiler.key_averages(group_by_input_shape=True):
                rows.append(dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,
                    cpu_us=e.cpu_time_total,self_device_us=getattr(e,'self_device_time_total',0),
                    device_us=getattr(e,'device_time_total',0),input_shapes=e.input_shapes))
            report=dict(state=state,cpu_heavy_ops=dict(cpu_heavy),gpu_to_cpu_returns=gpu_to_cpu,
                transfer_signatures=dict(transfers),accelerator_fp64_ops=dict(fp64),operator_counts=dict(counts),
                operators=rows,scope='One real training update after2warmup; profiler timings are diagnostic only')
            (output/'diagnostic_summary_r0.json').write_text(json.dumps(report,indent=2,default=str)+'\n')

    import deepspeed
    cls=deepspeed.DeepSpeedEngine
    original_engine_step=cls.step
    @functools.wraps(original_engine_step)
    def engine_step(self,*args,**kwargs):
        before=self.global_steps
        state['inside_engine']=True
        try:
            result=original_engine_step(self,*args,**kwargs)
        finally:
            state['inside_engine']=False
        if self.global_steps>before:
            boundary('DeepSpeedEngine.global_steps')
        return result
    cls.step=engine_step
    candidates=[torch.optim.SGD,torch.optim.AdamW]
    if backend=='musa':
        from torch_musa.optim import FusedAdamW
        candidates.append(FusedAdamW)
    for optimizer in set(candidates):
        original=optimizer.step
        def wrapped(self,*args,_original=original,**kwargs):
            result=_original(self,*args,**kwargs)
            if not state['inside_engine']:
                boundary('native_optimizer.step')
            return result
        optimizer.step=wrapped
    (output/'diagnostic_installed_r0.json').write_text(json.dumps(dict(backend=backend,activities=[str(a)for a in torch.profiler.supported_activities()])))
