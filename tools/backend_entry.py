"""Backend-only compatibility, followed by the unchanged native training lifecycle."""
from pathlib import Path
import argparse
import importlib
import json
import math
import os
import runpy
import sys
import hashlib
import re
import ast
import numbers
import contextlib
import contextvars

p = argparse.ArgumentParser()
p.add_argument('--module')
p.add_argument('--script')
p.add_argument('arguments', nargs=argparse.REMAINDER)
a = p.parse_args()
args = a.arguments[1:] if a.arguments[:1] == ['--'] else a.arguments
backend = os.environ['MATCHED_BACKEND']
root = Path(os.environ['MATCHED_ROOT'])
adaptations = []
if backend == 'musa':
    import torch_musa
    import torchada
    adaptations.append('Official torchada CUDA API -> MUSA, NCCL -> MCCL mapping')
import torch

native_device_overlays = []
native_amp_contexts = []
amp_api_repairs = []
if backend == 'musa':
    import importlib.abc
    import importlib.machinery
    native_roots = [(root/'runtime/source/model_benchmarks_20261012/repos').resolve()]
    native_fp32_scope_active=contextvars.ContextVar('native_musa_fp32_scope',default=False)
    def canonical_autocast_enabled(device_type=None):
        kind='musa' if device_type in (None,'cuda','musa') else device_type
        return torch._C.is_autocast_enabled(kind)
    canonical_autocast_enabled._matched_musa_amp=True
    def canonical_set_autocast_enabled(*args,**kwargs):
        if args and isinstance(args[0],str):
            kind=args[0];enabled=args[1] if len(args)>1 else kwargs['enabled']
        else:
            kind=kwargs.get('device_type','musa');enabled=args[0] if args else kwargs['enabled']
        torch._C.set_autocast_enabled('musa' if kind in ('cuda','musa') else kind,enabled)
    def repair_musa_amp(reason):
        if getattr(torch.is_autocast_enabled,'_matched_musa_amp',False):return
        import inspect
        getter=torch.is_autocast_enabled
        try:source=inspect.getsource(getter)
        except (TypeError,OSError):source=None
        amp_api_repairs.append(dict(reason=reason,previous_getter=repr(getter),
            previous_setter=repr(torch.set_autocast_enabled),previous_getter_module=getattr(getter,'__module__',None),
            previous_getter_source=source))
        torch.is_autocast_enabled=canonical_autocast_enabled
        torch.set_autocast_enabled=canonical_set_autocast_enabled
    def protect_transformer_engine_amp(module):
        original=getattr(module,'patch_after_import_torch',None)
        if original is not None and not getattr(original,'_matched_amp_guard',False):
            def patched(*args,**kwargs):
                result=original(*args,**kwargs)
                repair_musa_amp('after TransformerEngine CUDA-to-MUSA patch')
                return result
            patched._matched_amp_guard=True
            module.patch_after_import_torch=patched
        repair_musa_amp('after importing TransformerEngine MUSA')
    class TransformerEngineAmpLoader(importlib.abc.Loader):
        def __init__(self,original):self.original=original
        def create_module(self,spec):return self.original.create_module(spec)
        def exec_module(self,module):
            self.original.exec_module(module)
            protect_transformer_engine_amp(module)
        def __getattr__(self,name):return getattr(self.original,name)
    @contextlib.contextmanager
    def native_backend_autocast(dtype=None,enabled=True):
        repair_musa_amp('entering native MUSA AMP context')
        previous_enabled=torch._C.is_autocast_enabled('musa')
        previous_dtype=torch.get_autocast_dtype('musa')
        target=previous_dtype if dtype is None else dtype
        try:
            with torch_musa.amp.autocast(dtype=target,enabled=enabled):
                torch.set_autocast_dtype('musa',target)
                torch._C.set_autocast_enabled('musa',enabled)
                actual=torch._C.is_autocast_enabled('musa')
                if actual!=enabled:
                    def safe(fn):
                        try:return str(fn())
                        except Exception as e:return repr(e)
                    proof=dict(requested_enabled=enabled,requested_type=str(type(enabled)),raw_enabled=actual,
                        public_enabled=torch.is_autocast_enabled('musa'),
                        setter=repr(torch.set_autocast_enabled),getter=repr(torch.is_autocast_enabled),
                        raw_setter=repr(torch._C.set_autocast_enabled),raw_getter=repr(torch._C.is_autocast_enabled),
                        grad_enabled=torch.is_grad_enabled(),inference_mode=torch.is_inference_mode_enabled(),
                        exclude_keys=safe(torch._C._dispatch_tls_local_exclude_set),
                        include_keys=safe(torch._C._dispatch_tls_local_include_set),
                        dispatch_modes=safe(torch.utils._python_dispatch._get_current_dispatch_mode_stack),
                        function_modes=safe(torch.overrides._get_current_function_mode_stack))
                    p=Path(os.environ['MATCHED_OUTPUT'])/('amp_state_error_r'+os.environ.get('RANK','0')+'.json')
                    p.write_text(json.dumps(proof,indent=2,default=str)+'\n')
                    raise RuntimeError('MUSA AMP raw state did not match explicit request; diagnostic saved')
                yield
        finally:
            torch._C.set_autocast_enabled('musa',previous_enabled)
            torch.set_autocast_dtype('musa',previous_dtype)
    @contextlib.contextmanager
    def native_fp32_scope():
        token=native_fp32_scope_active.set(True)
        try:
            with native_backend_autocast(enabled=False):
                yield
        finally:
            native_fp32_scope_active.reset(token)
    def native_fp64_arange(*args, **kwargs):
        device = kwargs.get('device')
        bounds = list(args) + [kwargs[k] for k in ['start','end','step'] if k in kwargs]
        if (kwargs.get('dtype') == torch.float64 and device is not None
                and torch.device(device).type in ['musa','cuda']
                and all(isinstance(x,numbers.Integral) for x in bounds)):
            # The FP64 arange kernel is absent, while integer arange and FP64
            # conversion work. Integer bounds here produce identical FP64
            # values; both operations remain on the accelerator.
            options = dict(kwargs,dtype=torch.int64)
            return torch.arange(*args,**options).to(dtype=torch.float64)
        return torch.arange(*args,**kwargs)
    def native_musa_einsum(equation,*operands):
        if native_fp32_scope_active.get():
            operands=tuple(x.float() if isinstance(x,torch.Tensor)
                and x.dtype in (torch.float16,torch.bfloat16,torch.float32) else x for x in operands)
        try:
            return torch.einsum(equation,*operands)
        except RuntimeError:
            proof=dict(equation=equation,explicit_fp32_scope=native_fp32_scope_active.get(),
                autocast_enabled=torch.is_autocast_enabled('musa'),
                operands=[dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device))
                    for x in operands if isinstance(x,torch.Tensor)])
            (Path(os.environ['MATCHED_OUTPUT'])/('einsum_error_r'+os.environ.get('RANK','0')+'.json')).write_text(json.dumps(proof,indent=2)+'\n')
            raise
    def rewrite_fp64_arange(source, motus=False):
        data=source.encode();lines=data.splitlines(keepends=True)
        starts=[0]
        for line in lines:starts.append(starts[-1]+len(line))
        edits=[]
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):continue
            if not (isinstance(node.func.value,ast.Name) and node.func.value.id=='torch'):continue
            target=None
            if motus and node.func.attr=='einsum':target=b'_matched_einsum'
            elif node.func.attr=='arange' and any(k.arg=='dtype' and isinstance(k.value,ast.Attribute)
                       and isinstance(k.value.value,ast.Name) and k.value.value.id=='torch'
                       and k.value.attr=='float64' for k in node.keywords):target=b'_matched_fp64_arange'
            if target is None:continue
            f=node.func
            edits.append((starts[f.lineno-1]+f.col_offset,starts[f.end_lineno-1]+f.end_col_offset,target))
        for start,end,target in sorted(edits,reverse=True):data=data[:start]+target+data[end:]
        return data.decode()
    class NativeDeviceLoader(importlib.machinery.SourceFileLoader):
        def exec_module(self,module):
            module.__dict__['_matched_fp64_arange']=native_fp64_arange
            module.__dict__['_matched_fp32_scope']=native_fp32_scope
            module.__dict__['_matched_einsum']=native_musa_einsum
            module.__dict__['_matched_backend_autocast']=native_backend_autocast
            result=super().exec_module(module)
            if '/repos/motus/' in self.path and hasattr(module,'flash_attn_interface'):
                backend_flash=module.flash_attn_interface.flash_attn_varlen_func
                def native_fa3_result(*args,**kwargs):
                    value=backend_flash(*args,**kwargs)
                    return (value,) if isinstance(value,torch.Tensor) else value
                module.__dict__['_matched_fa3_native_result']=native_fa3_result
            if (module.__name__=='utils.device' and '/repos/motus/' in self.path):
                original_type=module.device_type
                def device_type(value):
                    kind=original_type(value)
                    return 'musa' if kind=='cuda' else kind
                module.device_type=device_type
                original_amp=module.amp_autocast
                @contextlib.contextmanager
                def amp_autocast(device,dtype=None,enabled=True):
                    if device_type(device)=='musa':
                        context=native_fp32_scope() if dtype==torch.float32 else native_backend_autocast(dtype,enabled)
                    else:
                        context=original_amp(device,dtype=dtype,enabled=enabled)
                    with context:
                        if len(native_amp_contexts)<64:
                            native_amp_contexts.append(dict(device=str(device),normalized=device_type(device),dtype=str(dtype),
                                musa_autocast_enabled=torch._C.is_autocast_enabled('musa'),
                                public_musa_autocast_enabled=torch.is_autocast_enabled('musa'),
                                explicit_fp32_scope=native_fp32_scope_active.get()))
                        yield
                module.amp_autocast=amp_autocast
            return result
        def get_code(self, fullname):
            original = Path(self.path).read_text()
            changed = original.replace('torch.cuda.is_available()', 'torch.musa.is_available()')
            changed = re.sub(r'(\.type\s*[!=]=\s*)([\"\x27])cuda\2',
                             lambda m:m[1]+m[2]+'musa'+m[2], changed)
            if (fullname=='utils.device' and Path(self.path).name=='device.py'
                    and '/repos/motus/' in self.path):
                # Motus otherwise treats an unknown accelerator as CPU and
                # disables CPU autocast, leaving the surrounding MUSA BF16
                # context active inside its explicitly FP32 time embedding.
                changed=re.sub(r'([\"\x27])cuda\1',lambda m:m[1]+'musa'+m[1],changed)
                changed=changed.replace('"nccl"','"mccl"').replace("'nccl'","'mccl'")
                changed=changed.replace('torch.amp.autocast("musa", enabled=False)',
                    '_matched_backend_autocast(enabled=False)')
                changed=changed.replace('if dtype in (None, torch.float32) and resolved != "musa":',
                    'if dtype == torch.float32 and resolved == "musa":\n'
                    '        return _matched_fp32_scope()\n'
                    '    if dtype in (None, torch.float32) and resolved != "musa":')
            changed = rewrite_fp64_arange(changed,motus='/repos/motus/' in self.path)
            if '/repos/motus/' in self.path:
                changed=changed.replace('flash_attn_interface.flash_attn_varlen_func(',
                    '_matched_fa3_native_result(')
                changed=changed.replace("in ('cuda', 'xpu')","in ('cuda', 'musa', 'xpu')")
                changed=changed.replace('in ("cuda", "xpu")','in ("cuda", "musa", "xpu")')
                changed=changed.replace('y_c[idx, :seq_len] = x_c[idx, :seq_len] * freq_grid',
                    'torch.view_as_real(y_c)[idx, :seq_len] = torch.view_as_real('
                    'torch.view_as_complex(torch.view_as_real(x_c)[idx, :seq_len]) * freq_grid)')
            if changed == original:
                return super().get_code(fullname)
            rank_id = os.environ.get('RANK', '0')
            path = Path(os.environ['MATCHED_OUTPUT'])/'native_device_overlay'/('rank'+rank_id)/(fullname.replace('.','/')+'.py')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(changed)
            native_device_overlays.append({'module':fullname,'original':self.path,'executed_source':str(path),
                'original_sha256':hashlib.sha256(original.encode()).hexdigest(),
                'executed_sha256':hashlib.sha256(changed.encode()).hexdigest()})
            return compile(changed, str(path), 'exec')
    class NativeDeviceFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if fullname=='transformer_engine.musa' and spec and spec.loader:
                spec.loader=TransformerEngineAmpLoader(spec.loader)
                return spec
            if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader) and spec.origin.endswith('.py'):
                resolved = Path(spec.origin).resolve()
                if any(resolved.is_relative_to(base) for base in native_roots):
                    spec.loader = NativeDeviceLoader(fullname, spec.origin)
            return spec
    sys.meta_path.insert(0, NativeDeviceFinder())
    if 'transformer_engine.musa' in sys.modules:
        protect_transformer_engine_amp(sys.modules['transformer_engine.musa'])
    adaptations.append('Native CUDA availability/device-type checks recognize MUSA; executed source hashes saved separately')
    adaptations.append('Native integer-bound FP64 arange uses accelerator int64 arange then FP64 conversion; output precision and device retained')
    adaptations.append('Motus original explicit FP32 autocast scopes use differentiable accelerator FP32 Linear/einsum operand casts; BF16 parameter storage and FP32 optimizer unchanged; FP64 operands retained')
    adaptations.append('Motus CUDA device metadata aliases normalize to MUSA so its native autocast scopes target the tensor device')
    adaptations.append('Motus requested BF16/FP32 contexts use official MUSA AMP with explicit state readback and nested-state restoration')
    adaptations.append('Motus public AMP query/set wrappers delegate to native MUSA C state; complex128 RoPE advanced indexing uses differentiable FP64 real views, precision retained')

if backend == 'musa':
    # MUSA properties lack CUDA's UUID field. Supply the actual host GMI UUID.
    identities = json.loads(Path(os.environ['ZERO_REPRO_GPU_IDENTITIES']).read_text())
    native_properties = torch.cuda.get_device_properties
    class Properties:
        def __init__(self, value, index):
            self._value = value
            self.uuid = identities[str(index)]
        def __getattr__(self, name):
            return getattr(self._value, name)
    def properties(device=None):
        index = torch.musa.current_device() if device is None else (device.index if isinstance(device, torch.device) else int(device))
        return Properties(native_properties(index), index)
    torch.cuda.get_device_properties = properties
    import deepspeed
    assert deepspeed.accelerator.get_accelerator().device_name() == 'musa'
    import deepspeed.runtime.utils as utils
    import deepspeed.runtime.zero.stage_1_and_2 as stage12
    patch = root / 'tools/allgather_buckets.py'
    exec(compile(patch.read_text(), str(patch), 'exec'), utils.__dict__)
    if hasattr(stage12, 'all_gather_dp_groups'):
        stage12.all_gather_dp_groups = utils.all_gather_dp_groups
    adaptations += ['Vendor DeepSpeed version retained and reported',
                    'Same bounded ZeRO1/2 AllGather algorithm; existing #7965 stream lifetime fix checked']

rank = int(os.environ.get('RANK', 0))
output = Path(os.environ['MATCHED_OUTPUT'])
output.mkdir(parents=True, exist_ok=True)
linear_precision_counts={}
if backend == 'musa':
    native_linear_forward=torch.nn.Linear.forward
    def linear_forward(self,value):
        try:
            if native_fp32_scope_active.get():
                result=torch.nn.functional.linear(value.float(),self.weight.float(),
                    None if self.bias is None else self.bias.float())
            else:
                result=native_linear_forward(self,value)
            if adam_updates==0 and value.device.type=='musa':
                key=(tuple(self.weight.shape),str(value.dtype),str(self.weight.dtype),str(result.dtype),
                    bool(self.weight.requires_grad),torch._C.is_autocast_enabled('musa'),native_fp32_scope_active.get())
                linear_precision_counts[key]=linear_precision_counts.get(key,0)+1
            return result
        except RuntimeError:
            def tensor_info(x):
                return None if x is None else dict(shape=list(x.shape),stride=list(x.stride()),
                    dtype=str(x.dtype),device=str(x.device),contiguous=x.is_contiguous())
            proof=dict(input=tensor_info(value),weight=tensor_info(self.weight),bias=tensor_info(self.bias),
                       autocast_enabled=torch.is_autocast_enabled('musa'),
                       autocast_dtype=str(torch.get_autocast_dtype('musa')))
            (output/f'linear_error_r{rank}.json').write_text(json.dumps(proof,indent=2)+'\n')
            raise
    torch.nn.Linear.forward=linear_forward
steps = int(os.environ.get('MATCHED_STEPS', 6))
adam_updates = 0
gradient_samples = []
optimizer_devices = set()
optimizer_types = set()
def instrument_step(implementation):
    def step(self, *step_args, **kwargs):
        global adam_updates
        adam_updates += 1
        if adam_updates == 1:
            devices = {p.device.type for group in self.param_groups for p in group['params'] if p.grad is not None}
            assert devices == {backend}, f'Training optimizer gradients are on unexpected devices: {devices}'
            optimizer_devices.update(devices)
        optimizer_types.add(type(self).__module__+'.'+type(self).__name__)
        if adam_updates == steps:
            sample = next((param.grad for group in self.param_groups for param in group['params']
                           if param.grad is not None and param.grad.numel()), None)
            if sample is not None:
                gradient_samples.append(sample.detach().reshape(-1)[:64].clone())
        return implementation(self, *step_args, **kwargs)
    return step
native_adam_class = torch.optim.AdamW
native_adam_class.step = instrument_step(native_adam_class.step)
torch.optim.SGD.step = instrument_step(torch.optim.SGD.step)
if backend == 'musa':
    from torch_musa.optim import FusedAdamW
    FusedAdamW.step = instrument_step(FusedAdamW.step)
    class BackendAdamW(native_adam_class):
        def __new__(cls, params, *optimizer_args, **kwargs):
            if kwargs.get('fused'):
                kwargs.pop('fused')
                return FusedAdamW(params, *optimizer_args, **kwargs)
            return super().__new__(cls)
    torch.optim.AdamW = BackendAdamW
    import deepspeed.runtime.zero.utils as zero_utils
    for optimizer_class in [BackendAdamW, FusedAdamW]:
        if optimizer_class not in zero_utils.ZERO_SUPPORTED_OPTIMIZERS:
            zero_utils.ZERO_SUPPORTED_OPTIMIZERS.append(optimizer_class)
    adaptations.append('fused AdamW -> official torch_musa.optim.FusedAdamW; same hyperparameters and FP32 master/moments')
    repair_musa_amp('before native benchmark startup')
    adaptations.append('TransformerEngine MUSA compatibility patch guarded against overriding real AMP state; first-update Linear dtype evidence recorded')

if os.environ.get('ZERO_REPRO_PROFILE') == '1':
    from native_diagnostic import install
    install(torch, backend, output)

try:
    if a.module:
        sys.argv = [a.module, *args]
        runpy.run_module(a.module, run_name='__main__', alter_sys=True)
    else:
        assert a.script
        sys.argv = [a.script, *args]
        runpy.run_path(a.script, run_name='__main__')
except BaseException:
    import traceback
    (output / f'backend_error_r{rank}.log').write_text(traceback.format_exc())
    (output / f'native_amp_contexts_r{rank}.json').write_text(json.dumps(native_amp_contexts,indent=2)+'\n')
    (output / f'amp_api_repairs_r{rank}.json').write_text(json.dumps(amp_api_repairs,indent=2)+'\n')
    raise
else:
    import importlib.metadata as metadata
    evidence = {'backend': backend, 'adaptations': adaptations,
                'native_device_overlays':native_device_overlays,
                'native_amp_contexts':native_amp_contexts,
                'amp_api_repairs':amp_api_repairs,
                'linear_precision_first_update':[dict(weight_shape=k[0],input_dtype=k[1],weight_dtype=k[2],output_dtype=k[3],
                    trainable=k[4],raw_musa_autocast_enabled=k[5],explicit_fp32_scope=k[6],calls=n)
                    for k,n in linear_precision_counts.items()],
                'versions': {n: metadata.version(n) for n in ['torch', 'deepspeed', 'transformers']},
                'optimizer_step_calls': adam_updates,
                'optimizer_gradient_devices': sorted(optimizer_devices),
                'optimizer_types': sorted(optimizer_types),
                'optimizer_call_count_note': 'ZeRO can call the inner optimizer multiple times per global update; native engine evidence records global updates',
                'gradient_sample_at_optimizer_call': steps,
                'gradient_sample_elements': sum(x.numel() for x in gradient_samples),
                'gradient_sample_finite': all(torch.isfinite(x).all().item() for x in gradient_samples)
                if gradient_samples else None,
                'scope': '64-element gradient sample; native full-loss and optimizer evidence retained'}
    (output / f'backend_evidence_r{rank}.json').write_text(json.dumps(evidence, indent=2) + '\n')
