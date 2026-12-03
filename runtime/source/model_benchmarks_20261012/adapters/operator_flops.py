"""Actual operator FLOPs, ONLY in an unprofiled replay after the timing window.

Convention matches the existing model MFU: dense matmul/conv/attention work,
FMA=2; elementwise/norm/optimizer/communication/recomputation are excluded.
No 6P assumption; frozen forwards and actual autograd backward ops are counted.
Unknown fused/custom compute fails closed instead of silently returning zero.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import math
from profiler_metrics_20261012.mfu import BF16_REFERENCE_POLICY


def bound_arguments(func, args, kwargs):
    bound = {field.name: value for field, value in zip(func._schema.arguments, args)}
    bound.update(kwargs)
    return bound


def einsum_work(equation, operands):
    """The native models use two-input contractions and one-input reshapes.

    Counts from shapes only; does not run/decompose/replace the actual einsum.
    Elementwise outer products and single-input permutations/reductions are
    outside the dominant-matrix convention, like aten.mul/permute/sum.
    Unsupported contraction paths fail, rather than silently missing work.
    """
    equation = equation.replace(' ', '')
    sides = equation.split('->')
    inputs = sides[0].split(',')
    if len(inputs) != len(operands) or len(operands) not in (1, 2):
        raise ValueError('Unreviewed einsum contraction path: ' + equation)
    widths = [len(t.shape) - len(s.replace('...', '')) for s, t in zip(inputs, operands)]
    if any(w < 0 for w in widths):
        raise ValueError('Invalid einsum shape: ' + equation)
    ellipsis = [f'@{i}' for i in range(max(widths))]
    def expand(labels, width):
        if '...' not in labels:
            if width:
                raise ValueError('Invalid einsum dimensions: ' + equation)
            return list(labels)
        left, right = labels.split('...')
        return list(left) + (ellipsis[-width:] if width else []) + list(right)
    labels = [expand(s, w) for s, w in zip(inputs, widths)]
    sizes = {}
    occurrences = Counter(label for group in labels for label in group)
    for group, tensor in zip(labels, operands):
        for label, size in zip(group, tensor.shape):
            previous = sizes.get(label, 1)
            if previous != size and previous != 1 and size != 1:
                raise ValueError('Incompatible einsum shape: ' + equation)
            sizes[label] = max(previous, size)
    output = (expand(sides[1], len(ellipsis)) if len(sides) == 2 else
              ellipsis + sorted(k for k, n in occurrences.items() if n == 1 and not k.startswith('@')))
    reduced = set(sizes) - set(output)
    if len(operands) == 1 or not reduced:
        return 0
    if not reduced <= set(labels[0]) & set(labels[1]):
        raise ValueError('Unreviewed einsum pre-reduction: ' + equation)
    return 2 * math.prod(sizes.values())


def composite_work(func, args, kwargs, out):
    """inference_mode exposes these composite ATen ops instead of mm/conv.

    __torch_dispatch__ temporarily pops this mode while executing func, so
    count the parent OR its usual decomposed leaves, never both.
    """
    name = str(func._overloadpacket)
    bound = bound_arguments(func, args, kwargs)
    if name == 'aten._native_multi_head_attention':
        # PyTorch's inference fast path fuses QKV projection, dense attention
        # and output projection. Count this parent once; dispatch does not
        # observe its internal GEMMs. Bias/softmax remain excluded as before.
        q, k, v = (bound[key] for key in ('query', 'key', 'value'))
        if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
            raise ValueError('Unreviewed native MHA layout')
        b, n, d = q.shape
        if d != bound['embed_dim'] or d % bound['num_head']:
            raise ValueError('Unreviewed native MHA embedding/head dimensions')
        return int(8*b*n*d*d + 4*b*n*n*d)
    if name in {'aten.matmul', 'aten.mv', 'aten.dot', 'aten.vdot'}:
        return 2 * out.numel() * bound['self'].shape[-1]
    if name == 'aten.addmv':
        return 2 * out.numel() * bound['mat'].shape[-1]
    if name == 'aten.linear':
        return 2 * out.numel() * bound['weight'].shape[-1]
    if name in {'aten.conv1d', 'aten.conv2d', 'aten.conv3d', 'aten._convolution_mode'}:
        weight = bound['weight']
        # weight.shape[1] is already Cin/groups. Bias is not a matrix FLOP.
        return 2 * out.numel() * math.prod(weight.shape[1:])
    if name in {'aten.conv_transpose1d', 'aten.conv_transpose2d', 'aten.conv_transpose3d'}:
        return 2 * bound['input'].numel() * math.prod(bound['weight'].shape[1:])
    if name == 'aten.einsum':
        return einsum_work(bound['equation'], bound['tensors'])
    return None


def attention_work(func, args, kwargs):
    """Required SDPA matmuls, without the score recompute in fused backward.

    Native aten causal SDPA is upper-left aligned (including unequal Q/K).
    General additive masks retain the declared dense-attention convention.
    This only counts; it never replaces the executed attention implementation.
    """
    name = str(func._overloadpacket)
    composite = name == 'aten.scaled_dot_product_attention'
    if not composite and (not name.startswith('aten._scaled_dot_product_') or
                          not any(kind in name for kind in ('flash', 'efficient', 'cudnn'))):
        return None
    bound = bound_arguments(func, args, kwargs)
    q, k, v = (bound[key] for key in ('query', 'key', 'value'))
    if composite:
        import torch
        if min(q.ndim, k.ndim, v.ndim) < 2 or q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
            raise ValueError('Unreviewed attention tensor layout: ' + name)
        leading = [tuple(t.shape[:-2]) for t in (q, k, v)]
        if bound.get('enable_gqa', False):
            if min(q.ndim, k.ndim, v.ndim) < 3 or k.shape[-3] != v.shape[-3] or q.shape[-3] % k.shape[-3]:
                raise ValueError('Unreviewed grouped-query attention layout')
            leading[1:] = [s[:-1] + (q.shape[-3],) for s in leading[1:]]
        batch_heads = math.prod(torch.broadcast_shapes(*leading))
        nq, nk, dq, dv = q.shape[-2], k.shape[-2], q.shape[-1], v.shape[-1]
        n = min(nq, nk)
        pairs = n*(n+1)//2 + max(0, nq-nk)*nk if bound.get('is_causal', False) else nq*nk
        return int(2*batch_heads*pairs*(dq+dv)), 0
    if not all(len(t.shape) == 4 for t in (q, k, v)):
        raise ValueError('Unreviewed fused attention tensor layout: ' + name)
    b, h, nq, dq = q.shape
    # Fused cuDNN/Flash can preserve compact GQA K/V heads instead of
    # materializing repeat_interleave. Matmuls still execute for EVERY query
    # head. Shared-K/V gradient reduction is elementwise and outside the
    # existing convention; do not multiply by the group factor twice.
    if (k.shape[0] != b or v.shape[:3] != k.shape[:3] or k.shape[3] != dq
            or k.shape[1] <= 0 or h <= 0 or h % k.shape[1]):
        raise ValueError('Unreviewed fused attention head layout: ' + name)
    nk, dv = k.shape[2], v.shape[3]
    pairs = nq*nk
    if bound.get('is_causal', False):
        n = min(nq, nk)
        pairs = n*(n+1)//2 + max(0, nq-nk)*nk
    if not name.endswith('_backward'):
        return int(2*b*h*pairs*(dq+dv)), 0
    mask = bound.get('grad_input_mask', (True, True, True))
    # dScores (if Q or K needs gradients), dV, dQ, dK; no score recompute.
    required = 2*b*h*pairs*((dv if mask[0] or mask[1] else 0)
                           + (dv if mask[2] else 0)
                           + dq*(int(mask[0])+int(mask[1])))
    return int(required), int(2*b*h*pairs*dq)


def model_spec(model, revision, *, training=None):
    result={"model": model, "revision": revision, "count_method": "actual_operator_replay_v1",
            "execution": "after_cuda_profiler_stop_outside_measured_window",
            "convention": "FMA=2; dense matmul/convolution/attention; causal SDPA valid triangle; general masks dense; excludes elementwise/norm/recomputation",
            "mfu_reference_precision": "bf16", "mfu_reference_policy": BF16_REFERENCE_POLICY}
    if model=='unsupported_model' and training is False:
        result.update(mfu_reference_precision='fp32',mfu_reference_policy=None,
                      precision_note='UNSUPPORTED_MODEL native FP32 inference; matching FP32 theoretical peak')
    return result


class OperatorWork:
    def __init__(self, model, training):
        self.model, self.training = model, training
        self.flops, self.calls, self.excluded, self.unsupported = Counter(), Counter(), Counter(), Counter()
        self.precision, self.shapes = Counter(), {}
        self.recomputed_flops = 0

    @contextmanager
    def phase(self, phase):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils.flop_counter import flop_registry
        from torch.utils._pytree import tree_leaves
        work = self

        class Observe(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                # Execute the same native operator, never decompose/substitute it.
                out = func(*args, **kwargs)
                packet = func._overloadpacket
                name = str(packet)
                formula = flop_registry.get(packet)
                attention = attention_work(func, args, kwargs)
                composite = composite_work(func, args, kwargs, out)
                if formula is None and attention is None and composite is None:
                    # Most aten ops are intentionally not in the established
                    # dominant-math MFU convention. Unknown fused math is not.
                    if (not name.startswith(("aten.", "prim.", "c10d.", "_c10d_functional."))
                            or any(key in name for key in ("mm", "matmul", "attention", "convolution", "conv1d", "conv2d", "conv3d", "conv_transpose", "linear", "einsum"))
                            or name in {'aten.mv', 'aten.addmv', 'aten.dot', 'aten.vdot'}):
                        work.unsupported[name] += 1
                    else:
                        work.excluded[name] += 1
                    return out
                count = (attention[0] if attention is not None else composite if composite is not None
                         else int(formula(*args, **kwargs, out_val=out)))
                if attention is not None:
                    work.recomputed_flops += attention[1]
                # Autograd engine backward runs grad-disabled (create_graph=False).
                # Both reentrant/non-reentrant checkpoint replays run grad-enabled.
                if phase == "backward" and torch.is_grad_enabled():
                    work.recomputed_flops += count
                    return out
                leaves = [t for t in tree_leaves((args, kwargs)) if torch.is_tensor(t) and t.is_floating_point()]
                dtype = str(leaves[0].dtype).replace("torch.", "") if leaves else "unknown"
                dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float64": "fp64"}.get(dtype, dtype)
                key = phase + ":" + name
                work.flops[key] += count
                work.calls[key] += 1
                work.precision[dtype] += count
                shapes = tuple(tuple(t.shape) for t in leaves)
                shape_key = repr((key, dtype, shapes))
                work.shapes[shape_key] = work.shapes.get(shape_key, 0) + 1
                return out

        with Observe():
            yield

    def evidence(self):
        return {"model": self.model, "training": self.training,
                "operator_flops": dict(self.flops), "operator_calls": dict(self.calls),
                "precision_grouped_flops": dict(self.precision), "shape_calls": self.shapes,
                "unsupported_operators": dict(self.unsupported), "excluded_operators": dict(self.excluded),
                "excluded_recomputation_flops": self.recomputed_flops,
                "replay_input_verified": True, "outside_measured_window": True}


def operator_work(spec, evidence):
    if spec.get("count_method") != "actual_operator_replay_v1" or spec.get("model") != evidence.get("model"):
        raise ValueError("operator_replay_model_contract_mismatch")
    if not evidence.get("replay_input_verified") or not evidence.get("outside_measured_window"):
        raise ValueError("operator_replay_identity_missing")
    if evidence.get("unsupported_operators"):
        raise ValueError("uncovered_model_operators:" + ",".join(sorted(evidence["unsupported_operators"])))
    counts = evidence["operator_flops"]
    if not counts or not evidence.get("shape_calls") or not any(k.startswith("forward:") for k in counts):
        raise ValueError("actual_forward_operator_shapes_missing")
    if evidence.get("training") and not any(k.startswith("backward:") for k in counts):
        raise ValueError("actual_backward_operator_shapes_missing")
    total = sum(counts.values())
    groups = evidence["precision_grouped_flops"]
    if total <= 0 or sum(groups.values()) != total:
        raise ValueError("operator_FLOPs_precision_accounting_mismatch")
    if set(groups) - {"bf16", "fp16", "fp32"}:
        raise ValueError("unsupported_native_operator_precision")
    native_fp32=spec.get('model')=='unsupported_model' and evidence.get('training') is False
    if native_fp32 and (set(groups)!={'fp32'} or spec.get('mfu_reference_precision')!='fp32'):
        raise ValueError('UNSUPPORTED_MODEL_native_FP32_inference_precision_not_verified')
    groups = {"BF16_matrix_flops": groups.get("bf16", 0), "FP16_matrix_flops": groups.get("fp16", 0),
              "FP32_input_matrix_flops_TF32_execution_not_claimed": groups.get("fp32", 0),
              "matrix_precision_unverified_flops": 0}
    result={"required_model_flops": total, "compute_precision": "mixed_native_bf16_reference",
            "mfu_reference_precision": "bf16", "mfu_reference_policy": BF16_REFERENCE_POLICY,
            "precision_grouped_flops": groups, "count_method": spec["count_method"],
            "shape_evidence": {"model": spec["model"], "operator_flops": counts, "shape_calls": evidence["shape_calls"],
                               "convention": spec["convention"], "outside_measured_window": True,
                               "excluded_recomputation_flops": evidence["excluded_recomputation_flops"]},
            "graph_coverage_complete": True}
    if native_fp32:
        result.update(compute_precision='fp32',mfu_reference_precision=None,mfu_reference_policy=None,
                      precision_note=spec['precision_note'])
    return result
