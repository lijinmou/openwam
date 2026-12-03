"""Move only pinned native action materialization to the CPU output phase.

No denoising, encoding, normalization formula or neural layer is rewritten.
The original methods are source-derived and fail closed if their exact tails
change. GPU float conversion in OpenWAM stays in forward; native VPP2's exact
CPU/dtype transfer belongs to output. Native repositories remain untouched.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import types


def _expression(text):
    return ast.parse(text, mode="eval").body


def _matches(node, text):
    return ast.dump(node, include_attributes=False) == ast.dump(_expression(text), include_attributes=False)


def _target(node, name):
    return isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)


def transform_output_source(source, model):
    tree = ast.parse(textwrap.dedent(source))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one pinned native inference function")
    function = tree.body[0]
    if model == "openwam":
        tail = function.body[-4:]
        if (len(tail) != 4 or not isinstance(tail[0], ast.Assign)
                or len(tail[0].targets) != 1 or not _target(tail[0].targets[0], "actions")
                or not _matches(tail[0].value, "action_latents.squeeze(0).float().cpu().numpy()")
                or not isinstance(tail[1], ast.Assign) or len(tail[1].targets) != 1
                or not _target(tail[1].targets[0], "normalizer")
                or not _matches(tail[1].value, 'getattr(self, "normalizer", None)')
                or not isinstance(tail[2], ast.If)
                or ast.dump(tail[2], include_attributes=False) != ast.dump(ast.parse(
                    "if normalizer is not None:\n    actions = normalizer.unnormalize(actions)\n"
                ).body[0], include_attributes=False)
                or not isinstance(tail[3], ast.Return)
                or not _matches(tail[3].value, '{"video": video_frames, "actions": actions}')):
            raise ValueError("Pinned OpenWAM output tail changed; refuse approximate split")
        tail[0].value = _expression("action_latents.squeeze(0).float()")
        function.body[-4:] = [tail[0], tail[3]]
    elif model == "vpp2":
        hits = [node for node in function.body if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and _target(node.targets[0], "result")
                and _matches(node.value, '{"action": self._unpack_action_tokens(latents_action)[0].detach().to(device="cpu", dtype=torch.float32)}')]
        if len(hits) != 1:
            raise ValueError("Pinned VPP2 action materialization changed; refuse approximate split")
        hits[0].value = _expression('{"action": self._unpack_action_tokens(latents_action)[0].detach()}')
    else:
        raise ValueError(model)
    function.name = "benchmark_native_action_tensor"
    function.decorator_list = []
    ast.fix_missing_locations(tree)
    return tree


def bind_output_boundary(model, name):
    method_name = "generate" if name == "openwam" else "infer_action"
    # getsource follows __wrapped__, whereas __globals__ on a decorated
    # method belongs to torch's contextlib wrapper. Use the same underlying
    # native function for both source and globals (torch/helpers included).
    original = inspect.unwrap(getattr(type(model), method_name))
    source = inspect.getsource(original)
    namespace = dict(original.__globals__)
    exec(compile(transform_output_source(source, name), f"<pinned-{name}-output-boundary>", "exec"), namespace)
    bound = types.MethodType(namespace["benchmark_native_action_tensor"], model)
    audit = {"native_output_method_sha256": hashlib.sha256(source.encode()).hexdigest(),
             "output_boundary_transform": "defer_exact_native_CPU_action_materialization_only",
             "native_actions_equivalence_GPU_test": "pending"}
    return bound, audit


def finish_output(name, result, model):
    if name == "openwam":
        actions = result.detach().cpu().numpy()
        normalizer = getattr(model, "normalizer", None)
        return normalizer.unnormalize(actions) if normalizer is not None else actions
    if name == "vpp2":
        import torch
        return result.to(device="cpu", dtype=torch.float32).numpy()
    raise ValueError(name)
