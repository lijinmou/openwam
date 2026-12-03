"""Surgically remove Motus's unused debug-video decode from the pinned method.

The active native denoising function is recompiled with precisely its final
video-only block removed. Neural computation, including VAE encoding and every
joint denoising iteration, is untouched. No approximate second implementation.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import types


def transform_source(source):
    tree = ast.parse(textwrap.dedent(source))
    function = tree.body[0]
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("Expected one native inference function")
    hits = []
    for i, node in enumerate(function.body):
        if isinstance(node, ast.With) and any(isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute) and child.func.attr == "decode_video"
                for child in ast.walk(node)):
            hits.append(i)
    if len(hits) != 1:
        raise ValueError("Pinned Motus video decode block changed; refuse approximate adaptation")
    decode_index = hits[0]
    following = function.body[decode_index + 1:]
    # Verify the only following tensor computation produces actions independently
    # of the decoded frame variables. If upstream changes semantics, fail closed.
    if any(isinstance(n, ast.Name) and n.id in {"decoded_frames", "predicted_frames"}
           for node in following[:-1] for n in ast.walk(node)):
        raise ValueError("Decoded video feeds actions; cannot remove it")
    end = function.body[-1]
    if not isinstance(end, ast.Return) or not isinstance(end.value, ast.Tuple) or len(end.value.elts) != 2:
        raise ValueError("Native return contract changed")
    if not isinstance(end.value.elts[1], ast.Name) or end.value.elts[1].id != "predicted_actions":
        raise ValueError("Native action result contract changed")
    function.body.pop(decode_index)
    end.value.elts[0] = ast.Constant(value=None)
    function.name = "benchmark_actions_only"
    function.decorator_list = []
    ast.fix_missing_locations(tree)
    return tree


def bind_actions_only(model):
    original = inspect.unwrap(type(model).inference_step)
    source = inspect.getsource(original)
    tree = transform_source(source)
    namespace = dict(original.__globals__)
    exec(compile(tree, "<pinned-motus-actions-only>", "exec"), namespace)
    function = namespace["benchmark_actions_only"]
    return types.MethodType(function, model), {
        "native_method_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "transform": "remove_final_unused_video_decode_block_only",
        "native_actions_equivalence_gpu_test": "pending",
    }

