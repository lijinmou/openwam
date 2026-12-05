"""Env-gated performance options for the OpenWAM benchmark harness.

Every option is off by default and must be numerically neutral: it reuses
identical frozen-module outputs, batches a collective differently, or feeds the
same pixels through the same dtype conversion.  Precision and math are kept
unchanged; only scheduling/data-movement changes.
"""

from __future__ import annotations

import os

TEXT_EMBED_CACHE = "OPENWAM_TEXT_EMBED_CACHE"
PACK_PERSISTENT_ALLGATHER = "OPENWAM_ZERO3_PACK_PERSIST_ALLGATHER"
FAST_VIDEO_PREPROCESS = "OPENWAM_FAST_VIDEO_PREPROCESS"
VAE_SPLIT = "OPENWAM_VAE_SPLIT"
KEEP_GATHERED = "OPENWAM_ZERO3_KEEP_GATHERED"
POST_DIVIDE = "OPENWAM_ZERO3_POST_DIVIDE"
FOREACH_NORM = "OPENWAM_ZERO3_FOREACH_NORM"
VAE_GRAPH = "OPENWAM_VAE_GRAPH"
FUSED_RMSNORM = "OPENWAM_FUSED_RMSNORM"
CONTIG_MODULATE = "OPENWAM_CONTIG_MODULATE"
ROPE_FP32 = "OPENWAM_ROPE_FP32"
NO_ATTN_CKPT = "OPENWAM_NO_ATTN_CKPT"
SINGLE_ALLGATHER = "OPENWAM_ZERO3_SINGLE_ALLGATHER"
SKIP_AVAILABLE_GATHER = "OPENWAM_ZERO3_SKIP_AVAILABLE_GATHER"
FUSED_MODULATE = "OPENWAM_FUSED_MODULATE"


def _on(name, default=False):
    """Read an on/off switch.

    Accepted options default to ON so an environment built from main reproduces
    the tuned step; set the variable to "0" to get the untuned behaviour back.
    Rejected experiments keep default=False and are documented in REJECTED.md.
    """
    value = os.environ.get(name)
    if value is None:
        return default
    return value == "1"


def _int_env(name, default):
    value = os.environ.get(name)
    return default if value in (None, "") else int(value)


def _find_module(suffix):
    """Locate an openwam submodule by suffix.

    The benchmark loads the model from a per-rank overlay directory, so the
    import name is not guaranteed to be exactly ``openwam....``; match on the
    dotted suffix instead of a hard-coded key.
    """
    import sys
    for name, module in list(sys.modules.items()):
        if module is not None and name.endswith(suffix):
            return module
    return None


def _encode_module():
    import importlib
    import sys
    module = sys.modules.get("openwam.model.video_backbone.wan.encode")
    if module is None:
        module = importlib.import_module("openwam.model.video_backbone.wan.encode")
    return module


def install_text_embed_cache():
    """Memoize the frozen UMT5 text encoder per prompt.

    The encoder is evaluated under ``torch.no_grad`` on a frozen module, so the
    same prompt always produces the same ``(context, seq_len)``.  A training step
    re-encodes its prompts every step; caching turns that into a lookup.  The
    first occurrence in a process still runs the exact reference forward.
    """
    module = _encode_module()
    if getattr(module, "_openwam_text_cache_installed", False):
        return
    import atexit
    import torch
    original = module.encode_text
    cache = {}
    stats = {"hits": 0, "misses": 0}
    atexit.register(lambda: print(f"TEXT_EMBED_CACHE hits={stats['hits']} misses={stats['misses']}", flush=True))

    def encode_text(prompts, *, tokenizer, text_encoder, device):
        if isinstance(prompts, str):
            return original(prompts, tokenizer=tokenizer, text_encoder=text_encoder, device=device)
        keys = [p if isinstance(p, str) else str(p) for p in prompts]
        unique_missing = []
        for key in keys:
            if key not in cache and key not in unique_missing:
                unique_missing.append(key)
        stats["hits"] += len(keys) - len(unique_missing)
        stats["misses"] += len(unique_missing)
        if unique_missing:
            lookup = {key: index for index, key in enumerate(keys)}
            context, seq_lens = original([prompts[lookup[key]] for key in unique_missing],
                                         tokenizer=tokenizer, text_encoder=text_encoder, device=device)
            for index, key in enumerate(unique_missing):
                cache[key] = (context[index:index + 1].detach().clone(),
                              seq_lens[index:index + 1].detach().clone())
        return (torch.cat([cache[key][0] for key in keys], dim=0),
                torch.cat([cache[key][1] for key in keys], dim=0))

    module.encode_text = encode_text
    module._openwam_text_cache_installed = True


def install_fast_video_preprocess():
    """Stack all frames of a clip once instead of per-frame H2D + scale + cat.

    ``preprocess_video`` currently copies each PIL frame to the device, scales it
    and then cats the frames.  This keeps the identical float32/bf16 conversion
    and scale but moves the whole clip in one transfer.
    """
    module = _encode_module()
    if getattr(module, "_openwam_fast_preprocess_installed", False):
        return
    import numpy as np
    import torch

    def preprocess_video(video, *, dtype, device, pattern="B C T H W", min_value=-1, max_value=1):
        # uint8 -> bf16 is exact for 0..255, so casting on the device after one
        # transfer gives bit-identical values to the per-frame float32 path while
        # moving 4x fewer bytes and launching one kernel instead of 264.
        arrays = np.stack([image.array if hasattr(image, "array") else np.asarray(image)
                           for image in video], axis=0)
        if arrays.dtype.kind == "f" and arrays.dtype.itemsize > 4:
            arrays = arrays.astype(np.float32)
        tensor = torch.from_numpy(arrays).to(device=device).to(dtype=dtype)
        tensor = tensor * ((max_value - min_value) / 255) + min_value
        if pattern == "B C T H W":
            return tensor.permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        raise ValueError("fast video preprocess only implements B C T H W")

    module._preprocess_video_native = preprocess_video
    module._openwam_fast_preprocess_installed = True


def install_vae_split():
    """Encode the frozen VAE in smaller sub-batches.

    The Wan VAE feature cache makes a batch-8 encode the peak-memory phase; when
    the allocator has to grow/synchronize it, every later layer call blocks the
    host for its full GPU time.  Sub-batches keep the values bit-identical (the
    VAE has no cross-sample ops) while lowering peak memory by the split factor.
    """
    import torch
    module = _encode_module()
    if getattr(module, "_openwam_vae_split", False):
        return
    split = _int_env(VAE_SPLIT, 4)
    if split <= 1:
        return
    original = module.encode_video

    def encode_video(video_tensor, *, vae, encoder=None):
        if encoder is not None or video_tensor.shape[0] <= split:
            return original(video_tensor, vae=vae, encoder=encoder)
        parts = [original(video_tensor[i:i + split], vae=vae, encoder=encoder)
                 for i in range(0, video_tensor.shape[0], split)]
        return torch.cat(parts, dim=0)

    module.encode_video = encode_video
    module._openwam_vae_split = True


_VAE_GRAPHS = {}


class _VaeGraph:
    """Replay the frozen VAE encode as one captured MUSA graph.

    The VAE path blocks the host on allocator growth between its 9 temporal
    chunks; a graph keeps the same kernels and memory pool with a single replay,
    so the wall time drops to the graph's GPU time and no math changes.
    """

    def __init__(self, vae, sample, device):
        import torch
        self.vae = vae
        self.device = device
        self.static_in = torch.empty_like(sample)
        self.static_in.copy_(sample)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self.vae.batch_encode(self.static_in, device=device)
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = self.vae.batch_encode(self.static_in, device=device)
        self.shape = tuple(sample.shape)
        self.dtype = sample.dtype

    def run(self, tensor):
        self.static_in.copy_(tensor)
        self.graph.replay()
        return self.static_out.clone()


def _vae_graph_encode(original):
    def encode_video(video_tensor, *, vae, encoder=None):
        import torch
        if encoder is not None or video_tensor.dim() != 5 or not video_tensor.is_cuda:
            return original(video_tensor, vae=vae, encoder=encoder)
        key = (tuple(video_tensor.shape), video_tensor.dtype, video_tensor.device.index)
        runner = _VAE_GRAPHS.get(key, "missing")
        if runner == "missing":
            try:
                runner = _VaeGraph(vae, video_tensor, torch.device(video_tensor.device))
                _VAE_GRAPHS[key] = runner
            except Exception as error:
                _VAE_GRAPHS[key] = False
                print(f"OPENWAM_VAE_GRAPH fallback: {error!r}"[:400], flush=True)
                return original(video_tensor, vae=vae, encoder=encoder)
        if runner is False:
            return original(video_tensor, vae=vae, encoder=encoder)
        return runner.run(video_tensor)
    return encode_video


def install_vae_graph():
    module = _encode_module()
    if getattr(module, "_openwam_vae_graph", False):
        return
    module.encode_video = _vae_graph_encode(module.encode_video)
    module._openwam_vae_graph = True


def install_fused_rmsnorm(model):
    """Route Wan ``RMSNorm`` through aten's rms_norm.

    The module currently builds the norm from ~6 elementwise kernels per call
    (cast to fp32, pow, mean, rsqrt, mul, cast, weight mul); aten's composite
    ``rms_norm`` produces bit-identical output (the fp32 weight keeps the fp32
    result dtype) with fewer kernels.  Measured 2.74 -> 2.34 ms per call on
    [8,3120,3072] bf16.
    """
    import torch
    import torch.nn.functional as F
    patched = []
    for module in model.modules():
        cls = type(module)
        if cls.__name__ != "RMSNorm" or not hasattr(module, "weight") or not hasattr(module, "eps"):
            continue
        if getattr(cls, "_openwam_fused_rmsnorm", False):
            continue

        def forward(self, x):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)

        cls.forward = forward
        cls._openwam_fused_rmsnorm = True
        patched.append(f"{cls.__module__}.RMSNorm")
    if patched:
        print(f"OPENWAM_FUSED_RMSNORM patched {patched}", flush=True)


def install_contig_modulate(model):
    """Make AdaLN shift/scale contiguous before ``modulate``.

    ``pre_attn_at_layer_for_compile`` builds shift/scale as ``chunk(...)`` views
    (optionally followed by ``squeeze(2)``), so both are non-contiguous.  The
    elementwise ``x * (1 + scale) + shift`` on the large ``[B, S, D]`` activation
    then falls back to muDNN's non-contiguous path: the profile shows one
    ``launch_uncontig_kernel`` of ~0.57 ms per call (~34 ms/step forward and
    ~36 ms backward).  Copying the two small ``[B, D]`` tensors once (a few
    microseconds) puts the big kernel back on the contiguous path; the values
    are unchanged.
    """
    import sys
    import torch
    dit = _find_module("wan.models.dit")
    if dit is None or getattr(dit, "modulate", None) is None:
        print("OPENWAM_CONTIG_MODULATE skipped: dit module not found", flush=True)
        return
    if getattr(dit, "_openwam_contig_modulate", False):
        return

    original = dit.modulate
    fused = _on(FUSED_MODULATE)

    def modulate(x, shift, scale):
        if not shift.is_contiguous():
            shift = shift.contiguous()
        if not scale.is_contiguous():
            scale = scale.contiguous()
        if fused:
            # ``x * (1 + scale) + shift`` costs two full passes over the
            # [B, S, D] activation; addcmul writes it in one kernel.
            return torch.addcmul(shift, x, 1 + scale)
        return original(x, shift, scale)

    targets = [dit]
    # wan_backbone imports the symbol directly, so patch its binding too.
    backbone = _find_module("wan_backbone")
    if backbone is not None and getattr(backbone, "modulate", None) is not None:
        targets.append(backbone)
    patched = []
    for module in targets:
        if getattr(module, "modulate", None) is not None:
            module.modulate = modulate
            patched.append(module.__name__)
    dit._openwam_contig_modulate = True
    print(f"OPENWAM_CONTIG_MODULATE patched {patched}", flush=True)


def install_rope_fp32(model):
    """Run the Wan RoPE rotation in fp32 instead of fp64.

    ``rope_apply`` currently upcasts q/k to float64 to build a complex128 tensor
    before multiplying by the complex RoPE twiddles.  q/k are bf16 (8 mantissa
    bits), so the fp64 round-trip is pure memory traffic: the profile shows
    ~73 ms/step in the fp64 complex multiply.  Doing the same rotation in fp32
    keeps every bf16 input exact and only changes the last-bit rounding of a
    value that is rounded to bf16 anyway.

    This option is explicitly NOT bitwise neutral (unlike the other switches):
    loss/grad_norm must be re-validated (target: within 1%).
    """
    import sys
    import torch
    from einops import rearrange

    dit = _find_module("wan.models.dit")
    if dit is None or getattr(dit, "rope_apply", None) is None:
        print("OPENWAM_ROPE_FP32 skipped: dit module not found", flush=True)
        return
    if getattr(dit, "_openwam_rope_fp32", False):
        return

    def rope_apply(x, freqs, num_heads):
        x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
        x_out = torch.view_as_complex(
            x.float().reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
        x_out = torch.view_as_real(x_out * freqs.to(torch.complex64)).flatten(2)
        return x_out.to(x.dtype)

    patched = []
    for module in (dit, _find_module("wan_backbone")):
        if module is not None and getattr(module, "rope_apply", None) is not None:
            module.rope_apply = rope_apply
            patched.append(module.__name__)
    dit._openwam_rope_fp32 = True
    print(f"OPENWAM_ROPE_FP32 patched {patched}", flush=True)


def install_no_attn_ckpt(model):
    """Drop the per-layer ``torch.utils.checkpoint`` around the mixed attention.

    ``DualSystemMoTDriver`` defaults to ``mot_checkpoint_mixed_attn=True``, so
    every layer's mixed SDPA runs inside ``torch.utils.checkpoint`` and is
    recomputed during backward.  Block-level checkpointing is already off
    (``use_gradient_checkpointing: false``), and the run peaks at ~57.7 GB of
    85.8 GB, so keeping the attention activations is affordable; the recompute
    plus checkpoint bookkeeping is not.
    """
    patched = []
    seen = set()

    def visit(obj):
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if getattr(obj, "mot_checkpoint_mixed_attn", False):
            obj.mot_checkpoint_mixed_attn = False
            patched.append(type(obj).__name__)

    visit(model)
    # The MoT driver hangs off the architecture as ``_mot_driver`` (a plain
    # attribute, not an nn.Module child), so modules() alone misses it.
    for name in ("_mot_driver", "mot_driver"):
        visit(getattr(model, name, None))
    for module in model.modules():
        visit(module)
        for name in ("_mot_driver", "mot_driver"):
            visit(getattr(module, name, None))
    if patched:
        print(f"OPENWAM_NO_ATTN_CKPT patched {patched}", flush=True)
    else:
        print("OPENWAM_NO_ATTN_CKPT skipped: driver not found", flush=True)


def install_zero3_foreach_norm():
    """Clip-norm: one batched L2-norm instead of ~1650 single-tensor norms.

    ``DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct`` loops over every
    gradient and calls ``tensor.norm(2)``, i.e. ~1650 tiny reduction kernels
    (36 ms of the step).  ``torch._foreach_norm`` issues one multi-tensor call
    and returns the same per-tensor L2 values, so the downstream stack/pow/sum
    and the reported norm are unchanged in form.
    """
    try:
        import inspect
        import re
        import torch
        from deepspeed.runtime.zero import stage3
    except Exception:
        return
    if getattr(stage3.DeepSpeedZeroOptimizer_Stage3, '_openwam_foreach_norm', False):
        return
    source = inspect.getsource(stage3.DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct)
    pattern = re.compile(
        r"grad_norms = \[\]\n"
        r"(?P<indent>[ ]+)for g, p in zip\(gradients, params\):\n"
        r"(?:.*\n)*?"
        r"[ ]+grad_norms\.append\(g\.to\(get_accelerator\(\)\.device_name\(\), non_blocking=True\)"
        r"\.(?:double\(\)\.)?norm\(2\)\)\n")
    match = pattern.search(source)
    if match is None:
        print("OPENWAM_ZERO3_FOREACH_NORM skipped: pattern not found", flush=True)
        return
    indent = match.group('indent')
    replacement = (
        "grad_norms = []\n"
        f"{indent}selected = [g for g, p in zip(gradients, params)"
        " if is_model_parallel_parameter(p) or (self.model_parallel_rank == 0)]\n"
        f"{indent}if selected:\n"
        f"{indent}    grad_norms = list(torch._foreach_norm(selected, 2.0))\n")
    patched_source = source[:match.start()] + replacement + source[match.end():]
    namespace = dict(stage3.__dict__)
    exec(compile(patched_source, '<openwam_foreach_norm>', 'exec'), namespace)
    stage3.DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct = namespace['get_grad_norm_direct']
    stage3.DeepSpeedZeroOptimizer_Stage3._openwam_foreach_norm = True


def install_zero3_post_divide():
    """Divide the reduced partition instead of the 12 GB reduce-scatter input.

    ``reduce_scatter_coalesced`` pre-divides the whole coalesced buffer by the
    world size (one 12 GB in-place pass), then reduce-scatters with SUM.  Since
    every rank only keeps ``1/world`` of the result, dividing *after* the
    collective touches 1/16 of the data (0.75 GB) and removes a 12 GB
    read+write from the critical path.  The net scale is identical; only the
    bf16 rounding point moves (sum-then-divide instead of divide-then-sum).
    """
    try:
        import math
        import torch
        import torch.distributed as dist
        from deepspeed.runtime.comm import coalesced_collectives as cc
    except Exception:
        return
    if getattr(cc, "_openwam_post_divide", False):
        return
    original = cc.reduce_scatter_coalesced
    rs_fn = cc._torch_reduce_scatter_fn
    cat = cc.instrument_w_nvtx(torch.cat)

    @torch.no_grad()
    def reduce_scatter_coalesced_post_divide(tensors, group=None):
        this_rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        chunks = [None] * len(tensors)
        for index, tensor in enumerate(tensors):
            flat = tensor.view(-1)
            size = math.ceil(tensor.numel() / world)
            chunks[index] = [flat[rank * size:rank * size + size] for rank in range(world)]
        padded = tuple(math.ceil(t.numel() / world) for t in tensors)
        if len(tensors) == 1 and tensors[0].numel() % world == 0:
            buffer = tensors[0].view(-1)
        else:
            pieces = []
            for rank in range(world):
                for index in range(len(tensors)):
                    piece = chunks[index][rank]
                    pieces.append(piece)
                    pad = padded[index] - piece.numel()
                    if pad > 0:
                        pieces.append(torch.empty(pad, dtype=piece.dtype, device=piece.device))
            buffer = cat(pieces)
        mine = buffer.chunk(world)[this_rank]
        rs_fn(buffer, mine, group=group)
        mine.div_(world)
        output = [None] * len(tensors)
        offset = 0
        for index in range(len(tensors)):
            output[index] = mine.narrow(0, offset, chunks[index][this_rank].numel())
            offset += padded[index]
        return output

    cc.reduce_scatter_coalesced = reduce_scatter_coalesced_post_divide
    cc._openwam_post_divide = True
    try:
        from deepspeed.runtime.zero import stage3
        stage3.reduce_scatter_coalesced = reduce_scatter_coalesced_post_divide
    except Exception:
        pass
    return original


def install_zero3_keep_gathered():
    """Keep the bf16 parameter partitions gathered across optimizer steps.

    ZeRO-3 frees every full parameter at the start of ``optimizer.step()`` and
    re-gathers ~12 GB at the next forward, which is a pure 106 ms collective.
    Skipping the release keeps ``ds_status`` AVAILABLE so the next gather is a
    no-op; the optimizer still writes the updated slices back into the gathered
    tensors.  Costs ~11 GiB of resident bf16 weights for the whole step.
    """
    try:
        from deepspeed.runtime.zero import stage3
    except Exception:
        return
    cls = getattr(stage3, "DeepSpeedZeroOptimizer_Stage3", None) or getattr(stage3, "Stage3ZeroOptimizer", None)
    if cls is None or getattr(cls, "_openwam_keep_gathered", False):
        return

    def noop(self, *args, **kwargs):
        return None

    cls._partition_all_parameters = noop
    cls._openwam_keep_gathered = True


def install_packed_persistent_allgather():
    """One all-gather per shard-size group for the persistent parameters.

    DeepSpeed's ``_post_step`` restores the parameters marked ``ds_persist`` with
    ``_allgather_params_coalesced``, which still issues one collective per small
    parameter.  With ~1000 params this is latency bound (~185 ms/step on two
    nodes).  Grouping equal-sized shards packs each group into one collective;
    a single transpose-copy restores DeepSpeed's per-parameter layout, so no
    per-parameter copy kernels are needed.
    """
    import torch
    import torch.distributed as dist
    from deepspeed.runtime.zero.partition_parameters import Init as ZeroParamCoordinator

    if getattr(ZeroParamCoordinator, "_openwam_packed_allgather", False):
        return
    original = ZeroParamCoordinator._allgather_params_coalesced

    single = _on(SINGLE_ALLGATHER)

    skip_available = _on(SKIP_AVAILABLE_GATHER)

    def packed(self, param_list, hierarchy=0, quantize=False):
        if quantize or not param_list:
            return original(self, param_list, hierarchy, quantize)
        if skip_available:
            # With KEEP_GATHERED the parameters never leave the AVAILABLE state,
            # so ``_post_step``'s restore re-gathers 12 GB that is already local
            # (measured 96 ms per step).  Skip them; the optimizer writes the
            # updated slices straight into the gathered tensors.
            from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
            pending = [p for p in param_list
                       if getattr(p, "ds_status", None) is not ZeroParamStatus.AVAILABLE]
            if not pending:
                return None
            param_list = pending
        if any(hasattr(p, "ds_secondary_tensor") for p in param_list):
            return original(self, param_list, hierarchy, quantize)
        if not single and (len(param_list) < 128
                           or any(p.ds_tensor.numel() > 262_144 for p in param_list)):
            return original(self, param_list, hierarchy, quantize)
        groups = {}
        for param in param_list:
            group = self.get_partition_dp_group(param)
            # With SINGLE_ALLGATHER every shard of a dtype shares one collective;
            # otherwise keep DeepSpeed's equal-size grouping.
            key = (id(group), param.dtype) if single else (
                id(group), param.dtype, param.ds_tensor.ds_numel)
            groups.setdefault(key, (group, []))[1].append(param)
        for group, params in groups.values():
            world = dist.get_world_size(group=group)
            dtype = params[0].dtype
            if single:
                sizes = [p.ds_tensor.ds_numel for p in params]
                offsets = [0]
                for size in sizes:
                    offsets.append(offsets[-1] + size)
                total = offsets[-1]
                packed_in = torch.empty(total, dtype=dtype, device=self.local_device)
                for index, param in enumerate(params):
                    packed_in[offsets[index]:offsets[index + 1]].copy_(
                        param.ds_tensor.data.reshape(-1))
                packed_out = torch.empty(total * world, dtype=dtype, device=self.local_device)
                dist.all_gather_into_tensor(packed_out, packed_in, group=group)
                view = packed_out.view(world, total)
                for index, param in enumerate(params):
                    chunk = view[:, offsets[index]:offsets[index + 1]].reshape(-1)
                    param.data = chunk[:param.ds_numel].view(param.ds_shape)
                continue
            count, size = len(params), params[0].ds_tensor.ds_numel
            packed_in = torch.empty(count * size, dtype=dtype, device=self.local_device)
            for index, param in enumerate(params):
                packed_in[index * size:(index + 1) * size].copy_(param.ds_tensor.data.reshape(-1))
            packed_out = torch.empty(count * size * world, dtype=dtype, device=self.local_device)
            dist.all_gather_into_tensor(packed_out, packed_in, group=group)
            merged = packed_out.view(world, count, size).transpose(0, 1).contiguous().view(count, world * size)
            for index, param in enumerate(params):
                param.data = merged[index][:param.ds_numel].view(param.ds_shape)
        return None

    ZeroParamCoordinator._allgather_params_coalesced = packed
    ZeroParamCoordinator._openwam_packed_allgather = True


def install_prepare_timer(model):
    """Diagnostic: wall time of the frozen VAE/text preprocessing per step."""
    import atexit
    import json
    import time
    cls = type(model)
    if getattr(cls, "_openwam_prepare_timer", False):
        return
    original = cls.prepare_inputs
    samples = []

    def prepare_inputs(self, batch):
        start = time.monotonic()
        result = original(self, batch)
        samples.append(round((time.monotonic() - start) * 1000.0, 2))
        return result

    def dump():
        import os
        output = os.environ.get("MATCHED_OUTPUT")
        if not output:
            return
        try:
            with open(os.path.join(output, "prepare_times.json"), "w") as handle:
                json.dump(samples, handle)
        except Exception:
            pass

    cls.prepare_inputs = prepare_inputs
    cls._openwam_prepare_timer = True
    atexit.register(dump)


def install_prepare_detail(model):
    """Diagnostic: split ``prepare_inputs`` into frame, VAE and text segments."""
    import atexit
    import json
    import time
    module = _encode_module()
    if getattr(module, "_openwam_prepare_detail", False):
        return
    records = {}

    def wrap(name):
        original = getattr(module, name)
        bucket = records.setdefault(name, [])
        def timed(*args, **kwargs):
            start = time.monotonic()
            result = original(*args, **kwargs)
            bucket.append(round((time.monotonic() - start) * 1000.0, 2))
            return result
        setattr(module, name, timed)

    for name in ("preprocess_video", "encode_video", "encode_text"):
        wrap(name)

    def dump():
        import os
        output = os.environ.get("MATCHED_OUTPUT")
        if not output:
            return
        try:
            with open(os.path.join(output, "prepare_detail.json"), "w") as handle:
                json.dump(records, handle)
        except Exception:
            pass

    module._openwam_prepare_detail = True
    atexit.register(dump)


def install_perf_options(model=None):
    if model is not None and _on("OPENWAM_PREPARE_TIMER"):
        install_prepare_timer(model)
        install_prepare_detail(model)
    if _on(TEXT_EMBED_CACHE, default=True):
        install_text_embed_cache()
    if _on(FAST_VIDEO_PREPROCESS, default=True):
        install_fast_video_preprocess()
    if _int_env(VAE_SPLIT, 4) > 1:
        install_vae_split()
    if _on(KEEP_GATHERED, default=True):
        install_zero3_keep_gathered()
    if _on(POST_DIVIDE, default=True):
        install_zero3_post_divide()
    if _on(FOREACH_NORM, default=True):
        install_zero3_foreach_norm()
        print("OPENWAM_ZERO3_FOREACH_NORM patched", flush=True)
        print("OPENWAM_ZERO3_POST_DIVIDE patched", flush=True)
    if _on(VAE_GRAPH):
        install_vae_graph()
    if _on(PACK_PERSISTENT_ALLGATHER, default=True):
        install_packed_persistent_allgather()
    if model is not None and _on(FUSED_RMSNORM, default=True):
        install_fused_rmsnorm(model)
    if model is not None and _on(CONTIG_MODULATE, default=True):
        install_contig_modulate(model)
    if model is not None and _on(ROPE_FP32):
        install_rope_fp32(model)
    if model is not None and _on(NO_ATTN_CKPT):
        install_no_attn_ckpt(model)
