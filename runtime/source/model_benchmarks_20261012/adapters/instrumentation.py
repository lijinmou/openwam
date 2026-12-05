"""Same NVTX and end-of-window worker buffer as UNSUPPORTED_LEGACY; generic native batches."""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import copy
from contextlib import contextmanager
from dataclasses import dataclass
import os
import random
import time
from .legacy import profile_io
from .replay import ReplayBatchSampler


class Phase:
    def __init__(self, events, rank, step, phase, enabled=True, *, record=True):
        self.events, self.rank, self.step, self.phase, self.enabled = events, rank, step, phase, enabled
        self.record = record

    def __enter__(self):
        self.detail = {}
        if not self.record:
            return self
        if self.enabled:
            import torch
            torch.cuda.nvtx.range_push(f"qprof|r{self.rank}|s{self.step}|{self.phase}")
        self.start, self.cpu = time.perf_counter_ns(), time.thread_time_ns()
        self.detail = {}
        return self

    def __exit__(self, *_):
        if not self.record:
            return
        end, cpu = time.perf_counter_ns(), time.thread_time_ns()
        if self.enabled:
            import torch
            torch.cuda.nvtx.range_pop()
        self.events.append({"rank": self.rank, "step": self.step, "phase": self.phase,
                "start_ns": self.start, "end_ns": end, "thread_cpu_ns": max(0, cpu - self.cpu), **self.detail})


class WorkerPhase:
    def __init__(self, buffer, rank, phase, ids, enabled):
        self.buffer, self.rank, self.phase, self.ids, self.enabled = buffer, rank, phase, ids, enabled

    def __enter__(self):
        gate = getattr(self.buffer, 'capture_gate', None)
        self.active = self.enabled and (gate is None or gate.value)
        if not self.active:
            return self
        import torch
        worker = torch.utils.data.get_worker_info()
        self.worker = worker.id if worker else -1
        self.minimal = os.environ.get('NEW_MODEL_COLLECTOR') == 'minimal'
        if self.enabled and not self.minimal:
            torch.cuda.nvtx.range_push(f"qprof|r{self.rank}|w{self.worker}|sample{self.ids[0]}|{self.phase}")
        self.start, self.cpu = time.perf_counter_ns(), time.thread_time_ns()

    def __exit__(self, *_):
        if not self.active:
            return
        end, cpu = time.perf_counter_ns(), time.thread_time_ns()
        if self.enabled and not self.minimal:
            import torch
            torch.cuda.nvtx.range_pop()
        if self.enabled:
            self.buffer.append({"rank": self.rank, "worker": self.worker, "phase": self.phase,
                "sample_id": self.ids[0], "sample_ids": self.ids, "start_ns": self.start,
                "end_ns": end, "thread_cpu_ns": max(0, cpu - self.cpu)})


@contextmanager
def sample_rng(seed):
    import numpy as np
    import torch
    py, numpy, cpu = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % (1 << 32))
        torch.manual_seed(seed)
        yield
    finally:
        random.setstate(py)
        np.random.set_state(numpy)
        torch.random.set_rng_state(cpu)


def move_to_device(value, device):
    import torch
    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, Mapping):
        moved = {k: move_to_device(v, device) for k, v in value.items()}
        if type(value) is dict:
            return moved
        # Preserve HF container methods/metadata and the original CPU batch.
        # Calling BatchFeature.to() here would mutate the source in place.
        if isinstance(value, MutableMapping):
            result = copy(value)
            result.update(moved)
            return result
        try:
            return type(value)(moved)
        except TypeError:
            return moved
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    return value


@dataclass
class Packet:
    data: object
    sample_ids: list
    source_evidence: list

    def pin_memory(self):
        from torch.utils.data._utils.pin_memory import pin_memory
        self.data = pin_memory(self.data)
        return self


class WorkerFrame:
    """uint8 frame decoded in the dataloader worker.

    Mimics the PIL attributes the harness hashes (``mode``/``size``/``tobytes``)
    so the warmup digest is byte-identical, while ``.array`` lets the video
    preprocessor stack the whole clip in one transfer.
    """

    __slots__ = ("array", "mode", "size")

    def __init__(self, array):
        self.array = array
        self.mode = "RGB"
        self.size = (int(array.shape[1]), int(array.shape[0]))

    def tobytes(self):
        return self.array.tobytes()

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        return self.array if dtype is None else np.asarray(self.array, dtype=dtype)


def worker_frames_enabled():
    import os
    return os.environ.get("OPENWAM_WORKER_FRAMES", "1") == "1"


def capture_video_frames(sample):
    """Replace a sample's PIL clip with worker-side uint8 frame references."""
    import numpy as np
    video = sample.get("video")
    if not isinstance(video, (list, tuple)) or not video:
        return sample
    first = video[0]
    if isinstance(first, WorkerFrame) or hasattr(first, "detach"):
        return sample
    if not hasattr(first, "size") or not hasattr(first, "tobytes"):
        return sample
    sample["video"] = [frame if isinstance(frame, WorkerFrame) else WorkerFrame(np.asarray(frame))
                       for frame in video]
    return sample


class ProfiledDataset:
    def __init__(self, base, buffer, rank, enabled):
        self.base, self.buffer, self.rank, self.enabled = base, buffer, rank, enabled

    def __len__(self):
        return len(self.base)

    def __getitem__(self, item):
        return self.__getitems__([item])[0]

    def __getitems__(self, indices):
        ids = [int(item[0]) for item in indices]
        with WorkerPhase(self.buffer, self.rank, "worker_fetch", ids, self.enabled):
            result = []
            for index, seed, sample_id in indices:
                with sample_rng(seed):
                    # Native VPP2 _get bypasses its random-on-error fallback.
                    getter = getattr(self.base, "_get", None) or self.base.__getitem__
                    sample = getter(index)
                if sample is None:
                    raise ValueError("Native loader returned None; never shrink a replay batch")
                if worker_frames_enabled():
                    sample = capture_video_frames(sample)
                result.append((sample_id, sample))
            return result


def source_evidence(samples):
    evidence = []
    for sample in samples:
        item = {}
        for key in ("episode_path", "episode_index", "start_frame", "end_frame", "task_name",
                    "trajectory_idx", "step_idx", "_benchmark_source"):
            if key in sample:
                value = sample[key]
                if hasattr(value, "item"):
                    value = value.item()
                if isinstance(value, (str, int, float, list, dict)):
                    item[key] = value
        evidence.append(item)
    return evidence


class ProfiledCollator:
    def __init__(self, native_collator, buffer, rank, enabled):
        self.base, self.buffer, self.rank, self.enabled = native_collator, buffer, rank, enabled

    def __call__(self, items):
        identifiers, samples = zip(*items)
        ids = list(identifiers)
        # Worker sample labels retain numeric dataset indices for old trace
        # grammar; JSON evidence carries the complete episode/frame identities.
        numeric = list(range(len(samples)))
        with WorkerPhase(self.buffer, self.rank, "worker_collate", numeric, self.enabled):
            data = self.base(list(samples))
            return Packet(data, ids, source_evidence(samples))


def make_loader(base, native_collator, records, spec, output, rank, profile, *, defer_capture=False):
    import torch
    io = profile_io()
    buffer = io.configure_profile_io(output, rank, spec.workers, profile,
        sample_ids_per_event=max((len(record['samples']) for record in records), default=1))
    if defer_capture:
        import ctypes
        import multiprocessing
        buffer.capture_gate = multiprocessing.RawValue(ctypes.c_bool, False)
    loader = torch.utils.data.DataLoader(
        ProfiledDataset(base, buffer, rank, profile), batch_sampler=ReplayBatchSampler(records),
        collate_fn=ProfiledCollator(native_collator, buffer, rank, profile), num_workers=spec.workers,
        pin_memory=True, persistent_workers=True, prefetch_factor=2,
        # CUDA/Nsight are already initialized; do not fork their live threads.
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(spec.seed + rank))
    io.register_loader(output, rank, loader)
    return loader

