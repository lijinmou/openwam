"""CPU-only parser instrumentation and lossless numerical interval helpers.

Nothing here changes the GPU/CPU scheduling barrier or model execution.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time


def union_duration(intervals):
    """Duration of an ALREADY sorted, disjoint interval union; do not re-sort."""
    return sum(end - start for start, end in intervals)


def captured_start_boundary(trace, rank, warmup, metadata):
    """Explicit drained-warmup capture boundary, never invent a warmup kernel.

    Old captures still require the previous optimizer completion. New captures
    deliberately contain no warmup CUDA activity and begin at the first real
    measured CPU-step NVTX range, after the runner's CUDA drain/barrier. With
    zero warmup, that same drain/barrier precedes the real step-0 range.
    """
    if not metadata.get('capture_after_warmup'):
        return None
    if (metadata.get('profile') is not True or warmup < 0
            or metadata.get('first_measured_boundary') != 'first_cpu_step_after_synchronized_warmup'):
        raise ValueError('Unproven post-warmup capture boundary')
    ranges = [e for group in trace['nvtx_by_thread'].values() for e in group
              if e.get('rank') == rank and e.get('step') == warmup and e.get('phase') == 'cpu_step']
    if len(ranges) != 1 or ranges[0]['end'] <= ranges[0]['start']:
        raise ValueError('Missing/ambiguous first measured NVTX boundary')
    return ranges[0]['start']


def union_difference_duration(left, right):
    """|left minus right| for normalized unions, O(len(left)+len(right))."""
    if not left:
        return 0
    total = union_duration(left)
    if not right:
        return total
    i = j = overlap = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        overlap += max(0, min(b, d) - max(a, c))
        if b < d:
            i += 1
        else:
            j += 1
    return total - overlap


def available_memory_bytes():
    """Linux host availability capped by container/cgroup remaining allowance."""
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(mem['MemAvailable'].split()[0]) * 1024
    for limit, used in (
        ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
        ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
    ):
        try:
            ceiling = Path(limit).read_text().strip()
            if ceiling != 'max':
                available = min(available, max(0, int(ceiling) - int(Path(used).read_text())))
        except FileNotFoundError:
            pass
    return available


@contextmanager
def acyclic_interval_work():
    """Avoid repeatedly GC-scanning a huge live trace during acyclic list work.

    Scoped to CPU interval accounting only. Reference counting remains active;
    restore the caller's GC state even on errors. Never wraps model execution.
    """
    enabled = gc.isenabled()
    if enabled:
        gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class PhaseRecorder:
    def __init__(self, output):
        self.path = Path(output) / "parser_performance.json"
        self.started = time.monotonic()
        self.data = {"schema": "parser-performance-v1", "pid": os.getpid(),
                     "phases": [], "state": "RUNNING", "counts": {}}

    def save(self):
        self.data["elapsed_seconds"] = time.monotonic() - self.started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        factor = 1 if sys.platform == "darwin" else 1024
        self.data["parent_peak_rss_bytes"] = peak * factor
        self.data["max_child_peak_rss_bytes"] = child_peak * factor
        self.data["memory_note"] = "Per-process high-water marks, NOT summed fleet memory"
        temporary = self.path.with_suffix(f".tmp.{os.getpid()}")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2))
        temporary.replace(self.path)

    @contextmanager
    def phase(self, name):
        entry = {"name": name, "state": "RUNNING"}
        self.data["phases"].append(entry)
        wall, cpu = time.monotonic(), time.process_time()
        child_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.save()
        print(f"[parser] {name}: started", flush=True)
        try:
            yield
        except BaseException as exc:
            entry.update(state="FAILED", error_type=type(exc).__name__, error=str(exc))
            self.data["state"] = "FAILED"
            raise
        else:
            entry["state"] = "COMPLETE"
        finally:
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            entry.update(wall_seconds=time.monotonic() - wall,
                         parent_cpu_seconds=time.process_time() - cpu,
                         child_cpu_seconds=after.ru_utime + after.ru_stime
                         - child_cpu.ru_utime - child_cpu.ru_stime)
            self.save()
            print(f"[parser] {name}: {entry['state']} {entry['wall_seconds']:.3f}s", flush=True)

    def complete(self):
        self.data["state"] = "COMPLETE"
        self.save()

    def call(self, name, function, *args, **kwargs):
        with self.phase(name):
            return function(*args, **kwargs)


class RectDeduplicator:
    """Deduplicate identical opaque SVG projections within a lane/color layer.

    Input coordinates must be the actual formatted SVG strings. Reset a lane
    when its paint changes: blue/red/blue cannot be collapsed across red.
    Titles are intentionally not part of geometry; the first tooltip survives.
    Full temporal evidence remains in raw trace, not the pixel-resolution SVG.
    """
    def __init__(self):
        self.layers = {}
        self.seen = self.emitted = self.duplicates = 0

    def keep(self, lane, color, geometry):
        self.seen += 1
        layer = self.layers.get(lane)
        if layer is None or layer[0] != color:
            layer = (color, set())
            self.layers[lane] = layer
        if geometry in layer[1]:
            self.duplicates += 1
            return False
        layer[1].add(geometry)
        self.emitted += 1
        return True

    def report(self):
        return {"candidates": self.seen, "emitted": self.emitted,
                "identical_projection_duplicates": self.duplicates,
                "numerical_metrics_changed": False, "color_layer_order_preserved": True,
                "tooltip_policy": "first tooltip for identical opaque projection retained"}
