"""Union/prefix integrals: O(N log N + B log N), not O(N * B)."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .contract import (MeasurementWindow, MetricResult, SeriesBin, bin_windows,
                       integer_ns, nonnegative_integer)


class IntervalUnionIndex:
    def __init__(self, intervals):
        checked = []
        for start, end in intervals:
            integer_ns(start, "interval start")
            integer_ns(end, "interval end")
            if end < start:
                raise ValueError("reversed interval")
            if end > start:
                checked.append((start, end))
        union = []
        for start, end in sorted(checked):
            if union and start <= union[-1][1]:
                union[-1] = (union[-1][0], max(end, union[-1][1]))
            else:
                union.append((start, end))
        self.starts = [a for a, _ in union]
        self.ends = [b for _, b in union]
        self.prefix_ns = [0]
        for start, end in union:
            self.prefix_ns.append(self.prefix_ns[-1] + end - start)

    def _before(self, timestamp):
        i = bisect_right(self.starts, timestamp) - 1
        if i < 0:
            return 0
        return self.prefix_ns[i] + min(timestamp, self.ends[i]) - self.starts[i]

    def duration_within(self, start, end):
        if end < start:
            raise ValueError("reversed query")
        return self._before(end) - self._before(start)


@dataclass(frozen=True)
class KernelEvent:
    gpu_uuid: str
    start_ns: int
    end_ns: int
    clock_domain: str
    kind: str = "kernel"
    is_nccl: bool = False
    name: str = ""

    def __post_init__(self):
        integer_ns(self.start_ns, "kernel start")
        integer_ns(self.end_ns, "kernel end")
        if not self.gpu_uuid or not self.clock_domain or self.end_ns < self.start_ns:
            raise ValueError("kernel device, clock, and non-reversed interval are required")


def compute_index(events, gpu_uuid, clock_domain):
    """Actual compute: includes optimizer/EMA/recompute, excludes NCCL/copies."""
    selected = []
    for event in events:
        if event.gpu_uuid != gpu_uuid:
            continue
        if event.clock_domain != clock_domain:
            raise ValueError("kernel and window clocks are not calibrated to the same domain")
        if event.kind == "kernel" and not event.is_nccl and "nccl" not in event.name.lower():
            selected.append((event.start_ns, event.end_ns))
    return IntervalUnionIndex(selected)


def cuda_compute_activity(events, window: MeasurementWindow, gpu_uuid: str,
                          *, trace_complete: bool) -> MetricResult:
    if not trace_complete:
        return MetricResult(None, "%", "trace_missing_or_incomplete", {"gpu_uuid": gpu_uuid})
    index = compute_index(events, gpu_uuid, window.clock_domain)
    active = index.duration_within(window.start_ns, window.end_ns)
    return MetricResult(100 * active / window.duration_ns, "%", evidence={
        "gpu_uuid": gpu_uuid, "clock_domain": window.clock_domain,
        "start_ns": window.start_ns, "end_ns": window.end_ns,
        "active_union_ns": active, "window_ns": window.duration_ns,
        "definition": "actual_non_nccl_kernel_union_including_optimizer_ema_recompute",
        "trace_complete": True})


def fleet_cuda_compute_activity(device_results, *, expected_physical_gpus):
    """Overall actual-compute rate, pooled over each device's LOCAL window.

    Input items are (DeviceScope, MeasurementWindow, cuda_compute_activity result).
    No node clock origins are subtracted or percentile means averaged.
    """
    nonnegative_integer(expected_physical_gpus, "physical GPU count", positive=True)
    items = list(device_results)
    keys = [(scope.node_id, scope.gpu_uuid) for scope, _, _ in items]
    if (len(keys) != expected_physical_gpus or len(set(keys)) != len(keys)
        or len({scope.gpu_uuid for scope, _, _ in items}) != len(items)):
        return MetricResult(None, "%", "physical_GPU_coverage_incomplete")
    contracts = {(window.warmup_steps, window.measured_steps, window.boundary_kind)
                 for _, window, _ in items}
    if len(contracts) != 1:
        raise ValueError("physical GPUs use different measurement window contracts")
    total_active, total_elapsed = 0, 0
    devices = []
    for scope, window, result in items:
        if not window.clock_domain.startswith(scope.node_id+":"):
            raise ValueError("CUDA device window clock belongs to another node")
        if not result.available:
            return MetricResult(None, "%", "one_or_more_GPU_traces_unavailable")
        evidence = result.evidence
        if (evidence.get("gpu_uuid") != scope.gpu_uuid or
            evidence.get("clock_domain") != window.clock_domain or
            evidence.get("start_ns") != window.start_ns or
            evidence.get("end_ns") != window.end_ns or
            evidence.get("window_ns") != window.duration_ns or
            evidence.get("trace_complete") is not True):
            raise ValueError("CUDA result scope/window evidence does not match")
        active = evidence["active_union_ns"]
        integer_ns(active, "CUDA active union")
        if not 0 <= active <= window.duration_ns:
            raise ValueError("CUDA active union exceeds measurement window")
        total_active += active
        total_elapsed += window.duration_ns
        devices.append({"node_id": scope.node_id, "gpu_uuid": scope.gpu_uuid,
                        "active_union_ns": active, "window_ns": window.duration_ns})
    return MetricResult(100*total_active/total_elapsed, "%", evidence={
        "scope": "all_assigned_physical_GPU_time", "physical_GPU_count": len(items),
        "active_union_GPU_ns": total_active, "window_GPU_ns": total_elapsed,
        "devices": devices, "definition": "sum_local_compute_unions_over_sum_local_wall_windows",
        "no_cross_node_clock_subtraction": True})


def cuda_audit_bins(events, window, gpu_uuid, *, trace_complete, width_ns=1_000_000_000):
    """Internal audit/future extension; first-version plot is GPU-Util only."""
    index = compute_index(events, gpu_uuid, window.clock_domain) if trace_complete else None
    return [SeriesBin(a, b, None if index is None else 100 * index.duration_within(a, b) / (b-a),
                      0 if index is None else b-a,
                      "trace_missing_or_incomplete" if index is None else None)
            for a, b in bin_windows(window, width_ns)]
