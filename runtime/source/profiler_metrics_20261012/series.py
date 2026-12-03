"""NVML time-weighted summaries/bins, separate from step latency percentiles."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

from .contract import DeviceScope, MeasurementWindow, MetricResult, SeriesBin, bin_windows
from .intervals import IntervalUnionIndex


class WeightedIntervalIndex:
    """Non-overlapping sample exposure integral; gaps remain unobserved."""

    def __init__(self, segments):
        self.segments = sorted(segments)
        self.starts, self.ends, self.values = [], [], []
        self.covered = [0]
        self.area = [0.0]
        for start, end, value in self.segments:
            if end <= start or (self.ends and start < self.ends[-1]):
                raise ValueError("invalid/overlapping utilization exposures")
            self.starts.append(start)
            self.ends.append(end)
            self.values.append(value)
            self.covered.append(self.covered[-1] + end-start)
            self.area.append(self.area[-1] + value*(end-start))

    def _before(self, stamp):
        i = bisect_right(self.starts, stamp) - 1
        if i < 0:
            return 0, 0.0
        duration = min(stamp, self.ends[i]) - self.starts[i]
        return self.covered[i] + duration, self.area[i] + duration*self.values[i]

    def within(self, start, end):
        a, b = self._before(start), self._before(end)
        return b[0]-a[0], b[1]-a[1]


def weighted_percentile(value_weights, q):
    if not 0 <= q <= 1:
        raise ValueError("percentile outside [0, 1]")
    pairs = sorted((value, weight) for value, weight in value_weights if weight > 0)
    if not pairs:
        return None
    threshold = q * sum(weight for _, weight in pairs)
    running = 0
    for value, weight in pairs:
        running += weight
        if running >= threshold:
            return value
    return pairs[-1][0]


def exclusivity_reason(records, scope, window, max_gap_ns):
    """Require continuous, bounded-age ownership evidence, not one initial check."""
    if records is None:
        return "GPU_exclusivity_unverified"
    checks = sorted((r for r in records if r["gpu_uuid"] == scope.gpu_uuid),
                    key=lambda r: r["monotonic_ns"])
    evidence_ranges = []
    for i, record in enumerate(checks):
        start = max(record["monotonic_ns"], window.start_ns)
        next_stamp = checks[i+1]["monotonic_ns"] if i+1 < len(checks) else window.end_ns
        end = min(next_stamp, record["monotonic_ns"]+max_gap_ns, window.end_ns)
        if end <= start:
            continue
        if not record["verified"]:
            return record.get("reason") or "GPU_exclusivity_unverified"
        evidence_ranges.append((start, end))
    covered = IntervalUnionIndex(evidence_ranges).duration_within(window.start_ns, window.end_ns)
    return None if covered == window.duration_ns else "GPU_exclusivity_evidence_gap"


@dataclass(frozen=True)
class GpuUtilSeries:
    scope: DeviceScope
    window: MeasurementWindow
    bins: list[SeriesBin]
    mean: MetricResult
    sampling_p50_pct: float | None
    sampling_p95_pct: float | None
    exposures: list[tuple[int, int, float]]
    evidence: dict = field(default_factory=dict)
    provenance: str = "measured"


def gpu_util_series(samples, scope: DeviceScope, window: MeasurementWindow, *,
                    device_identity_verified, clock_mappings=None, exclusivity_records=None,
                    require_exclusive=True, width_ns=1_000_000_000,
                    max_gap_ns=2_000_000_000, boundary_guard_ns=0,
                    provenance="measured") -> GpuUtilSeries:
    if window.clock_domain != scope.monotonic_domain:
        raise ValueError("NVML window must use its own node monotonic domain")
    if max_gap_ns <= 0 or boundary_guard_ns < 0:
        raise ValueError("invalid sampling quality contract")
    if provenance not in {"measured", "synthetic"}:
        raise ValueError("provenance must be measured or synthetic")
    if not device_identity_verified:
        return _unavailable(scope, window, width_ns, "physical_GPU_identity_unverified", provenance)
    maps = clock_mappings or {}
    points, mapping_evidence, sources = {}, {}, set()
    outside_calibration = 0
    for sample in samples:
        if sample.gpu_uuid != scope.gpu_uuid:
            continue
        if sample.node_id != scope.node_id:
            raise ValueError("GPU UUID reused across node scopes")
        if sample.clock_domain == window.clock_domain:
            stamp = sample.timestamp_ns
        else:
            mapping = maps.get(sample.clock_domain)
            if mapping is None:
                return _unavailable(scope, window, width_ns, "NVML_clock_mapping_missing", provenance)
            if mapping.node_id != scope.node_id or mapping.target_domain != window.clock_domain:
                raise ValueError("cross-node clock mapping is forbidden")
            if not mapping.first.source_ns <= sample.timestamp_ns <= mapping.last.source_ns:
                outside_calibration += 1
                continue
            stamp = mapping.convert(sample.timestamp_ns)
            mapping_evidence[sample.clock_domain] = mapping.evidence()
        if stamp in points and points[stamp] != sample.value_pct:
            raise ValueError("conflicting GPU samples at one calibrated timestamp")
        points[stamp] = sample.value_pct
        sources.add(sample.source)
    if len(sources) > 1:
        return _unavailable(scope, window, width_ns, "mixed_native_and_poll_sources", provenance)
    ordered = sorted(points.items())
    exposures, dropped_gaps = [], 0
    for (before, _), (stamp, value) in zip(ordered, ordered[1:]):
        if stamp-before > max_gap_ns:
            dropped_gaps += 1
            continue
        # NVML is a backwards-looking DRIVER average, not a millisecond kernel
        # trace. Use actual observations; no automatic warmup guard or
        # minimum-coverage gate for short measurement windows.
        # Never use a post-measurement sample to fill the last interval.
        if stamp > window.end_ns:
            continue
        start = max(before, window.start_ns+boundary_guard_ns)
        end = min(stamp, window.end_ns)
        if end > start:
            exposures.append((start, end, value))
    index = WeightedIntervalIndex(exposures)
    total_covered, total_area = index.within(window.start_ns, window.end_ns)
    coverage = total_covered/window.duration_ns
    ownership_reason = (exclusivity_reason(exclusivity_records, scope, window, max_gap_ns)
                        if require_exclusive else None)
    reason = ownership_reason
    if not reason and not total_covered:
        reason = "no_NVML_observation"
    bins = []
    for start, end in bin_windows(window, width_ns):
        covered, area = index.within(start, end)
        bins.append(SeriesBin(start, end, None if not covered or reason else area/covered,
                              covered, reason or ("no_NVML_observation" if not covered
                                                 else "partial_sampling_coverage" if covered < end-start
                                                 else None)))
    evidence = {"gpu_uuid": scope.gpu_uuid, "node_id": scope.node_id,
        "coverage_ns": total_covered, "window_ns": window.duration_ns,
        "coverage_fraction": coverage, "max_gap_ns": max_gap_ns,
        "dropped_gap_count": dropped_gaps, "outside_calibration_samples": outside_calibration,
        "boundary_guard_ns": boundary_guard_ns,
        "clock_mappings": mapping_evidence, "sources": sorted(sources),
        "exclusivity_required": require_exclusive,
        'gpu_util_scope':'exclusive_device' if require_exclusive else 'device_wide',
        'ownership_diagnostic_reason':exclusivity_reason(exclusivity_records,scope,window,max_gap_ns),
        'ownership_note':('整卡 NVML GPU-Util；不代表本任务的进程级占比，未宣称独占已验证' if not require_exclusive else
                          '整卡 NVML GPU-Util；启用独占进程归属校验'),
        "exclusivity_verified": not ownership_reason if require_exclusive else False,
        "physical_GPU_identity_verified": device_identity_verified,
        "weight_definition": "adjacent-sample elapsed exposure; driver reporting windows are not reconstructed",
        "boundary_note": "observed sample-time mean; coverage reported, not gated; no post-window fill; NVML rolling-window alignment is approximate",
        "contains_NCCL_kernel_activity": True, "sampling_quantiles_are_not_step_quantiles": True}
    pairs = [(v, b-a) for a, b, v in exposures]
    return GpuUtilSeries(scope, window, bins,
        MetricResult(None if reason else total_area/total_covered, "%", reason, evidence),
        None if reason else weighted_percentile(pairs, .5),
        None if reason else weighted_percentile(pairs, .95), exposures, evidence, provenance)


def _unavailable(scope, window, width_ns, reason, provenance):
    bins = [SeriesBin(a, b, None, 0, reason) for a, b in bin_windows(window, width_ns)]
    return GpuUtilSeries(scope, window, bins, MetricResult(None, "%", reason), None, None, [],
                         {"reason": reason, "coverage_fraction": 0}, provenance)


def fleet_gpu_util(series_list, *, expected_physical_gpus):
    """Pool device-time observations, not node percentiles or rank0 values."""
    values = list(series_list)
    keys = [(s.scope.node_id, s.scope.gpu_uuid) for s in values]
    if (len(keys) != expected_physical_gpus or len(set(keys)) != len(keys)
        or len({s.scope.gpu_uuid for s in values}) != len(values)):
        return MetricResult(None, "%", "physical_GPU_coverage_incomplete")
    if any(not s.mean.available for s in values):
        return MetricResult(None, "%", "one_or_more_GPU_metrics_unavailable")
    modes={s.evidence.get('gpu_util_scope','exclusive_device') for s in values}
    if len(modes)!=1:return MetricResult(None,'%','GPU_utilization_scopes_disagree')
    pairs = [(value, b-a) for s in values for a, b, value in s.exposures]
    total_ns = sum(weight for _, weight in pairs)
    if not total_ns:
        return MetricResult(None, "%", "no_valid_GPU_time")
    return MetricResult(sum(value*weight for value, weight in pairs)/total_ns, "%", evidence={
        "scope": "all_assigned_physical_GPU_time", "physical_GPU_count": len(values),
        'gpu_util_scope':modes.pop(),
        'ownership_note':values[0].evidence.get('ownership_note',''),
        "GPU_time_coverage_ns": total_ns, "sampling_p50_pct": weighted_percentile(pairs,.5),
        "sampling_p95_pct": weighted_percentile(pairs,.95),
        "definition": "GPU-time weighted mean; quantiles pool samples, never average node quantiles"})
