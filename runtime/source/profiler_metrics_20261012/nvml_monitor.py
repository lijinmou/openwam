"""One node sampler, no CUDA synchronization, no I/O until explicitly finished.

Run NodeMonitor.run in ONE process per node. The host integration supplies only
the assigned physical UUIDs and host PID allowlists; it owns the stop event.
No model processes or cluster tasks are created here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

from .clock import capture_wall_anchor
from .contract import DeviceScope, finite_number, integer_ns, nonnegative_integer


class NativeSamplesUnsupported(Exception):
    pass


@dataclass(frozen=True)
class HostPidMapping:
    host_pid: int
    container_pid: int
    nspid_chain: tuple[int, ...]
    host_proc_view_verified: bool

    def __post_init__(self):
        nonnegative_integer(self.host_pid, "host PID", positive=True)
        nonnegative_integer(self.container_pid, "container PID", positive=True)
        if not isinstance(self.nspid_chain, tuple):
            raise ValueError("NSpid evidence must be an immutable ordered tuple")
        for pid in self.nspid_chain:
            nonnegative_integer(pid, "NSpid PID", positive=True)
        if not isinstance(self.host_proc_view_verified, bool):
            raise ValueError("host /proc view attestation must be explicit boolean")

    @property
    def verified(self):
        # /proc in a container may show only the container-relative chain.
        # The FIRST PID is a host PID only in an attested host /proc view.
        return (self.host_proc_view_verified and bool(self.nspid_chain)
                and self.nspid_chain[0] == self.host_pid
                and self.nspid_chain[-1] == self.container_pid
                and self.host_pid > 0 and self.container_pid > 0)


@dataclass(frozen=True)
class UtilSample:
    node_id: str
    gpu_uuid: str
    timestamp_ns: int
    clock_domain: str
    value_pct: float
    source: str
    query_monotonic_ns: int

    def __post_init__(self):
        integer_ns(self.timestamp_ns, "sample timestamp")
        integer_ns(self.query_monotonic_ns, "query timestamp")
        if not self.node_id or not self.gpu_uuid or not self.clock_domain:
            raise ValueError("sample device and clock domain are required")
        if not 0 <= finite_number(self.value_pct, "GPU-Util") <= 100:
            raise ValueError("GPU-Util outside [0, 100]")
        if self.source not in {"nvml_native", "nvml_poll"}:
            raise ValueError("unknown GPU-Util source")


class PynvmlBackend:
    """Optional dependency imported only for actual GPU monitoring, not tests."""

    def __init__(self):
        import pynvml
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handles = {}

    def handle(self, gpu_uuid):
        if gpu_uuid not in self.handles:
            self.handles[gpu_uuid] = self.nvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        return self.handles[gpu_uuid]

    def device_info(self, gpu_uuid):
        n, h = self.nvml, self.handle(gpu_uuid)
        def text(x):
            return x.decode() if isinstance(x, bytes) else str(x)
        pci = n.nvmlDeviceGetPciInfo(h)
        return {"gpu_uuid": text(n.nvmlDeviceGetUUID(h)),
                "physical_index": n.nvmlDeviceGetIndex(h), "pci_bus_id": text(pci.busId)}

    def native_samples(self, gpu_uuid, after_us):
        n = self.nvml
        try:
            value_type, samples = n.nvmlDeviceGetSamples(
                self.handle(gpu_uuid), n.NVML_GPU_UTILIZATION_SAMPLES, after_us)
        except (n.NVMLError_NotSupported, n.NVMLError_FunctionNotFound) as exc:
            raise NativeSamplesUnsupported(type(exc).__name__) from exc
        except n.NVMLError_NotFound:
            return []
        if value_type != n.NVML_VALUE_TYPE_UNSIGNED_INT:
            raise ValueError("unexpected native NVML sample value type")
        return [(int(s.timeStamp), int(s.sampleValue.uiVal)) for s in samples]

    def poll_utilization(self, gpu_uuid):
        return self.nvml.nvmlDeviceGetUtilizationRates(self.handle(gpu_uuid)).gpu

    def running_pids(self, gpu_uuid):
        # GPU-Util is device-wide, so check graphics AND compute ownership.
        n, h = self.nvml, self.handle(gpu_uuid)
        result = set()
        for function in (n.nvmlDeviceGetComputeRunningProcesses,
                         n.nvmlDeviceGetGraphicsRunningProcesses):
            result.update(int(p.pid) for p in function(h))
        return result

    def close(self):
        self.nvml.nvmlShutdown()


class NodeMonitor:
    def __init__(self, scopes, backend, *, allowed_host_pids=None, host_pid_mappings=None,
                 poll_seconds=0.2, pid_check_seconds=1.0, monotonic_ns=None,
                 wall_anchor=None, utilization_scope='exclusive_device'):
        self.scopes = list(scopes)
        if not self.scopes or len({s.node_id for s in self.scopes}) != 1:
            raise ValueError("one monitor must own exactly one node")
        if len({s.gpu_uuid for s in self.scopes}) != len(self.scopes):
            raise ValueError("duplicate physical GPU UUID")
        finite_number(poll_seconds, "poll interval", positive=True)
        finite_number(pid_check_seconds, "PID check interval", positive=True)
        self.backend = backend
        if utilization_scope not in {'exclusive_device','device_wide'}:
            raise ValueError('invalid_GPU_utilization_scope')
        self.utilization_scope=utilization_scope
        self.poll_seconds = poll_seconds
        self.pid_check_ns = round(pid_check_seconds * 1_000_000_000)
        self.monotonic_ns = monotonic_ns or time.perf_counter_ns
        self.wall_anchor = wall_anchor or capture_wall_anchor
        self.allowed_host_pids = {k: set(v) for k, v in (allowed_host_pids or {}).items()}
        self.host_pid_mappings = {k: list(v) for k, v in (host_pid_mappings or {}).items()}
        self.sources = {s.gpu_uuid: "nvml_native" for s in self.scopes}
        self.last_native_us = {s.gpu_uuid: 0 for s in self.scopes}
        self._native_seen = {s.gpu_uuid: {} for s in self.scopes}
        self.samples = []
        self.errors = []
        self.exclusivity = []
        self.clock_anchors = []
        self.device_evidence = {}
        self.final_device_evidence = {}
        self.device_identity_verified = {s.gpu_uuid: False for s in self.scopes}
        self._last_pid_check = None
        self._finished = False
        for scope in self.scopes:
            info = backend.device_info(scope.gpu_uuid)
            if info["gpu_uuid"] != scope.gpu_uuid or info["physical_index"] != scope.physical_index:
                raise ValueError("GPU UUID/index identity mismatch")
            if scope.pci_bus_id and info.get("pci_bus_id") != scope.pci_bus_id:
                raise ValueError("GPU PCI identity mismatch")
            self.device_evidence[scope.gpu_uuid] = dict(info)
        self.clock_anchors.append(asdict(self.wall_anchor()))

    def _error(self, scope, now, operation, exc):
        self.errors.append({"gpu_uuid": scope.gpu_uuid, "monotonic_ns": now,
                            "operation": operation, "error_type": type(exc).__name__})

    def collect_once(self):
        if self._finished:
            raise RuntimeError("monitor already finished")
        now = self.monotonic_ns()
        for scope in self.scopes:
            uuid = scope.gpu_uuid
            try:
                if self.sources[uuid] == "nvml_native":
                    try:
                        values = self.backend.native_samples(uuid, self.last_native_us[uuid])
                    except NativeSamplesUnsupported:
                        self.sources[uuid] = "nvml_poll"
                        values = None
                    if values is not None:
                        # De-duplicate by UUID/timestamp, NEVER by percentage.
                        unique = {}
                        for stamp, value in values:
                            if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp <= 0:
                                raise ValueError("invalid native CPU timestamp")
                            if stamp in unique and unique[stamp] != value:
                                raise ValueError("conflicting duplicate native timestamp")
                            unique[stamp] = value
                        for stamp, value in sorted(unique.items()):
                            seen = self._native_seen[uuid]
                            if stamp in seen and seen[stamp] != value:
                                raise ValueError("native timestamp changed value between queries")
                            if stamp <= self.last_native_us[uuid]:
                                continue
                            self.samples.append(UtilSample(scope.node_id, uuid, stamp * 1000,
                                f"{scope.node_id}:nvml_cpu_ns", value, "nvml_native", now))
                            self.last_native_us[uuid] = stamp
                            seen[stamp] = value
                if self.sources[uuid] == "nvml_poll":
                    before = self.monotonic_ns()
                    value = self.backend.poll_utilization(uuid)
                    after = self.monotonic_ns()
                    self.samples.append(UtilSample(scope.node_id, uuid, (before+after)//2,
                        scope.monotonic_domain, value, "nvml_poll", now))
            except Exception as exc:
                self._error(scope, now, "utilization", exc)
        if self._last_pid_check is None or now - self._last_pid_check >= self.pid_check_ns:
            for scope in self.scopes:
                allowed = self.allowed_host_pids.get(scope.gpu_uuid)
                mappings = self.host_pid_mappings.get(scope.gpu_uuid, [])
                mapping_ok = (bool(mappings) and all(p.verified for p in mappings)
                              and {p.host_pid for p in mappings} == allowed)
                try:
                    observed = self.backend.running_pids(scope.gpu_uuid)
                    verified = allowed is not None and mapping_ok and not (set(observed) - allowed)
                    reason = None if verified else ("PID_allowlist_missing" if allowed is None else
                        "host_PID_mapping_evidence_missing" if not mapping_ok else "foreign_GPU_process_observed")
                    self.exclusivity.append({"gpu_uuid": scope.gpu_uuid, "monotonic_ns": now,
                        "verified": verified, "reason": reason,
                        "observed_host_pids": sorted(observed)})
                except Exception as exc:
                    self._error(scope, now, "exclusivity", exc)
                    self.exclusivity.append({"gpu_uuid": scope.gpu_uuid, "monotonic_ns": now,
                        "verified": False, "reason": "GPU_process_query_unavailable"})
            self._last_pid_check = now

    def run(self, stop_event):
        """Blocking worker entrypoint for the integration's one-per-node process."""
        try:
            while not stop_event.is_set():
                self.collect_once()
                stop_event.wait(self.poll_seconds)
        finally:
            self.finish()

    def finish(self):
        if not self._finished:
            now = self.monotonic_ns()
            # Check identities at boundaries, not on every 200ms sample.
            for scope in self.scopes:
                try:
                    info = self.backend.device_info(scope.gpu_uuid)
                    self.final_device_evidence[scope.gpu_uuid] = dict(info)
                    verified = info == self.device_evidence[scope.gpu_uuid]
                    self.device_identity_verified[scope.gpu_uuid] = verified
                    if not verified:
                        self._error(scope, now, "device_identity_changed", ValueError())
                except Exception as exc:
                    self._error(scope, now, "device_identity_recheck", exc)
            self.clock_anchors.append(asdict(self.wall_anchor()))
            self._finished = True

    def report(self):
        return {"schema": "profiler-metrics-v1", "node_id": self.scopes[0].node_id,
                'gpu_util_scope':self.utilization_scope,
                "scopes": [asdict(s) for s in self.scopes],
                "devices": self.device_evidence, "sources": self.sources,
                "final_devices": self.final_device_evidence,
                "device_identity_verified": self.device_identity_verified,
                "host_PID_mappings": {u:[asdict(p) for p in ps] for u,ps in self.host_pid_mappings.items()},
                "poll_seconds": self.poll_seconds, "PID_check_seconds": self.pid_check_ns / 1e9,
                "samples": [asdict(s) for s in self.samples], "errors": self.errors,
                "exclusivity": self.exclusivity, "wall_clock_anchors": self.clock_anchors,
                "finished": self._finished,
                "native_period_note": "driver window approximately 167ms to 1s; poll cadence is not resolution",
                "ownership_note": "host PIDs, not container-namespace PIDs; no inference from CUDA ordinal"}

    def flush(self, output_dir):
        if not self._finished:
            raise RuntimeError("refusing I/O before measurement/monitor has ended")
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=False)
        # Fresh audit directory only; never replace an older result.
        (path / "gpu_util_nvml.json").write_text(json.dumps(self.report(), indent=2), encoding="utf-8")
