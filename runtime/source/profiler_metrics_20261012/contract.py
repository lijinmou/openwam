"""Immutable scopes and time contracts shared by CPU-only analysis modules."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

NS_PER_SECOND = 1_000_000_000


def finite_number(value: float, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"invalid {label}")
    return result


def integer_ns(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer number of nanoseconds")
    return value


def nonnegative_integer(value: int, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (1 if positive else 0):
        raise ValueError(f"{label} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


@dataclass(frozen=True)
class DeviceScope:
    """One physical device. Multiple devices may belong to one model replica."""

    node_id: str
    gpu_uuid: str
    physical_index: int
    global_rank: int | None = None
    local_rank: int | None = None
    pci_bus_id: str | None = None
    model_replica: str | None = None

    def __post_init__(self):
        nonnegative_integer(self.physical_index, "physical GPU index")
        for label, value in (("global rank", self.global_rank), ("local rank", self.local_rank)):
            if value is not None:
                nonnegative_integer(value, label)
        if not isinstance(self.node_id, str) or not isinstance(self.gpu_uuid, str) or not self.node_id or not self.gpu_uuid:
            raise ValueError("device node, UUID, and physical index are required")

    @property
    def monotonic_domain(self) -> str:
        return f"{self.node_id}:monotonic_ns"


@dataclass(frozen=True)
class MeasurementWindow:
    start_ns: int
    end_ns: int
    clock_domain: str
    boundary_kind: str
    warmup_steps: int = 40
    measured_steps: int = 200
    boundary_evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        integer_ns(self.start_ns, "window start")
        integer_ns(self.end_ns, "window end")
        nonnegative_integer(self.warmup_steps, "warmup count")
        nonnegative_integer(self.measured_steps, "measured count", positive=True)
        if self.end_ns <= self.start_ns or not self.clock_domain or not self.boundary_kind:
            raise ValueError("invalid measurement window")
        if self.warmup_steps < 0 or self.measured_steps <= 0:
            raise ValueError("invalid warmup/measurement count")

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass(frozen=True)
class MetricResult:
    value: float | None
    unit: str
    reason: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.value is not None


@dataclass(frozen=True)
class SeriesBin:
    start_ns: int
    end_ns: int
    value_pct: float | None
    coverage_ns: int
    reason: str | None = None

    def __post_init__(self):
        integer_ns(self.start_ns, "bin start")
        integer_ns(self.end_ns, "bin end")
        nonnegative_integer(self.coverage_ns, "bin coverage")
        if self.end_ns <= self.start_ns or not 0 <= self.coverage_ns <= self.duration_ns:
            raise ValueError("invalid time bin or coverage")
        if self.value_pct is not None and not 0 <= finite_number(self.value_pct, "percentage") <= 100:
            raise ValueError("percentage outside [0, 100]")

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


def bin_windows(window: MeasurementWindow, width_ns: int = NS_PER_SECOND):
    integer_ns(width_ns, "bin width")
    if width_ns <= 0:
        raise ValueError("bin width must be positive")
    start = window.start_ns
    while start < window.end_ns:
        end = min(start + width_ns, window.end_ns)
        yield start, end
        start = end

