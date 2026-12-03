"""Explicit same-node clock mappings; never subtract clocks from two nodes."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from fractions import Fraction
import time

from .contract import finite_number, integer_ns, nonnegative_integer


@dataclass(frozen=True)
class ClockAnchor:
    source_ns: int
    monotonic_ns: int
    uncertainty_ns: int = 0

    def __post_init__(self):
        integer_ns(self.source_ns, "source timestamp")
        integer_ns(self.monotonic_ns, "monotonic timestamp")
        nonnegative_integer(self.uncertainty_ns, "clock uncertainty")


@dataclass(frozen=True)
class ClockMapping:
    node_id: str
    source_domain: str
    first: ClockAnchor
    last: ClockAnchor
    max_drift_ppm: float = 500.0
    max_anchor_uncertainty_ns: int = 2_000_000

    def __post_init__(self):
        if not self.node_id or not self.source_domain:
            raise ValueError("clock domains must be explicit")
        if finite_number(self.max_drift_ppm, "maximum clock drift") < 0:
            raise ValueError("negative maximum clock drift")
        nonnegative_integer(self.max_anchor_uncertainty_ns, "maximum clock uncertainty")
        if self.source_delta <= 0 or self.target_delta <= 0:
            raise ValueError("clock anchors must increase")
        if max(self.first.uncertainty_ns, self.last.uncertainty_ns) > self.max_anchor_uncertainty_ns:
            raise ValueError("clock anchor uncertainty exceeds contract")
        if abs(self.drift_ppm) > self.max_drift_ppm:
            raise ValueError("clock drift/jump exceeds contract; create validated segments")

    @property
    def source_delta(self):
        return self.last.source_ns - self.first.source_ns

    @property
    def target_delta(self):
        return self.last.monotonic_ns - self.first.monotonic_ns

    @property
    def drift_ppm(self):
        return float(Fraction(self.target_delta, self.source_delta) - 1) * 1_000_000

    @property
    def target_domain(self):
        return f"{self.node_id}:monotonic_ns"

    def convert(self, value_ns: int, *, allow_extrapolation: bool = False) -> int:
        integer_ns(value_ns, "source timestamp")
        if not allow_extrapolation and not self.first.source_ns <= value_ns <= self.last.source_ns:
            raise ValueError("timestamp outside calibrated clock range")
        # Do not convert epoch-scale nanoseconds to float: that loses precision.
        offset = round(Fraction((value_ns - self.first.source_ns) * self.target_delta,
                                self.source_delta))
        return self.first.monotonic_ns + offset

    def evidence(self):
        return {"node_id": self.node_id, "source_domain": self.source_domain,
                "target_domain": self.target_domain, "first": asdict(self.first),
                "last": asdict(self.last), "drift_ppm": self.drift_ppm,
                "mapping": "two_anchor_affine_no_cross_node_subtraction"}


def capture_wall_anchor() -> ClockAnchor:
    """Bracket CLOCK_REALTIME with local monotonic reads; no CUDA operation."""
    before = time.perf_counter_ns()
    wall = time.time_ns()
    after = time.perf_counter_ns()
    return ClockAnchor(wall, (before + after) // 2, (after - before + 1) // 2)

