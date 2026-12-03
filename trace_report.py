"""Summarize the GPU kernel intervals in one rank-0 MUSA trace."""

import argparse
from pathlib import Path
import json


def duration_ms(intervals):
    covered = 0
    stop = float("-inf")
    for start, end in sorted(intervals):
        covered += max(0, end - max(start, stop))
        stop = max(stop, end)
    return covered / 1000


def measure(path):
    events = json.loads(path.read_text())["traceEvents"]
    comm, compute = [], []
    gathers = 0
    for event in events:
        if event.get("cat") != "kernel" or event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        name = event["name"].lower()
        target = comm if "mcclkernel" in name else compute
        target.append((event["ts"], event["ts"] + event["dur"]))
        gathers += "mcclkernel_allgather" in name
    if not (comm and compute and gathers):
        raise ValueError(f"Expected MCCL AllGather and compute GPU events: {path}")
    return {"allgather_kernel_count": gathers, "collective_union_ms": duration_ms(comm),
            "compute_kernel_union_ms": duration_ms(compute),
            "collective_outside_compute_ms": duration_ms(comm + compute) - duration_ms(compute)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.trace), indent=2))
